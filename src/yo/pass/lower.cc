/* lower.cc - Axes become loops.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   Each yo.bind, yo.reduce and yo.store becomes one linalg.generic, whose
   loops are the axes of its value.

   Scalars have no place of their own in the result: each linalg.generic
   repeats those that it needs.  Tensors get the types that they have in
   memory.  */

#include "ir/ir.h"
#include "llvm/ADT/TypeSwitch.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "pass/nests.h"
#include "pass/pass.h"
#include "pass/shapes.h"

using namespace mlir;

namespace yo
{

namespace
{

/* The state of one kernel: what became of its LENGTHS and of its values.  */
struct lowering
{
    const yo_target_t &target;
    length_table_t lengths;
    known_values_t known;
};

typedef struct lowering lowering_t;

SmallVector<Value> lower_block (OpBuilder &b, lowering_t &l, Block &from);

/* Return a tensor over the axes DIMS for elements of type ELEMENT, which have
   no values yet.  */
Value
make_empty (OpBuilder &b, lowering_t &l, Location loc, ArrayRef<AxisOp> dims,
            Type element)
{
    return tensor::EmptyOp::create (b, loc,
                                    l.lengths.get (get_axis_lengths (dims)),
                                    get_stored_type (element));
}

/* Return OUT with the identity of KIND, for numbers of type T, everywhere.  */
Value
fill_identity (OpBuilder &b, Location loc, ReductionKind kind, Type t,
               Value out)
{
    Value start = arith::getIdentityValue (get_arith_kind (kind, t),
                                           get_signless_type (t), b, loc);

    return linalg::FillOp::create (b, loc, convert_to_memory (b, start, t), out)
        .getResult (0);
}

/* The functions lower_op add what OP becomes at B, and return the tensor that
   takes the place of its result.  This one makes a tensor without values.  */
Value
lower_op (OpBuilder &b, lowering_t &l, EmptyOp op)
{
    return tensor::EmptyOp::create (
        b, op.getLoc (), l.lengths.get (get_lengths (op.getType ())),
        get_stored_type (op.getType ().getElementType ()));
}

/* Return the elements of OP as they are in memory, or null for a scalar, which
   is repeated where it is used.  */
Value
lower_op (OpBuilder &b, lowering_t &, ConstOp op)
{
    auto all = dyn_cast<DenseElementsAttr> (op.getValue ());

    if (!all)
        return {};

    Type from = all.getElementType (), to = get_stored_type (from);
    unsigned bits = to.getIntOrFloatBitWidth ();

    if (is_small_float (from))
        all = all.mapValues (to, [&] (const APFloat &x)
                             { return x.bitcastToAPInt ().zext (bits); });
    else if (from.isUnsignedInteger ())
        all = all.mapValues (to,
                             [&] (const APInt &x) { return x.zext (bits); });
    else if (from.isIntOrIndex ())
        all = all.mapValues (to,
                             [&] (const APInt &x) { return x.sext (bits); });

    return arith::ConstantOp::create (b, op.getLoc (), all);
}

/* The axes become the loops, in the order of the dimensions.  */
Value
lower_op (OpBuilder &b, lowering_t &l, BindOp op)
{
    Location loc = op.getLoc ();
    SmallVector<AxisOp> loops = to_axes (op.getAxes ());
    Value out = make_empty (b, l, loc, loops, op.getValue ().getType ());

    return nest_builder (b, loc, l.known, l.lengths, loops)
        .build (op.getValue (), out, std::nullopt);
}

/* A reduction is computed once for each index of the axes that are left,
   even if it is used in more loops.  */
Value
lower_op (OpBuilder &b, lowering_t &l, ReduceOp op)
{
    Location loc = op.getLoc ();
    Type ty = op.getType ();
    SmallVector<AxisOp> loops = to_axes (get_layout (op.getResult ()));

    Value out = fill_identity (b, loc, op.getKind (), ty,
                               make_empty (b, l, loc, loops, ty));

    llvm::append_range (loops, to_axes (op.getAxes ()));

    return nest_builder (b, loc, l.known, l.lengths, loops)
        .build (op.getValue (), out, op.getKind ());
}

/* Compute the new elements, and insert them unless they are the whole tensor.
 */
Value
lower_op (OpBuilder &b, lowering_t &l, StoreOp op)
{
    Location loc = op.getLoc ();
    SmallVector<AxisOp> loops;
    SmallVector<OpFoldResult> offsets;
    SmallVector<int64_t> sizes;
    SmallVector<ReassociationIndices> groups;

    for (Value idx : op.getIndices ())
    {
        spot_t spot = *get_spot (idx);
        ReassociationIndices group;

        offsets.push_back (b.getIndexAttr (spot.shift));
        sizes.push_back (1);

        for (AxisOp axis : spot.axes)
        {
            int64_t n = int64_t (axis.getSize ());

            /* A dynamic length is alone.  */
            sizes.back () = sizes.back () == 1 ? n : sizes.back () * n;
            group.push_back (int64_t (loops.size ()));
            loops.push_back (axis);
        }

        if (!group.empty ())
            groups.push_back (group);
    }

    Value out = make_empty (b, l, loc, loops, op.getValue ().getType ());
    Value part = nest_builder (b, loc, l.known, l.lengths, loops)
                     .build (op.getValue (), out, std::nullopt);

    if (loops.size () > groups.size ())
        part = tensor::CollapseShapeOp::create (b, loc, part, groups);

    if (groups.size () == sizes.size ()
        && ArrayRef<int64_t> (sizes) == get_lengths (op.getDest ().getType ()))
        return part;

    return set_part (b, loc, part, l.known.lookup (op.getDest ()), offsets,
                     l.lengths.get (sizes));
}

/* Return into how many parts to cut the outer loop of OP, which runs for
   SIZES.  Several threads may not change the same element, so each part gets a
   copy of the tensor, whose type is TY.  This pays if there are many more
   updates than elements.  */
int64_t
get_num_parts (const yo_target_t &target, UpdateOp op, ArrayRef<int64_t> sizes,
               ShapedType ty)
{
    constexpr int64_t least_updates = 1 << 16, most_bits = 2 << 20;

    if (target.isgpu || !op.getKind () || !ty.hasStaticShape ()
        || has_dyn (sizes) || ty.getElementTypeBitWidth () < 8)
        return 1;

    int64_t parts = target.cores, elements = ty.getNumElements ();
    int64_t updates = computeProduct (sizes);

    if (updates < std::max (least_updates, 8 * parts * elements)
        || elements * ty.getElementTypeBitWidth () > most_bits
        || sizes[0] < parts)
        return 1;

    return parts;
}

/* Do the updates of OP to DEST for COUNT indices of the first of the AXES, from
   FIRST on.  With several PARTS, DEST has one row for each of them, and the
   next part goes on after COUNT indices.  */
Value
scatter (OpBuilder &b, lowering_t &l, UpdateOp op, ArrayRef<AxisOp> axes,
         Value dest, int64_t first, int64_t count, int64_t parts)
{
    Location loc = op.getLoc ();
    Type ty = op.getValue ().getType ();
    SmallVector<int64_t> sizes = get_axis_lengths (axes);

    if (!axes.empty ())
        sizes[0] = count;

    if (parts > 1)
        sizes.insert (sizes.begin (), parts);

    auto [known, dynamic] = decomposeMixedValues (l.lengths.get (sizes));

    auto scatter
        = ScatterOp::create (b, loc, dest.getType (), op.getKindAttr (), ty,
                             known, bool (op.getMask ()), dest, dynamic);

    OpBuilder::InsertionGuard guard (b);
    Block &body = scatter.getBody ().emplaceBlock ();

    b.setInsertionPointToEnd (&body);

    SmallVector<Value> out;
    Value offset;

    if (parts > 1)
    {
        out.push_back (body.addArgument (b.getIndexType (), loc));
        offset
            = arith::MulIOp::create (b, loc, out[0], get_index (b, loc, count));
    }
    else if (first)
    {
        offset = get_index (b, loc, first);
    }

    llvm::DenseMap<Operation *, Value> indices;

    for (AxisOp axis : axes)
    {
        Value idx = body.addArgument (b.getIndexType (), loc);

        if (offset && indices.empty ())
            idx = arith::AddIOp::create (b, loc, offset, idx);

        indices[axis] = idx;
    }

    auto idx = [&] (AxisOp axis)
    {
        return indices.lookup (axis);
    };

    cloner_t cloner (b, l.known, l.lengths, idx);

    for (Value v : op.getIndices ())
        out.push_back (cloner.clone (v));

    out.push_back (convert_to_memory (b, cloner.clone (op.getValue ()), ty));

    if (Value mask = op.getMask ())
        out.push_back (cloner.clone (mask));

    YieldOp::create (b, loc, out);

    return scatter->getResult (0);
}

/* Return DEST with the rows of COPIES combined into it as in OP.  */
Value
combine_copies (OpBuilder &b, UpdateOp op, Value copies, Value dest)
{
    Type ty = op.getValue ().getType ();
    auto kind = get_arith_kind (*op.getKind (), ty);
    unsigned rank = unsigned (cast<ShapedType> (dest.getType ()).getRank ());

    /* The innermost loop goes over the copies.  */
    AffineMap all = b.getMultiDimIdentityMap (rank + 1);
    AffineMap to = all.dropResult (rank);
    AffineMap maps[] = { to.insertResult (all.getResult (rank), 0), to };

    SmallVector<utils::IteratorType> loops (rank,
                                            utils::IteratorType::parallel);

    loops.push_back (utils::IteratorType::reduction);

    auto add = [&] (OpBuilder &b, Location loc, ValueRange args)
    {
        Value v = arith::getReductionOp (kind, b, loc,
                                         convert_from_memory (b, args[1], ty),
                                         convert_from_memory (b, args[0], ty));

        relax (v);
        linalg::YieldOp::create (b, loc, convert_to_memory (b, v, ty));
    };

    return linalg::GenericOp::create (b, op.getLoc (), dest.getType (), copies,
                                      dest, maps, loops, add)
        .getResult (0);
}

/* Do the updates in one loop, or in parts for several threads.  */
Value
lower_op (OpBuilder &b, lowering_t &l, UpdateOp op)
{
    Value dest = l.known.lookup (op.getDest ());
    auto ty = cast<RankedTensorType> (dest.getType ());
    SmallVector<AxisOp> axes;

    for (Value v : op.getOperands ())
    {
        for (AxisOp axis : get_axes (v))
        {
            if (!llvm::is_contained (axes, axis))
                axes.push_back (axis);
        }
    }

    SmallVector<int64_t> sizes = get_axis_lengths (axes);

    /* The threads share the first axis, so it should not be a short one.  */
    if (!op.getKind () && !axes.empty () && sizes[0] < 8 * l.target.cores
        && !llvm::any_of (sizes, ShapedType::isDynamic))
    {
        size_t longest = llvm::max_element (sizes) - sizes.begin ();

        std::swap (axes[0], axes[longest]);
        std::swap (sizes[0], sizes[longest]);
    }

    int64_t size = axes.empty () ? 1 : sizes[0];
    int64_t parts = get_num_parts (l.target, op, sizes, ty);

    if (parts == 1)
        return scatter (b, l, op, axes, dest, 0, size, 1);

    /* Each part starts from nothing.  */
    SmallVector<int64_t> shape (ty.getShape ());

    shape.insert (shape.begin (), parts);

    Value copies = tensor::EmptyOp::create (b, op.getLoc (), shape,
                                            ty.getElementType ());

    copies = fill_identity (b, op.getLoc (), *op.getKind (),
                            op.getValue ().getType (), copies);

    int64_t count = size / parts, rest = size % parts;

    copies = scatter (b, l, op, axes, copies, 0, count, parts);
    dest = combine_copies (b, op, copies, dest);

    if (rest)
        dest = scatter (b, l, op, axes, dest, size - rest, rest, 1);

    return dest;
}

/* Note that the values OLD became NOW.  */
void
replace (lowering_t &l, ValueRange old, ValueRange now)
{
    for (auto [from, to] : llvm::zip_equal (old, now))
        l.known[from] = to;
}

/* Lower the condition OP with both its blocks.  */
void
lower_if (OpBuilder &b, lowering_t &l, IfOp op)
{
    Value cond = TestOp::create (b, op.getLoc (), b.getI1Type (),
                                 l.known.lookup (op.getCond ()));

    auto then = [&] (OpBuilder &b, Location loc)
    {
        scf::YieldOp::create (b, loc,
                              lower_block (b, l, op.getThen ().front ()));
    };

    auto otherwise = [&] (OpBuilder &b, Location loc)
    {
        scf::YieldOp::create (b, loc,
                              lower_block (b, l, op.getElse ().front ()));
    };

    auto done = scf::IfOp::create (b, op.getLoc (), cond, then, otherwise);

    replace (l, op.getResults (), done.getResults ());
}

/* Lower the loop OP.  A yo.while in its body tells when it ends, if this is not
   only after all iterations.  */
void
lower_for (OpBuilder &b, lowering_t &l, ForOp op)
{
    Location loc = op.getLoc ();
    Block &from = op.getBody ().front ();
    SmallVector<Value> starts;
    Value first;

    if (op.getFirst ())
        first = TestOp::create (b, loc, b.getI1Type (),
                                l.known.lookup (op.getFirst ()));

    for (Value v : op.getStarts ())
        starts.push_back (l.known.lookup (v));

    auto body = [&] (OpBuilder &b, Location loc, Value number, ValueRange in)
    {
        l.known[from.getArgument (0)] = number;
        replace (l, from.getArguments ().drop_front (), in);

        SmallVector<Value> last = lower_block (b, l, from);
        Value next;

        if (op.getTested ())
            next
                = TestOp::create (b, loc, b.getI1Type (), last.pop_back_val ());

        if (first || next)
            WhileOp::create (b, loc, first, next);

        scf::YieldOp::create (b, loc, last);
    };

    auto loop
        = scf::ForOp::create (b, loc, get_index (b, loc, 0),
                              get_index (b, loc, int64_t (op.getCount ())),
                              get_index (b, loc, 1), starts, body);

    replace (l, op.getResults (), loop.getResults ());
}

/* Lower the operations of FROM, and return what became of its results.  */
SmallVector<Value>
lower_block (OpBuilder &b, lowering_t &l, Block &from)
{
    for (Operation &op : from.without_terminator ())
    {
        llvm::TypeSwitch<Operation *> (&op)
            .Case<EmptyOp, ConstOp, BindOp, ReduceOp, StoreOp, UpdateOp> (
                [&] (auto x) { l.known[x] = lower_op (b, l, x); })
            .Case<ForOp> ([&] (auto x) { lower_for (b, l, x); })
            .Case<IfOp> ([&] (auto x) { lower_if (b, l, x); });
    }

    return llvm::map_to_vector (from.getTerminator ()->getOperands (),
                                [&] (Value v) { return l.known.lookup (v); });
}

/* Replace the kernel KERN by a function on tensors as in memory, which has the
   dynamic lengths as arguments behind the others.  */
void
lower_kernel (func::FuncOp kern, const yo_target_t &target)
{
    Location loc = kern.getLoc ();

    OpBuilder b (kern);
    auto func = func::FuncOp::create (b, loc, kern.getSymName (),
                                      b.getFunctionType ({}, {}));

    Block &from = kern.getBody ().front (), &body = *func.addEntryBlock ();

    lowering_t l{ target, length_table (func, b), known_values_t () };

    for (BlockArgument arg : from.getArguments ())
        l.known[arg]
            = body.addArgument (get_stored_tensor (arg.getType ()), loc);

    b.setInsertionPointToStart (&body);

    SmallVector<Value> results = lower_block (b, l, from);

    func::ReturnOp::create (b, loc, results);

    SmallVector<SmallVector<OpFoldResult>> shapes;

    for (Type t : kern.getArgumentTypes ())
        shapes.push_back (l.lengths.get (get_lengths (t)));

    func.setFunctionType (b.getFunctionType (body.getArgumentTypes (),
                                             TypeRange (ValueRange (results))));

    for (auto [arg, shape] : llvm::zip (body.getArguments (), shapes))
        set_lengths (arg, shape);

    if (!l.lengths.order.empty ())
        func->setAttr (mark::sizes, b.getDenseI64ArrayAttr (l.lengths.order));

    kern.erase ();
}

/* Add the reductions and stores that compute V in their loops to OUT.  */
void
add_nests (Value v, llvm::SmallPtrSetImpl<Operation *> &out)
{
    for (Operation *user : v.getUsers ())
    {
        if (isa<Elementwise> (user))
            add_nests (user->getResult (0), out);
        else
            out.insert (user);
    }
}

/* Return whether OP is a reduction of so many numbers that loops for them
   alone pay.  */
bool
is_long_reduction (Operation *op)
{
    constexpr int64_t least = 64;
    auto reduce = dyn_cast<ReduceOp> (op);
    int64_t length = 1;

    if (!reduce)
        return false;

    for (int64_t n : get_axis_lengths (to_axes (reduce.getAxes ())))
        length *= get_likely_size (n);

    return length >= least;
}

/* Give expensive numbers that a reduction and somebody else need a tensor,
   as the loops would compute them twice.  */
void
share_expensive (func::FuncOp kern)
{
    SmallVector<Value> shared;

    kern.walk (
        [&] (Elementwise op)
        {
            llvm::SmallPtrSet<Operation *, 4> nests;
            Value v = op->getResult (0);

            if (op.cost () < math_cost || get_axes (v).empty ())
                return;

            add_nests (v, nests);

            if (nests.size () > 1 && llvm::any_of (nests, is_long_reduction))
                shared.push_back (v);
        });

    OpBuilder b (kern);

    for (Value v : shared)
    {
        SmallVector<AxisOp> loops = get_axes (v);

        SmallVector<Value> axes (loops.begin (), loops.end ());
        Type ty = get_tensor_type (get_axis_lengths (loops), v.getType ());

        b.setInsertionPointAfterValue (v);

        auto all = BindOp::create (b, v.getLoc (), ty, v, axes);
        Value load = LoadOp::create (b, v.getLoc (), all, axes);

        v.replaceAllUsesExcept (load, all);
    }
}

}

LogicalResult
lower_to_linalg (ModuleOp mod, const yo_target_t &target)
{
    if (failed (split_tensors (mod)))
        return failure ();

    for (auto kern : llvm::to_vector (mod.getOps<func::FuncOp> ()))
    {
        /* The memory of a GPU is slower than its functions.  */
        if (!target.isgpu)
            share_expensive (kern);

        lower_kernel (kern, target);
    }

    return success ();
}

}
