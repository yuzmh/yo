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
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "pass/nests.h"
#include "pass/pass.h"
#include "pass/shapes.h"

using namespace mlir;

namespace yo
{

namespace
{

/* Lowers one kernel, operation by operation.  */
class kernel_lowering
{
  public:
    kernel_lowering (OpBuilder &b, const yo_target_t &target, func::FuncOp func)
        : b (b), target (target), func (func), lengths (func, b)
    {
    }

    void run (KernOp kern);

  private:
    OpBuilder &b;
    const yo_target_t &target;
    func::FuncOp func;
    length_table lengths;
    known_values known;

    Value empty (Location loc, ArrayRef<AxisOp> dims, Type element);
    void block (Block &blk);
    void visit (ConstOp op);
    void visit (BindOp op);
    void visit (ReduceOp op);
    void visit (StoreOp op);
    void visit (UpdateOp op);
    Value scatter (UpdateOp op, ArrayRef<AxisOp> axes, Value dest,
                   int64_t first, int64_t count, int64_t parts);

    int64_t get_parts (UpdateOp op, ArrayRef<AxisOp> axes, ShapedType ty);
    void visit (ForOp op);
    void visit (IfOp op);
    void visit_branch (OpBuilder &inner, Block &blk);

    SmallVector<Value>
    lookup (ValueRange all)
    {
        return llvm::map_to_vector (all,
                                    [&] (Value v) { return known.lookup (v); });
    }

    void
    replace (ValueRange old, ValueRange now)
    {
        for (auto [from, to] : llvm::zip (old, now))
            known[from] = to;
    }
};

/* Return a tensor without values over the axes DIMS.  */
Value
kernel_lowering::empty (Location loc, ArrayRef<AxisOp> dims, Type element)
{
    return tensor::EmptyOp::create (b, loc,
                                    lengths.get (get_axis_lengths (dims)),
                                    get_stored_type (element));
}

void
kernel_lowering::visit (ConstOp op)
{
    auto all = dyn_cast<DenseElementsAttr> (op.getValue ());

    /* Scalars are repeated where they are used.  */
    if (!all)
        return;

    Type from = all.getElementType (), to = get_stored_type (from);

    if (is_small_float (from))
    {
        all = all.mapValues (
            to, [&] (const APFloat &x)
            { return x.bitcastToAPInt ().zext (to.getIntOrFloatBitWidth ()); });
    }
    else if (isa<IntegerType, IndexType> (from))
    {
        unsigned bits = to.getIntOrFloatBitWidth ();
        bool sign = !from.isUnsignedInteger ();

        all = all.mapValues (
            to, [&] (const APInt &x)
            { return sign ? x.sextOrTrunc (bits) : x.zextOrTrunc (bits); });
    }

    known[op] = arith::ConstantOp::create (b, op.getLoc (), all);
}

void
kernel_lowering::visit (BindOp op)
{
    SmallVector<AxisOp> loops = to_axes (op.getAxes ());
    Value out = empty (op.getLoc (), loops, op.getValue ().getType ());

    known[op] = nest_builder (b, op.getLoc (), known, lengths, loops)
                    .build (op.getValue (), out, std::nullopt);
}

/* A reduction is computed once for each index of the axes that are left,
   even if it is used in more loops.  */
void
kernel_lowering::visit (ReduceOp op)
{
    Location loc = op.getLoc ();
    Type ty = op.getType ();
    SmallVector<AxisOp> loops = to_axes (get_layout (op.getResult ()));

    Value start = arith::getIdentityValue (get_arith_kind (op.getKind (), ty),
                                           get_signless_type (ty), b, loc);

    Value out = empty (loc, loops, ty);

    out = linalg::FillOp::create (b, loc, convert_to_memory (b, start, ty), out)
              .getResult (0);

    llvm::append_range (loops, to_axes (op.getAxes ()));
    known[op] = nest_builder (b, loc, known, lengths, loops)
                    .build (op.getValue (), out, op.getKind ());
}

void
kernel_lowering::visit (StoreOp op)
{
    Location loc = op.getLoc ();
    Value dest = known.lookup (op.getDest ());
    SmallVector<AxisOp> loops;
    SmallVector<OpFoldResult> offsets, sizes;

    for (Value idx : op.getIndices ())
    {
        axis_offset spot = *get_axis_offset (idx);
        int64_t size = spot.axis ? int64_t (spot.axis.getSize ()) : 1;

        offsets.push_back (b.getIndexAttr (spot.shift));
        sizes.push_back (lengths.get (size));

        if (spot.axis)
            loops.push_back (spot.axis);
    }

    Value out = empty (loc, loops, op.getValue ().getType ());
    Value part = nest_builder (b, loc, known, lengths, loops)
                     .build (op.getValue (), out, std::nullopt);

    if (ArrayRef<int64_t> (get_axis_lengths (loops))
        != get_lengths (op.getDest ().getType ()))
        part = set_part (b, loc, part, dest, offsets, sizes);

    known[op] = part;
}

/* Return into how many parts to cut the outer loop of OP.  Several threads
   may not change the same element, so each part gets a copy of the tensor,
   whose type is TY.  This pays if there are many more updates than
   elements.  */
int64_t
kernel_lowering::get_parts (UpdateOp op, ArrayRef<AxisOp> axes, ShapedType ty)
{
    constexpr int64_t least_updates = 1 << 16, most_bytes = 256 << 10;

    if (target.isgpu || !op.getKind () || axes.empty () || !ty.hasStaticShape ()
        || has_dyn (get_axis_lengths (axes))
        || ty.getElementTypeBitWidth () < 8)
        return 1;

    int64_t updates = 1, elements = ty.getNumElements ();

    for (AxisOp axis : axes)
        updates *= int64_t (axis.getSize ());

    int64_t parts = target.cores;

    if (updates < least_updates || updates < 8 * parts * elements
        || elements * ty.getElementTypeBitWidth () / 8 > most_bytes
        || int64_t (AxisOp (axes[0]).getSize ()) < parts)
        return 1;

    return parts;
}

/* Do the updates of OP for COUNT indices of the first of the AXES, from
   FIRST on.  With several PARTS, DEST has one row for each of them.  */
Value
kernel_lowering::scatter (UpdateOp op, ArrayRef<AxisOp> axes, Value dest,
                          int64_t first, int64_t count, int64_t parts)
{
    Location loc = op.getLoc ();
    Type ty = op.getValue ().getType ();
    SmallVector<int64_t> sizes;

    if (parts > 1)
        sizes.push_back (parts);

    for (AxisOp axis : axes)
        sizes.push_back (int64_t (axis.getSize ()));

    if (!axes.empty ())
        sizes[parts > 1] = count;

    SmallVector<int64_t> fixed;
    SmallVector<Value> dynamic;

    dispatchIndexOpFoldResults (lengths.get (sizes), dynamic, fixed);
    auto scatter
        = ScatterOp::create (b, loc, dest.getType (), op.getKindAttr (), ty,
                             fixed, bool (op.getMask ()), dest, dynamic);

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

    cloner cloner (b, known, lengths, idx);

    for (Value v : op.getIndices ())
        out.push_back (cloner.clone (v));

    out.push_back (convert_to_memory (b, cloner.clone (op.getValue ()), ty));

    if (Value mask = op.getMask ())
        out.push_back (cloner.clone (mask));

    YieldOp::create (b, loc, out);

    return scatter->getResult (0);
}

void
kernel_lowering::visit (UpdateOp op)
{
    Location loc = op.getLoc ();
    Value dest = known.lookup (op.getDest ());
    auto dest_ty = cast<RankedTensorType> (dest.getType ());
    llvm::SmallSetVector<Operation *, 4> all;

    for (Value v : op.getOperands ())
    {
        if (v != op.getDest ())
            all.insert_range (get_axes (v));
    }

    auto axes = llvm::map_to_vector (all, [] (Operation *axis)
                                     { return cast<AxisOp> (axis); });

    int64_t size = axes.empty () ? 1 : int64_t (axes[0].getSize ());

    int64_t parts = get_parts (op, axes, dest_ty);

    if (parts == 1)
    {
        known[op] = scatter (op, axes, dest, 0, size, 1);

        return;
    }

    /* Each part starts from nothing.  */
    Type ty = op.getValue ().getType ();
    auto kind = get_arith_kind (*op.getKind (), ty);
    SmallVector<int64_t> shape = { parts };

    llvm::append_range (shape, dest_ty.getShape ());
    Value start = convert_to_memory (
        b, arith::getIdentityValue (kind, get_signless_type (ty), b, loc), ty);

    Value copies
        = tensor::EmptyOp::create (b, loc, shape, dest_ty.getElementType ());

    copies = linalg::FillOp::create (b, loc, start, copies).getResult (0);
    int64_t count = size / parts;

    copies = scatter (op, axes, copies, 0, count, parts);

    /* The sum of all parts comes on top of the old elements.  */
    unsigned rank = unsigned (dest_ty.getRank ());
    SmallVector<AffineExpr> from = { b.getAffineDimExpr (rank) }, to;

    for (unsigned i = 0; i < rank; ++i)
    {
        from.push_back (b.getAffineDimExpr (i));
        to.push_back (b.getAffineDimExpr (i));
    }

    AffineMap maps[] = { AffineMap::get (rank + 1, 0, from, b.getContext ()),
                         AffineMap::get (rank + 1, 0, to, b.getContext ()) };

    SmallVector<utils::IteratorType> loops (rank,
                                            utils::IteratorType::parallel);

    loops.push_back (utils::IteratorType::reduction);
    Value sum = linalg::GenericOp::create (
                    b, loc, dest_ty, copies, dest, maps, loops,
                    [&] (OpBuilder &b, Location loc, ValueRange args)
                    {
                        Value v = arith::getReductionOp (
                            kind, b, loc, convert_from_memory (b, args[1], ty),
                            convert_from_memory (b, args[0], ty));

                        relax (v);
                        linalg::YieldOp::create (b, loc,
                                                 convert_to_memory (b, v, ty));
                    })
                    .getResult (0);

    /* What is left over continues it.  */
    int64_t done = count * parts;

    known[op]
        = done == size ? sum : scatter (op, axes, sum, done, size - done, 1);
}

/* Lower the block BLK of a condition to the end of that of INNER.  */
void
kernel_lowering::visit_branch (OpBuilder &inner, Block &blk)
{
    OpBuilder::InsertionGuard guard (b);
    b.setInsertionPointToEnd (inner.getInsertionBlock ());
    block (blk);
    SmallVector<Value> last = lookup (blk.getTerminator ()->getOperands ());

    scf::YieldOp::create (b, blk.getTerminator ()->getLoc (), last);
}

void
kernel_lowering::visit (IfOp op)
{
    Value cond = TestOp::create (b, op.getLoc (), b.getI1Type (),
                                 known.lookup (op.getCond ()));

    auto branch = scf::IfOp::create (
        b, op.getLoc (), cond, [&] (OpBuilder &inner, Location)
        { visit_branch (inner, op.getThen ().front ()); },
        [&] (OpBuilder &inner, Location)
        { visit_branch (inner, op.getElse ().front ()); });

    replace (op.getResults (), branch.getResults ());
}

void
kernel_lowering::visit (ForOp op)
{
    Location loc = op.getLoc ();
    Value first;

    if (op.getFirst ())
        first = TestOp::create (b, loc, b.getI1Type (),
                                known.lookup (op.getFirst ()));

    Value zero = get_index (b, loc, 0);
    Value one = get_index (b, loc, 1);
    Value count = get_index (b, loc, int64_t (op.getCount ()));

    SmallVector<Value> starts = lookup (op.getStarts ());

    auto loop = scf::ForOp::create (b, loc, zero, count, one, starts);

    OpBuilder::InsertionGuard guard (b);
    Block &body = op.getBody ().front ();

    if (starts.empty ())
        b.setInsertionPoint (loop.getBody ()->getTerminator ());
    else
        b.setInsertionPointToEnd (loop.getBody ());

    replace (body.getArguments (), loop.getBody ()->getArguments ());

    block (body);

    SmallVector<Value> last = lookup (body.getTerminator ()->getOperands ());
    Value next;

    if (op.getTested ())
        next = TestOp::create (b, loc, b.getI1Type (), last.pop_back_val ());

    if (first || next)
        WhileOp::create (b, loc, first, next);

    if (!starts.empty ())
        scf::YieldOp::create (b, loc, last);

    replace (op.getResults (), loop.getResults ());
}

void
kernel_lowering::block (Block &blk)
{
    for (Operation &op : blk.without_terminator ())
    {
        llvm::TypeSwitch<Operation *> (&op)
            .Case<ConstOp, BindOp, ReduceOp, StoreOp, UpdateOp, ForOp, IfOp> (
                [&] (auto x) { visit (x); })
            .Case<EmptyOp> (
                [&] (EmptyOp x)
                {
                    auto ty = get_stored_tensor (x.getType ());

                    known[x] = tensor::EmptyOp::create (
                        b, x.getLoc (),
                        lengths.get (get_lengths (x.getType ())),
                        ty.getElementType ());
                });
    }
}

void
kernel_lowering::run (KernOp kern)
{
    Location loc = kern.getLoc ();
    SmallVector<Type> types;

    for (Type t : kern.getArgumentTypes ())
        types.push_back (get_stored_tensor (t));

    func.setFunctionType (b.getFunctionType (types, types));
    Block *entry = func.addEntryBlock ();
    Block &body = kern.getBody ().front ();

    b.setInsertionPointToStart (entry);

    replace (body.getArguments (), entry->getArguments ());

    block (body);

    SmallVector<Value> last = lookup (body.getTerminator ()->getOperands ());

    func::ReturnOp::create (b, loc, last);

    /* Now all lengths that the kernel needs are arguments.  */
    for (BlockArgument arg : body.getArguments ())
        (void)lengths.get (get_lengths (arg.getType ()));

    types.append (lengths.get_order ().size (), b.getIndexType ());
    func.setFunctionType (
        b.getFunctionType (types, func.getFunctionType ().getResults ()));

    if (lengths.get_order ().empty ())
    {
        kern.erase ();

        return;
    }

    func->setAttr (mark::sizes, b.getDenseI64ArrayAttr (lengths.get_order ()));

    for (BlockArgument arg : body.getArguments ())
        set_lengths (entry->getArgument (arg.getArgNumber ()),
                     lengths.get (get_lengths (arg.getType ())));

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
    constexpr uint64_t least = 64;
    auto reduce = dyn_cast<ReduceOp> (op);
    uint64_t length = 1;

    if (reduce)
        for (AxisOp axis : to_axes (reduce.getAxes ()))
            length *= uint64_t (get_likely_size (int64_t (axis.getSize ())));

    return length >= least;
}

/* Give expensive numbers that a reduction and somebody else need a tensor,
   as the loops would compute them twice.  */
void
share_expensive (KernOp kern)
{
    SmallVector<Value> shared;

    kern.walk (
        [&] (Elementwise op)
        {
            if (!isa<ExpOp, LogOp, SinOp, CosOp, TanhOp, PowOp, ErfOp> (op)
                || get_axes (op->getResult (0)).empty ())
                return;

            llvm::SmallPtrSet<Operation *, 4> nests;

            add_nests (op->getResult (0), nests);

            if (nests.size () > 1 && llvm::any_of (nests, is_long_reduction))
                shared.push_back (op->getResult (0));
        });

    for (Value v : shared)
    {
        OpBuilder b (v.getContext ());
        b.setInsertionPointAfterValue (v);
        SmallVector<Value> axes;
        SmallVector<int64_t> shape;

        for (AxisOp axis : get_axes (v))
        {
            axes.push_back (axis);
            shape.push_back (int64_t (axis.getSize ()));
        }

        auto all = BindOp::create (
            b, v.getLoc (), get_tensor_type (shape, v.getType ()), v, axes);

        Value load = LoadOp::create (b, v.getLoc (), v.getType (), all, axes);

        v.replaceAllUsesExcept (load, all);
    }
}

}

LogicalResult
lower_to_linalg (ModuleOp mod, const yo_target_t &target)
{
    uint64_t next_id = 0;

    mod.walk ([&] (AxisOp axis)
              { next_id = std::max (next_id, uint64_t (axis.getId ()) + 1); });

    /* First, only elements are left in the dialect of Yo itself.  */
    RewritePatternSet set (mod.getContext ());
    populate_whole_tensor_patterns (set, next_id);
    LoadOp::getCanonicalizationPatterns (set, mod.getContext ());

    if (failed (applyPatternsGreedily (mod, std::move (set))))
        return failure ();

    OpBuilder b (mod.getContext ());

    for (KernOp kern : llvm::to_vector (mod.getOps<KernOp> ()))
    {
        /* The memory of a GPU is slower than its functions.  */
        if (!target.isgpu)
            share_expensive (kern);

        b.setInsertionPoint (kern);
        auto func = func::FuncOp::create (b, kern.getLoc (), kern.getSymName (),
                                          b.getFunctionType ({}, {}));

        kernel_lowering (b, target, func).run (kern);
    }

    return success ();
}

}
