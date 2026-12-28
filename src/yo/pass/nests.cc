/* nests.cc - Loops that compute scalars.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   Elements at positions that are sums of axes, like "2 * axis + other +
   shift", become operands of the linalg.generic, so that MLIR knows all
   about their access.  Other positions become tensor.extract in the body.  */

#include "pass/nests.h"
#include "llvm/ADT/SetVector.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "pass/shapes.h"

using namespace mlir;
using namespace yo;

OpFoldResult
length_table_t::get (int64_t size)
{
    if (!yo_isdyn (size))
        return b.getIndexAttr (size);

    /* They are the last arguments, in the same order.  */
    Block &entry = func.getBody ().front ();
    size_t at = llvm::find (order, size) - order.begin ();

    if (at < order.size ())
        return entry.getArguments ().take_back (order.size ())[at];

    order.push_back (size);

    return entry.addArgument (b.getIndexType (), func.getLoc ());
}

SmallVector<OpFoldResult>
length_table_t::get (ArrayRef<int64_t> shape)
{
    return llvm::map_to_vector (shape, [&] (int64_t n) { return get (n); });
}

RankedTensorType
yo::get_stored_tensor (Type t)
{
    auto shaped = cast<RankedTensorType> (t);

    /* Without the names of dynamic lengths.  */
    return RankedTensorType::get (shaped.getShape (),
                                  get_stored_type (shaped.getElementType ()));
}

SmallVector<int64_t>
yo::get_axis_lengths (ArrayRef<AxisOp> axes)
{
    SmallVector<int64_t> lengths;

    for (AxisOp axis : axes)
        lengths.push_back (axis.getSize ());

    return lengths;
}

SmallVector<AxisOp>
yo::to_axes (ValueRange values)
{
    return llvm::map_to_vector (values, [] (Value v)
                                { return v.getDefiningOp<AxisOp> (); });
}

/* Return the positions of the first tensor that V becomes a part of.  */
static ValueRange
get_place (Value v)
{
    for (Operation *user : v.getUsers ())
    {
        if (auto store = dyn_cast<StoreOp> (user))
            return store.getIndices ();

        if (auto bind = dyn_cast<BindOp> (user))
            return bind.getAxes ();

        if (!isa<Elementwise> (user))
            continue;

        ValueRange found = get_place (user->getResult (0));

        if (!found.empty ())
            return found;
    }

    return {};
}

SmallVector<Value>
yo::get_layout (Value v)
{
    SmallVector<AxisOp> axes = get_axes (v);
    llvm::SmallSetVector<Value, 4> layout;

    for (Value idx : get_place (v))
    {
        auto spot = get_axis_offset (idx);

        if (spot && llvm::is_contained (axes, spot->axis))
            layout.insert (spot->axis);
    }

    for (AxisOp axis : axes)
        layout.insert (axis);

    return SmallVector<Value> (layout.getArrayRef ());
}

/* Return the constant OP with a type of arith.  */
static Value
clone_number (OpBuilder &b, ConstOp op)
{
    TypedAttr n = op.getValue ();
    Type ty = get_signless_type (op.getType ());

    if (auto integer = dyn_cast<IntegerAttr> (n))
        n = b.getIntegerAttr (ty, integer.getValue ());
    else if (is_small_float (op.getType ()))
        n = b.getIntegerAttr (
            ty, cast<FloatAttr> (n).getValue ().bitcastToAPInt ());

    return arith::ConstantOp::create (b, op.getLoc (), n);
}

Value
cloner_t::clone (Value v)
{
    if (Value old = done.lookup (v))
        return old;

    Operation *op = v.getDefiningOp ();
    Value out, source;
    SmallVector<Value> in;

    if (!op)
    {
        /* The number of an iteration.  */
        out = known.lookup (v);
    }
    else if (auto axis = dyn_cast<AxisOp> (op))
    {
        out = idx (axis);
    }
    else if (auto size = dyn_cast<SizeOp> (op))
    {
        out = cast<Value> (lengths.get (int64_t (size.getSize ())));
    }
    else if (auto number = dyn_cast<ConstOp> (op))
    {
        out = clone_number (b, number);
    }
    else if (auto load = dyn_cast<LoadOp> (op))
    {
        source = known.lookup (load.getSource ());
        llvm::append_range (in, load.getIndices ());
    }
    else if (isa<ReduceOp> (op))
    {
        source = known.lookup (v);
        in = get_layout (v);
    }
    else
    {
        llvm::append_range (in, op->getOperands ());
    }

    for (Value &x : in)
        x = clone (x);

    if (source)
        out = convert_from_memory (
            b, tensor::ExtractOp::create (b, source.getLoc (), source, in),
            v.getType ());
    else if (!out)
        out = cast<Elementwise> (op).emit (b, in);

    return done[v] = out;
}

/* Return the position V if it is constant.  */
static std::optional<int64_t>
get_fixed (Value v)
{
    auto span = get_index_range (v);

    if (span && span->lo == span->hi)
        return span->lo;

    return std::nullopt;
}

/* Return the position V as a sum of loops that starts at 0, without its
   constant part.  There is none if V falls while a loop grows, or has
   another form.  */
static AffineExpr
get_expr (const nest_builder_t &n, Value v)
{
    if (auto spot = get_axis_offset (v))
    {
        if (!spot->axis)
            return n.b.getAffineConstantExpr (0);

        auto at = llvm::find (n.loops, spot->axis);

        return at == n.loops.end ()
                   ? AffineExpr ()
                   : n.b.getAffineDimExpr (at - n.loops.begin ());
    }

    Operation *op = v.getDefiningOp ();

    if (!isa_and_nonnull<AddOp, SubOp, MulOp> (op))
        return {};

    Value left = op->getOperand (0), right = op->getOperand (1);
    AffineExpr x = get_expr (n, left), y = get_expr (n, right);

    if (!x || !y)
        return {};

    if (isa<AddOp> (op))
        return x + y;

    if (isa<SubOp> (op))
        return get_fixed (right) ? x : AffineExpr ();

    /* The constant part of the other factor is left out, too.  */
    if (auto times = get_fixed (right); times && *times > 0)
        return x * *times;

    if (auto times = get_fixed (left); times && *times > 0)
        return y * *times;

    return {};
}

/* Make the element V of SOURCE, which has the lengths SHAPE, an operand,
   if its positions permit it.  */
static bool
add_load (nest_builder_t &n, Value v, Value source, ArrayRef<int64_t> shape,
          ValueRange positions)
{
    SmallVector<OpFoldResult> offsets, sizes;

    SmallVector<OpFoldResult> ones (positions.size (), n.b.getIndexAttr (1));
    SmallVector<int64_t> kept;
    SmallVector<AffineExpr> exprs;

    for (Value position : positions)
    {
        AffineExpr expr = get_expr (n, position);
        auto span = get_index_range (position);

        if (!expr || !span)
            return false;

        int64_t size = span->hi - span->lo + 1;

        offsets.push_back (n.b.getIndexAttr (span->lo));
        sizes.push_back (n.lengths.get (size));

        if (!isa<AffineConstantExpr> (expr))
        {
            kept.push_back (size);
            exprs.push_back (expr);
        }
    }

    if (ArrayRef (kept) != shape)
    {
        auto part = get_stored_tensor (get_tensor_type (
            kept, cast<ShapedType> (source.getType ()).getElementType ()));

        source = tensor::ExtractSliceOp::create (n.b, n.loc, part, source,
                                                 offsets, sizes, ones);
    }

    n.loads.push_back (v);
    n.inputs.push_back (source);
    n.maps.push_back (
        AffineMap::get (n.loops.size (), 0, exprs, n.b.getContext ()));

    return true;
}

/* Find the elements that V is computed from.  */
static void
add_loads (nest_builder_t &n, Value v)
{
    Operation *op = v.getDefiningOp ();

    if (!op || isa<ShapedType> (v.getType ()) || !n.seen.insert (op).second)
        return;

    if (isa<ReduceOp> (op))
    {
        SmallVector<Value> layout = get_layout (v);

        add_load (n, v, n.known.lookup (v), get_axis_lengths (to_axes (layout)),
                  layout);

        return;
    }

    auto load = dyn_cast<LoadOp> (op);

    if (load
        && add_load (n, v, n.known.lookup (load.getSource ()),
                     get_lengths (load.getSource ().getType ()),
                     load.getIndices ()))
        return;

    for (Value operand : op->getOperands ())
        add_loads (n, operand);
}

/* Linalg takes the length of each loop from an operand.  Add one without
   use for those of the loops after the first RANK that no operand has.  */
static void
add_shape (nest_builder_t &n, unsigned rank)
{
    SmallVector<OpFoldResult> shape;
    SmallVector<AffineExpr> exprs;

    for (unsigned i = rank; i < n.loops.size (); i++)
    {
        AffineExpr dim = n.b.getAffineDimExpr (i);

        if (llvm::any_of (n.maps, [&] (AffineMap map)
                          { return map.getResultPosition (dim); }))
            continue;

        AxisOp axis = n.loops[i];

        shape.push_back (n.lengths.get (int64_t (axis.getSize ())));
        exprs.push_back (dim);
    }

    if (shape.empty ())
        return;

    n.inputs.push_back (
        tensor::EmptyOp::create (n.b, n.loc, shape, n.b.getI8Type ()));

    n.maps.push_back (
        AffineMap::get (n.loops.size (), 0, exprs, n.b.getContext ()));
}

void
yo::relax (Value v)
{
    auto op = v.getDefiningOp<arith::ArithFastMathInterface> ();

    if (!op)
        return;

    auto flags = arith::FastMathFlags::contract | arith::FastMathFlags::reassoc;

    /* The two zeros are equal for Yo.  */
    if (isa<arith::MaximumFOp, arith::MinimumFOp> (op))
        flags = flags | arith::FastMathFlags::nsz;

    op->setAttr (op.getFastMathAttrName (),
                 arith::FastMathFlagsAttr::get (v.getContext (), flags));
}

Value
nest_builder_t::build (Value v, Value out, std::optional<ReductionKind> kind)
{
    Type ty = v.getType ();
    unsigned rank = cast<ShapedType> (out.getType ()).getRank ();

    add_loads (*this, v);
    add_shape (*this, rank);

    SmallVector<AffineExpr> first (rank);

    bindDimsList (b.getContext (), MutableArrayRef (first));
    maps.push_back (AffineMap::get (loops.size (), 0, first, b.getContext ()));

    SmallVector<utils::IteratorType> kinds (loops.size (),
                                            utils::IteratorType::reduction);

    std::fill_n (kinds.begin (), rank, utils::IteratorType::parallel);

    auto body = [&] (OpBuilder &b, Location loc, ValueRange args)
    {
        auto idx = [&] (AxisOp axis) -> Value
        {
            return linalg::IndexOp::create (
                b, loc, llvm::find (loops, axis) - loops.begin ());
        };

        cloner_t cloner (b, known, lengths, idx);

        for (auto [load, arg] : llvm::zip (loads, args))
            cloner.done[load] = convert_from_memory (b, arg, load.getType ());

        Value x = cloner.clone (v);

        if (kind)
        {
            Value old = convert_from_memory (b, args.back (), ty);

            x = arith::getReductionOp (get_arith_kind (*kind, ty), b, loc, old,
                                       x);

            relax (x);
        }

        linalg::YieldOp::create (b, loc, convert_to_memory (b, x, ty));
    };

    return linalg::GenericOp::create (b, loc, out.getType (), inputs, out, maps,
                                      kinds, body)
        .getResult (0);
}
