/* nests.cc - Loops that compute scalars.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   Elements at positions that are sums of axes, like "2 * axis + other +
   shift", become operands of the linalg.generic, so that MLIR knows all
   about their access.  Other positions become tensor.extract in the body.  */

#include "pass/nests.h"
#include "llvm/ADT/SmallBitVector.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "pass/shapes.h"

using namespace mlir;
using namespace yo;

RankedTensorType
yo::get_stored_tensor (Type t)
{
    auto shaped = cast<RankedTensorType> (t);

    return RankedTensorType::get (shaped.getShape (),
                                  get_stored_type (shaped.getElementType ()));
}

SmallVector<int64_t>
yo::get_axis_lengths (ArrayRef<AxisOp> axes)
{
    return llvm::map_to_vector (axes, [] (AxisOp axis)
                                { return int64_t (axis.getSize ()); });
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

        if (isa<Elementwise> (user))
        {
            ValueRange found = get_place (user->getResult (0));

            if (!found.empty ())
                return found;
        }
    }

    return {};
}

SmallVector<Value>
yo::get_layout (Value v)
{
    SmallVector<AxisOp> axes = get_axes (v);
    SmallVector<Value> out;

    for (Value idx : get_place (v))
    {
        auto spot = get_axis_offset (idx);

        if (spot && spot->axis && llvm::is_contained (axes, spot->axis)
            && !llvm::is_contained (out, spot->axis.getResult ()))
            out.push_back (spot->axis);
    }

    for (AxisOp axis : axes)
    {
        if (!llvm::is_contained (out, axis.getResult ()))
            out.push_back (axis);
    }

    return out;
}

SmallVector<AxisOp>
yo::to_axes (ValueRange values)
{
    return llvm::map_to_vector (values, [] (Value v)
                                { return v.getDefiningOp<AxisOp> (); });
}

Value
cloner::number (ConstOp op)
{
    TypedAttr val = op.getValue ();

    if (auto integer = dyn_cast<IntegerAttr> (val))
        val = IntegerAttr::get (get_signless_type (op.getType ()),
                                integer.getValue ());
    else if (is_small_float (op.getType ()))
        val = IntegerAttr::get (
            get_signless_type (op.getType ()),
            cast<FloatAttr> (val).getValue ().bitcastToAPInt ());

    return arith::ConstantOp::create (b, op.getLoc (), val);
}

/* Return the element of SOURCE at POSITIONS, which has type TY.  */
Value
cloner::load (Value source, ValueRange positions, Type ty)
{
    SmallVector<Value> at;

    for (Value v : positions)
        at.push_back (clone (v));

    Value v = tensor::ExtractOp::create (b, source.getLoc (), source, at);

    return convert_from_memory (b, v, ty);
}

Value
cloner::clone (Value v)
{
    if (Value old = done.lookup (v))
        return old;

    Operation *op = v.getDefiningOp ();
    Value out;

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
    else if (auto constant = dyn_cast<ConstOp> (op))
    {
        out = number (constant);
    }
    else if (auto element = dyn_cast<LoadOp> (op))
    {
        out = load (known.lookup (element.getSource ()), element.getIndices (),
                    v.getType ());
    }
    else if (isa<ReduceOp> (op))
    {
        out = load (known.lookup (v), get_layout (v), v.getType ());
    }
    else
    {
        SmallVector<Value> in;

        for (Value operand : op->getOperands ())
            in.push_back (clone (operand));

        out = cast<Elementwise> (op).emit (b, in);
    }

    return done[v] = out;
}

std::optional<unsigned>
nest_builder::get_number_of (AxisOp axis) const
{
    const auto *it = llvm::find (loops, axis);

    if (it == loops.end ())
        return std::nullopt;

    return unsigned (it - loops.begin ());
}

/* Return the position V as a sum of loops that starts at 0, without its
   constant part.  There is none if V falls while a loop grows, or has
   another form.  */
std::optional<AffineExpr>
nest_builder::get_expr (Value v) const
{
    if (auto spot = get_axis_offset (v))
    {
        if (!spot->axis)
            return b.getAffineConstantExpr (0);

        if (auto number = get_number_of (spot->axis))
            return b.getAffineDimExpr (*number);

        return std::nullopt;
    }

    Operation *op = v.getDefiningOp ();

    if (!isa_and_nonnull<AddOp, SubOp, MulOp> (op))
        return std::nullopt;

    Value left = op->getOperand (0), right = op->getOperand (1);
    auto x = get_expr (left), y = get_expr (right);

    if (!x || !y)
        return std::nullopt;

    if (isa<AddOp> (op))
        return *x + *y;

    auto fixed = [] (Value v) -> std::optional<int64_t>
    {
        auto span = get_index_range (v);

        return span && span->lo == span->hi ? std::optional (span->lo)
                                            : std::nullopt;
    };

    if (isa<SubOp> (op))
        return fixed (right) ? x : std::nullopt;

    /* The constant part of the other factor is left out, too.  */
    if (auto times = fixed (right); times && *times > 0)
        return *x * *times;

    if (auto times = fixed (left); times && *times > 0)
        return *y * *times;

    return std::nullopt;
}

/* Find the elements that V is computed from.  */
void
nest_builder::collect (Value v)
{
    Operation *op = v.getDefiningOp ();

    if (!op || isa<ShapedType> (v.getType ()) || !seen.insert (op).second)
        return;

    if (isa<ReduceOp> (op))
    {
        SmallVector<Value> layout = get_layout (v);

        add_load (v, known.lookup (v), get_axis_lengths (to_axes (layout)),
                  layout);

        return;
    }

    if (auto load = dyn_cast<LoadOp> (op))
    {
        if (add_load (v, known.lookup (load.getSource ()),
                      get_lengths (load.getSource ().getType ()),
                      load.getIndices ()))
            return;
    }

    for (Value operand : op->getOperands ())
        collect (operand);
}

/* Make the element V of SOURCE, which has the lengths SHAPE, an operand,
   if its positions permit it.  */
bool
nest_builder::add_load (Value v, Value source, ArrayRef<int64_t> shape,
                        ValueRange positions)
{
    auto ty = cast<RankedTensorType> (source.getType ());
    SmallVector<OpFoldResult> offsets, sizes;

    SmallVector<OpFoldResult> strides (positions.size (), b.getIndexAttr (1));
    SmallVector<int64_t> kept;
    SmallVector<AffineExpr> exprs;

    for (Value position : positions)
    {
        auto expr = get_expr (position);
        auto span = get_index_range (position);

        if (!expr || !span)
            return false;

        int64_t size = span->hi - span->lo + 1;

        offsets.push_back (b.getIndexAttr (span->lo));
        sizes.push_back (lengths.get (size));

        if (!isa<AffineConstantExpr> (*expr))
        {
            kept.push_back (size);
            exprs.push_back (*expr);
        }
    }

    if (ArrayRef<int64_t> (kept) != shape)
    {
        auto part
            = get_stored_tensor (get_tensor_type (kept, ty.getElementType ()));

        source = tensor::ExtractSliceOp::create (b, loc, part, source, offsets,
                                                 sizes, strides);
    }

    loads.push_back (v);
    inputs.push_back (source);
    maps.push_back (
        AffineMap::get (unsigned (loops.size ()), 0, exprs, b.getContext ()));

    return true;
}

/* Linalg takes the length of each loop from an operand.  Add one without
   use for the loops that no operand has.  */
void
nest_builder::add_shape (unsigned rank)
{
    llvm::SmallBitVector have (unsigned (loops.size ()));
    have.set (0, rank);

    for (AffineMap map : maps)
    {
        for (AffineExpr expr : map.getResults ())
        {
            if (auto dim = dyn_cast<AffineDimExpr> (expr))
                have.set (dim.getPosition ());
        }
    }

    SmallVector<int64_t> shape;
    SmallVector<AffineExpr> exprs;

    for (auto [i, axis] : llvm::enumerate (loops))
    {
        if (have[unsigned (i)])
            continue;

        shape.push_back (int64_t (AxisOp (axis).getSize ()));
        exprs.push_back (b.getAffineDimExpr (unsigned (i)));
    }

    if (shape.empty ())
        return;

    inputs.push_back (
        tensor::EmptyOp::create (b, loc, lengths.get (shape), b.getI8Type ()));

    maps.push_back (
        AffineMap::get (unsigned (loops.size ()), 0, exprs, b.getContext ()));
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
nest_builder::body (OpBuilder &b, ValueRange args, Value v,
                    std::optional<ReductionKind> kind) const
{
    auto idx = [&] (AxisOp axis) -> Value
    {
        return linalg::IndexOp::create (b, loc, *get_number_of (axis));
    };

    cloner cloner (b, known, lengths, idx);

    for (auto [load, arg] : llvm::zip (loads, args))
        cloner.done[load] = convert_from_memory (b, arg, load.getType ());

    Value x = cloner.clone (v);

    if (!kind)
        return convert_to_memory (b, x, v.getType ());

    Value old = convert_from_memory (b, args.back (), v.getType ());

    x = arith::getReductionOp (get_arith_kind (*kind, v.getType ()), b, loc,
                               old, x);

    relax (x);

    return convert_to_memory (b, x, v.getType ());
}

Value
nest_builder::build (Value v, Value out, std::optional<ReductionKind> kind)
{
    unsigned rank = unsigned (cast<ShapedType> (out.getType ()).getRank ());

    collect (v);
    add_shape (rank);

    SmallVector<AffineExpr> first;

    for (unsigned i = 0; i < rank; i++)
        first.push_back (b.getAffineDimExpr (i));

    maps.push_back (
        AffineMap::get (unsigned (loops.size ()), 0, first, b.getContext ()));

    SmallVector<utils::IteratorType> iterators (loops.size (),
                                                utils::IteratorType::reduction);

    std::fill_n (iterators.begin (), rank, utils::IteratorType::parallel);

    auto make = [&] (OpBuilder &inner, Location, ValueRange args)
    {
        linalg::YieldOp::create (inner, loc, body (inner, args, v, kind));
    };

    return linalg::GenericOp::create (b, loc, out.getType (), inputs, out, maps,
                                      iterators, make)
        .getResult (0);
}
