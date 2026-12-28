/* ir.cc - The dialect of Yo.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "ir/ir.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"

using namespace mlir;

#include "ir/dialect.cpp.inc"
#include "ir/enums.cpp.inc"
#include "ir/interfaces.cpp.inc"

#define GET_OP_CLASSES
#include "ir/ops.cpp.inc"

namespace yo
{

/* Tell MLIR about the operations.  */
void
YoDialect::initialize ()
{
    addOperations<
#define GET_OP_LIST
#include "ir/ops.cpp.inc"
        > ();
}

/* Return a constant with the number VAL, which a fold computed.  */
Operation *
YoDialect::materializeConstant (OpBuilder &b, Attribute val, Type, Location loc)
{
    return ConstOp::create (b, loc, cast<TypedAttr> (val));
}

/* Checks of what the user can do wrong.  */

/* Fail with an error unless AXES, which OP uses, are different axes.  */
static LogicalResult
check_axes (Operation *op, ValueRange axes)
{
    llvm::SmallPtrSet<Operation *, 8> seen;

    for (Value v : axes)
    {
        auto axis = v.getDefiningOp<AxisOp> ();

        if (!axis)
            return op->emitOpError ("needs axes, not other positions");

        if (!seen.insert (axis).second)
            return op->emitOpError ("has the same axis twice");
    }

    return success ();
}

/* A dimension can only have one axis.  */
LogicalResult
BindOp::verify ()
{
    return check_axes (*this, getAxes ());
}

/* Only axes can be reduced, and each of them once.  */
LogicalResult
ReduceOp::verify ()
{
    return check_axes (*this, getAxes ());
}

/* Return the length SIZE for the user, such as "8" or "N0+1".  */
static std::string
get_length_text (int64_t size)
{
    if (!yo_isdyn (size))
        return std::to_string (size);

    int64_t rest = yo_dynrest (size);
    std::string text = "N" + std::to_string (yo_dynindex (size));

    if (rest)
        text += (rest > 0 ? "+" : "") + std::to_string (rest);

    return text;
}

/* Fail if a position is outside of the tensor.  Those whose range is not known
   are the business of the user.  */
LogicalResult
LoadOp::verify ()
{
    auto lengths = get_lengths (getSource ().getType ());

    for (auto [idx, size] : llvm::zip (getIndices (), lengths))
    {
        auto range = get_index_range (idx);

        if (!range)
            continue;

        /* The launch checks what depends on two dynamic lengths.  */
        bool is_dyn = yo_isdyn (size);

        bool is_known
            = yo_isdyn (range->hi) == is_dyn
              && (!is_dyn || yo_dynindex (range->hi) == yo_dynindex (size));

        if (range->lo >= 0 && (!is_known || range->hi < size))
            continue;

        return emitOpError ("reaches position ")
               << get_length_text (range->lo < 0 ? range->lo : range->hi)
               << " of a dimension of length " << get_length_text (size);
    }

    return success ();
}

/* Loops and conditions.  */

/* Make a loop of COUNT iterations with an empty body, whose arguments are the
   number of the iteration and the values that begin as STARTS.  FIRST decides
   whether it runs at all, and may be null.  */
void
ForOp::build (OpBuilder &b, OperationState &state, int64_t count,
              ValueRange starts, Value first)
{
    build (b, state, starts.getTypes (), count, starts, first, false);

    Block &body = state.regions[0]->emplaceBlock ();

    body.addArgument (b.getIndexType (), state.location);

    for (Value v : starts)
        body.addArgument (v.getType (), v.getLoc ());
}

/* Make a condition with two empty blocks, which yield values of the types
   RESULTS.  */
void
IfOp::build (OpBuilder &b, OperationState &state, Value cond, TypeRange results)
{
    build (b, state, results, cond);

    for (auto &region : state.regions)
        region->emplaceBlock ();
}

/* Tensors and buffers.  */

void
add_effects (OpOperand &operand, bool reads, bool writes,
             SmallVectorImpl<MemoryEffects::EffectInstance> &effects)
{
    if (reads)
        effects.emplace_back (MemoryEffects::Read::get (), &operand);

    if (writes)
        effects.emplace_back (MemoryEffects::Write::get (), &operand);
}

LogicalResult
bufferize_operands (RewriterBase &b, DestinationStyleOpInterface op,
                    const bufferization::BufferizationOptions &options,
                    bufferization::BufferizationState &state)
{
    SmallVector<Value> operands;

    for (Value v : op->getOperands ())
    {
        if (isa<TensorType> (v.getType ()))
        {
            auto memory = bufferization::getBuffer (b, v, options, state);

            if (failed (memory))
                return failure ();

            v = *memory;
        }

        operands.push_back (v);
    }

    auto fresh = cast<DestinationStyleOpInterface> (
        cloneWithoutRegions (b, op, TypeRange{}, operands));

    for (auto [to, from] : llvm::zip (fresh->getRegions (), op->getRegions ()))
        to.takeBody (from);

    bufferization::replaceOpWithBufferizedValues (
        b, op, SmallVector<Value> (fresh.getDpsInits ()));

    return success ();
}

/* Read the element from the buffer that the tensor becomes.  */
LogicalResult
TestOp::bufferize (RewriterBase &b,
                   const bufferization::BufferizationOptions &options,
                   bufferization::BufferizationState &state)
{
    auto memory = bufferization::getBuffer (b, getSource (), options, state);

    if (failed (memory))
        return failure ();

    bufferization::replaceOpWithNewBufferizedOp<TestOp> (
        b, *this, b.getI1Type (), *memory);

    return success ();
}

/* They can if each one has a row of its own, or if it does not matter which of
   several stores to an element is the last.  A processor cannot write less than
   a byte at once, nor more than 64 bits.  */
bool
ScatterOp::canSplit ()
{
    Block &body = getBody ().front ();
    auto ty = cast<ShapedType> (getDest ().getType ());
    unsigned bits = ty.getElementTypeBitWidth ();

    if (!body.getNumArguments () || !ty.getRank () || bits < 8)
        return false;

    return (!getKind () && bits <= 64)
           || body.getTerminator ()->getOperand (0) == body.getArgument (0);
}

/* The outer dimension of the result, or the number of its words.  */
int64_t
WordsOp::getNumParts ()
{
    auto ty = cast<ShapedType> (getSource ().getType ());
    int64_t last = ty.getRank () - 1;

    if (int64_t (getDim ()) == last)
        return last ? ty.getDimSize (0) : 1;

    return ty.getDimSize (last) / 64;
}

}
