/* memory.cc - Give tensors memory.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   MLIR decides which tensors can share memory, and copies as little as
   possible.  Kernels and their steps are separate: a kernel only gives whole
   tensors to its steps, and a step only has memory of its own for small
   temporary copies, on the stack.  */

#include "ir/ir.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h"
#include "mlir/Dialect/Bufferization/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "pass/num.h"
#include "pass/pass.h"
#include "pass/shapes.h"
#include "pass/tiling.h"

using namespace mlir;

namespace yo
{

namespace
{

/* Add the arguments whose memory V may use to OUT.  Steps, loops and
   conditions may write their results into the memory that they start from.  */
void
add_roots (Value v, llvm::SetVector<Value> &out)
{
    if (!out.insert (v))
        return;

    if (auto arg = dyn_cast<BlockArgument> (v))
    {
        if (auto loop = dyn_cast<scf::ForOp> (arg.getOwner ()->getParentOp ()))
            add_roots (loop.getTiedLoopInit (arg)->get (), out);

        return;
    }

    unsigned number = cast<OpResult> (v).getResultNumber ();

    if (auto step = v.getDefiningOp<StepOp> ())
        add_roots (step.getOutputs ()[0], out);

    if (auto loop = v.getDefiningOp<scf::ForOp> ())
    {
        add_roots (loop.getInitArgs ()[number], out);
        add_roots (loop.getYieldedValues ()[number], out);
    }

    if (auto branch = v.getDefiningOp<scf::IfOp> ())
    {
        add_roots (branch.thenYield ().getOperand (number), out);
        add_roots (branch.elseYield ().getOperand (number), out);
    }
}

/* The kernel stores its results into the arguments one after another.
   Copy those that may be in the memory of an argument that was already
   changed.  */
void
add_copies (Block &entry)
{
    Operation *end = entry.getTerminator ();

    OpBuilder b (end);

    for (auto [i, result] : llvm::enumerate (end->getOpOperands ()))
    {
        Value v = result.get ();
        llvm::SetVector<Value> roots;

        if (v == entry.getArgument (unsigned (i)))
            continue;

        add_roots (v, roots);

        for (auto [j, arg] : llvm::enumerate (entry.getArguments ()))
        {
            if (i == j || !roots.contains (arg)
                || end->getOperand (unsigned (j)) == arg)
                continue;

            result.set (bufferization::AllocTensorOp::create (
                b, v.getLoc (), cast<RankedTensorType> (v.getType ()),
                ValueRange (), v));

            break;
        }
    }
}

/* Return the type of the memory for a tensor of type T.  */
MemRefType
get_memory_type (Type t)
{
    auto ty = cast<RankedTensorType> (t);

    return MemRefType::get (ty.getShape (), ty.getElementType ());
}

/* Return the memory of type TY with the lengths LENGTHS that starts at
   START.  */
Value
get_whole (OpBuilder &b, Value start, MemRefType ty,
           ArrayRef<OpFoldResult> lengths)
{
    Location loc = start.getLoc ();

    SmallVector<OpFoldResult> strides (lengths.size (), b.getIndexAttr (1));

    for (size_t i = lengths.size () - 1; i; --i)
        strides[i - 1]
            = (num_t (b, loc, strides[i]) * num_t (b, loc, lengths[i])).v;

    Value whole = memref::ReinterpretCastOp::create (
        b, loc, start, b.getIndexAttr (0), lengths, strides);

    return memref::CastOp::create (b, loc, ty, whole);
}

/* Make the tensor ARG memory of type TY.  Without known lengths, this may be
   only the start of the memory.  Return all of it.  */
Value
take (OpBuilder &b, BlockArgument arg, MemRefType ty, bool is_writable)
{
    Location loc = arg.getLoc ();
    Type tensor = arg.getType ();
    MemRefType memory = get_memory_type (tensor);
    SmallVector<OpFoldResult> lengths = find_lengths (arg);
    SmallVector<OpOperand *> uses;

    for (OpOperand &use : arg.getUses ())
        uses.push_back (&use);

    arg.setType (ty);

    Value whole = arg;

    if (ty != memory)
        whole = get_whole (b, arg, memory, lengths);

    Value before = bufferization::ToTensorOp::create (
        b, loc, tensor, whole, /*restrict=*/true, is_writable);

    for (OpOperand *use : uses)
        use->set (before);

    return whole;
}

/* Store the tensor V into MEMORY.  */
void
store (OpBuilder &b, Value v, Value memory)
{
    bufferization::MaterializeInDestinationOp::create (
        b, v.getLoc (), Type (), v, memory, /*restrict=*/true,
        /*writable=*/true);
}

/* Make the arguments of the kernel FUNC memory, into which it stores its
   results.  */
void
take_kernel (func::FuncOp func)
{
    Block &entry = func.getBody ().front ();
    Operation *end = entry.getTerminator ();
    OpBuilder b = OpBuilder::atBlockBegin (&entry), last (end);

    add_copies (entry);

    /* The lengths come last.  */
    for (unsigned i = 0; i < end->getNumOperands (); ++i)
    {
        BlockArgument arg = entry.getArgument (i);
        bool is_changed = end->getOperand (i) != arg;

        take (b, arg, get_memory_type (arg.getType ()), is_changed);

        if (is_changed)
            store (last, end->getOperand (i), arg);
    }

    end->setOperands ({});

    func.setFunctionType (b.getFunctionType (entry.getArgumentTypes (), {}));
}

/* Make the tensors that the step FUNC takes memory.  Return the output,
   which is the last one.  */
BlockArgument
take_step (func::FuncOp func)
{
    Block &entry = func.getBody ().front ();
    Operation *end = entry.getTerminator ();
    OpBuilder b = OpBuilder::atBlockBegin (&entry), last (end);

    auto args = llvm::make_filter_range (
        entry.getArguments (),
        [] (Value v) { return isa<RankedTensorType> (v.getType ()); });

    SmallVector<BlockArgument> tensors (args);
    BlockArgument out = tensors.back ();

    for (BlockArgument arg : tensors)
    {
        MemRefType ty = get_memory_type (arg.getType ());

        if (!ty.hasStaticShape ())
            ty = MemRefType::get ({}, ty.getElementType ());

        Value memory = take (b, arg, ty, arg == out);

        if (arg == out)
            store (last, end->getOperand (0), memory);
    }

    end->setOperands ({});

    func.setFunctionType (b.getFunctionType (entry.getArgumentTypes (), {}));

    return out;
}

/* Give each use of an empty tensor in FUNC one of its own.  As nobody reads
   these, MLIR would let several uses write into the same memory.  */
void
split_empty_tensors (func::FuncOp func)
{
    for (auto op : collect<tensor::EmptyOp> (func))
    {
        OpBuilder b (op);

        for (OpOperand &use :
             llvm::make_early_inc_range (llvm::drop_begin (op->getUses ())))
            use.set (b.clone (*op)->getResult (0));
    }
}

/* Replace all tensors of FUNC by memory.  */
LogicalResult
bufferize (func::FuncOp func)
{
    IRRewriter b (func.getContext ());

    split_empty_tensors (func);

    /* This analyzes all of FUNC, and few steps have such tensors.  */
    if (!collect<tensor::EmptyOp> (func).empty ()
        && failed (bufferization::eliminateEmptyTensors (b, func)))
        return failure ();

    /* This may leave several tensors for the same memory.  The analysis only
       sees which of them depend on each other if they are the same value.  */
    llvm::DenseMap<Value, Value> tensors;

    for (auto op : collect<bufferization::ToTensorOp> (func))
    {
        auto [first, is_new]
            = tensors.try_emplace (op.getBuffer (), op.getResult ());

        if (!is_new)
            b.replaceOp (op, first->second);
    }

    bufferization::OneShotBufferizationOptions options;
    bufferization::BufferizationState state;

    options.allowReturnAllocsFromLoops = true;
    options.bufferAlignment = yo_align;

    return bufferization::runOneShotBufferize (func, options, state);
}

/* Return whether something uses the elements of MEMORY, and not only its
   lengths.  */
bool
has_elements (Value memory)
{
    return llvm::any_of (memory.getUses (),
                         [] (OpOperand &use)
                         {
                             Operation *op = use.getOwner ();

                             if (auto nest = dyn_cast<linalg::LinalgOp> (op))
                                 return nest.payloadUsesValueFromOperand (&use);

                             if (isa<ViewLikeOpInterface> (op))
                                 return llvm::any_of (op->getResults (),
                                                      has_elements);

                             return !isa<memref::DimOp> (op);
                         });
}

/* Move temporary memory of FUNC to the stack.  */
LogicalResult
move_to_stack (func::FuncOp func)
{
    resolve_lengths (func);

    for (auto op : collect<memref::AllocOp> (func))
    {
        MemRefType ty = op.getType (), room = ty;
        SmallVector<OpFoldResult> lengths = op.getMixedSizes ();

        if (!ty.hasStaticShape ())
        {
            if (auto most = find_room (lengths, ty.getElementType ()))
                room = get_memory_type (most);
        }

        /* A loop only reads the length of some operands.  */
        if (!has_elements (op))
            room = MemRefType::get (SmallVector<int64_t> (ty.getRank (), 1),
                                    ty.getElementType ());

        if (!room.hasStaticShape ()
            || room.getNumElements () * room.getElementTypeBitWidth ()
                   > 8 * max_stack_bytes)
            return op.emitError ("a step needs too much memory of its own");

        OpBuilder b = OpBuilder::atBlockBegin (&func.getBody ().front ());
        Value memory = memref::AllocaOp::create (
            b, op.getLoc (), room, b.getI64IntegerAttr (yo_align));

        /* The rows only have the length that is needed.  */
        b.setInsertionPoint (op);

        if (room != ty)
            memory = get_whole (b, memory, ty, lengths);

        op.replaceAllUsesWith (memory);
        op.erase ();
    }

    return success ();
}

}

/* Give the tensors of all kernels in MOD memory, which steps take as
   tensors still.  This fails if MLIR cannot do it.  */
LogicalResult
bufferize_kernels (ModuleOp mod, const yo_target_t &)
{
    for (auto func : mod.getOps<func::FuncOp> ())
    {
        if (func->hasAttr (mark::step))
            continue;

        take_kernel (func);

        if (failed (bufferize (func)))
            return failure ();
    }

    return success ();
}

/* Give the tensors of FUNC memory if it is a step.  This fails if MLIR cannot
   do it, or if the step needs too much memory of its own.  */
LogicalResult
bufferize_steps (func::FuncOp func, const yo_target_t &)
{
    if (!func->hasAttr (mark::step))
        return success ();

    BlockArgument out = take_step (func);

    if (failed (bufferize (func)))
        return failure ();

    /* A step in place reads what it will replace.  */
    for (BlockArgument arg : func.getArguments ())
    {
        if (func.removeArgAttr (arg.getArgNumber (), mark::same))
            arg.replaceAllUsesWith (out);
    }

    return move_to_stack (func);
}

}
