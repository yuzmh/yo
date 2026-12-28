/* memory.cc - Give tensors memory.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   MLIR decides which tensors can share memory, and copies as little as
   possible.  Kernels and their steps are separate: a kernel only gives whole
   tensors to its steps, and a step only has memory of its own for small
   temporary copies, on the stack.  */

#include "ir/ir.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h"
#include "mlir/Dialect/Bufferization/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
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

    if (auto step = v.getDefiningOp<StepOp> ())
        add_roots (step.getOutputs ()[0], out);

    if (auto loop = v.getDefiningOp<scf::ForOp> ())
    {
        unsigned number = cast<OpResult> (v).getResultNumber ();

        add_roots (loop.getInitArgs ()[number], out);
        add_roots (loop.getYieldedValues ()[number], out);
    }

    if (auto branch = v.getDefiningOp<scf::IfOp> ())
    {
        unsigned number = cast<OpResult> (v).getResultNumber ();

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

    for (OpOperand &result : end->getOpOperands ())
    {
        llvm::SetVector<Value> roots;

        add_roots (result.get (), roots);

        bool shared = llvm::any_of (
            roots,
            [&] (Value v)
            {
                auto arg = dyn_cast<BlockArgument> (v);

                return arg && arg.getOwner () == &entry
                       && arg.getArgNumber () != result.getOperandNumber ()
                       && end->getOperand (arg.getArgNumber ()) != arg;
            });

        if (!shared
            || result.get () == entry.getArgument (result.getOperandNumber ()))
            continue;

        result.set (bufferization::AllocTensorOp::create (
            b, end->getLoc (),
            cast<RankedTensorType> (result.get ().getType ()), ValueRange (),
            result.get ()));
    }
}

/* Make the arguments of the kernel FUNC memory, into which it stores its
   results.  */
void
take_memory (func::FuncOp func)
{
    Block &entry = func.getBody ().front ();
    OpBuilder b = OpBuilder::atBlockBegin (&entry);
    Operation *end = entry.getTerminator ();
    Location loc = func.getLoc ();
    SmallVector<Type> types;

    add_copies (entry);

    for (auto [i, arg] : llvm::enumerate (entry.getArguments ()))
    {
        /* The lengths come last.  */
        auto ty = dyn_cast<RankedTensorType> (arg.getType ());

        if (!ty)
            break;

        auto memory = MemRefType::get (ty.getShape (), ty.getElementType ());
        Value last = end->getOperand (unsigned (i));
        bool changed = last != arg;

        b.setInsertionPointToStart (&entry);
        arg.setType (memory);
        auto before = bufferization::ToTensorOp::create (b, loc, ty, arg,
                                                         /*restrict=*/true,
                                                         /*writable=*/changed);
        arg.replaceAllUsesExcept (before, before);
        types.push_back (memory);

        if (!changed)
            continue;

        b.setInsertionPoint (end);
        auto store = bufferization::MaterializeInDestinationOp::create (
            b, loc, end->getOperand (unsigned (i)), arg);

        store.setRestrict (true);
        store.setWritable (true);
    }

    end->setOperands ({});

    types.append (func.getNumArguments () - types.size (), b.getIndexType ());
    func.setFunctionType (b.getFunctionType (types, {}));
}

/* Replace all tensors of FUNC by memory.  */
LogicalResult
bufferize (func::FuncOp func)
{
    IRRewriter rewriter (func.getContext ());

    if (failed (bufferization::eliminateEmptyTensors (rewriter, func)))
        return failure ();

    /* This may leave several tensors for one argument.  The analysis only
       sees which of them depend on each other if they are the same value.  */
    for (BlockArgument arg : func.getArguments ())
    {
        bufferization::ToTensorOp first;

        func.walk (
            [&] (bufferization::ToTensorOp now)
            {
                if (now.getBuffer () != arg)
                    return;

                if (first)
                    rewriter.replaceOp (now, first);
                else
                    first = now;
            });
    }

    bufferization::OneShotBufferizationOptions options;
    bufferization::BufferizationState state;

    options.allowReturnAllocsFromLoops = true;
    options.bufferAlignment = 64;

    return bufferization::runOneShotBufferize (func, options, state);
}

/* Return the memory of type TY with the lengths LENGTHS that starts at
   START.  */
Value
get_whole (OpBuilder &b, Value start, MemRefType ty,
           ArrayRef<OpFoldResult> lengths)
{
    Location loc = start.getLoc ();

    SmallVector<OpFoldResult> strides (lengths.size ());
    OpFoldResult stride = b.getIndexAttr (1);

    for (size_t i = lengths.size (); i--;)
    {
        strides[i] = stride;

        if (!i)
            break;

        auto x = getConstantIntValue (stride),
             y = getConstantIntValue (lengths[i]);

        if (x && y)
            stride = b.getIndexAttr (*x * *y);
        else
            stride
                = arith::MulIOp::create (
                      b, loc, getValueOrCreateConstantIndexOp (b, loc, stride),
                      getValueOrCreateConstantIndexOp (b, loc, lengths[i]),
                      arith::IntegerOverflowFlags::nsw)
                      .getResult ();
    }

    Value whole = memref::ReinterpretCastOp::create (
        b, loc, start, b.getIndexAttr (0), lengths, strides);

    return memref::CastOp::create (b, loc, ty, whole);
}

/* Make the tensors that FUNC takes memory.  Return the output.  */
BlockArgument
take_step (func::FuncOp func)
{
    Block &entry = func.getBody ().front ();
    Operation *end = entry.getTerminator ();

    OpBuilder b (func.getContext ());
    BlockArgument out;
    Value target;

    /* The output is the last tensor.  */
    for (BlockArgument arg : entry.getArguments ())
    {
        if (isa<RankedTensorType> (arg.getType ()))
            out = arg;
    }

    b.setInsertionPointToStart (&entry);

    for (BlockArgument arg : entry.getArguments ())
    {
        auto ty = dyn_cast<RankedTensorType> (arg.getType ());

        if (!ty)
            continue;

        /* Without known lengths, the argument is only the start of the memory.
         */
        SmallVector<OpFoldResult> lengths = find_lengths (arg);
        bool is_known = ty.hasStaticShape ();
        auto memory = MemRefType::get (ty.getShape (), ty.getElementType ());

        SmallVector<Operation *> users (arg.getUsers ());
        arg.setType (is_known ? memory
                              : MemRefType::get ({}, ty.getElementType ()));

        Value whole
            = is_known ? Value (arg) : get_whole (b, arg, memory, lengths);

        auto before
            = bufferization::ToTensorOp::create (b, func.getLoc (), ty, whole,
                                                 /*restrict=*/true,
                                                 /*writable=*/arg == out);
        arg.replaceUsesWithIf (
            before, [&] (OpOperand &use)
            { return llvm::is_contained (users, use.getOwner ()); });

        if (arg == out)
            target = whole;
    }

    b.setInsertionPoint (end);
    auto store = bufferization::MaterializeInDestinationOp::create (
        b, func.getLoc (), end->getOperand (0), target);

    store.setRestrict (true);
    store.setWritable (true);

    end->setOperands ({});

    func.setFunctionType (b.getFunctionType (entry.getArgumentTypes (), {}));

    return out;
}

/* Move temporary memory of FUNC to the stack.  */
LogicalResult
move_to_stack (func::FuncOp func)
{
    resolve_lengths (func);

    for (auto op : collect<memref::AllocOp> (func))
    {
        MemRefType ty = op.getType (), own = ty;

        if (!ty.hasStaticShape ())
        {
            RankedTensorType room
                = find_room (op.getMixedSizes (), ty.getElementType ());

            if (room)
                ty = MemRefType::get (room.getShape (), ty.getElementType ());
        }

        if (!ty.hasStaticShape ()
            || ty.getNumElements () * ty.getElementTypeBitWidth ()
                   > 8 * max_stack_bytes)
            return op.emitError ("a step needs too much memory of its own");

        OpBuilder b = OpBuilder::atBlockBegin (&func.getBody ().front ());
        auto stack = memref::AllocaOp::create (b, op.getLoc (), ty,
                                               b.getI64IntegerAttr (64));

        if (ty == own)
        {
            op.replaceAllUsesWith (stack.getResult ());
            op.erase ();
            continue;
        }

        /* The rows only have the length that is needed.  */
        b.setInsertionPoint (op);
        Value start = memref::ReinterpretCastOp::create (
            b, op.getLoc (), MemRefType::get ({}, ty.getElementType ()), stack,
            b.getIndexAttr (0), ArrayRef<OpFoldResult> (),
            ArrayRef<OpFoldResult> ());

        op.replaceAllUsesWith (get_whole (b, start, own, op.getMixedSizes ()));
        op.erase ();
    }

    return success ();
}

}

LogicalResult
bufferize_kernels (ModuleOp mod, const yo_target_t &)
{
    for (auto func : mod.getOps<func::FuncOp> ())
    {
        if (func->hasAttr (mark::step))
            continue;

        take_memory (func);

        if (failed (bufferize (func)))
            return failure ();
    }

    return success ();
}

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
