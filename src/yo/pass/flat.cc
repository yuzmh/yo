/* flat.cc - Loops for all that is no vector.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "ir/ir.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "pass/num.h"
#include "pass/pass.h"
#include "pass/shapes.h"

using namespace mlir;

namespace yo
{

namespace
{

/* Return the operation for Kind on numbers in memory.  */
arith::AtomicRMWKind
get_memory_kind (ScatterOp op)
{
    Type t = cast<MemRefType> (op.getDest ().getType ()).getElementType ();

    if (isa<IntegerType> (t))
        t = IntegerType::get (op.getContext (), t.getIntOrFloatBitWidth (),
                              op.getType ().isUnsignedInteger ()
                                  ? IntegerType::Unsigned
                                  : IntegerType::Signed);

    return get_arith_kind (*op.getKind (), t);
}

/* Return whether the memory V belongs to the caller of the step.  */
bool
is_outside (Value v)
{
    while (auto part = v.getDefiningOp<ViewLikeOpInterface> ())
        v = part.getViewSource ();

    return isa<BlockArgument> (v);
}

/* Return whether the place of the memory V is the same for each unit of
   work.  */
bool
is_fixed (Value v)
{
    while (auto part = v.getDefiningOp<ViewLikeOpInterface> ())
    {
        auto offsets = dyn_cast<OffsetSizeAndStrideOpInterface> (*part);

        if (offsets && !offsets.getOffsets ().empty ())
            return false;

        v = part.getViewSource ();
    }

    return true;
}

/* Return whether FUNC runs more than once, for a part of the work each.  */
bool
is_shared (func::FuncOp func)
{
    auto terms = func->getAttrOfType<DenseI64ArrayAttr> (mark::unit_terms);

    return func->getAttrOfType<IntegerAttr> (mark::units).getInt () > 1
           || (terms && !terms.empty ());
}

/* Return whether a GPU has an instruction that combines a number of OP
   with its memory.  */
bool
is_direct (ScatterOp op)
{
    Type memory = cast<MemRefType> (op.getDest ().getType ()).getElementType ();
    unsigned bits = memory.getIntOrFloatBitWidth ();

    return bits >= 8 && bits == op.getType ().getIntOrFloatBitWidth ()
           && *op.getKind () != ReductionKind::Mul;
}

/* Combine V with the place AT of MEMORY as OP does.  */
void
update (OpBuilder &b, const yo_target_t &target, ScatterOp op, Value memory,
        ValueRange at, Value v)
{
    Location loc = op.getLoc ();
    Type ty = op.getType ();
    bool packed = v.getType ().getIntOrFloatBitWidth () < 8;

    /* The value may have fewer bits than its memory.  */
    auto combine = [&] (OpBuilder &b, Value old)
    {
        if (!op.getKind ())
            return v;

        Value now = arith::getReductionOp (
            get_arith_kind (*op.getKind (), ty), b, loc,
            convert_from_memory (b, old, ty), convert_from_memory (b, v, ty));

        return convert_to_memory (b, now, ty);
    };

    if (!op.getKind () && !(target.isgpu && packed))
    {
        memref::StoreOp::create (b, loc, v, memory, at);
    }
    else if (!target.isgpu)
    {
        Value old = memref::LoadOp::create (b, loc, memory, at);

        memref::StoreOp::create (b, loc, combine (b, old), memory, at);
    }
    else if (op.getKind () && is_direct (op))
    {
        memref::AtomicRMWOp::create (b, loc, get_memory_kind (op), v, memory,
                                     at);
    }
    else
    {
        /* Other work items may change the same byte.  */
        auto all = memref::GenericAtomicRMWOp::create (b, loc, memory, at);
        OpBuilder inner = OpBuilder::atBlockEnd (all.getBody ());
        Value now = combine (inner, all.getCurrentValue ());

        memref::AtomicYieldOp::create (inner, loc, now);
    }
}

/* Let all items of a group wait until each of them is here, and see what
   the others wrote.  */
void
wait_for_group (OpBuilder &b, Location loc)
{
    constexpr llvm::StringLiteral scope = "workgroup";

    LLVM::FenceOp::create (b, loc, LLVM::AtomicOrdering::release, scope);
    LLVM::CallIntrinsicOp::create (
        b, loc, b.getStringAttr ("llvm.amdgcn.s.barrier"), ValueRange ());

    LLVM::FenceOp::create (b, loc, LLVM::AtomicOrdering::acquire, scope);
}

/* Return the indices of the element NUMBER of a tensor with the lengths
   SIZES, whose last index is that of neighbors.  */
SmallVector<Value>
get_indices (OpBuilder &b, Location loc, Num number,
             ArrayRef<OpFoldResult> sizes)
{
    SmallVector<Value> indices (sizes.size ());

    for (size_t i = sizes.size (); i--;)
    {
        Num size (b, loc, sizes[i]);
        indices[i] = number % size;
        number = number / size;
    }

    return indices;
}

/* Do the update of OP for INDICES in MEMORY.  */
void
run (OpBuilder &b, const yo_target_t &target, ScatterOp op, ValueRange indices,
     Value memory)
{
    IRMapping map;
    Block &body = op.getBody ().front ();

    map.map (body.getArguments (), indices);

    for (Operation &x : body.without_terminator ())
        b.clone (x, map);

    SmallVector<Value> out;

    for (Value v : body.getTerminator ()->getOperands ())
        out.push_back (map.lookupOrDefault (v));

    OpBuilder::InsertionGuard guard (b);

    if (op.getMasked ())
    {
        auto branch = scf::IfOp::create (b, op.getLoc (), out.pop_back_val ());

        b.setInsertionPointToStart (branch.thenBlock ());
    }

    Value v = out.pop_back_val ();

    update (b, target, op, memory, out, v);
}

/* Let each item do BATCH updates of OP in a copy that its group shares,
   and then add this to the memory.  */
void
run_batch (OpBuilder &b, const yo_target_t &target, ScatterOp op, int64_t batch)
{
    Location loc = op.getLoc ();
    auto number = [&] (int64_t n)
    {
        return get_index (b, loc, n);
    };

    auto func = op->getParentOfType<func::FuncOp> ();

    Num unit (b, func.getArgument (func.getNumArguments () - 2));
    Num item = unit % yo_groupsize, group = unit / yo_groupsize;

    auto ty = cast<MemRefType> (op.getDest ().getType ());

    auto own_ty
        = MemRefType::get (ty.getShape (), ty.getElementType (), AffineMap (),
                           b.getI64IntegerAttr (group_space));

    Value own = memref::AllocaOp::create (b, loc, own_ty);
    Value start = arith::getIdentityValue (get_memory_kind (op),
                                           ty.getElementType (), b, loc);

    /* Each item has every 256th element of the copy.  */
    SmallVector<OpFoldResult> shape
        = getAsIndexOpFoldResult (b.getContext (), ty.getShape ());

    auto for_own = [&] (llvm::function_ref<void (ValueRange)> body)
    {
        auto loop = scf::ForOp::create (
            b, loc, item, number (ty.getNumElements ()), number (yo_groupsize));

        OpBuilder::InsertionGuard guard (b);
        b.setInsertionPointToStart (loop.getBody ());
        body (get_indices (b, loc, { b, loop.getInductionVar () }, shape));
    };

    for_own ([&] (ValueRange at)
             { memref::StoreOp::create (b, loc, start, own, at); });

    wait_for_group (b, loc);

    int64_t updates = 1;

    for (int64_t n : op.getSizes ())
        updates *= n;

    {
        OpBuilder::InsertionGuard guard (b);
        auto loop = scf::ForOp::create (b, loc, number (0), number (batch),
                                        number (1));

        b.setInsertionPointToStart (loop.getBody ());
        Num i
            = (group * batch + Num (b, loop.getInductionVar ())) * yo_groupsize
              + item;

        if (updates % (batch * yo_groupsize))
        {
            auto branch = scf::IfOp::create (b, loc, i < updates);

            b.setInsertionPointToStart (branch.thenBlock ());
        }

        run (b, target, op, get_indices (b, loc, i, op.getMixedSizes ()), own);
    }

    wait_for_group (b, loc);

    /* Many elements may have had no update.  */
    for_own (
        [&] (ValueRange at)
        {
            Num v (b, memref::LoadOp::create (b, loc, own, at));
            auto branch = scf::IfOp::create (b, loc, v != Num (b, start));

            b.setInsertionPointToStart (branch.thenBlock ());
            update (b, target, op, op.getDest (), at, v);
        });
}

/* Turn OP into loops, or into what a work item runs.  */
void
lower (IRRewriter &b, const yo_target_t &target, ScatterOp op)
{
    Location loc = op.getLoc ();
    auto func = op->getParentOfType<func::FuncOp> ();

    b.setInsertionPoint (op);

    if (auto batch = func->getAttrOfType<IntegerAttr> (mark::batch))
    {
        run_batch (b, target, op, batch.getInt ());
    }
    else if (target.isgpu)
    {
        Num unit (b, func.getArgument (func.getNumArguments () - 2));
        run (b, target, op, get_indices (b, loc, unit, op.getMixedSizes ()),
             op.getDest ());
    }
    else
    {
        SmallVector<Value> indices;
        Value zero = get_index (b, loc, 0), one = get_index (b, loc, 1);

        for (auto [i, n] : llvm::enumerate (op.getMixedSizes ()))
        {
            Value first = zero,
                  last = getValueOrCreateConstantIndexOp (b, loc, n);

            if (!i && op.hasOwnRows ())
            {
                auto args = func.getArguments ();

                first = args.drop_back ().back ();
                last = args.back ();
            }

            auto loop = scf::ForOp::create (b, loc, first, last, one);

            indices.push_back (loop.getInductionVar ());
            b.setInsertionPointToStart (loop.getBody ());
        }

        run (b, target, op, indices, op.getDest ());
    }

    b.eraseOp (op);
}

}

LogicalResult
flatten_loops (func::FuncOp func, const yo_target_t &target)
{
    IRRewriter b (func.getContext ());

    for (auto op : collect<memref::CopyOp> (func))
    {
        if (op.getSource () == op.getTarget ())
        {
            op.erase ();
            continue;
        }

        /* Each unit of work would do this copy again.  */
        if (op->getParentOp () == func && is_shared (func)
            && is_outside (op.getTarget ()) && is_fixed (op.getTarget ()))
        {
            op.emitError ("a step copies its whole result");

            return failure ();
        }

        b.setInsertionPoint (op);
        linalg::makeMemRefCopyOp (b, op.getLoc (), op.getSource (),
                                  op.getTarget ());

        b.eraseOp (op);
    }

    for (auto op : collect<linalg::LinalgOp> (func))
    {
        b.setInsertionPoint (op);

        if (failed (linalg::linalgOpToLoops (b, op)))
            return failure ();

        b.eraseOp (op);
    }

    for (auto op : collect<ScatterOp> (func))
        lower (b, target, op);

    RewritePatternSet set (func.getContext ());
    memref::populateFoldMemRefAliasOpPatterns (set);

    return applyPatternsGreedily (func, std::move (set));
}

}
