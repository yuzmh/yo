/* flat.cc - Loops for all that is no vector.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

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

/* Return whether each unit of work writes all of V, and V belongs to the
   caller of the step.  */
bool
is_whole_result (Value v)
{
    while (auto part = v.getDefiningOp<ViewLikeOpInterface> ())
    {
        auto offsets = dyn_cast<OffsetSizeAndStrideOpInterface> (*part);

        if (offsets && !offsets.getOffsets ().empty ())
            return false;

        v = part.getViewSource ();
    }

    return isa<BlockArgument> (v);
}

/* Return whether FUNC runs more than once, for a part of the work each.  */
bool
is_shared (func::FuncOp func)
{
    auto terms = func->getAttrOfType<DenseI64ArrayAttr> (mark::unit_terms);

    return func->getAttrOfType<IntegerAttr> (mark::units).getInt () > 1
           || (terms && !terms.empty ());
}

/* Return the type of the elements that OP updates, as they are in memory.  */
Type
get_memory_type (ScatterOp op)
{
    return cast<MemRefType> (op.getDest ().getType ()).getElementType ();
}

/* Return the operation of OP on numbers in memory.  */
arith::AtomicRMWKind
get_memory_kind (ScatterOp op)
{
    Type t = get_memory_type (op);

    if (isa<IntegerType> (t))
        t = IntegerType::get (op.getContext (), t.getIntOrFloatBitWidth (),
                              op.getType ().isUnsignedInteger ()
                                  ? IntegerType::Unsigned
                                  : IntegerType::Signed);

    return get_arith_kind (*op.getKind (), t);
}

/* Return whether a GPU has an instruction that combines a number of OP
   with its memory.  */
bool
is_direct (ScatterOp op)
{
    unsigned bits = get_memory_type (op).getIntOrFloatBitWidth ();

    return op.getKind () && *op.getKind () != ReductionKind::Mul && bits >= 8
           && bits == op.getType ().getIntOrFloatBitWidth ();
}

/* Combine V with the place AT of MEMORY as OP does.  */
void
update (OpBuilder &b, const yo_target_t &target, ScatterOp op, Value memory,
        ValueRange at, Value v)
{
    Location loc = op.getLoc ();
    Type ty = op.getType ();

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

    if (target.isgpu && is_direct (op))
    {
        memref::AtomicRMWOp::create (b, loc, get_memory_kind (op), v, memory,
                                     at);
    }
    else if (target.isgpu
             && (op.getKind () || v.getType ().getIntOrFloatBitWidth () < 8))
    {
        /* Other work items may change the same byte.  */
        auto all = memref::GenericAtomicRMWOp::create (b, loc, memory, at);
        OpBuilder inner = OpBuilder::atBlockEnd (all.getBody ());
        Value now = combine (inner, all.getCurrentValue ());

        memref::AtomicYieldOp::create (inner, loc, now);
    }
    else
    {
        if (op.getKind ())
            v = combine (b, memref::LoadOp::create (b, loc, memory, at));

        memref::StoreOp::create (b, loc, v, memory, at);
    }
}

/* Let all items of a group wait until each of them is here, and see what
   the others wrote.  */
void
wait_for_group (OpBuilder &b, const yo_target_t &target, Location loc)
{
    constexpr llvm::StringLiteral scope = "workgroup";

    if (is_nvidia (target))
    {
        Value number = arith::ConstantIntOp::create (b, loc, 0, 32);

        LLVM::CallIntrinsicOp::create (
            b, loc, b.getStringAttr ("llvm.nvvm.barrier.cta.sync.aligned.all"),
            ValueRange (number));

        return;
    }

    LLVM::FenceOp::create (b, loc, LLVM::AtomicOrdering::release, scope);
    LLVM::CallIntrinsicOp::create (
        b, loc, b.getStringAttr ("llvm.amdgcn.s.barrier"), ValueRange ());

    LLVM::FenceOp::create (b, loc, LLVM::AtomicOrdering::acquire, scope);
}

/* Return the indices of the element NUMBER of a tensor with the lengths
   SIZES, whose last index is that of neighbors.  */
SmallVector<Value>
get_indices (OpBuilder &b, Location loc, num_t number,
             ArrayRef<OpFoldResult> sizes)
{
    SmallVector<Value> indices (sizes.size ());

    for (size_t i = sizes.size (); i--;)
    {
        num_t size (b, loc, sizes[i]);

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
    OpBuilder::InsertionGuard guard (b);
    IRMapping map;
    Block &body = op.getBody ().front ();

    map.map (body.getArguments (), indices);

    for (Operation &x : body.without_terminator ())
        b.clone (x, map);

    SmallVector<Value> out;

    for (Value v : body.getTerminator ()->getOperands ())
        out.push_back (map.lookupOrDefault (v));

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
run_batch (OpBuilder &b, const yo_target_t &target, ScatterOp op, num_t unit,
           int64_t batch)
{
    Location loc = op.getLoc ();
    auto ty = cast<MemRefType> (op.getDest ().getType ());
    num_t item = unit % yo_groupsize, group = unit / yo_groupsize;

    Value own = memref::AllocaOp::create (
        b, loc,
        MemRefType::get (ty.getShape (), ty.getElementType (), AffineMap (),
                         b.getI64IntegerAttr (group_space)));

    Value start = arith::getIdentityValue (get_memory_kind (op),
                                           ty.getElementType (), b, loc);

    /* Each item has every 256th element of the copy.  */
    auto for_own = [&] (llvm::function_ref<void (ValueRange)> body)
    {
        OpBuilder::InsertionGuard guard (b);
        auto loop = scf::ForOp::create (
            b, loc, item, get_index (b, loc, ty.getNumElements ()),
            get_index (b, loc, yo_groupsize));

        b.setInsertionPointToStart (loop.getBody ());
        body (get_indices (
            b, loc, { b, loop.getInductionVar () },
            getAsIndexOpFoldResult (b.getContext (), ty.getShape ())));
    };

    for_own ([&] (ValueRange at)
             { memref::StoreOp::create (b, loc, start, own, at); });

    wait_for_group (b, target, loc);

    int64_t updates = ShapedType::getNumElements (op.getSizes ());

    auto loop
        = scf::ForOp::create (b, loc, get_index (b, loc, 0),
                              get_index (b, loc, batch), get_index (b, loc, 1));

    b.setInsertionPointToStart (loop.getBody ());
    num_t i
        = (group * batch + num_t (b, loop.getInductionVar ())) * yo_groupsize
          + item;

    if (updates % (batch * yo_groupsize))
    {
        auto branch = scf::IfOp::create (b, loc, i < updates);

        b.setInsertionPointToStart (branch.thenBlock ());
    }

    run (b, target, op, get_indices (b, loc, i, op.getMixedSizes ()), own);
    b.setInsertionPointAfter (loop);
    wait_for_group (b, target, loc);

    /* Many elements may have had no update.  */
    for_own (
        [&] (ValueRange at)
        {
            num_t v (b, memref::LoadOp::create (b, loc, own, at));
            auto branch = scf::IfOp::create (b, loc, v != num_t (b, start));

            b.setInsertionPointToStart (branch.thenBlock ());
            update (b, target, op, op.getDest (), at, v);
        });
}

/* Turn OP into loops, or into what a work item runs.  */
void
lower (OpBuilder &b, const yo_target_t &target, ScatterOp op)
{
    Location loc = op.getLoc ();
    auto func = op->getParentOfType<func::FuncOp> ();
    ArrayRef<BlockArgument> args = func.getArguments ();
    SmallVector<OpFoldResult> sizes = op.getMixedSizes ();

    if (target.isgpu)
    {
        num_t unit (b, args[args.size () - 2]);

        if (auto batch = func->getAttrOfType<IntegerAttr> (mark::batch))
            run_batch (b, target, op, unit, batch.getInt ());
        else
            run (b, target, op, get_indices (b, loc, unit, sizes),
                 op.getDest ());

        return;
    }

    SmallVector<Value> first (sizes.size (), get_index (b, loc, 0));
    SmallVector<Value> last = getValueOrCreateConstantIndexOp (b, loc, sizes);

    SmallVector<Value> step (sizes.size (), get_index (b, loc, 1));

    if (op.canSplit ())
    {
        first[0] = args[args.size () - 2];
        last[0] = args.back ();
    }

    scf::buildLoopNest (b, loc, first, last, step,
                        [&] (OpBuilder &b, Location, ValueRange indices)
                        { run (b, target, op, indices, op.getDest ()); });
}

}

/* Turn all copies, linalg operations and updates of FUNC into loops for
   TARGET.  This fails if MLIR cannot do it, or if each unit of work would copy
   the whole result.  */
LogicalResult
flatten_loops (func::FuncOp func, const yo_target_t &target)
{
    IRRewriter b (func.getContext ());

    for (auto op : collect<memref::CopyOp> (func))
    {
        b.setInsertionPoint (op);

        if (op->getParentOp () == func && is_shared (func)
            && op.getSource () != op.getTarget ()
            && is_whole_result (op.getTarget ()))
            return op.emitError ("a step copies its whole result");

        if (op.getSource () != op.getTarget ())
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
    {
        b.setInsertionPoint (op);
        lower (b, target, op);
        b.eraseOp (op);
    }

    RewritePatternSet set (func.getContext ());
    memref::populateFoldMemRefAliasOpPatterns (set);

    return applyPatternsGreedily (func, std::move (set));
}

}
