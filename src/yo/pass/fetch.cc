/* fetch.cc - Load the next rows early.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   Processors find the next line of a row by themselves, but not the next row
   of a wide matrix.  So loops over such rows ask for them early.  */

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "pass/num.h"
#include "pass/pass.h"

using namespace mlir;

namespace yo
{

namespace
{

/* Rows that are closer than this are found by the processor.  */
constexpr int64_t far_bytes = 1024;

/* A place that a loop reads.  */
struct row_read
{
    Value memory;
    SmallVector<Value> at;

    /* The dimension whose neighbors are far from each other, and how many of
       these are read at once.  */
    size_t far = 0;
    int64_t rows = 1;
};

/* Return what OP reads if it is an argument with far rows.  */
std::optional<row_read>
get_far_read (Operation *op)
{
    row_read read;
    auto vector = dyn_cast<vector::TransferReadOp> (op);

    if (auto load = dyn_cast<memref::LoadOp> (op))
    {
        read.memory = load.getMemRef ();
        read.at = llvm::to_vector (load.getIndices ());
    }
    else if (vector)
    {
        read.memory = vector.getBase ();
        read.at = llvm::to_vector (vector.getIndices ());
    }
    else
    {
        return std::nullopt;
    }

    Value whole = read.memory;

    if (auto parts = whole.getDefiningOp<memref::ExpandShapeOp> ())
        whole = parts.getSrc ();

    auto ty = dyn_cast<MemRefType> (read.memory.getType ());

    if (!ty || !ty.hasStaticShape () || ty.getRank () < 2
        || !isa<BlockArgument> (whole) || !ty.getLayout ().isIdentity ())
        return std::nullopt;

    size_t dim = size_t (ty.getRank ()) - 1;
    int64_t bits = ty.getElementTypeBitWidth ();

    do
    {
        bits *= ty.getDimSize (unsigned (dim));

        if (!dim--)
            return std::nullopt;
    } while (bits / 8 < far_bytes);
    read.far = dim;

    if (vector)
    {
        AffineMap map = vector.getPermutationMap ();

        for (auto [i, expr] : llvm::enumerate (map.getResults ()))
        {
            if (expr == getAffineDimExpr (unsigned (dim), op->getContext ()))
                read.rows = vector.getVectorType ().getDimSize (i);
        }
    }

    return read;
}

/* Return whether the row of READ changes with LOOP.  */
bool
is_step (scf::ForOp loop, const row_read &read)
{
    Value line = read.at[read.far];

    if (line == loop.getInductionVar ())
        return true;

    SetVector<Operation *> slice;
    BackwardSliceOptions options;

    options.inclusive = true;
    options.filter = [&] (Operation *op)
    {
        return loop->isProperAncestor (op);
    };

    (void)getBackwardSlice (line, &slice, options);

    return llvm::any_of (slice,
                         [&] (Operation *op)
                         {
                             return llvm::is_contained (
                                 op->getOperands (), loop.getInductionVar ());
                         });
}

/* Ask for what OP will READ some iterations of LOOP later.  */
void
fetch (scf::ForOp loop, Operation *op, const row_read &read)
{
    auto inner = dyn_cast<scf::ForOp> (op->getParentOp ());

    OpBuilder b (loop.getBody (), loop.getBody ()->begin ());
    Location loc = op->getLoc ();
    IRMapping map;

    int64_t step = *getConstantIntValue (loop.getStep ());

    Num next
        = Num (b, loop.getInductionVar ()) + (inner == loop ? step : 6 * step);

    map.map (loop.getInductionVar (), next);

    if (inner != loop)
        map.map (inner.getInductionVar (), inner.getLowerBound ());

    SetVector<Operation *> slice;
    BackwardSliceOptions options;

    options.inclusive = true;
    options.filter = [&] (Operation *x)
    {
        return loop->isProperAncestor (x);
    };

    for (Value v : read.at)
        (void)getBackwardSlice (v, &slice, options);

    if (!llvm::all_of (slice, [] (Operation *x)
                       { return isPure (x) && !x->getNumRegions (); }))
        return;

    for (Operation *x : slice)
        b.clone (*x, map);

    SmallVector<Value> at;

    for (Value v : read.at)
        at.push_back (map.lookupOrDefault (v));

    Num first (b, at[read.far]);

    for (int64_t row = 0; row < read.rows; ++row)
    {
        if (row)
            at[read.far] = first + row;

        memref::PrefetchOp::create (b, loc, read.memory, at, false, 3, true);
    }
}

void
visit (scf::ForOp loop)
{
    if (!getConstantIntValue (loop.getStep ()))
        return;

    SmallVector<std::pair<Operation *, row_read>> all;

    loop.walk (
        [&] (Operation *op)
        {
            auto read = get_far_read (op);
            Operation *up = op->getParentOp ();

            if (read && is_step (loop, *read)
                && (up == loop
                    || (isa<scf::ForOp> (up) && up->getParentOp () == loop)))
                all.emplace_back (op, *read);
        });

    for (auto &[op, read] : all)
        fetch (loop, op, read);
}

}

LogicalResult
prefetch_rows (func::FuncOp func, const yo_target_t &)
{
    func.walk ([&] (scf::ForOp loop) { visit (loop); });

    return success ();
}

}
