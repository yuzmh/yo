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

/* What an operation reads: ROWS neighbors in the dimension FAR, which are far
   from each other, behind the indices AT of MEMORY.  */
struct far_read
{
    Operation *op;
    Value memory;
    SmallVector<Value> at;
    unsigned far;
    int64_t rows;
};

typedef struct far_read far_read_t;

/* Return whether OP reads an argument with far rows, and set READ to that.  */
bool
find_far_read (Operation *op, far_read_t &read)
{
    auto load = dyn_cast<memref::LoadOp> (op);
    auto vector = dyn_cast<vector::TransferReadOp> (op);

    if (!load && !vector)
        return false;

    Value memory = op->getOperand (0), whole = memory;

    if (auto parts = whole.getDefiningOp<memref::ExpandShapeOp> ())
        whole = parts.getSrc ();

    auto ty = dyn_cast<MemRefType> (memory.getType ());

    if (!isa<BlockArgument> (whole) || !ty || !ty.hasStaticShape ()
        || !ty.getLayout ().isIdentity () || ty.getRank () < 2)
        return false;

    unsigned next = unsigned (ty.getRank ()) - 1;
    int64_t bits = ty.getElementTypeBitWidth () * ty.getDimSize (next);

    while (--next && bits < 8 * far_bytes)
        bits *= ty.getDimSize (next);

    if (bits < 8 * far_bytes)
        return false;

    read = { op, memory,
             llvm::to_vector (load ? load.getIndices () : vector.getIndices ()),
             next, 1 };

    if (!vector)
        return true;

    auto lane = vector.getPermutationMap ().getResultPosition (
        getAffineDimExpr (next, op->getContext ()));

    if (lane)
        read.rows = vector.getVectorType ().getDimSize (*lane);

    return true;
}

/* Return the operations in LOOP that compute VALUES.  */
SetVector<Operation *>
find_makers (scf::ForOp loop, ArrayRef<Value> values)
{
    SetVector<Operation *> makers;
    BackwardSliceOptions options;

    options.inclusive = true;
    options.filter = [&] (Operation *op)
    {
        return loop->isProperAncestor (op);
    };

    for (Value v : values)
        (void)getBackwardSlice (v, &makers, options);

    return makers;
}

/* Return whether the row of READ changes with LOOP.  */
bool
is_step (scf::ForOp loop, const far_read_t &read)
{
    Value i = loop.getInductionVar (), row = read.at[read.far];

    return row == i
           || llvm::any_of (
               find_makers (loop, row), [&] (Operation *op)
               { return llvm::is_contained (op->getOperands (), i); });
}

/* Ask for what READ needs some iterations of LOOP later.  */
void
fetch (scf::ForOp loop, const far_read_t &read)
{
    SetVector<Operation *> makers = find_makers (loop, read.at);

    if (!llvm::all_of (makers, [] (Operation *op)
                       { return isPure (op) && !op->getNumRegions (); }))
        return;

    auto inner = cast<scf::ForOp> (read.op->getParentOp ());
    OpBuilder b = OpBuilder::atBlockBegin (loop.getBody ());
    IRMapping map;
    int64_t step = *getConstantIntValue (loop.getStep ());

    if (inner != loop)
    {
        map.map (inner.getInductionVar (), inner.getLowerBound ());
        step *= 6;
    }

    map.map (loop.getInductionVar (),
             num_t (b, loop.getInductionVar ()) + step);

    for (Operation *op : makers)
        b.clone (*op, map);

    SmallVector<Value> at;

    for (Value v : read.at)
        at.push_back (map.lookupOrDefault (v));

    num_t first (b, at[read.far]);

    for (int64_t row = 0; row < read.rows; ++row)
    {
        if (row)
            at[read.far] = first + row;

        memref::PrefetchOp::create (b, read.op->getLoc (), read.memory, at,
                                    /*isWrite=*/false, /*localityHint=*/3,
                                    /*isDataCache=*/true);
    }
}

/* Add prefetches to LOOP for what it and the loops right in it read.  */
void
visit (scf::ForOp loop)
{
    if (!getConstantIntValue (loop.getStep ()))
        return;

    SmallVector<far_read_t> all;

    loop.walk (
        [&] (Operation *op)
        {
            Operation *up = op->getParentOp ();
            far_read_t read;

            if ((up == loop
                 || (isa<scf::ForOp> (up) && up->getParentOp () == loop))
                && find_far_read (op, read) && is_step (loop, read))
                all.push_back (read);
        });

    for (const far_read_t &read : all)
        fetch (loop, read);
}

}

/* Add prefetches to all loops of FUNC.  This never fails.  */
LogicalResult
prefetch_rows (func::FuncOp func, const yo_target_t &)
{
    func.walk (visit);

    return success ();
}

}
