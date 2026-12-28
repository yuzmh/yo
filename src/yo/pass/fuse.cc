/* fuse.cc - Join computations.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A tensor that is only read once does not need memory: its computation
   moves into the loops of its reader.  MLIR does the rewrite, and this file
   decides when it pays.  */

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "pass/pass.h"
#include "pass/shapes.h"
#include "pass/tiling.h"

using namespace mlir;

namespace yo
{

namespace
{

/* Return about how many cycles an element of OP takes to compute.  */
int64_t
get_cost (linalg::LinalgOp op)
{
    int64_t cost = 0;

    for (Operation &x : op.getBlock ()->without_terminator ())
    {
        if (isa<math::MathDialect> (x.getDialect ()) && !isa<math::AbsFOp> (x))
            cost += 20;
        else if (isa<arith::DivFOp, arith::RemFOp, arith::DivSIOp,
                     arith::DivUIOp, arith::RemSIOp, arith::RemUIOp> (x))
            cost += 10;
        else if (isa<tensor::ExtractOp> (x))
            cost += 4;
        else
            cost += 1;
    }

    return cost;
}

/* Return about how many cycles of computation take as long as a store and
   a load of an element of OP.  */
int64_t
get_memory_cost (linalg::LinalgOp op, bool is_gpu)
{
    /* A GPU has many more units for each byte of its memory.  But few of
       them are for long numbers, and reading several operands again takes as
       long.  */
    constexpr int64_t most_inputs = 2;

    if (is_gpu && op.getNumDpsInputs () <= most_inputs
        && getElementTypeOrSelf (op.getDpsInits ()[0]).getIntOrFloatBitWidth ()
               <= 32)
        return 64;

    return 4;
}

/* Return whether the producer of OPERAND should move into its reader.  */
bool
should_fuse (OpOperand *operand, bool is_gpu)
{
    auto maker = operand->get ().getDefiningOp<linalg::LinalgOp> ();
    auto reader = cast<linalg::LinalgOp> (operand->getOwner ());

    /* More operands than this do not fit into the registers.  */
    constexpr int64_t most = 12;

    if (!maker || maker.getNumDpsInputs () + reader.getNumDpsInputs () > most)
        return false;

    int64_t uses = std::distance (maker->use_begin (), maker->use_end ());
    int64_t again = std::max (
        get_num_iterations (reader) / get_num_iterations (maker), int64_t (1));

    if (uses * again == 1)
        return true;

    /* A product that reads each element many times would compute it as often
       in its innermost loop, where only conversions are free.  */
    constexpr int64_t many = 16;

    if (again >= many && reader.getNumReductionLoops ()
        && llvm::any_of (
            maker.getBlock ()->without_terminator (), [] (Operation &x)
            { return !isa<CastOpInterface, arith::ConstantOp> (x); }))
        return false;

    return get_cost (maker) <= get_memory_cost (maker, is_gpu);
}

/* Sums over several axes of a product, which all operands have next to
   each other, are one longer sum.  */
LogicalResult
join_sums (linalg::GenericOp op, PatternRewriter &b)
{
    if (op.getNumReductionLoops () < 2 || op.getNumDpsInputs () < 2
        || op.getNumDpsInits () != 1 || !op.getNumParallelLoops ()
        || !op.hasPureTensorSemantics () || !has_plain_body (op))
        return failure ();

    SmallVector<unsigned> reduced = get_dims (op).reduced;

    for (size_t i = 0; i + 1 < reduced.size (); ++i)
    {
        ReassociationIndices pair
            = { int64_t (reduced[i]), int64_t (reduced[i + 1]) };

        if (pair[1] != pair[0] + 1
            || !linalg::areDimSequencesPreserved (op.getIndexingMapsArray (),
                                                  pair))
            continue;

        auto done = linalg::collapseOpIterationDims (op, pair, b);

        if (failed (done))
            return failure ();

        b.replaceOp (op, done->results);

        return success ();
    }

    return failure ();
}

/* A producer that moves into a loop leaves its result there, even if
   nobody uses it.  Its tensor becomes an operand, which another rule
   removes unless only it tells the length of a loop.  */
LogicalResult
drop_result (linalg::GenericOp op, PatternRewriter &b)
{
    auto dead = llvm::find_if (
        op.getDpsInitsMutable (),
        [&] (OpOperand &x)
        {
            return op.getTiedOpResult (&x).use_empty ()
                   && op.getMatchingBlockArgument (&x).use_empty ();
        });

    if (op.getNumResults () < 2 || dead == op.getDpsInitsMutable ().end ()
        || !op.hasPureTensorSemantics ())
        return failure ();

    const unsigned inputs = unsigned (op.getNumDpsInputs ());
    const unsigned old = dead->getOperandNumber (), number = old - inputs;

    SmallVector<Value> in (op.getDpsInputs ()), out (op.getDpsInits ());
    SmallVector<AffineMap> maps = op.getIndexingMapsArray ();

    in.push_back (dead->get ());
    out.erase (out.begin () + number);
    std::rotate (maps.begin () + inputs, maps.begin () + old,
                 maps.begin () + old + 1);

    auto fresh = linalg::GenericOp::create (
        b, op.getLoc (), ValueRange (out).getTypes (), in, out, maps,
        op.getIteratorTypesArray ());

    fresh.getRegion ().takeBody (op.getRegion ());
    Block *body = fresh.getBlock ();

    body->insertArgument (inputs, body->getArgument (old).getType (),
                          op.getLoc ());

    body->eraseArgument (old + 1);
    body->getTerminator ()->eraseOperand (number);

    /* The dead result has no uses, so any value can stand for it.  */
    SmallVector<Value> results (fresh.getResults ());
    results.insert (results.begin () + number, dead->get ());
    b.replaceOp (op, results);

    return success ();
}

}

LogicalResult
fuse_loops (func::FuncOp func, const yo_target_t &target)
{
    MLIRContext *c = func.getContext ();

    RewritePatternSet join (c);
    auto may_fuse = [is_gpu = target.isgpu] (OpOperand *x)
    {
        return should_fuse (x, is_gpu);
    };

    linalg::populateElementwiseOpsFusionPatterns (join, may_fuse);
    linalg::populateConstantFoldLinalgOperations (join, may_fuse);
    linalg::populateInlineConstantOperandsPatterns (join);
    linalg::GenericOp::getCanonicalizationPatterns (join, c);
    tensor::ExtractSliceOp::getCanonicalizationPatterns (join, c);
    tensor::ExtractOp::getCanonicalizationPatterns (join, c);

    if (failed (applyPatternsGreedily (func, std::move (join))))
        return failure ();

    RewritePatternSet rest (c);
    rest.add (drop_result);
    linalg::populateEraseUnusedOperandsAndResultsPatterns (rest);

    if (!target.isgpu)
        rest.add (join_sums);

    return applyPatternsGreedily (func, std::move (rest));
}

}
