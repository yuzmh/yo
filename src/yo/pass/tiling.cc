/* tiling.cc - What both ways to cut loops share.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "pass/tiling.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "pass/pass.h"
#include "pass/shapes.h"

using namespace mlir;
using namespace yo;
using linalg::LinalgOp;

int
yo::get_dim_of (AffineExpr expr)
{
    auto dim = dyn_cast<AffineDimExpr> (expr);

    return dim ? int (dim.getPosition ()) : -1;
}

int
yo::get_last_dim (AffineMap map)
{
    return map.getNumResults () ? get_dim_of (map.getResults ().back ()) : -1;
}

bool
yo::is_dense_along (AffineMap map, int dim)
{
    return get_last_dim (map) == dim
           && llvm::none_of (map.getResults ().drop_back (), [&] (AffineExpr x)
                             { return x.isFunctionOfDim (dim); });
}

bool
yo::has_dim (AffineMap map, int dim)
{
    return dim >= 0 && map.isFunctionOfDim (dim);
}

unsigned
yo::get_bit_width (Value v)
{
    return getElementTypeOrSelf (v.getType ()).getIntOrFloatBitWidth ();
}

SmallVector<LinalgOp>
yo::find_marked (func::FuncOp func, StringRef name)
{
    return collect<LinalgOp> (func,
                              [&] (LinalgOp op) { return op->hasAttr (name); });
}

bool
yo::is_whole_bytes (LinalgOp root, int64_t elements)
{
    Value out = root.getDpsInits ()[0];
    unsigned bits = get_bit_width (out);

    return bits >= 8
           || (cast<ShapedType> (out.getType ()).hasStaticShape ()
               && !out.getDefiningOp<tensor::ExtractSliceOp> ()
               && elements * bits % 8 == 0);
}

FailureOr<SmallVector<LoopLikeOpInterface>>
yo::cut_loops (IRRewriter &b, LinalgOp op, const scf::SCFTilingOptions &options,
               bool together)
{
    auto target = cast<TilingInterface> (op.getOperation ());

    b.setInsertionPoint (op);

    if (!together)
    {
        auto done = scf::tileUsingSCF (b, target, options);

        if (failed (done))
            return failure ();

        b.replaceOp (op, done->replacements);

        return done->loops;
    }

    scf::SCFTileAndFuseOptions both;

    both.setTilingOptions (options);
    auto done = scf::tileConsumerAndFuseProducersUsingSCF (b, target, both);

    if (failed (done))
        return failure ();

    for (OpResult v : op->getResults ())
        b.replaceAllUsesWith (v, done->replacements.lookup (v));

    return SmallVector<LoopLikeOpInterface> (done->loops);
}

/* Return whether X reads a tensor at any position, or is a function that is no
   instruction.  */
static bool
is_complex (Operation &x)
{
    return isa<tensor::ExtractOp> (x)
           || (isa<math::MathDialect> (x.getDialect ())
               && !isa<math::AbsFOp, math::SqrtOp, math::CtPopOp> (x));
}

bool
yo::has_plain_body (LinalgOp op)
{
    return llvm::none_of (
        *op.getBlock (), [] (Operation &x)
        { return is_complex (x) || isa<linalg::IndexOp> (x); });
}

bool
yo::is_plain (LinalgOp op)
{
    return has_plain_body (op) && can_be_vectors (op);
}

bool
yo::can_be_vectors (LinalgOp op)
{
    return llvm::none_of (*op.getBlock (), is_complex)
           && llvm::all_of (op->getOperands (),
                            [] (Value v) { return get_bit_width (v) >= 8; });
}

bool
yo::shares_reads (LinalgOp op, int row)
{
    /* More than a line of the cache would be read in several rounds, between
       which others need the cache.  */
    constexpr int64_t most = 32, line_bits = 1024;
    SmallVector<int64_t> sizes = get_loop_sizes (op);

    if (row < 0 || sizes[row] > most || !has_known_loops (op)
        || !can_be_vectors (op))
        return false;

    int64_t terms = count_iterations (sizes, get_dims (op).reduced);

    return terms * get_bit_width (op.getDpsInputs ()[0]) <= line_bits
           && llvm::any_of (
               op.getDpsInputOperands (), [&] (OpOperand *x)
               { return !has_dim (op.getMatchingIndexingMap (x), row); });
}

LogicalResult
yo::clean_tiles (func::FuncOp func)
{
    MLIRContext *c = func.getContext ();

    RewritePatternSet set (c);

    linalg::populateLinalgTilingCanonicalizationPatterns (set);
    scf::populateSCFForLoopCanonicalizationPatterns (set);
    scf::ForOp::getCanonicalizationPatterns (set, c);
    linalg::GenericOp::getCanonicalizationPatterns (set, c);
    tensor::populateFoldTensorEmptyPatterns (set);
    c->getLoadedDialect<tensor::TensorDialect> ()->getCanonicalizationPatterns (
        set);

    return applyPatternsGreedily (func, std::move (set));
}

void
yo::mark_small (func::FuncOp func)
{
    constexpr int64_t most = 256;

    func.walk (
        [&] (LinalgOp op)
        {
            int64_t count = 1;

            for (int64_t n : op.getStaticLoopRanges ())
                count = ShapedType::isDynamic (n) || count > most ? most + 1
                                                                  : count * n;

            if (count <= most && can_be_vectors (op))
                op->setAttr (mark::small, UnitAttr::get (func.getContext ()));
        });
}

scf::ForOp
yo::peel_loop (IRRewriter &b, scf::ForOp loop)
{
    scf::ForOp rest;
    auto step = getConstantIntValue (loop.getStep ());

    b.setInsertionPoint (loop);

    if (failed (scf::peelForLoopAndSimplifyBounds (b, loop, rest)) || !rest
        || !step)
        return rest;

    /* What is left over is shorter than a step, which MLIR cannot see any
       more.  */
    rest.walk (
        [&] (affine::AffineApplyOp size)
        {
            AffineMap map = size.getAffineMap ();

            SmallVector<Value> operands (size.getMapOperands ());

            if (operands
                    != SmallVector<Value>{ rest.getInductionVar (),
                                           rest.getUpperBound () }

                || map.getNumDims () != 1
                || map.getResult (0)
                       != b.getAffineSymbolExpr (0) - b.getAffineDimExpr (0))
                return;

            AffineExpr results[]
                = { map.getResult (0), b.getAffineConstantExpr (*step) };

            b.setInsertionPoint (size);
            b.replaceOpWithNewOp<affine::AffineMinOp> (
                size, AffineMap::get (1, 1, results, b.getContext ()),
                operands);
        });

    return rest;
}

RankedTensorType
yo::find_room (ArrayRef<OpFoldResult> shape, Type element)
{
    SmallVector<int64_t> room;

    for (OpFoldResult size : shape)
    {
        auto most = ValueBoundsConstraintSet::computeConstantBound (
            presburger::BoundType::UB, size, /*stopCondition=*/nullptr,
            ValueBoundsOptions{ /*closedUB=*/true });

        if (failed (most) || *most < 1)
            return {};

        room.push_back (*most);
    }

    return RankedTensorType::get (room, element);
}
