/* Functions like exp as polynomials.
   SPDX-License-Identifier: MIT

   A call in a loop spills all registers, and few systems have such functions
   for vectors.  So the steps for processors compute them in place, with errors
   below 5 units in the last place.  The logarithm of the library is as fast and
   right for subnormal numbers too, so it is preferred if there is one.  */

#include "gen.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Math/Transforms/Passes.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace yo {

namespace {

struct Inline : PassWrapper<Inline, OperationPass<func::FuncOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Inline)

    explicit Inline(bool haslog) : haslog(haslog) {}

    StringRef getArgument() const final { return "yo-func"; }
    StringRef getDescription() const final { return "Compute functions"; }

    void getDependentDialects(DialectRegistry &r) const final
    {
        r.insert<arith::ArithDialect, math::MathDialect,
                 vector::VectorDialect>();
    }

    void runOnOperation() final;

    bool haslog;
};

void Inline::runOnOperation()
{
    auto isours = [this](StringRef name) {
        return name == math::ExpOp::getOperationName() ||
               name == math::TanhOp::getOperationName() ||
               (!haslog && name == math::LogOp::getOperationName());
    };

    /* Small floats are computed as F32.  */
    RewritePatternSet set(&getContext());
    populateMathF32ExpansionPatterns(set, isours);
    populateMathPolynomialApproximationPatterns(set, isours);

    if (failed(applyPatternsGreedily(getOperation(), std::move(set))))
        signalPassFailure();
}

} // namespace

std::unique_ptr<Pass> newfunc(const Target &target)
{
    return std::make_unique<Inline>(target.vectormath);
}

} // namespace yo
