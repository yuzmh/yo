/* What a device can compute.
   SPDX-License-Identifier: MIT

   YoPi does not imitate types that a device has no instructions for.  A kernel
   that computes with one is an error.  Memory consists of bits, so that every
   device can store, load and choose elements of all types, and yo.bits gives
   their bits.  */

#include "gen.h"

#include "ir.h"

#include "llvm/TargetParser/Triple.h"
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;

namespace yo {

namespace {

/* Return whether TARGET converts the small float T from and to F32.  */
bool converts(const Target &target, Type t)
{
    StringRef chip = target.cpu;

    /* The conversions came with these two lines of accelerators.  */
    if (!target.isgpu)
        return false;
    if (chip.starts_with("gfx94"))
        return isa<Float8E5M2FNUZType, Float8E4M3FNUZType>(t);

    return chip.starts_with("gfx95") && isa<Float8E5M2Type, Float8E4M3FNType>(t);
}

/* Return whether TARGET has instructions for sums and products of T.  */
bool computes(const Target &target, Type t)
{
    llvm::Triple triple(target.triple);

    if (t.isF80())
        return !target.isgpu && triple.isX86() && !triple.isOSWindows();
    if (t.isF128())
        return triple.isSystemZ() ||
               (triple.isPPC64() &&
                StringRef(target.features).contains("+float128"));

    return !issmall(t);
}

/* Return whether OP is a function that a processor gets from the C library, and
   that a GPU only has for smaller floats.  */
bool isfunction(Operation *op)
{
    return isa<ExpOp, Exp2Op, Expm1Op, LogOp, Log2Op, Log10Op, Log1pOp, SinOp,
               CosOp, TanOp, AsinOp, AcosOp, AtanOp, SinhOp, CoshOp, TanhOp,
               AsinhOp, AcoshOp, AtanhOp, ErfOp, ErfcOp, CbrtOp, PowOp,
               Atan2Op>(op);
}

struct Able : PassWrapper<Able, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Able)

    Target target;

    explicit Able(const Target &target) : target(target) {}

    StringRef getArgument() const final { return "yo-able"; }
    StringRef getDescription() const final { return "Check the device"; }

    void runOnOperation() final
    {
        getOperation().walk([&](Operation *op) {
            if (!isa<Elementwise, ReduceOp, UpdateOp>(op) ||
                isa<SelectOp, BitsOp>(op))
                return WalkResult::advance();

            /* Without an operation, an update only stores.  */
            if (auto update = dyn_cast<UpdateOp>(op); update && !update.getKind())
                return WalkResult::advance();

            for (Type t : llvm::concat<const Type>(
                     llvm::to_vector(op->getOperandTypes()),
                     llvm::to_vector(op->getResultTypes()))) {
                if (failed(check(op, getElementTypeOrSelf(t)))) {
                    signalPassFailure();
                    return WalkResult::interrupt();
                }
            }

            return WalkResult::advance();
        });
    }

    LogicalResult check(Operation *op, Type t)
    {
        if (issmall(t) && !isa<CastOp>(op))
            return op->emitError("only casts compute with ")
                   << t << "; use yo_cast";
        if (!computes(target, t) && !(issmall(t) && converts(target, t)))
            return op->emitError("this device has no instructions for ") << t;
        if (target.isgpu && t.isF64() && isfunction(op))
            return op->emitError("the GPU cannot compute this function with "
                                 "YO_F64");

        return success();
    }
};

} // namespace

std::unique_ptr<Pass> newable(const Target &target)
{
    return std::make_unique<Able>(target);
}

} // namespace yo
