//===- CheckTypes.cpp - Refuse types without instructions -----------------===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// YoPi does not imitate types that a device has no instructions for. A kernel
// that computes with one is an error. Memory consists of bits, so that every
// device can store, load and choose elements of all types, and yo.bits gives
// their bits.
//
//===----------------------------------------------------------------------===//

#include "yopi/Pipeline.h"
#include "yopi/IR/YopiDialect.h"
#include "llvm/TargetParser/Triple.h"
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;

namespace yopi {

namespace {

/// Return whether \p Target converts the small float \p T from and to F32.
bool converts(const TargetInfo &Target, Type T)
{
    StringRef Chip = Target.CPU;

    // The conversions came with these two lines of accelerators.
    if (!Target.IsGPU)
        return false;
    if (Chip.starts_with("gfx94"))
        return isa<Float8E5M2FNUZType, Float8E4M3FNUZType>(T);

    return Chip.starts_with("gfx95") && isa<Float8E5M2Type, Float8E4M3FNType>(T);
}

/// Return whether \p Target has instructions for sums and products of \p T.
bool computes(const TargetInfo &Target, Type T)
{
    llvm::Triple Triple(Target.Triple);

    if (T.isF80())
        return !Target.IsGPU && Triple.isX86() && !Triple.isOSWindows();
    if (T.isF128())
        return Triple.isSystemZ() ||
               (Triple.isPPC64() &&
                StringRef(Target.Features).contains("+float128"));

    return !isSmallFloat(T);
}

/// Return whether \p Op is a function that a processor gets from the C library,
/// and that a GPU only has for smaller floats.
bool isMathFunction(Operation *Op)
{
    return isa<ExpOp, Exp2Op, Expm1Op, LogOp, Log2Op, Log10Op, Log1pOp, SinOp,
               CosOp, TanOp, AsinOp, AcosOp, AtanOp, SinhOp, CoshOp, TanhOp,
               AsinhOp, AcoshOp, AtanhOp, ErfOp, ErfcOp, CbrtOp, PowOp,
               Atan2Op>(Op);
}

struct CheckTypes : PassWrapper<CheckTypes, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CheckTypes)

    TargetInfo Target;

    explicit CheckTypes(const TargetInfo &Target) : Target(Target) {}

    StringRef getArgument() const final { return "yopi-able"; }
    StringRef getDescription() const final { return "Check the device"; }

    void runOnOperation() final
    {
        getOperation().walk([&](Operation *Op) {
            if (!isa<Elementwise, ReduceOp, UpdateOp>(Op) ||
                isa<SelectOp, BitsOp>(Op))
                return WalkResult::advance();

            // Without an operation, an update only stores.
            if (auto Update = dyn_cast<UpdateOp>(Op); Update && !Update.getKind())
                return WalkResult::advance();

            for (Type T : llvm::concat<const Type>(
                     llvm::to_vector(Op->getOperandTypes()),
                     llvm::to_vector(Op->getResultTypes()))) {
                if (failed(check(Op, getElementTypeOrSelf(T)))) {
                    signalPassFailure();
                    return WalkResult::interrupt();
                }
            }

            return WalkResult::advance();
        });
    }

    LogicalResult check(Operation *Op, Type T)
    {
        if (isSmallFloat(T) && !isa<CastOp>(Op))
            return Op->emitError("only casts compute with ")
                   << T << "; cast it";
        if (!computes(Target, T) && !(isSmallFloat(T) && converts(Target, T)))
            return Op->emitError("this device has no instructions for ") << T;
        if (Target.IsGPU && T.isF64() && isMathFunction(Op))
            return Op->emitError("the GPU cannot compute this function with "
                                 "F64");

        return success();
    }
};

} // namespace

std::unique_ptr<Pass> createCheckTypesPass(const TargetInfo &Target)
{
    return std::make_unique<CheckTypes>(Target);
}

} // namespace yopi
