//===- CheckTypes.cpp - Refuse types without instructions -----------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Yo does not imitate types that a device has no instructions for. A kernel
// that computes with one is an error. Memory consists of bits, so that every
// device can store, load and choose elements of all types, and yo.bits gives
// their bits.
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/TypeUtilities.h"
#include "yo/IR/YoDialect.h"
#include "yo/Pipeline.h"
#include "llvm/TargetParser/Triple.h"

using namespace mlir;

namespace yo {

namespace {

/// Return whether \p Target converts the small float \p T from and to F32.
bool converts(const TargetInfo &target, Type t) {
  StringRef chip = target.CPU;

  // The conversions came with these two lines of accelerators.
  if (!target.IsGPU)
    return false;
  if (chip.starts_with("gfx94"))
    return isa<Float8E5M2FNUZType, Float8E4M3FNUZType>(t);

  return chip.starts_with("gfx95") && isa<Float8E5M2Type, Float8E4M3FNType>(t);
}

/// Return whether \p Target has instructions for sums and products of \p T.
bool computes(const TargetInfo &target, Type t) {
  llvm::Triple triple(target.Triple);

  if (t.isF80())
    return !target.IsGPU && triple.isX86();
  if (t.isF128())
    return triple.isSystemZ() ||
           (triple.isPPC64() &&
            StringRef(target.Features).contains("+float128"));

  return !is_small_float(t);
}

/// Return whether \p Op is a function that a processor gets from the C library,
/// and that a GPU only has for smaller floats.
bool is_math_function(Operation *op) {
  return isa<ExpOp, Exp2Op, Expm1Op, LogOp, Log2Op, Log10Op, Log1pOp, SinOp,
             CosOp, TanOp, AsinOp, AcosOp, AtanOp, SinhOp, CoshOp, TanhOp,
             AsinhOp, AcoshOp, AtanhOp, ErfOp, ErfcOp, CbrtOp, PowOp, Atan2Op>(
      op);
}

} // namespace

bool is_supported(const TargetInfo &target, Type t) {
  return computes(target, t) || (is_small_float(t) && converts(target, t));
}

/// Check that \p Target can run \p Op with numbers of type \p T.
static LogicalResult check(Operation *op, Type t, const TargetInfo &target) {
  if (is_small_float(t) && !isa<CastOp>(op))
    return op->emitError("only casts compute with ") << t << "; cast it";
  if (!is_supported(target, t))
    return op->emitError("this device has no instructions for ") << t;
  if (target.IsGPU && t.isF64() && is_math_function(op))
    return op->emitError("the GPU cannot compute this function with F64");
  return success();
}

LogicalResult check_types(ModuleOp mod, const TargetInfo &target) {
  WalkResult done = mod.walk([&](Operation *op) {
    if (!isa<Elementwise, ReduceOp, UpdateOp>(op) || isa<SelectOp, BitsOp>(op))
      return WalkResult::advance();

    // Without an operation, an update only stores.
    if (auto update = dyn_cast<UpdateOp>(op); update && !update.getKind())
      return WalkResult::advance();

    for (Type t :
         llvm::concat<const Type>(llvm::to_vector(op->getOperandTypes()),
                                  llvm::to_vector(op->getResultTypes()))) {
      if (failed(check(op, getElementTypeOrSelf(t), target)))
        return WalkResult::interrupt();
    }

    return WalkResult::advance();
  });
  return failure(done.wasInterrupted());
}

} // namespace yo
