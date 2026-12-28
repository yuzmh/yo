//===- Flatten.cpp - Loops for all that is no vector ----------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "yo/IR/YoDialect.h"
#include "yo/Pipeline.h"

using namespace mlir;

namespace yo {

namespace {

/// Return the operation for Kind on numbers in memory.
arith::AtomicRMWKind getMemoryKind(ScatterOp Op) {
  Type T = cast<MemRefType>(Op.getDest().getType()).getElementType();

  if (isa<IntegerType>(T))
    T = IntegerType::get(Op.getContext(), T.getIntOrFloatBitWidth(),
                         Op.getType().isUnsignedInteger()
                             ? IntegerType::Unsigned
                             : IntegerType::Signed);

  return getArithKind(*Op.getKind(), T);
}

/// Return whether the memory \p V belongs to the caller of the step.
bool isOutside(Value V) {
  while (auto Part = V.getDefiningOp<ViewLikeOpInterface>())
    V = Part.getViewSource();

  return isa<BlockArgument>(V);
}

/// Return whether the place of the memory \p V is the same for each unit of
/// work.
bool isFixed(Value V) {
  while (auto Part = V.getDefiningOp<ViewLikeOpInterface>()) {
    auto Offsets = dyn_cast<OffsetSizeAndStrideOpInterface>(*Part);
    if (Offsets && !Offsets.getOffsets().empty())
      return false;
    V = Part.getViewSource();
  }

  return true;
}

/// Return whether \p Func runs more than once, for a part of the work each.
bool isShared(func::FuncOp Func) {
  auto Terms = Func->getAttrOfType<DenseI64ArrayAttr>(mark::UnitTerms);
  return Func->getAttrOfType<IntegerAttr>(mark::Units).getInt() > 1 ||
         (Terms && !Terms.empty());
}

struct FlattenLoops : PassWrapper<FlattenLoops, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FlattenLoops)

  TargetInfo Target;

  explicit FlattenLoops(const TargetInfo &Target) : Target(Target) {}

  StringRef getArgument() const final { return "yo-flat"; }
  StringRef getDescription() const final { return "Lower to loops"; }

  void getDependentDialects(DialectRegistry &R) const final {
    R.insert<memref::MemRefDialect, scf::SCFDialect>();
  }

  void runOnOperation() final {
    func::FuncOp Func = getOperation();
    IRRewriter B(&getContext());

    SmallVector<memref::CopyOp> Copies;
    Func.walk([&](memref::CopyOp Op) { Copies.push_back(Op); });
    for (memref::CopyOp Op : Copies) {
      if (Op.getSource() == Op.getTarget()) {
        Op.erase();
        continue;
      }

      // Each unit of work would do this copy again.
      if (Op->getParentOp() == Func && isShared(Func) &&
          isOutside(Op.getTarget()) && isFixed(Op.getTarget())) {
        Op.emitError("a step copies its whole result");
        return signalPassFailure();
      }

      B.setInsertionPoint(Op);
      linalg::makeMemRefCopyOp(B, Op.getLoc(), Op.getSource(), Op.getTarget());
      B.eraseOp(Op);
    }

    SmallVector<linalg::LinalgOp> All;
    Func.walk([&](linalg::LinalgOp Op) { All.push_back(Op); });
    for (linalg::LinalgOp Op : All) {
      B.setInsertionPoint(Op);
      if (failed(linalg::linalgOpToLoops(B, Op)))
        return signalPassFailure();
      B.eraseOp(Op);
    }

    SmallVector<ScatterOp> Updates;
    Func.walk([&](ScatterOp Op) { Updates.push_back(Op); });
    for (ScatterOp Op : Updates)
      lower(B, Op);

    RewritePatternSet Set(&getContext());
    memref::populateFoldMemRefAliasOpPatterns(Set);
    if (failed(applyPatternsGreedily(Func, std::move(Set))))
      signalPassFailure();
  }

  void lower(IRRewriter &B, ScatterOp Op);
  void update(OpBuilder &B, ScatterOp Op, ValueRange At, Value V);
};

/// Return whether a GPU has an instruction that combines a number of \p Op with
/// its memory.
bool isDirect(ScatterOp Op) {
  Type Memory = cast<MemRefType>(Op.getDest().getType()).getElementType();
  unsigned Bits = Memory.getIntOrFloatBitWidth();

  return Bits >= 8 && Bits == Op.getType().getIntOrFloatBitWidth() &&
         *Op.getKind() != ReductionKind::Mul;
}

/// Combine \p V with the place \p At of the memory of \p Op.
void FlattenLoops::update(OpBuilder &B, ScatterOp Op, ValueRange At, Value V) {
  Location Loc = Op.getLoc();
  Value Memory = Op.getDest();
  Type Ty = Op.getType();
  bool Packed = V.getType().getIntOrFloatBitWidth() < 8;

  // The value may have fewer bits than its memory.
  auto Combine = [&](OpBuilder &B, Value Old) {
    if (!Op.getKind())
      return V;
    Value Now = arith::getReductionOp(getArithKind(*Op.getKind(), Ty), B, Loc,
                                      convertFromMemory(B, Old, Ty),
                                      convertFromMemory(B, V, Ty));
    return convertToMemory(B, Now, Ty);
  };

  if (!Op.getKind() && !(Target.IsGPU && Packed)) {
    memref::StoreOp::create(B, Loc, V, Memory, At);
  } else if (!Target.IsGPU) {
    Value Old = memref::LoadOp::create(B, Loc, Memory, At);
    memref::StoreOp::create(B, Loc, Combine(B, Old), Memory, At);
  } else if (Op.getKind() && isDirect(Op)) {
    memref::AtomicRMWOp::create(B, Loc, getMemoryKind(Op), V, Memory, At);
  } else {
    // Other work items may change the same byte.
    auto All = memref::GenericAtomicRMWOp::create(B, Loc, Memory, At);
    OpBuilder Inner = OpBuilder::atBlockEnd(All.getBody());
    Value Now = Combine(Inner, All.getCurrentValue());
    memref::AtomicYieldOp::create(Inner, Loc, Now);
  }
}

/// Turn \p Op into loops, or into the one iteration that a work item runs.
void FlattenLoops::lower(IRRewriter &B, ScatterOp Op) {
  Location Loc = Op.getLoc();
  B.setInsertionPoint(Op);

  auto Number = [&](int64_t N) -> Value {
    return arith::ConstantIndexOp::create(B, Loc, N);
  };
  SmallVector<Value> Indices;

  if (Target.IsGPU) {
    auto Func = Op->getParentOfType<func::FuncOp>();
    Value Left = Func.getArgument(Func.getNumArguments() - 2);

    for (OpFoldResult N : llvm::reverse(Op.getMixedSizes())) {
      Value Size = getValueOrCreateConstantIndexOp(B, Loc, N);
      Indices.insert(Indices.begin(),
                     arith::RemUIOp::create(B, Loc, Left, Size));
      Left = arith::DivUIOp::create(B, Loc, Left, Size);
    }
  } else {
    Value Zero = Number(0), One = Number(1);

    for (auto [I, N] : llvm::enumerate(Op.getMixedSizes())) {
      Value First = Zero, Last = getValueOrCreateConstantIndexOp(B, Loc, N);
      if (!I && Op.hasOwnRows()) {
        auto Args = Op->getParentOfType<func::FuncOp>().getArguments();
        First = Args.drop_back().back();
        Last = Args.back();
      }
      auto Loop = scf::ForOp::create(B, Loc, First, Last, One);
      Indices.push_back(Loop.getInductionVar());
      B.setInsertionPointToStart(Loop.getBody());
    }
  }

  IRMapping Map;
  Block &Body = Op.getBody().front();
  Map.map(Body.getArguments(), Indices);
  for (Operation &X : Body.without_terminator())
    B.clone(X, Map);

  SmallVector<Value> Out;
  for (Value V : Body.getTerminator()->getOperands())
    Out.push_back(Map.lookupOrDefault(V));

  if (Op.getMasked()) {
    auto If = scf::IfOp::create(B, Loc, Out.pop_back_val());
    B.setInsertionPointToStart(If.thenBlock());
  }
  Value V = Out.pop_back_val();
  update(B, Op, Out, V);
  B.eraseOp(Op);
}

} // namespace

std::unique_ptr<Pass> createFlattenPass(const TargetInfo &Target) {
  return std::make_unique<FlattenLoops>(Target);
}

} // namespace yo
