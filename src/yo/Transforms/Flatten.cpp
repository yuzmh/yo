//===- Flatten.cpp - Loops for all that is no vector ----------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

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
    R.insert<LLVM::LLVMDialect, memref::MemRefDialect, scf::SCFDialect>();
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
  void runBatch(OpBuilder &B, ScatterOp Op, int64_t Batch);
  void run(OpBuilder &B, ScatterOp Op, ValueRange Indices, Value Memory);
  void update(OpBuilder &B, ScatterOp Op, Value Memory, ValueRange At, Value V);
};

/// Return whether a GPU has an instruction that combines a number of \p Op with
/// its memory.
bool isDirect(ScatterOp Op) {
  Type Memory = cast<MemRefType>(Op.getDest().getType()).getElementType();
  unsigned Bits = Memory.getIntOrFloatBitWidth();

  return Bits >= 8 && Bits == Op.getType().getIntOrFloatBitWidth() &&
         *Op.getKind() != ReductionKind::Mul;
}

/// Combine \p V with the place \p At of \p Memory as \p Op does.
void FlattenLoops::update(OpBuilder &B, ScatterOp Op, Value Memory,
                          ValueRange At, Value V) {
  Location Loc = Op.getLoc();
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

/// Let all items of a group wait until each of them is here, and see what the
/// others wrote.
void waitForGroup(OpBuilder &B, Location Loc) {
  constexpr llvm::StringLiteral Scope = "workgroup";
  LLVM::FenceOp::create(B, Loc, LLVM::AtomicOrdering::release, Scope);
  LLVM::CallIntrinsicOp::create(
      B, Loc, B.getStringAttr("llvm.amdgcn.s.barrier"), ValueRange());
  LLVM::FenceOp::create(B, Loc, LLVM::AtomicOrdering::acquire, Scope);
}

/// Return the indices of the element \p Number of a tensor with the lengths \p
/// Sizes, whose last index is that of neighbors.
SmallVector<Value> getIndices(OpBuilder &B, Location Loc, Value Number,
                              ArrayRef<OpFoldResult> Sizes) {
  SmallVector<Value> Indices(Sizes.size());
  for (size_t I = Sizes.size(); I--;) {
    Value Size = getValueOrCreateConstantIndexOp(B, Loc, Sizes[I]);
    Indices[I] = arith::RemUIOp::create(B, Loc, Number, Size);
    Number = arith::DivUIOp::create(B, Loc, Number, Size);
  }
  return Indices;
}

/// Do the update of \p Op for \p Indices in \p Memory.
void FlattenLoops::run(OpBuilder &B, ScatterOp Op, ValueRange Indices,
                       Value Memory) {
  IRMapping Map;
  Block &Body = Op.getBody().front();
  Map.map(Body.getArguments(), Indices);
  for (Operation &X : Body.without_terminator())
    B.clone(X, Map);

  SmallVector<Value> Out;
  for (Value V : Body.getTerminator()->getOperands())
    Out.push_back(Map.lookupOrDefault(V));

  OpBuilder::InsertionGuard Guard(B);
  if (Op.getMasked()) {
    auto If = scf::IfOp::create(B, Op.getLoc(), Out.pop_back_val());
    B.setInsertionPointToStart(If.thenBlock());
  }
  Value V = Out.pop_back_val();
  update(B, Op, Memory, Out, V);
}

/// Let each item do \p Batch updates of \p Op in a copy that its group shares,
/// and then add this to the memory.
void FlattenLoops::runBatch(OpBuilder &B, ScatterOp Op, int64_t Batch) {
  Location Loc = Op.getLoc();
  auto Number = [&](int64_t N) -> Value {
    return arith::ConstantIndexOp::create(B, Loc, N);
  };
  auto Func = Op->getParentOfType<func::FuncOp>();
  Value Unit = Func.getArgument(Func.getNumArguments() - 2);
  Value All = Number(GroupSize), Zero = Number(0), One = Number(1);
  Value Item = arith::RemUIOp::create(B, Loc, Unit, All);
  Value Group = arith::DivUIOp::create(B, Loc, Unit, All);

  auto Ty = cast<MemRefType>(Op.getDest().getType());
  auto OwnTy = MemRefType::get(Ty.getShape(), Ty.getElementType(), AffineMap(),
                               B.getI64IntegerAttr(GroupSpace));
  Value Own = memref::AllocaOp::create(B, Loc, OwnTy);
  Value Start =
      arith::getIdentityValue(getMemoryKind(Op), Ty.getElementType(), B, Loc);

  // Each item has every 256th element of the copy.
  SmallVector<OpFoldResult> Shape =
      getAsIndexOpFoldResult(B.getContext(), Ty.getShape());
  auto ForOwn = [&](llvm::function_ref<void(ValueRange)> Do) {
    auto Loop =
        scf::ForOp::create(B, Loc, Item, Number(Ty.getNumElements()), All);
    OpBuilder::InsertionGuard Guard(B);
    B.setInsertionPointToStart(Loop.getBody());
    Do(getIndices(B, Loc, Loop.getInductionVar(), Shape));
  };

  ForOwn(
      [&](ValueRange At) { memref::StoreOp::create(B, Loc, Start, Own, At); });
  waitForGroup(B, Loc);

  int64_t Updates = 1;
  for (int64_t N : Op.getSizes())
    Updates *= N;
  {
    OpBuilder::InsertionGuard Guard(B);
    auto Loop = scf::ForOp::create(B, Loc, Zero, Number(Batch), One);
    B.setInsertionPointToStart(Loop.getBody());
    Value I = arith::MulIOp::create(B, Loc, Group, Number(Batch));
    I = arith::AddIOp::create(B, Loc, I, Loop.getInductionVar());
    I = arith::MulIOp::create(B, Loc, I, All);
    I = arith::AddIOp::create(B, Loc, I, Item);
    if (Updates % (Batch * GroupSize)) {
      Value IsReal = arith::CmpIOp::create(B, Loc, arith::CmpIPredicate::ult, I,
                                           Number(Updates));
      auto If = scf::IfOp::create(B, Loc, IsReal);
      B.setInsertionPointToStart(If.thenBlock());
    }
    run(B, Op, getIndices(B, Loc, I, Op.getMixedSizes()), Own);
  }
  waitForGroup(B, Loc);

  // Many elements may have had no update.
  ForOwn([&](ValueRange At) {
    Value V = memref::LoadOp::create(B, Loc, Own, At), IsNew;
    if (isa<FloatType>(V.getType()))
      IsNew =
          arith::CmpFOp::create(B, Loc, arith::CmpFPredicate::UNE, V, Start);
    else
      IsNew = arith::CmpIOp::create(B, Loc, arith::CmpIPredicate::ne, V, Start);
    auto If = scf::IfOp::create(B, Loc, IsNew);
    B.setInsertionPointToStart(If.thenBlock());
    update(B, Op, Op.getDest(), At, V);
  });
}

/// Turn \p Op into loops, or into what a work item runs.
void FlattenLoops::lower(IRRewriter &B, ScatterOp Op) {
  Location Loc = Op.getLoc();
  auto Func = Op->getParentOfType<func::FuncOp>();
  B.setInsertionPoint(Op);

  if (auto Batch = Func->getAttrOfType<IntegerAttr>(mark::Batch)) {
    runBatch(B, Op, Batch.getInt());
  } else if (Target.IsGPU) {
    Value Unit = Func.getArgument(Func.getNumArguments() - 2);
    run(B, Op, getIndices(B, Loc, Unit, Op.getMixedSizes()), Op.getDest());
  } else {
    SmallVector<Value> Indices;
    Value Zero = arith::ConstantIndexOp::create(B, Loc, 0);
    Value One = arith::ConstantIndexOp::create(B, Loc, 1);
    for (auto [I, N] : llvm::enumerate(Op.getMixedSizes())) {
      Value First = Zero, Last = getValueOrCreateConstantIndexOp(B, Loc, N);
      if (!I && Op.hasOwnRows()) {
        auto Args = Func.getArguments();
        First = Args.drop_back().back();
        Last = Args.back();
      }
      auto Loop = scf::ForOp::create(B, Loc, First, Last, One);
      Indices.push_back(Loop.getInductionVar());
      B.setInsertionPointToStart(Loop.getBody());
    }
    run(B, Op, Indices, Op.getDest());
  }
  B.eraseOp(Op);
}

} // namespace

std::unique_ptr<Pass> createFlattenPass(const TargetInfo &Target) {
  return std::make_unique<FlattenLoops>(Target);
}

} // namespace yo
