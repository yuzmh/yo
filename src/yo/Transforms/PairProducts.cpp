//===- PairProducts.cpp - Sums of products of small integers --------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Processors of the x86 family have an instruction that multiplies numbers of
// 16 bits, and adds the products of neighbors to one number of 32 bits. This
// pass takes two iterations of the innermost loop of a matrix product at once
// to use it, which halves the arithmetic:
//
//   sum[i][j] += a[i][k] * b[k][j] + a[i][k + 1] * b[k + 1][j]
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "yo/Pipeline.h"
#include "llvm/TargetParser/Triple.h"

using namespace mlir;

namespace yo {

namespace {

/// Return the instruction for vectors of \p Target, or an empty string.
StringRef findInstruction(const TargetInfo &Target) {
  if (!llvm::Triple(Target.Triple).isX86())
    return "";
  switch (Target.VectorBits) {
  case 128:
    return "llvm.x86.sse2.pmadd.wd";
  case 256:
    return "llvm.x86.avx2.pmadd.wd";
  case 512:
    return StringRef(Target.Features).contains("+avx512bw")
               ? "llvm.x86.avx512.pmaddw.d.512"
               : "";
  default:
    return "";
  }
}

/// A factor of the products: what is read, and how it becomes larger.
struct Factor {
  vector::TransferReadOp Read;
  bool IsSigned = false;
};

/// Return where \p V comes from if it is read from memory, and has a value of
/// 16 bits with a sign.
std::optional<Factor> findFactor(Value V) {
  Factor F;
  bool Extended = false;
  while (Operation *Op = V.getDefiningOp()) {
    if (auto Read = dyn_cast<vector::TransferReadOp>(Op)) {
      F.Read = Read;
      break;
    }
    if (isa<arith::ExtSIOp, arith::ExtUIOp>(Op)) {
      if (Extended)
        return std::nullopt;
      Extended = true;
      F.IsSigned = isa<arith::ExtSIOp>(Op);
    } else if (!isa<vector::BroadcastOp>(Op)) {
      return std::nullopt;
    }
    V = Op->getOperand(0);
  }
  if (!Extended || !F.Read || F.Read.getMask() || F.Read.hasOutOfBoundsDim() ||
      !isa<MemRefType>(F.Read.getBase().getType()))
    return std::nullopt;
  unsigned Bits = F.Read.getVectorType().getElementTypeBitWidth();
  return Bits == 8 || (Bits == 16 && F.IsSigned) ? std::optional(F)
                                                 : std::nullopt;
}

/// A loop that adds the products of the rows of one factor, whose neighbors
/// along the loop are neighbors in memory, and of one row of the other factor.
struct ProductLoop {
  scf::ForOp Loop;
  Factor Tall, Wide;
  int64_t Height, Width, Trips;

  static std::optional<ProductLoop> find(scf::ForOp Loop, int64_t Lanes);
  void runPairs(StringRef Instruction, int64_t Lanes);
};

/// Return whether \p Read has the rows of \p Loop in its first dimension, and
/// one number for all lanes, with its neighbor in the next iteration behind it.
bool isTall(vector::TransferReadOp Read, scf::ForOp Loop) {
  AffineMap Map = Read.getPermutationMap();
  OperandRange At = Read.getIndices();
  Value Counter = Loop.getInductionVar();
  auto Row = dyn_cast<AffineDimExpr>(Map.getResult(0));
  return Map.getNumResults() == 2 && Row &&
         Row.getPosition() + 1 < Map.getNumDims() &&
         isa<AffineConstantExpr>(Map.getResult(1)) && At.back() == Counter &&
         llvm::all_of(At.drop_back(),
                      [&](Value V) { return Loop.isDefinedOutsideOfLoop(V); });
}

std::optional<ProductLoop> ProductLoop::find(scf::ForOp Loop, int64_t Lanes) {
  auto First = getConstantIntValue(Loop.getLowerBound());
  auto Last = getConstantIntValue(Loop.getUpperBound());
  if (Loop.getNumRegionIterArgs() != 1 || !First || !Last ||
      getConstantIntValue(Loop.getStep()) != 1 || *Last - *First < 2)
    return std::nullopt;
  auto Ty = dyn_cast<VectorType>(Loop.getResult(0).getType());
  if (!Ty || Ty.getRank() != 2 || Ty.isScalable() ||
      !Ty.getElementType().isInteger(32) || Ty.getDimSize(1) % Lanes)
    return std::nullopt;

  // All else in the loop can run twice.
  for (Operation &Op : Loop.getBody()->without_terminator()) {
    if (Op.getNumRegions() ||
        (!isa<memref::PrefetchOp>(Op) && !isMemoryEffectFree(&Op) &&
         !isa<vector::TransferReadOp>(Op)))
      return std::nullopt;
  }

  Value Sum = Loop.getRegionIterArg(0);
  auto Add = Loop.getYieldedValues()[0].getDefiningOp<arith::AddIOp>();
  if (!Add || !Sum.hasOneUse() || (Add.getLhs() != Sum && Add.getRhs() != Sum))
    return std::nullopt;
  Value Rest = Add.getLhs() == Sum ? Add.getRhs() : Add.getLhs();
  auto Product = Rest.getDefiningOp<arith::MulIOp>();
  if (!Product)
    return std::nullopt;
  auto X = findFactor(Product.getLhs()), Y = findFactor(Product.getRhs());
  if (!X || !Y)
    return std::nullopt;

  if (!isTall(X->Read, Loop))
    std::swap(X, Y);
  if (!isTall(X->Read, Loop) || Y->Read.getVectorType().getRank() != 1 ||
      !Y->Read.getPermutationMap().isMinorIdentity() ||
      Y->Read.getVectorType().getDimSize(0) != Ty.getDimSize(1))
    return std::nullopt;
  return ProductLoop{Loop,          *X, *Y, Ty.getDimSize(0), Ty.getDimSize(1),
                     *Last - *First};
}

/// Extend \p V to 16 bits.
Value extend(OpBuilder &B, Location Loc, Value V, bool IsSigned) {
  auto Ty = cast<VectorType>(V.getType());
  auto To = Ty.clone(B.getI16Type());
  if (Ty == To)
    return V;
  if (IsSigned)
    return arith::ExtSIOp::create(B, Loc, To, V);
  return arith::ExtUIOp::create(B, Loc, To, V);
}

/// Replace the loop by one with half of the iterations. An odd one is left to
/// the old loop.
void ProductLoop::runPairs(StringRef Instruction, int64_t Lanes) {
  OpBuilder B(Loop);
  Location Loc = Loop.getLoc();
  int64_t Parts = Width / Lanes;
  auto PartTy = VectorType::get(Lanes, B.getI32Type());

  // Each register has a sum of its own.
  SmallVector<Value> Sums;
  for (int64_t Row = 0; Row < Height; ++Row) {
    Value All = vector::ExtractOp::create(B, Loc, Loop.getInitArgs()[0], Row);
    for (int64_t Part = 0; Part < Parts; ++Part)
      Sums.push_back(vector::ExtractStridedSliceOp::create(
          B, Loc, All, Part * Lanes, Lanes, 1));
  }

  int64_t First = *getConstantIntValue(Loop.getLowerBound());
  int64_t End = First + Trips / 2 * 2;
  Value Middle = arith::ConstantIndexOp::create(B, Loc, End);
  Value Two = arith::ConstantIndexOp::create(B, Loc, 2);
  auto Pairs =
      scf::ForOp::create(B, Loc, Loop.getLowerBound(), Middle, Two, Sums);

  B.setInsertionPointToStart(Pairs.getBody());
  Value One = arith::ConstantIndexOp::create(B, Loc, 1);
  Value Counters[] = {
      Pairs.getInductionVar(),
      arith::AddIOp::create(B, Loc, Pairs.getInductionVar(), One)};
  Value Rows[2];
  vector::TransferReadOp Tails;
  for (int I : {0, 1}) {
    IRMapping Map;
    Map.map(Loop.getInductionVar(), Counters[I]);
    Map.map(Loop.getRegionIterArg(0), Loop.getInitArgs()[0]);
    for (Operation &Op : Loop.getBody()->without_terminator())
      B.clone(Op, Map);
    Rows[I] = Map.lookup(Wide.Read.getResult());
    if (!I)
      Tails = Map.lookup(Tall.Read.getResult())
                  .getDefiningOp<vector::TransferReadOp>();
  }

  // Both numbers of a pair are read at once, and repeated together.
  Type Small = Tall.Read.getVectorType().getElementType();
  unsigned Bits = Small.getIntOrFloatBitWidth();
  AffineMap Old = Tails.getPermutationMap();
  auto Map = AffineMap::get(
      Old.getNumDims(), 0,
      {Old.getResult(0), B.getAffineDimExpr(Old.getNumDims() - 1)},
      B.getContext());
  Value Numbers = vector::TransferReadOp::create(
      B, Loc, VectorType::get({Height, 2}, Small), Tails.getBase(),
      Tails.getIndices(), Tails.getPadding(), Map, ArrayRef<bool>{true, true});

  // The lanes of the two rows alternate.
  SmallVector<Value> Mixed;
  for (int64_t Part = 0; Part < Parts; ++Part) {
    SmallVector<int64_t> Order;
    for (int64_t Lane = 0; Lane < Lanes; ++Lane)
      Order.append({Part * Lanes + Lane, Width + Part * Lanes + Lane});
    Value Lines = vector::ShuffleOp::create(B, Loc, Rows[0], Rows[1], Order);
    Mixed.push_back(extend(B, Loc, Lines, Wide.IsSigned));
  }

  Type Double = B.getIntegerType(2 * Bits);
  SmallVector<Value> Next;
  for (int64_t Row = 0; Row < Height; ++Row) {
    Value Pair = vector::ExtractOp::create(B, Loc, Numbers, Row);
    Pair = vector::BitCastOp::create(B, Loc, VectorType::get(1, Double), Pair);
    Pair = vector::ExtractOp::create(B, Loc, Pair, 0);
    Pair = vector::BroadcastOp::create(B, Loc, VectorType::get(Lanes, Double),
                                       Pair);
    Pair = vector::BitCastOp::create(B, Loc, VectorType::get(2 * Lanes, Small),
                                     Pair);
    Pair = extend(B, Loc, Pair, Tall.IsSigned);
    for (int64_t Part = 0; Part < Parts; ++Part) {
      Value Products = LLVM::CallIntrinsicOp::create(
                           B, Loc, PartTy, B.getStringAttr(Instruction),
                           ValueRange{Pair, Mixed[size_t(Part)]})
                           .getResults();
      Value Sum = Pairs.getRegionIterArg(unsigned(Row * Parts + Part));
      Next.push_back(arith::AddIOp::create(B, Loc, Sum, Products));
    }
  }
  scf::YieldOp::create(B, Loc, Next);

  // Join the registers.
  B.setInsertionPoint(Loop);
  auto Ty = cast<VectorType>(Loop.getResult(0).getType());
  Value Out = ub::PoisonOp::create(B, Loc, Ty);
  for (int64_t Row = 0; Row < Height; ++Row) {
    Value All =
        ub::PoisonOp::create(B, Loc, VectorType::get(Width, B.getI32Type()));
    for (int64_t Part = 0; Part < Parts; ++Part)
      All = vector::InsertStridedSliceOp::create(
          B, Loc, Pairs.getResult(unsigned(Row * Parts + Part)), All,
          Part * Lanes, 1);
    Out = vector::InsertOp::create(B, Loc, All, Out, Row);
  }

  if (Trips % 2) {
    Loop.setLowerBound(Middle);
    Loop.getInitArgsMutable().assign(Out);
    return;
  }
  Loop.getResult(0).replaceAllUsesWith(Out);
  Loop.erase();
}

struct PairProducts : PassWrapper<PairProducts, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PairProducts)

  TargetInfo Target;

  explicit PairProducts(const TargetInfo &Target) : Target(Target) {}

  StringRef getArgument() const final { return "yo-pairs"; }
  StringRef getDescription() const final { return "Add products in pairs"; }

  void getDependentDialects(DialectRegistry &R) const final {
    R.insert<LLVM::LLVMDialect, ub::UBDialect, vector::VectorDialect>();
  }

  void runOnOperation() final {
    StringRef Instruction = findInstruction(Target);
    if (Instruction.empty())
      return;

    int64_t Lanes = Target.VectorBits / 32;
    SmallVector<ProductLoop> All;
    getOperation().walk([&](scf::ForOp Loop) {
      if (auto Found = ProductLoop::find(Loop, Lanes))
        All.push_back(*Found);
    });
    for (ProductLoop &Loop : All)
      Loop.runPairs(Instruction, Lanes);
  }
};

} // namespace

std::unique_ptr<Pass> createPairProductsPass(const TargetInfo &Target) {
  return std::make_unique<PairProducts>(Target);
}

} // namespace yo
