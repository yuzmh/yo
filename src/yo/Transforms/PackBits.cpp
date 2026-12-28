//===- PackBits.cpp - Elements smaller than a byte ------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Memory only has bytes, so an element of 1, 2 or 4 bits is a part of one. The
// first element has the lowest bits. Loops over such elements run a byte at a
// time, so that LLVM can join the accesses to its parts.
//
// On a GPU, work items may write different parts of the same byte. These writes
// are atomic operations on the byte.
//
// Words of 64 bits are read at once, and turned with shifts and masks.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "yo/IR/YoDialect.h"
#include "yo/Pipeline.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

namespace yo {

namespace {

unsigned getBitWidth(Value Memory) {
  return cast<MemRefType>(Memory.getType()).getElementTypeBitWidth();
}

/// The place of a small element: the number of its byte, and the bits before
/// it.
struct BitPlace {
  Value Unit;
  Value Shift;
};

struct PackBits : PassWrapper<PackBits, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PackBits)

  StringRef getArgument() const final { return "yo-bits"; }
  StringRef getDescription() const final { return "Pack small elements"; }

  void getDependentDialects(DialectRegistry &R) const final {
    R.insert<vector::VectorDialect>();
  }

  void runOnOperation() final {
    func::FuncOp Func = getOperation();
    SmallVector<Value> All;

    for (Value Arg : Func.getArguments()) {
      if (isa<MemRefType>(Arg.getType()) && getBitWidth(Arg) < 8)
        All.push_back(Arg);
    }
    Func.walk([&](memref::AllocaOp Op) {
      if (getBitWidth(Op) < 8)
        All.push_back(Op);
    });
    if (All.empty())
      return;

    unroll(Func);

    for (Value V : All) {
      if (failed(convert(V)))
        return signalPassFailure();
    }
    Func.setFunctionType(FunctionType::get(
        &getContext(), Func.getBody().getArgumentTypes(), {}));
  }

  /// The lengths of the memory that is converted.
  SmallVector<OpFoldResult> Lengths;

  void unroll(func::FuncOp Func);
  BitPlace find(OpBuilder &B, Location Loc, MemRefType Ty, ValueRange At);
  LogicalResult convert(Value Memory);
  void load(memref::LoadOp Op, MemRefType Ty);
  void store(memref::StoreOp Op, MemRefType Ty);
  void update(memref::GenericAtomicRMWOp Op, MemRefType Ty);
  LogicalResult read(vector::TransferReadOp Op, MemRefType Ty);
  LogicalResult write(vector::TransferWriteOp Op, MemRefType Ty);
  void words(WordsOp Op, MemRefType Ty);
  Value turn(OpBuilder &B, Location Loc, Value Rows);
};

/// Let each iteration of the innermost loops handle all parts of a byte.
void PackBits::unroll(func::FuncOp Func) {
  SmallVector<std::pair<scf::ForOp, unsigned>> All;

  Func.walk([&](scf::ForOp Loop) {
    unsigned Most = 1;
    for (Operation &Op : *Loop.getBody()) {
      if (Op.getNumRegions())
        return;
      Value Memory;
      if (auto Load = dyn_cast<memref::LoadOp>(Op))
        Memory = Load.getMemRef();
      if (auto Store = dyn_cast<memref::StoreOp>(Op))
        Memory = Store.getMemRef();
      if (Memory && getBitWidth(Memory) < 8)
        Most = std::max(Most, 8 / getBitWidth(Memory));
    }
    if (Most > 1)
      All.push_back({Loop, Most});
  });

  for (auto [Loop, Count] : All)
    (void)loopUnrollByFactor(Loop, Count);
}

/// Return where the element \p At of memory with \p Ty is, in bytes.
BitPlace PackBits::find(OpBuilder &B, Location Loc, MemRefType Ty,
                        ValueRange At) {
  auto Number = [&](int64_t N) -> Value {
    return arith::ConstantIndexOp::create(B, Loc, N);
  };
  auto Flags =
      arith::IntegerOverflowFlags::nsw | arith::IntegerOverflowFlags::nuw;
  Value Sum = Number(0);

  for (auto [N, I] : llvm::zip(Lengths, At)) {
    Sum = arith::MulIOp::create(
        B, Loc, Sum, getValueOrCreateConstantIndexOp(B, Loc, N), Flags);
    Sum = arith::AddIOp::create(B, Loc, Sum, I, Flags);
  }

  unsigned Bits = Ty.getElementTypeBitWidth();
  Value Unit =
      arith::ShRUIOp::create(B, Loc, Sum, Number(llvm::Log2_32(8 / Bits)));
  Value Rest = arith::AndIOp::create(B, Loc, Sum, Number(8 / Bits - 1));
  Value Shift = arith::MulIOp::create(B, Loc, Rest, Number(Bits), Flags);

  return {Unit, arith::IndexCastUIOp::create(B, Loc, B.getI8Type(), Shift)};
}

/// Return the element \p Part of \p Byte.
Value extract(OpBuilder &B, Location Loc, Value Byte, BitPlace Part,
              MemRefType Ty) {
  Value V = arith::ShRUIOp::create(B, Loc, Byte, Part.Shift);

  return arith::TruncIOp::create(B, Loc, Ty.getElementType(), V);
}

/// Return \p Byte with \p V as its element \p Part.
Value insert(OpBuilder &B, Location Loc, Value Byte, Value V, BitPlace Part,
             MemRefType Ty) {
  unsigned Bits = Ty.getElementTypeBitWidth();

  Value Mask = arith::ConstantIntOp::create(B, Loc, (1 << Bits) - 1, 8);
  Value Ones = arith::ConstantIntOp::create(B, Loc, -1, 8);
  Mask = arith::ShLIOp::create(B, Loc, Mask, Part.Shift);
  Mask = arith::XOrIOp::create(B, Loc, Mask, Ones);

  V = arith::ExtUIOp::create(B, Loc, B.getI8Type(), V);
  V = arith::ShLIOp::create(B, Loc, V, Part.Shift);
  Byte = arith::AndIOp::create(B, Loc, Byte, Mask);

  return arith::OrIOp::create(B, Loc, Byte, V);
}

void PackBits::load(memref::LoadOp Op, MemRefType Ty) {
  OpBuilder B(Op);
  BitPlace Part = find(B, Op.getLoc(), Ty, Op.getIndices());
  Value Byte =
      memref::LoadOp::create(B, Op.getLoc(), Op.getMemRef(), Part.Unit);

  Op.replaceAllUsesWith(extract(B, Op.getLoc(), Byte, Part, Ty));
  Op.erase();
}

void PackBits::store(memref::StoreOp Op, MemRefType Ty) {
  OpBuilder B(Op);
  Location Loc = Op.getLoc();
  BitPlace Part = find(B, Loc, Ty, Op.getIndices());
  Value Byte = memref::LoadOp::create(B, Loc, Op.getMemRef(), Part.Unit);

  memref::StoreOp::create(B, Loc, insert(B, Loc, Byte, Op.getValue(), Part, Ty),
                          Op.getMemRef(), Part.Unit);
  Op.erase();
}

/// The same for an operation that nothing comes between.
void PackBits::update(memref::GenericAtomicRMWOp Op, MemRefType Ty) {
  OpBuilder B(Op);
  Location Loc = Op.getLoc();
  BitPlace Part = find(B, Loc, Ty, Op.getIndices());
  Value Memory = Op.getMemref();

  auto All = memref::GenericAtomicRMWOp::create(B, Loc, Memory, Part.Unit);
  B.setInsertionPointToEnd(All.getBody());

  Value Old = All.getCurrentValue();
  IRMapping Map;
  Map.map(Op.getCurrentValue(), extract(B, Loc, Old, Part, Ty));
  for (Operation &X : Op.getBody()->without_terminator())
    B.clone(X, Map);
  Value V = Map.lookupOrDefault(Op.getBody()->getTerminator()->getOperand(0));
  memref::AtomicYieldOp::create(B, Loc, insert(B, Loc, Old, V, Part, Ty));

  Op.erase();
}

/// Return whether \p Op accesses whole rows of bits that begin with a byte.
template <class TransferOp> bool isRow(TransferOp Op) {
  VectorType Ty = Op.getVectorType();
  return Ty.getElementTypeBitWidth() == 1 && !Op.getMask() &&
         !Op.hasOutOfBoundsDim() && Op.getPermutationMap().isMinorIdentity() &&
         Ty.getNumElements() == Ty.getShape().back();
}

/// Read a vector of bits, which begins with a byte.
LogicalResult PackBits::read(vector::TransferReadOp Op, MemRefType Ty) {
  if (!isRow(Op))
    return Op.emitError("cannot read these bits as a vector");
  OpBuilder B(Op);
  Location Loc = Op.getLoc();
  int64_t Size = Op.getVectorType().getNumElements();
  int64_t Bytes = int64_t(llvm::divideCeil(Size, 8));
  BitPlace Part = find(B, Loc, Ty, Op.getIndices());
  Value V = vector::LoadOp::create(
      B, Loc, VectorType::get({Bytes}, B.getI8Type()), Op.getBase(), Part.Unit);
  V = vector::BitCastOp::create(B, Loc,
                                VectorType::get({8 * Bytes}, B.getI1Type()), V);
  if (Size % 8)
    V = vector::ShuffleOp::create(B, Loc, V, V,
                                  llvm::to_vector(llvm::seq<int64_t>(0, Size)));
  if (V.getType() != Op.getVectorType())
    V = vector::ShapeCastOp::create(B, Loc, Op.getVectorType(), V);
  Op.replaceAllUsesWith(V);
  Op.erase();
  return success();
}

/// The same for a write. Bits after the end of a tensor become 0.
LogicalResult PackBits::write(vector::TransferWriteOp Op, MemRefType Ty) {
  if (!isRow(Op))
    return Op.emitError("cannot write these bits as a vector");
  OpBuilder B(Op);
  Location Loc = Op.getLoc();
  int64_t Size = Op.getVectorType().getNumElements();
  int64_t Bytes = int64_t(llvm::divideCeil(Size, 8));
  BitPlace Part = find(B, Loc, Ty, Op.getIndices());
  Value V = Op.getVector();
  auto Flat = VectorType::get({Size}, B.getI1Type());
  if (V.getType() != Flat)
    V = vector::ShapeCastOp::create(B, Loc, Flat, V);
  if (Size % 8) {
    Value Zero = arith::ConstantOp::create(B, Loc, B.getZeroAttr(Flat));
    V = vector::ShuffleOp::create(
        B, Loc, V, Zero,
        llvm::map_to_vector(llvm::seq<int64_t>(0, 8 * Bytes),
                            [&](int64_t I) { return std::min(I, Size); }));
  }
  V = vector::BitCastOp::create(B, Loc, VectorType::get({Bytes}, B.getI8Type()),
                                V);
  vector::StoreOp::create(B, Loc, V, Op.getBase(), Part.Unit);
  Op.erase();
  return success();
}

/// Return the transpose of the 64 x 64 bits \p Rows, a vector of words.
Value PackBits::turn(OpBuilder &B, Location Loc, Value Rows) {
  auto Half = VectorType::get({32}, B.getI64Type());
  // Each round exchanges two quarters of all squares of twice the size.
  uint64_t Mask = 0xffffffff;
  for (int64_t Size = 32; Size; Size /= 2, Mask ^= Mask << Size) {
    SmallVector<int64_t> Upper, Lower, Back;
    for (int64_t I = 0; I < 64; ++I) {
      (I & Size ? Lower : Upper).push_back(I);
      // The place among those without this bit.
      int64_t Place = (I & (Size - 1)) | (I / (2 * Size) * Size);
      Back.push_back(I & Size ? 32 + Place : Place);
    }
    auto Fill = [&](uint64_t N) -> Value {
      return arith::ConstantOp::create(
          B, Loc,
          DenseElementsAttr::get(Half, B.getI64IntegerAttr(int64_t(N))));
    };
    Value X = vector::ShuffleOp::create(B, Loc, Rows, Rows, Upper);
    Value Y = vector::ShuffleOp::create(B, Loc, Rows, Rows, Lower);
    Value T = arith::ShRUIOp::create(B, Loc, X, Fill(uint64_t(Size)));
    T = arith::XOrIOp::create(B, Loc, T, Y);
    T = arith::AndIOp::create(B, Loc, T, Fill(Mask));
    Y = arith::XOrIOp::create(B, Loc, Y, T);
    T = arith::ShLIOp::create(B, Loc, T, Fill(uint64_t(Size)));
    X = arith::XOrIOp::create(B, Loc, X, T);
    Rows = vector::ShuffleOp::create(B, Loc, X, Y, Back);
  }
  return Rows;
}

/// Read the bits of \p Op as words, which are in the order of the memory or
/// have to be turned.
void PackBits::words(WordsOp Op, MemRefType Ty) {
  OpBuilder B(Op);
  Location Loc = Op.getLoc();
  Value From = Op.getSource(), To = Op.getDest();
  ArrayRef<int64_t> Shape = Ty.getShape();
  int64_t Dim = int64_t(Op.getDim()), Last = Ty.getRank() - 1;
  auto Args = Op->getParentOfType<func::FuncOp>().getArguments();
  Value First = Args.drop_back().back(), End = Args.back();
  auto Number = [&](int64_t N) -> Value {
    return arith::ConstantIndexOp::create(B, Loc, N);
  };
  auto Add = [&](Value X, Value Y) -> Value {
    return arith::AddIOp::create(B, Loc, X, Y);
  };
  auto Times = [&](Value X, int64_t N) -> Value {
    return arith::MulIOp::create(B, Loc, X, Number(N));
  };
  auto Repeat = [&](Value Begin, Value End) -> Value {
    auto Loop = scf::ForOp::create(B, Loc, Begin, End, Number(1));
    B.setInsertionPointToStart(Loop.getBody());
    return Loop.getInductionVar();
  };
  auto Load = [&](Value Byte) -> Value {
    Value Bytes = vector::LoadOp::create(
        B, Loc, VectorType::get({8}, B.getI8Type()), From, Byte);
    Value Word = vector::BitCastOp::create(
        B, Loc, VectorType::get({1}, B.getI64Type()), Bytes);
    return vector::ExtractOp::create(B, Loc, Word, 0);
  };

  // The bytes between neighbors in each dimension.
  SmallVector<int64_t> Gaps(Shape.size());
  int64_t Gap = Shape[Last] / 8;
  for (int64_t I = Last; I-- > 0; Gap *= Shape[I])
    Gaps[I] = Gap;

  bool Turned = Dim != Last;
  Value Columns = Turned ? Repeat(First, End) : Value();
  Value Byte = Turned ? Times(Columns, 8) : Number(0);
  SmallVector<Value> Out;
  for (int64_t I = 0; I < Last; ++I) {
    if (I == Dim)
      continue;
    Value Idx = !Turned && !I ? Repeat(First, End)
                              : Repeat(Number(0), Number(Shape[I]));
    Byte = Add(Byte, Times(Idx, Gaps[I]));
    Out.push_back(Idx);
  }
  Value Word =
      Repeat(Number(0), Number(int64_t(llvm::divideCeil(Shape[Dim], 64))));

  if (!Turned) {
    Out.push_back(Word);
    memref::StoreOp::create(B, Loc, Load(Add(Byte, Times(Word, 8))), To, Out);
    Op.erase();
    return;
  }

  auto Block = VectorType::get({64}, B.getI64Type());
  Value Zero = arith::ConstantOp::create(B, Loc, B.getZeroAttr(Block));
  Byte = Add(Byte, Times(Word, 64 * Gaps[Dim]));
  auto Read = [&](int64_t Count) {
    Value Rows = Zero;
    for (int64_t I = 0; I < Count; ++I)
      Rows = vector::InsertOp::create(
          B, Loc, Load(Add(Byte, Number(I * Gaps[Dim]))), Rows, I);
    return Rows;
  };
  Value Rows;
  int64_t Rest = Shape[Dim] % 64;
  if (!Rest) {
    Rows = Read(64);
  } else if (Shape[Dim] < 64) {
    Rows = Read(Rest);
  } else {
    // The last word is not full.
    Value IsFull = arith::CmpIOp::create(B, Loc, arith::CmpIPredicate::slt,
                                         Word, Number(Shape[Dim] / 64));
    auto If = scf::IfOp::create(B, Loc, Block, IsFull, /*withElse=*/true);
    OpBuilder::InsertionGuard Guard(B);
    B.setInsertionPointToStart(If.thenBlock());
    scf::YieldOp::create(B, Loc, Read(64));
    B.setInsertionPointToStart(If.elseBlock());
    scf::YieldOp::create(B, Loc, Read(Rest));
    Rows = If.getResult(0);
  }
  Rows = turn(B, Loc, Rows);

  Value Column = Times(Columns, 64);
  Out.push_back(Value());
  Out.push_back(Word);
  for (int64_t I = 0; I < 64; ++I) {
    Out[Out.size() - 2] = Add(Column, Number(I));
    Value Bits = vector::ExtractOp::create(B, Loc, Rows, I);
    memref::StoreOp::create(B, Loc, Bits, To, Out);
  }
  Op.erase();
}

/// Make \p Memory consist of bytes, and change all accesses.
LogicalResult PackBits::convert(Value Memory) {
  auto Ty = cast<MemRefType>(Memory.getType());
  Lengths = getAsIndexOpFoldResult(&getContext(), Ty.getShape());

  // With dynamic lengths, there is a cast of the start of the memory.
  for (Operation *User : llvm::to_vector(Memory.getUsers())) {
    auto Start = dyn_cast<memref::ReinterpretCastOp>(User);
    if (!Start)
      continue;
    Lengths = Start.getMixedSizes();
    Value Whole = Start;
    if (Start->hasOneUse()) {
      if (auto Cast = dyn_cast<memref::CastOp>(*Start->user_begin()))
        Whole = Cast;
    }
    Ty = cast<MemRefType>(Whole.getType());
    Whole.replaceAllUsesWith(Memory);
    if (Whole != Start)
      Whole.getDefiningOp()->erase();
    Start.erase();
  }

  int64_t Bytes =
      !Ty.hasStaticShape()
          ? 1
          : llvm::divideCeil(Ty.getNumElements() * Ty.getElementTypeBitWidth(),
                             8);

  Memory.setType(MemRefType::get({Bytes}, IntegerType::get(&getContext(), 8)));

  for (Operation *User : llvm::to_vector(Memory.getUsers())) {
    if (auto Op = dyn_cast<memref::LoadOp>(User))
      load(Op, Ty);
    else if (auto Op = dyn_cast<memref::StoreOp>(User))
      store(Op, Ty);
    else if (auto Op = dyn_cast<memref::GenericAtomicRMWOp>(User))
      update(Op, Ty);
    else if (auto Op = dyn_cast<WordsOp>(User))
      words(Op, Ty);
    else if (auto Op = dyn_cast<vector::TransferReadOp>(User)) {
      if (failed(read(Op, Ty)))
        return failure();
    } else if (auto Op = dyn_cast<vector::TransferWriteOp>(User)) {
      if (failed(write(Op, Ty)))
        return failure();
    } else
      return User->emitError("cannot access elements smaller than a byte"
                             " this way");
  }

  return success();
}

} // namespace

std::unique_ptr<Pass> createPackBitsPass() {
  return std::make_unique<PackBits>();
}

} // namespace yo
