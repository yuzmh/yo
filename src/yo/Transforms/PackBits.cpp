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
#include "yo/Transforms/Num.h"
#include "yo/Transforms/Shapes.h"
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

/// Changes the accesses to memory of small elements.
struct BitPacker {
  MemRefType Ty;

  /// The lengths of the memory, which may be dynamic.
  SmallVector<OpFoldResult> Lengths;

  LogicalResult convert(Value Memory);

private:
  BitPlace find(OpBuilder &B, Location Loc, ValueRange At);
  Value extract(OpBuilder &B, Location Loc, Value Byte, BitPlace Part);
  Value insert(OpBuilder &B, Location Loc, Value Byte, Value V, BitPlace Part);
  void load(memref::LoadOp Op);
  void store(memref::StoreOp Op);
  void update(memref::GenericAtomicRMWOp Op);
  LogicalResult read(vector::TransferReadOp Op);
  LogicalResult write(vector::TransferWriteOp Op);
  void words(WordsOp Op);
};

/// Let each iteration of the innermost loops handle all parts of a byte.
void unroll(func::FuncOp Func) {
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
BitPlace BitPacker::find(OpBuilder &B, Location Loc, ValueRange At) {
  Num Sum(B, getIndex(B, Loc, 0));
  for (auto [N, I] : llvm::zip(Lengths, At))
    Sum = Sum * Num(B, Loc, N) + Num(B, I);

  // Divisions are shifts later.
  unsigned Bits = Ty.getElementTypeBitWidth();
  Num Shift = Sum % (8 / Bits) * Bits;
  return {Sum / (8 / Bits),
          arith::IndexCastUIOp::create(B, Loc, B.getI8Type(), Shift)};
}

/// Return the element \p Part of \p Byte.
Value BitPacker::extract(OpBuilder &B, Location Loc, Value Byte,
                         BitPlace Part) {
  return arith::TruncIOp::create(B, Loc, Ty.getElementType(),
                                 shiftZeros(Num(B, Byte), Num(B, Part.Shift)));
}

/// Return \p Byte with \p V as its element \p Part.
Value BitPacker::insert(OpBuilder &B, Location Loc, Value Byte, Value V,
                        BitPlace Part) {
  Num Shift(B, Part.Shift);
  Num Mask = Num((1 << Ty.getElementTypeBitWidth()) - 1) << Shift;
  Num Bits(B, arith::ExtUIOp::create(B, Loc, B.getI8Type(), V));
  return (Num(B, Byte) & (Mask ^ -1)) | (Bits << Shift);
}

void BitPacker::load(memref::LoadOp Op) {
  OpBuilder B(Op);
  BitPlace Part = find(B, Op.getLoc(), Op.getIndices());
  Value Byte =
      memref::LoadOp::create(B, Op.getLoc(), Op.getMemRef(), Part.Unit);

  Op.replaceAllUsesWith(extract(B, Op.getLoc(), Byte, Part));
  Op.erase();
}

void BitPacker::store(memref::StoreOp Op) {
  OpBuilder B(Op);
  Location Loc = Op.getLoc();
  BitPlace Part = find(B, Loc, Op.getIndices());
  Value Byte = memref::LoadOp::create(B, Loc, Op.getMemRef(), Part.Unit);

  memref::StoreOp::create(B, Loc, insert(B, Loc, Byte, Op.getValue(), Part),
                          Op.getMemRef(), Part.Unit);
  Op.erase();
}

/// The same for an operation that nothing comes between.
void BitPacker::update(memref::GenericAtomicRMWOp Op) {
  OpBuilder B(Op);
  Location Loc = Op.getLoc();
  BitPlace Part = find(B, Loc, Op.getIndices());
  Value Memory = Op.getMemref();

  auto All = memref::GenericAtomicRMWOp::create(B, Loc, Memory, Part.Unit);
  B.setInsertionPointToEnd(All.getBody());

  Value Old = All.getCurrentValue();
  IRMapping Map;
  Map.map(Op.getCurrentValue(), extract(B, Loc, Old, Part));
  for (Operation &X : Op.getBody()->without_terminator())
    B.clone(X, Map);
  Value V = Map.lookupOrDefault(Op.getBody()->getTerminator()->getOperand(0));
  memref::AtomicYieldOp::create(B, Loc, insert(B, Loc, Old, V, Part));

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
LogicalResult BitPacker::read(vector::TransferReadOp Op) {
  if (!isRow(Op))
    return Op.emitError("cannot read these bits as a vector");
  OpBuilder B(Op);
  Location Loc = Op.getLoc();
  int64_t Size = Op.getVectorType().getNumElements();
  int64_t Bytes = int64_t(llvm::divideCeil(Size, 8));
  BitPlace Part = find(B, Loc, Op.getIndices());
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
LogicalResult BitPacker::write(vector::TransferWriteOp Op) {
  if (!isRow(Op))
    return Op.emitError("cannot write these bits as a vector");
  OpBuilder B(Op);
  Location Loc = Op.getLoc();
  int64_t Size = Op.getVectorType().getNumElements();
  int64_t Bytes = int64_t(llvm::divideCeil(Size, 8));
  BitPlace Part = find(B, Loc, Op.getIndices());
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
Value turn(OpBuilder &B, Location Loc, Value Rows) {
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
    Num X(B, vector::ShuffleOp::create(B, Loc, Rows, Rows, Upper));
    Num Y(B, vector::ShuffleOp::create(B, Loc, Rows, Rows, Lower));
    Num Changed = (shiftZeros(X, Size) ^ Y) & Mask;
    Y = Y ^ Changed;
    X = X ^ (Changed << Size);
    Rows = vector::ShuffleOp::create(B, Loc, X, Y, Back);
  }
  return Rows;
}

/// Read the bits of \p Op as words, which are in the order of the memory or
/// have to be turned.
void BitPacker::words(WordsOp Op) {
  OpBuilder B(Op);
  Location Loc = Op.getLoc();
  Value From = Op.getSource(), To = Op.getDest();
  ArrayRef<int64_t> Shape = Ty.getShape();
  int64_t Dim = int64_t(Op.getDim()), Last = Ty.getRank() - 1;
  auto Args = Op->getParentOfType<func::FuncOp>().getArguments();
  Value First = Args.drop_back().back(), End = Args.back();
  auto Number = [&](int64_t N) { return getIndex(B, Loc, N); };
  auto Repeat = [&](Value Begin, Value End) -> Num {
    auto Loop = scf::ForOp::create(B, Loc, Begin, End, Number(1));
    B.setInsertionPointToStart(Loop.getBody());
    return {B, Loop.getInductionVar()};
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
  Num Columns = Turned ? Repeat(First, End) : Num(0);
  Num Byte = Turned ? Columns * 8 : Num(B, Number(0));
  SmallVector<Value> Out;
  for (int64_t I = 0; I < Last; ++I) {
    if (I == Dim)
      continue;
    Num Idx = !Turned && !I ? Repeat(First, End)
                            : Repeat(Number(0), Number(Shape[I]));
    Byte = Byte + Idx * Gaps[I];
    Out.push_back(Idx);
  }
  Num Word =
      Repeat(Number(0), Number(int64_t(llvm::divideCeil(Shape[Dim], 64))));

  if (!Turned) {
    Out.push_back(Word);
    memref::StoreOp::create(B, Loc, Load(Byte + Word * 8), To, Out);
    Op.erase();
    return;
  }

  auto Block = VectorType::get({64}, B.getI64Type());
  Value Zero = arith::ConstantOp::create(B, Loc, B.getZeroAttr(Block));
  Byte = Byte + Word * (64 * Gaps[Dim]);
  auto Read = [&](int64_t Count) {
    Value Rows = Zero;
    for (int64_t I = 0; I < Count; ++I)
      Rows =
          vector::InsertOp::create(B, Loc, Load(Byte + I * Gaps[Dim]), Rows, I);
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
    auto If = scf::IfOp::create(B, Loc, Block, Word < Shape[Dim] / 64,
                                /*withElse=*/true);
    OpBuilder::InsertionGuard Guard(B);
    B.setInsertionPointToStart(If.thenBlock());
    scf::YieldOp::create(B, Loc, Read(64));
    B.setInsertionPointToStart(If.elseBlock());
    scf::YieldOp::create(B, Loc, Read(Rest));
    Rows = If.getResult(0);
  }
  Rows = turn(B, Loc, Rows);

  Num Column = Columns * 64;
  Out.push_back(Value());
  Out.push_back(Word);
  for (int64_t I = 0; I < 64; ++I) {
    Out[Out.size() - 2] = Column + I;
    Value Bits = vector::ExtractOp::create(B, Loc, Rows, I);
    memref::StoreOp::create(B, Loc, Bits, To, Out);
  }
  Op.erase();
}

/// Make \p Memory consist of bytes, and change all accesses.
LogicalResult BitPacker::convert(Value Memory) {
  MLIRContext *C = Memory.getContext();
  Ty = cast<MemRefType>(Memory.getType());
  Lengths = getAsIndexOpFoldResult(C, Ty.getShape());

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

  Memory.setType(MemRefType::get({Bytes}, IntegerType::get(C, 8)));

  for (Operation *User : llvm::to_vector(Memory.getUsers())) {
    if (auto Op = dyn_cast<memref::LoadOp>(User))
      load(Op);
    else if (auto Op = dyn_cast<memref::StoreOp>(User))
      store(Op);
    else if (auto Op = dyn_cast<memref::GenericAtomicRMWOp>(User))
      update(Op);
    else if (auto Op = dyn_cast<WordsOp>(User))
      words(Op);
    else if (auto Op = dyn_cast<vector::TransferReadOp>(User)) {
      if (failed(read(Op)))
        return failure();
    } else if (auto Op = dyn_cast<vector::TransferWriteOp>(User)) {
      if (failed(write(Op)))
        return failure();
    } else
      return User->emitError("cannot access elements smaller than a byte"
                             " this way");
  }

  return success();
}

} // namespace

LogicalResult packBits(func::FuncOp Func, const TargetInfo &) {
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
    return success();

  unroll(Func);

  for (Value V : All) {
    if (failed(BitPacker().convert(V)))
      return failure();
  }
  Func.setFunctionType(FunctionType::get(
      Func.getContext(), Func.getBody().getArgumentTypes(), {}));
  return success();
}

} // namespace yo
