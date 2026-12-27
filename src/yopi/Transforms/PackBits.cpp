//===- PackBits.cpp - Elements smaller than a byte ------------------------===//
//
// Part of the YoPi project, under the MIT License.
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
//===----------------------------------------------------------------------===//

#include "yopi/Pipeline.h"
#include "yopi/IR/YopiDialect.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/IR/IRMapping.h"

using namespace mlir;

namespace yopi {

namespace {

unsigned getBitWidth(Value Memory)
{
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

    StringRef getArgument() const final { return "yopi-bits"; }
    StringRef getDescription() const final { return "Pack small elements"; }

    void runOnOperation() final
    {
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

    void unroll(func::FuncOp Func);
    BitPlace find(OpBuilder &B, Location Loc, MemRefType Ty, ValueRange At);
    LogicalResult convert(Value Memory);
    void load(memref::LoadOp Op, MemRefType Ty);
    void store(memref::StoreOp Op, MemRefType Ty);
    void update(memref::GenericAtomicRMWOp Op, MemRefType Ty);
};

/// Let each iteration of the innermost loops handle all parts of a byte.
void PackBits::unroll(func::FuncOp Func)
{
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
BitPlace PackBits::find(OpBuilder &B, Location Loc, MemRefType Ty, ValueRange At)
{
    auto Number = [&](int64_t N) -> Value {
        return arith::ConstantIndexOp::create(B, Loc, N);
    };
    auto Flags = arith::IntegerOverflowFlags::nsw |
                 arith::IntegerOverflowFlags::nuw;
    Value Sum = Number(0);

    for (auto [N, I] : llvm::zip(Ty.getShape(), At)) {
        Sum = arith::MulIOp::create(B, Loc, Sum, Number(N), Flags);
        Sum = arith::AddIOp::create(B, Loc, Sum, I, Flags);
    }

    unsigned Bits = Ty.getElementTypeBitWidth();
    Value Unit = arith::ShRUIOp::create(B, Loc, Sum,
                                        Number(llvm::Log2_32(8 / Bits)));
    Value Rest = arith::AndIOp::create(B, Loc, Sum, Number(8 / Bits - 1));
    Value Shift = arith::MulIOp::create(B, Loc, Rest, Number(Bits), Flags);

    return {Unit, arith::IndexCastUIOp::create(
                      B, Loc, B.getI8Type(), Shift)};
}

/// Return the element \p Part of \p Byte.
Value extract(OpBuilder &B, Location Loc, Value Byte, BitPlace Part,
              MemRefType Ty)
{
    Value V = arith::ShRUIOp::create(B, Loc, Byte, Part.Shift);

    return arith::TruncIOp::create(B, Loc, Ty.getElementType(), V);
}

/// Return \p Byte with \p V as its element \p Part.
Value insert(OpBuilder &B, Location Loc, Value Byte, Value V, BitPlace Part,
             MemRefType Ty)
{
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

void PackBits::load(memref::LoadOp Op, MemRefType Ty)
{
    OpBuilder B(Op);
    BitPlace Part = find(B, Op.getLoc(), Ty, Op.getIndices());
    Value Byte =
        memref::LoadOp::create(B, Op.getLoc(), Op.getMemRef(), Part.Unit);

    Op.replaceAllUsesWith(extract(B, Op.getLoc(), Byte, Part, Ty));
    Op.erase();
}

void PackBits::store(memref::StoreOp Op, MemRefType Ty)
{
    OpBuilder B(Op);
    Location Loc = Op.getLoc();
    BitPlace Part = find(B, Loc, Ty, Op.getIndices());
    Value Byte = memref::LoadOp::create(B, Loc, Op.getMemRef(), Part.Unit);

    memref::StoreOp::create(B, Loc,
                            insert(B, Loc, Byte, Op.getValue(), Part, Ty),
                            Op.getMemRef(), Part.Unit);
    Op.erase();
}

/// The same for an operation that nothing comes between.
void PackBits::update(memref::GenericAtomicRMWOp Op, MemRefType Ty)
{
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

/// Make \p Memory consist of bytes, and change all accesses.
LogicalResult PackBits::convert(Value Memory)
{
    auto Ty = cast<MemRefType>(Memory.getType());
    int64_t Bytes = llvm::divideCeil(
        Ty.getNumElements() * Ty.getElementTypeBitWidth(), 8);

    Memory.setType(MemRefType::get({Bytes}, IntegerType::get(&getContext(), 8)));

    for (Operation *User : llvm::to_vector(Memory.getUsers())) {
        if (auto Op = dyn_cast<memref::LoadOp>(User))
            load(Op, Ty);
        else if (auto Op = dyn_cast<memref::StoreOp>(User))
            store(Op, Ty);
        else if (auto Op = dyn_cast<memref::GenericAtomicRMWOp>(User))
            update(Op, Ty);
        else
            return User->emitError("cannot access elements smaller than a byte"
                                   " this way");
    }

    return success();
}

} // namespace

std::unique_ptr<Pass> createPackBitsPass()
{
    return std::make_unique<PackBits>();
}

} // namespace yopi
