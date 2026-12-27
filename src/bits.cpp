/* Elements that are smaller than a byte.
   SPDX-License-Identifier: MIT

   Memory only has bytes, so an element of 1, 2 or 4 bits is a part of one.  The
   first element has the lowest bits.  Loops over such elements run a byte at a
   time, so that LLVM can join the accesses to its parts.

   On a GPU, work items may write different parts of the same byte.  Such steps
   have the attribute yo.shared, and change words of 32 bits with atomic
   operations.  */

#include "gen.h"

#include "ir.h"

#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"

using namespace mlir;

namespace yo {

namespace {

unsigned bitsof(Value memory)
{
    return cast<MemRefType>(memory.getType()).getElementTypeBitWidth();
}

/* The place of a small element: the number of its byte or word, and the bits
   before it.  */
struct Part {
    Value unit;
    Value shift;
};

struct Bits : PassWrapper<Bits, OperationPass<func::FuncOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Bits)

    StringRef getArgument() const final { return "yo-bits"; }
    StringRef getDescription() const final { return "Pack small elements"; }

    void runOnOperation() final
    {
        func::FuncOp func = getOperation();
        SmallVector<Value> all;

        for (Value arg : func.getArguments()) {
            if (isa<MemRefType>(arg.getType()) && bitsof(arg) < 8)
                all.push_back(arg);
        }
        func.walk([&](memref::AllocaOp op) {
            if (bitsof(op) < 8)
                all.push_back(op);
        });
        if (all.empty())
            return;

        unroll(func);

        for (Value v : all) {
            if (failed(convert(v)))
                return signalPassFailure();
        }
        func.setFunctionType(FunctionType::get(
            &getContext(), func.getBody().getArgumentTypes(), {}));
    }

    void unroll(func::FuncOp func);
    Part find(OpBuilder &b, Location loc, MemRefType type, ValueRange at,
              unsigned width);
    LogicalResult convert(Value memory);
    void load(memref::LoadOp op, MemRefType type);
    void store(memref::StoreOp op, MemRefType type);
    void storeshared(memref::StoreOp op, MemRefType type);
};

/* Let each iteration of the innermost loops handle all parts of a byte.  */
void Bits::unroll(func::FuncOp func)
{
    SmallVector<std::pair<scf::ForOp, unsigned>> all;

    func.walk([&](scf::ForOp loop) {
        unsigned most = 1;
        for (Operation &op : *loop.getBody()) {
            if (op.getNumRegions())
                return;
            Value memory;
            if (auto load = dyn_cast<memref::LoadOp>(op))
                memory = load.getMemRef();
            if (auto store = dyn_cast<memref::StoreOp>(op))
                memory = store.getMemRef();
            if (memory && bitsof(memory) < 8)
                most = std::max(most, 8 / bitsof(memory));
        }
        if (most > 1)
            all.push_back({loop, most});
    });

    for (auto [loop, count] : all)
        (void)loopUnrollByFactor(loop, count);
}

/* Return where the element AT of memory with TYPE is, in units of WIDTH
   bits.  */
Part Bits::find(OpBuilder &b, Location loc, MemRefType type, ValueRange at,
                unsigned width)
{
    auto number = [&](int64_t n) -> Value {
        return arith::ConstantIndexOp::create(b, loc, n);
    };
    auto flags = arith::IntegerOverflowFlags::nsw |
                 arith::IntegerOverflowFlags::nuw;
    Value sum = number(0);

    for (auto [n, i] : llvm::zip(type.getShape(), at)) {
        sum = arith::MulIOp::create(b, loc, sum, number(n), flags);
        sum = arith::AddIOp::create(b, loc, sum, i, flags);
    }

    unsigned bits = type.getElementTypeBitWidth();
    Value unit = arith::ShRUIOp::create(b, loc, sum,
                                        number(llvm::Log2_32(width / bits)));
    Value rest = arith::AndIOp::create(b, loc, sum, number(width / bits - 1));
    Value shift = arith::MulIOp::create(b, loc, rest, number(bits), flags);

    return {unit, arith::IndexCastUIOp::create(
                      b, loc, b.getIntegerType(width), shift)};
}

void Bits::load(memref::LoadOp op, MemRefType type)
{
    OpBuilder b(op);
    Location loc = op.getLoc();
    Part part = find(b, loc, type, op.getIndices(), 8);

    Value v = memref::LoadOp::create(b, loc, op.getMemRef(), part.unit);
    v = arith::ShRUIOp::create(b, loc, v, part.shift);
    v = arith::TruncIOp::create(b, loc, type.getElementType(), v);

    op.replaceAllUsesWith(v);
    op.erase();
}

void Bits::store(memref::StoreOp op, MemRefType type)
{
    OpBuilder b(op);
    Location loc = op.getLoc();
    Part part = find(b, loc, type, op.getIndices(), 8);
    unsigned bits = type.getElementTypeBitWidth();

    Value mask = arith::ConstantIntOp::create(b, loc, (1 << bits) - 1, 8);
    Value ones = arith::ConstantIntOp::create(b, loc, -1, 8);
    mask = arith::ShLIOp::create(b, loc, mask, part.shift);
    mask = arith::XOrIOp::create(b, loc, mask, ones);

    Value v = arith::ExtUIOp::create(b, loc, b.getI8Type(), op.getValue());
    v = arith::ShLIOp::create(b, loc, v, part.shift);

    Value old = memref::LoadOp::create(b, loc, op.getMemRef(), part.unit);
    old = arith::AndIOp::create(b, loc, old, mask);
    v = arith::OrIOp::create(b, loc, old, v);

    memref::StoreOp::create(b, loc, v, op.getMemRef(), part.unit);
    op.erase();
}

/* The same if other work items write to the same byte: clear the bits of the
   element, and set those of the value.  */
void Bits::storeshared(memref::StoreOp op, MemRefType type)
{
    OpBuilder b(op);
    Location loc = op.getLoc();
    Part part = find(b, loc, type, op.getIndices(), 32);
    unsigned bits = type.getElementTypeBitWidth();
    Type word = b.getI32Type();

    Value four = arith::ConstantIndexOp::create(b, loc, 4);
    Value byte = arith::MulIOp::create(b, loc, part.unit, four);
    Value place =
        memref::ViewOp::create(b, loc, MemRefType::get({1}, word),
                               op.getMemRef(), byte, ValueRange());
    Value zero = arith::ConstantIndexOp::create(b, loc, 0);

    Value mask = arith::ConstantIntOp::create(b, loc, (1 << bits) - 1, 32);
    Value ones = arith::ConstantIntOp::create(b, loc, -1, 32);
    mask = arith::ShLIOp::create(b, loc, mask, part.shift);
    mask = arith::XOrIOp::create(b, loc, mask, ones);

    Value v = arith::ExtUIOp::create(b, loc, word, op.getValue());
    v = arith::ShLIOp::create(b, loc, v, part.shift);

    using arith::AtomicRMWKind;
    memref::AtomicRMWOp::create(b, loc, AtomicRMWKind::andi, mask, place, zero);
    memref::AtomicRMWOp::create(b, loc, AtomicRMWKind::ori, v, place, zero);
    op.erase();
}

/* Make MEMORY consist of bytes, and change all accesses.  */
LogicalResult Bits::convert(Value memory)
{
    auto type = cast<MemRefType>(memory.getType());
    bool shared = getOperation()->hasAttr(mark::shared);
    int64_t bytes = llvm::divideCeil(
        type.getNumElements() * type.getElementTypeBitWidth(), 8);

    memory.setType(MemRefType::get({bytes}, IntegerType::get(&getContext(), 8)));

    for (Operation *user : llvm::to_vector(memory.getUsers())) {
        if (auto op = dyn_cast<memref::LoadOp>(user))
            load(op, type);
        else if (auto op = dyn_cast<memref::StoreOp>(user))
            shared ? storeshared(op, type) : store(op, type);
        else
            return user->emitError("cannot access elements smaller than a byte"
                                   " this way");
    }

    return success();
}

} // namespace

std::unique_ptr<Pass> newbits()
{
    return std::make_unique<Bits>();
}

} // namespace yo
