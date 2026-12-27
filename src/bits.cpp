/* Elements that are smaller than a byte.
   SPDX-License-Identifier: MIT

   Memory only has bytes, so an element of 1, 2 or 4 bits is a part of one.  The
   first element has the lowest bits.  Loops over such elements run a byte at a
   time, so that LLVM can join the accesses to its parts.

   On a GPU, work items may write different parts of the same byte.  These writes
   are atomic operations on the byte.  */

#include "gen.h"

#include "ir.h"

#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/IR/IRMapping.h"

using namespace mlir;

namespace yo {

namespace {

unsigned bitsof(Value memory)
{
    return cast<MemRefType>(memory.getType()).getElementTypeBitWidth();
}

/* The place of a small element: the number of its byte, and the bits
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
    Part find(OpBuilder &b, Location loc, MemRefType type, ValueRange at);
    LogicalResult convert(Value memory);
    void load(memref::LoadOp op, MemRefType type);
    void store(memref::StoreOp op, MemRefType type);
    void update(memref::GenericAtomicRMWOp op, MemRefType type);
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

/* Return where the element AT of memory with TYPE is, in bytes.  */
Part Bits::find(OpBuilder &b, Location loc, MemRefType type, ValueRange at)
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
                                        number(llvm::Log2_32(8 / bits)));
    Value rest = arith::AndIOp::create(b, loc, sum, number(8 / bits - 1));
    Value shift = arith::MulIOp::create(b, loc, rest, number(bits), flags);

    return {unit, arith::IndexCastUIOp::create(
                      b, loc, b.getI8Type(), shift)};
}

/* Return the element PART of BYTE.  */
Value extract(OpBuilder &b, Location loc, Value byte, Part part,
              MemRefType type)
{
    Value v = arith::ShRUIOp::create(b, loc, byte, part.shift);

    return arith::TruncIOp::create(b, loc, type.getElementType(), v);
}

/* Return BYTE with V as its element PART.  */
Value insert(OpBuilder &b, Location loc, Value byte, Value v, Part part,
             MemRefType type)
{
    unsigned bits = type.getElementTypeBitWidth();

    Value mask = arith::ConstantIntOp::create(b, loc, (1 << bits) - 1, 8);
    Value ones = arith::ConstantIntOp::create(b, loc, -1, 8);
    mask = arith::ShLIOp::create(b, loc, mask, part.shift);
    mask = arith::XOrIOp::create(b, loc, mask, ones);

    v = arith::ExtUIOp::create(b, loc, b.getI8Type(), v);
    v = arith::ShLIOp::create(b, loc, v, part.shift);
    byte = arith::AndIOp::create(b, loc, byte, mask);

    return arith::OrIOp::create(b, loc, byte, v);
}

void Bits::load(memref::LoadOp op, MemRefType type)
{
    OpBuilder b(op);
    Part part = find(b, op.getLoc(), type, op.getIndices());
    Value byte =
        memref::LoadOp::create(b, op.getLoc(), op.getMemRef(), part.unit);

    op.replaceAllUsesWith(extract(b, op.getLoc(), byte, part, type));
    op.erase();
}

void Bits::store(memref::StoreOp op, MemRefType type)
{
    OpBuilder b(op);
    Location loc = op.getLoc();
    Part part = find(b, loc, type, op.getIndices());
    Value byte = memref::LoadOp::create(b, loc, op.getMemRef(), part.unit);

    memref::StoreOp::create(b, loc,
                            insert(b, loc, byte, op.getValue(), part, type),
                            op.getMemRef(), part.unit);
    op.erase();
}

/* The same for an operation that nothing comes between.  */
void Bits::update(memref::GenericAtomicRMWOp op, MemRefType type)
{
    OpBuilder b(op);
    Location loc = op.getLoc();
    Part part = find(b, loc, type, op.getIndices());
    Value memory = op.getMemref();

    auto all = memref::GenericAtomicRMWOp::create(b, loc, memory, part.unit);
    b.setInsertionPointToEnd(all.getBody());

    Value old = all.getCurrentValue();
    IRMapping map;
    map.map(op.getCurrentValue(), extract(b, loc, old, part, type));
    for (Operation &x : op.getBody()->without_terminator())
        b.clone(x, map);
    Value v = map.lookupOrDefault(op.getBody()->getTerminator()->getOperand(0));
    memref::AtomicYieldOp::create(b, loc, insert(b, loc, old, v, part, type));

    op.erase();
}

/* Make MEMORY consist of bytes, and change all accesses.  */
LogicalResult Bits::convert(Value memory)
{
    auto type = cast<MemRefType>(memory.getType());
    int64_t bytes = llvm::divideCeil(
        type.getNumElements() * type.getElementTypeBitWidth(), 8);

    memory.setType(MemRefType::get({bytes}, IntegerType::get(&getContext(), 8)));

    for (Operation *user : llvm::to_vector(memory.getUsers())) {
        if (auto op = dyn_cast<memref::LoadOp>(user))
            load(op, type);
        else if (auto op = dyn_cast<memref::StoreOp>(user))
            store(op, type);
        else if (auto op = dyn_cast<memref::GenericAtomicRMWOp>(user))
            update(op, type);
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
