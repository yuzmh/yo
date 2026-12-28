/* bits.cc - Elements smaller than a byte.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   Memory only has bytes, so an element of 1, 2 or 4 bits is a part of one.
   The first element has the lowest bits.  Loops over such elements run a
   byte at a time, so that LLVM can join the accesses to its parts.

   On a GPU, work items may write different parts of the same byte.  These
   writes are atomic operations on the byte.

   Words of 64 bits are read at once, and turned with shifts and masks.  */

#include "ir/ir.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "pass/num.h"
#include "pass/pass.h"
#include "pass/shapes.h"

using namespace mlir;

namespace yo
{

namespace
{

unsigned
get_bit_width (Value memory)
{
    return cast<MemRefType> (memory.getType ()).getElementTypeBitWidth ();
}

/* The place of a small element: the number of its byte, and the bits
   before it.  */
struct bit_place
{
    Value unit;
    Value shift;
};

/* Changes the accesses to memory of small elements.  */
struct bit_packer
{
    MemRefType ty;

    /* The lengths of the memory, which may be dynamic.  */
    SmallVector<OpFoldResult> lengths;

    LogicalResult convert (Value memory);

  private:
    bit_place find (OpBuilder &b, Location loc, ValueRange at);
    Value extract (OpBuilder &b, Location loc, Value byte, bit_place part);
    Value insert (OpBuilder &b, Location loc, Value byte, Value v,
                  bit_place part);

    void load (memref::LoadOp op);
    void store (memref::StoreOp op);
    void update (memref::GenericAtomicRMWOp op);
    LogicalResult read (vector::TransferReadOp op);
    LogicalResult write (vector::TransferWriteOp op);
    void words (WordsOp op);
};

/* Let each iteration of the innermost loops handle all parts of a byte.  */
void
unroll (func::FuncOp func)
{
    SmallVector<std::pair<scf::ForOp, unsigned>> all;

    func.walk (
        [&] (scf::ForOp loop)
        {
            unsigned most = 1;

            for (Operation &op : *loop.getBody ())
            {
                if (op.getNumRegions ())
                    return;

                Value memory;

                if (auto load = dyn_cast<memref::LoadOp> (op))
                    memory = load.getMemRef ();

                if (auto store = dyn_cast<memref::StoreOp> (op))
                    memory = store.getMemRef ();

                if (memory && get_bit_width (memory) < 8)
                    most = std::max (most, 8 / get_bit_width (memory));
            }

            if (most > 1)
                all.push_back ({ loop, most });
        });

    for (auto [loop, count] : all)
        (void)loopUnrollByFactor (loop, count);
}

/* Return where the element AT of memory with TY is, in bytes.  */
bit_place
bit_packer::find (OpBuilder &b, Location loc, ValueRange at)
{
    Num sum (b, get_index (b, loc, 0));

    for (auto [n, i] : llvm::zip (lengths, at))
        sum = sum * Num (b, loc, n) + Num (b, i);

    /* Divisions are shifts later.  */
    unsigned bits = ty.getElementTypeBitWidth ();
    Num shift = sum % (8 / bits) * bits;

    return { sum / (8 / bits),
             arith::IndexCastUIOp::create (b, loc, b.getI8Type (), shift) };
}

/* Return the element PART of BYTE.  */
Value
bit_packer::extract (OpBuilder &b, Location loc, Value byte, bit_place part)
{
    return arith::TruncIOp::create (
        b, loc, ty.getElementType (),
        shift_zeros (Num (b, byte), Num (b, part.shift)));
}

/* Return BYTE with V as its element PART.  */
Value
bit_packer::insert (OpBuilder &b, Location loc, Value byte, Value v,
                    bit_place part)
{
    Num shift (b, part.shift);
    Num mask = Num ((1 << ty.getElementTypeBitWidth ()) - 1) << shift;

    Num bits (b, arith::ExtUIOp::create (b, loc, b.getI8Type (), v));

    return (Num (b, byte) & (mask ^ -1)) | (bits << shift);
}

void
bit_packer::load (memref::LoadOp op)
{
    OpBuilder b (op);
    bit_place part = find (b, op.getLoc (), op.getIndices ());

    Value byte
        = memref::LoadOp::create (b, op.getLoc (), op.getMemRef (), part.unit);

    op.replaceAllUsesWith (extract (b, op.getLoc (), byte, part));
    op.erase ();
}

void
bit_packer::store (memref::StoreOp op)
{
    OpBuilder b (op);
    Location loc = op.getLoc ();
    bit_place part = find (b, loc, op.getIndices ());
    Value byte = memref::LoadOp::create (b, loc, op.getMemRef (), part.unit);

    memref::StoreOp::create (b, loc,
                             insert (b, loc, byte, op.getValue (), part),
                             op.getMemRef (), part.unit);

    op.erase ();
}

/* The same for an operation that nothing comes between.  */
void
bit_packer::update (memref::GenericAtomicRMWOp op)
{
    OpBuilder b (op);
    Location loc = op.getLoc ();
    bit_place part = find (b, loc, op.getIndices ());
    Value memory = op.getMemref ();

    auto all = memref::GenericAtomicRMWOp::create (b, loc, memory, part.unit);

    b.setInsertionPointToEnd (all.getBody ());

    Value old = all.getCurrentValue ();
    IRMapping map;

    map.map (op.getCurrentValue (), extract (b, loc, old, part));

    for (Operation &x : op.getBody ()->without_terminator ())
        b.clone (x, map);

    Value v
        = map.lookupOrDefault (op.getBody ()->getTerminator ()->getOperand (0));

    memref::AtomicYieldOp::create (b, loc, insert (b, loc, old, v, part));

    op.erase ();
}

/* Return whether OP accesses whole rows of bits that begin with a byte.  */
template <class transfer_op>
bool
is_row (transfer_op op)
{
    VectorType ty = op.getVectorType ();

    return ty.getElementTypeBitWidth () == 1 && !op.getMask ()
           && !op.hasOutOfBoundsDim ()
           && op.getPermutationMap ().isMinorIdentity ()
           && ty.getNumElements () == ty.getShape ().back ();
}

/* Read a vector of bits, which begins with a byte.  */
LogicalResult
bit_packer::read (vector::TransferReadOp op)
{
    if (!is_row (op))
        return op.emitError ("cannot read these bits as a vector");

    OpBuilder b (op);
    Location loc = op.getLoc ();
    int64_t size = op.getVectorType ().getNumElements ();
    int64_t bytes = int64_t (llvm::divideCeil (size, 8));
    bit_place part = find (b, loc, op.getIndices ());
    Value v = vector::LoadOp::create (
        b, loc, VectorType::get ({ bytes }, b.getI8Type ()), op.getBase (),
        part.unit);

    v = vector::BitCastOp::create (
        b, loc, VectorType::get ({ 8 * bytes }, b.getI1Type ()), v);

    if (size % 8)
        v = vector::ShuffleOp::create (
            b, loc, v, v, llvm::to_vector (llvm::seq<int64_t> (0, size)));

    if (v.getType () != op.getVectorType ())
        v = vector::ShapeCastOp::create (b, loc, op.getVectorType (), v);

    op.replaceAllUsesWith (v);
    op.erase ();

    return success ();
}

/* The same for a write.  Bits after the end of a tensor become 0.  */
LogicalResult
bit_packer::write (vector::TransferWriteOp op)
{
    if (!is_row (op))
        return op.emitError ("cannot write these bits as a vector");

    OpBuilder b (op);
    Location loc = op.getLoc ();
    int64_t size = op.getVectorType ().getNumElements ();
    int64_t bytes = int64_t (llvm::divideCeil (size, 8));
    bit_place part = find (b, loc, op.getIndices ());
    Value v = op.getVector ();
    auto flat = VectorType::get ({ size }, b.getI1Type ());

    if (v.getType () != flat)
        v = vector::ShapeCastOp::create (b, loc, flat, v);

    if (size % 8)
    {
        Value zero = arith::ConstantOp::create (b, loc, b.getZeroAttr (flat));

        v = vector::ShuffleOp::create (
            b, loc, v, zero,
            llvm::map_to_vector (llvm::seq<int64_t> (0, 8 * bytes),
                                 [&] (int64_t i)
                                 { return std::min (i, size); }));
    }

    v = vector::BitCastOp::create (
        b, loc, VectorType::get ({ bytes }, b.getI8Type ()), v);

    vector::StoreOp::create (b, loc, v, op.getBase (), part.unit);
    op.erase ();

    return success ();
}

/* Return the transpose of the 64 x 64 bits ROWS, a vector of words.  */
Value
turn (OpBuilder &b, Location loc, Value rows)
{
    /* Each round exchanges two quarters of all squares of twice the size.  */
    uint64_t mask = 0xffffffff;

    for (int64_t size = 32; size; size /= 2, mask ^= mask << size)
    {
        SmallVector<int64_t> upper, lower, back;

        for (int64_t i = 0; i < 64; ++i)
        {
            (i & size ? lower : upper).push_back (i);

            /* The place among those without this bit.  */
            int64_t place = (i & (size - 1)) | (i / (2 * size) * size);

            back.push_back (i & size ? 32 + place : place);
        }

        Num x (b, vector::ShuffleOp::create (b, loc, rows, rows, upper));
        Num y (b, vector::ShuffleOp::create (b, loc, rows, rows, lower));
        Num changed = (shift_zeros (x, size) ^ y) & mask;

        y = y ^ changed;
        x = x ^ (changed << size);
        rows = vector::ShuffleOp::create (b, loc, x, y, back);
    }

    return rows;
}

/* Read the bits of OP as words, which are in the order of the memory or
   have to be turned.  */
void
bit_packer::words (WordsOp op)
{
    OpBuilder b (op);
    Location loc = op.getLoc ();
    Value from = op.getSource (), to = op.getDest ();
    ArrayRef<int64_t> shape = ty.getShape ();
    int64_t dim = int64_t (op.getDim ()), last = ty.getRank () - 1;
    auto args = op->getParentOfType<func::FuncOp> ().getArguments ();
    Value first = args.drop_back ().back (), end = args.back ();
    auto number = [&] (int64_t n)
    {
        return get_index (b, loc, n);
    };

    auto repeat = [&] (Value begin, Value end) -> Num
    {
        auto loop = scf::ForOp::create (b, loc, begin, end, number (1));

        b.setInsertionPointToStart (loop.getBody ());

        return { b, loop.getInductionVar () };
    };

    auto load = [&] (Value byte) -> Value
    {
        Value bytes = vector::LoadOp::create (
            b, loc, VectorType::get ({ 8 }, b.getI8Type ()), from, byte);

        Value word = vector::BitCastOp::create (
            b, loc, VectorType::get ({ 1 }, b.getI64Type ()), bytes);

        return vector::ExtractOp::create (b, loc, word, 0);
    };

    /* The bytes between neighbors in each dimension.  */
    SmallVector<int64_t> gaps (shape.size ());
    int64_t gap = shape[last] / 8;

    for (int64_t i = last; i-- > 0; gap *= shape[i])
        gaps[i] = gap;

    bool turned = dim != last;
    Num columns = turned ? repeat (first, end) : Num (0);
    Num byte = turned ? columns * 8 : Num (b, number (0));
    SmallVector<Value> out;

    for (int64_t i = 0; i < last; ++i)
    {
        if (i == dim)
            continue;

        Num idx = !turned && !i ? repeat (first, end)
                                : repeat (number (0), number (shape[i]));

        byte = byte + idx * gaps[i];
        out.push_back (idx);
    }

    Num word = repeat (number (0),
                       number (int64_t (llvm::divideCeil (shape[dim], 64))));

    if (!turned)
    {
        out.push_back (word);
        memref::StoreOp::create (b, loc, load (byte + word * 8), to, out);
        op.erase ();

        return;
    }

    auto block = VectorType::get ({ 64 }, b.getI64Type ());
    Value zero = arith::ConstantOp::create (b, loc, b.getZeroAttr (block));

    byte = byte + word * (64 * gaps[dim]);
    auto read = [&] (int64_t count)
    {
        Value rows = zero;

        for (int64_t i = 0; i < count; ++i)
            rows = vector::InsertOp::create (
                b, loc, load (byte + i * gaps[dim]), rows, i);

        return rows;
    };

    Value rows;
    int64_t rest = shape[dim] % 64;

    if (!rest)
    {
        rows = read (64);
    }
    else if (shape[dim] < 64)
    {
        rows = read (rest);
    }
    else
    {
        /* The last word is not full.  */
        auto branch = scf::IfOp::create (b, loc, block, word < shape[dim] / 64,
                                         /*withElse=*/true);
        OpBuilder::InsertionGuard guard (b);
        b.setInsertionPointToStart (branch.thenBlock ());
        scf::YieldOp::create (b, loc, read (64));
        b.setInsertionPointToStart (branch.elseBlock ());
        scf::YieldOp::create (b, loc, read (rest));
        rows = branch.getResult (0);
    }

    rows = turn (b, loc, rows);

    Num column = columns * 64;

    out.push_back (Value ());
    out.push_back (word);

    for (int64_t i = 0; i < 64; ++i)
    {
        out[out.size () - 2] = column + i;
        Value bits = vector::ExtractOp::create (b, loc, rows, i);

        memref::StoreOp::create (b, loc, bits, to, out);
    }

    op.erase ();
}

/* Make MEMORY consist of bytes, and change all accesses.  */
LogicalResult
bit_packer::convert (Value memory)
{
    MLIRContext *c = memory.getContext ();

    ty = cast<MemRefType> (memory.getType ());
    lengths = getAsIndexOpFoldResult (c, ty.getShape ());

    /* With dynamic lengths, there is a cast of the start of the memory.  */
    for (Operation *user : llvm::to_vector (memory.getUsers ()))
    {
        auto start = dyn_cast<memref::ReinterpretCastOp> (user);

        if (!start)
            continue;

        lengths = start.getMixedSizes ();
        Value whole = start;

        if (start->hasOneUse ())
        {
            if (auto cast = dyn_cast<memref::CastOp> (*start->user_begin ()))
                whole = cast;
        }

        ty = cast<MemRefType> (whole.getType ());
        whole.replaceAllUsesWith (memory);

        if (whole != start)
            whole.getDefiningOp ()->erase ();

        start.erase ();
    }

    int64_t bytes
        = !ty.hasStaticShape ()
              ? 1
              : llvm::divideCeil (
                    ty.getNumElements () * ty.getElementTypeBitWidth (), 8);

    memory.setType (MemRefType::get ({ bytes }, IntegerType::get (c, 8)));

    for (Operation *user : llvm::to_vector (memory.getUsers ()))
    {
        if (auto op = dyn_cast<memref::LoadOp> (user))
            load (op);
        else if (auto op = dyn_cast<memref::StoreOp> (user))
            store (op);
        else if (auto op = dyn_cast<memref::GenericAtomicRMWOp> (user))
            update (op);
        else if (auto op = dyn_cast<WordsOp> (user))
            words (op);
        else if (auto op = dyn_cast<vector::TransferReadOp> (user))
        {
            if (failed (read (op)))
                return failure ();
        }
        else if (auto op = dyn_cast<vector::TransferWriteOp> (user))
        {
            if (failed (write (op)))
                return failure ();
        }
        else
            return user->emitError ("cannot access elements smaller than a byte"
                                    " this way");
    }

    return success ();
}

}

LogicalResult
pack_bits (func::FuncOp func, const yo_target_t &)
{
    SmallVector<Value> all;

    for (Value arg : func.getArguments ())
    {
        if (isa<MemRefType> (arg.getType ()) && get_bit_width (arg) < 8)
            all.push_back (arg);
    }

    func.walk (
        [&] (memref::AllocaOp op)
        {
            if (get_bit_width (op) < 8)
                all.push_back (op);
        });

    if (all.empty ())
        return success ();

    unroll (func);

    for (Value v : all)
    {
        if (failed (bit_packer ().convert (v)))
            return failure ();
    }

    func.setFunctionType (FunctionType::get (
        func.getContext (), func.getBody ().getArgumentTypes (), {}));

    return success ();
}

}
