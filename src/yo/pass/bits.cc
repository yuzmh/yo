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

/* Memory of small elements, as it was before it became bytes.  */
struct bit_memory
{
    Type element;
    unsigned bits;
    SmallVector<OpFoldResult> lengths;
};

typedef struct bit_memory bit_memory_t;

/* The place of a small element: the number of its byte, and the bits
   before it.  */
struct bit_place
{
    Value byte;
    Value shift;
};

typedef struct bit_place bit_place_t;

/* Return the bits of the elements of V if it is memory of parts of bytes,
   or 8.  */
unsigned
get_part_bits (Value v)
{
    auto ty = dyn_cast<MemRefType> (v.getType ());

    return ty ? std::min (ty.getElementTypeBitWidth (), 8u) : 8;
}

/* Return how many parts of a byte the elements are that LOOP accesses, or 1 if
   it has other loops inside.  */
unsigned
get_parts (scf::ForOp loop)
{
    unsigned bits = 8;

    for (Operation &op : *loop.getBody ())
    {
        if (op.getNumRegions ())
            return 1;

        if (isa<memref::LoadOp, memref::StoreOp> (op))
        {
            for (Value v : op.getOperands ())
                bits = std::min (bits, get_part_bits (v));
        }
    }

    return 8 / bits;
}

/* Let each iteration of the innermost loops of FUNC handle all parts of a
   byte.  */
void
unroll (func::FuncOp func)
{
    for (auto loop : collect<scf::ForOp> (func, [] (scf::ForOp loop)
                                          { return get_parts (loop) > 1; }))
        (void)loopUnrollByFactor (loop, get_parts (loop));
}

/* Return where the element AT of MEM is.  */
bit_place_t
find_place (OpBuilder &b, Location loc, const bit_memory_t &mem, ValueRange at)
{
    num_t sum (b, get_index (b, loc, 0));

    for (auto [n, i] : llvm::zip (mem.lengths, at))
        sum = sum * num_t (b, loc, n) + num_t (b, i);

    unsigned parts = 8 / mem.bits;
    num_t shift = sum % parts * mem.bits;

    return { sum / parts,
             convert<arith::IndexCastUIOp> (shift, b.getI8Type ()) };
}

/* Return the element of MEM that BYTE has after SHIFT bits.  */
Value
extract (OpBuilder &b, const bit_memory_t &mem, Value byte, Value shift)
{
    num_t bits = shift_zeros (num_t (b, byte), num_t (b, shift));

    return convert<arith::TruncIOp> (bits, mem.element);
}

/* Return BYTE with V as its element after SHIFT bits.  */
Value
insert (OpBuilder &b, const bit_memory_t &mem, Value byte, Value v, Value shift)
{
    num_t at (b, shift), mask = num_t ((1 << mem.bits) - 1) << at;
    num_t bits = convert<arith::ExtUIOp> (num_t (b, v), b.getI8Type ());

    return (num_t (b, byte) & (mask ^ -1)) | (bits << at);
}

/* Let OP read the byte that has its element of MEM.  */
void
load (memref::LoadOp op, const bit_memory_t &mem)
{
    OpBuilder b (op);
    Location loc = op.getLoc ();

    auto [at, shift] = find_place (b, loc, mem, op.getIndices ());
    Value byte = memref::LoadOp::create (b, loc, op.getMemRef (), at);

    op.replaceAllUsesWith (extract (b, mem, byte, shift));
    op.erase ();
}

/* Let OP change its element of MEM in a byte, whose other bits stay.  */
void
store (memref::StoreOp op, const bit_memory_t &mem)
{
    OpBuilder b (op);
    Location loc = op.getLoc ();

    auto [at, shift] = find_place (b, loc, mem, op.getIndices ());
    Value byte = memref::LoadOp::create (b, loc, op.getMemRef (), at);

    byte = insert (b, mem, byte, op.getValue (), shift);
    memref::StoreOp::create (b, loc, byte, op.getMemRef (), at);
    op.erase ();
}

/* The same for an operation OP that no other thread comes between.  */
void
update (memref::GenericAtomicRMWOp op, const bit_memory_t &mem)
{
    OpBuilder b (op);
    Location loc = op.getLoc ();

    auto [at, shift] = find_place (b, loc, mem, op.getIndices ());
    auto whole
        = memref::GenericAtomicRMWOp::create (b, loc, op.getMemref (), at);

    b.setInsertionPointToEnd (whole.getBody ());

    Value byte = whole.getCurrentValue ();
    IRMapping map;

    map.map (op.getCurrentValue (), extract (b, mem, byte, shift));

    for (Operation &x : op.getBody ()->without_terminator ())
        b.clone (x, map);

    Value v
        = map.lookupOrDefault (op.getBody ()->getTerminator ()->getOperand (0));

    byte = insert (b, mem, byte, v, shift);
    memref::AtomicYieldOp::create (b, loc, byte);
    op.erase ();
}

/* Return whether OP accesses a row of bits.  Rows begin with a byte.  */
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

/* Let OP read a row of the bits MEM as bytes.  This fails for other parts of
   MEM than rows.  */
LogicalResult
read (vector::TransferReadOp op, const bit_memory_t &mem)
{
    if (!is_row (op))
        return op.emitError ("cannot read these bits as a vector");

    OpBuilder b (op);
    Location loc = op.getLoc ();
    int64_t size = op.getVectorType ().getNumElements ();
    int64_t bytes = llvm::divideCeilSigned (size, 8);
    auto byte_ty = VectorType::get (bytes, b.getI8Type ());
    auto bit_ty = VectorType::get (8 * bytes, b.getI1Type ());

    Value v = vector::LoadOp::create (
        b, loc, byte_ty, op.getBase (),
        find_place (b, loc, mem, op.getIndices ()).byte);

    v = vector::BitCastOp::create (b, loc, bit_ty, v);

    if (size % 8)
        v = vector::ShuffleOp::create (
            b, loc, v, v, llvm::to_vector (llvm::seq<int64_t> (0, size)));

    op.replaceAllUsesWith (
        b.createOrFold<vector::ShapeCastOp> (loc, op.getVectorType (), v));

    op.erase ();

    return success ();
}

/* The same for a write OP.  Bits after the end of a tensor become 0.  */
LogicalResult
write (vector::TransferWriteOp op, const bit_memory_t &mem)
{
    if (!is_row (op))
        return op.emitError ("cannot write these bits as a vector");

    OpBuilder b (op);
    Location loc = op.getLoc ();
    int64_t size = op.getVectorType ().getNumElements ();
    int64_t bytes = llvm::divideCeilSigned (size, 8);
    auto byte_ty = VectorType::get (bytes, b.getI8Type ());
    auto bit_ty = VectorType::get (size, b.getI1Type ());

    Value v
        = b.createOrFold<vector::ShapeCastOp> (loc, bit_ty, op.getVector ());

    if (size % 8)
    {
        Value zero = arith::ConstantOp::create (b, loc, b.getZeroAttr (bit_ty));

        SmallVector<int64_t> order (size_t (8 * bytes), size);

        std::iota (order.begin (), order.begin () + size, 0);
        v = vector::ShuffleOp::create (b, loc, v, zero, order);
    }

    v = vector::BitCastOp::create (b, loc, byte_ty, v);
    vector::StoreOp::create (b, loc, v, op.getBase (),
                             find_place (b, loc, mem, op.getIndices ()).byte);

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

        num_t x (b, vector::ShuffleOp::create (b, loc, rows, rows, upper));
        num_t y (b, vector::ShuffleOp::create (b, loc, rows, rows, lower));
        num_t changed = (shift_zeros (x, size) ^ y) & mask;

        rows = vector::ShuffleOp::create (b, loc, x ^ (changed << size),
                                          y ^ changed, back);
    }

    return rows;
}

/* Begin a loop from FIRST to before LAST, and return its counter.  B is
   inside of the loop then.  */
num_t
repeat (OpBuilder &b, Location loc, Value first, Value last)
{
    auto loop = scf::ForOp::create (b, loc, first, last, get_index (b, loc, 1));

    b.setInsertionPointToStart (loop.getBody ());

    return { b, loop.getInductionVar () };
}

/* The same for a loop from 0 to before COUNT.  */
num_t
repeat (OpBuilder &b, Location loc, int64_t count)
{
    return repeat (b, loc, get_index (b, loc, 0), get_index (b, loc, count));
}

/* Return the word that begins with number BYTE of the bytes FROM.  */
Value
load_word (OpBuilder &b, Location loc, Value from, Value byte)
{
    Value bytes = vector::LoadOp::create (
        b, loc, VectorType::get (8, b.getI8Type ()), from, byte);

    Value word = vector::BitCastOp::create (
        b, loc, VectorType::get (1, b.getI64Type ()), bytes);

    return vector::ExtractOp::create (b, loc, word, 0);
}

/* Read the words of OP from tensors of the lengths SHAPE.  The outermost loop
   runs the units of the step.  */
void
read_words (WordsOp op, ArrayRef<int64_t> shape)
{
    OpBuilder b (op);
    Location loc = op.getLoc ();
    Value from = op.getSource (), to = op.getDest ();
    size_t dim = op.getDim (), last = shape.size () - 1;
    int64_t length = shape[dim];

    ValueRange units
        = op->getParentOfType<func::FuncOp> ().getArguments ().take_back (2);

    /* The bytes between neighbors in each dimension, which are words in the
       last one.  */
    SmallVector<int64_t> gaps (shape.size (), 8);

    for (size_t i = last; i-- > 0;)
        gaps[i] = i + 1 == last ? shape[last] / 8 : gaps[i + 1] * shape[i + 1];

    SmallVector<size_t> dims;
    SmallVector<Value> at;

    for (size_t i = 0; i < last; ++i)
    {
        if (i != dim)
            dims.push_back (i);
    }

    if (dim != last)
        dims.insert (dims.begin (), last);

    num_t byte (b, get_index (b, loc, 0));

    for (size_t i : dims)
    {
        num_t n = at.empty () ? repeat (b, loc, units[0], units[1])
                              : repeat (b, loc, shape[i]);

        byte = byte + n * gaps[i];
        at.push_back (n);
    }

    if (dim == last)
    {
        num_t word = repeat (b, loc, length / 64);

        at.push_back (word);
        memref::StoreOp::create (
            b, loc, load_word (b, loc, from, byte + word * 8), to, at);

        op.erase ();

        return;
    }

    /* The words come from squares of bits.  The last one may not be full.  */
    num_t column = num_t (b, at[0]) * 64;
    auto turn_square = [&] (num_t word, int64_t count)
    {
        Value rows = arith::ConstantOp::create (
            b, loc, b.getZeroAttr (VectorType::get (64, b.getI64Type ())));

        for (int64_t i = 0; i < count; ++i)
            rows = vector::InsertOp::create (
                b, loc,
                load_word (b, loc, from, byte + (word * 64 + i) * gaps[dim]),
                rows, i);

        rows = turn (b, loc, rows);

        SmallVector<Value> place (llvm::drop_begin (at));

        place.append ({ column, word });

        for (int64_t i = 0; i < 64; ++i)
        {
            Value bits = vector::ExtractOp::create (b, loc, rows, i);

            place[last - 1] = column + i;
            memref::StoreOp::create (b, loc, bits, to, place);
        }
    };

    if (length % 64)
        turn_square ({ b, get_index (b, loc, length / 64) }, length % 64);

    if (length >= 64)
        turn_square (repeat (b, loc, length / 64), 64);

    op.erase ();
}

/* Make MEMORY consist of bytes, and change all accesses.  This fails if one
   of them is not possible.  */
LogicalResult
convert (Value memory)
{
    Builder b (memory.getContext ());
    auto ty = cast<MemRefType> (memory.getType ());

    bit_memory_t mem
        = { ty.getElementType (), ty.getElementTypeBitWidth (),
            getAsIndexOpFoldResult (b.getContext (), ty.getShape ()) };

    /* With dynamic lengths, there are casts of the start of the memory.  */
    for (Operation *user : llvm::to_vector (memory.getUsers ()))
    {
        auto start = dyn_cast<memref::ReinterpretCastOp> (user);

        if (!start)
            continue;

        ty = start.getType ();
        mem.lengths = start.getMixedSizes ();

        for (Operation *x : llvm::to_vector (start->getUsers ()))
        {
            if (!isa<memref::CastOp> (x))
                continue;

            x->replaceAllUsesWith (ValueRange (memory));
            x->erase ();
        }

        start.getResult ().replaceAllUsesWith (memory);
        start.erase ();
    }

    int64_t bytes
        = ty.hasStaticShape ()
              ? llvm::divideCeilSigned (ty.getNumElements () * mem.bits, 8)
              : 1;

    memory.setType (MemRefType::get (bytes, b.getI8Type ()));

    for (Operation *user : llvm::to_vector (memory.getUsers ()))
    {
        LogicalResult done = success ();

        if (auto op = dyn_cast<memref::LoadOp> (user))
            load (op, mem);
        else if (auto op = dyn_cast<memref::StoreOp> (user))
            store (op, mem);
        else if (auto op = dyn_cast<memref::GenericAtomicRMWOp> (user))
            update (op, mem);
        else if (auto op = dyn_cast<WordsOp> (user))
            read_words (op, ty.getShape ());
        else if (auto op = dyn_cast<vector::TransferReadOp> (user))
            done = read (op, mem);
        else if (auto op = dyn_cast<vector::TransferWriteOp> (user))
            done = write (op, mem);
        else
            done = user->emitError ("cannot access elements smaller than a "
                                    "byte this way");

        if (failed (done))
            return failure ();
    }

    return success ();
}

}

/* Pack the elements of FUNC that are smaller than a byte.  This fails if there
   are accesses to them that cannot be changed.  */
LogicalResult
pack_bits (func::FuncOp func, const yo_target_t &)
{
    SmallVector<Value> all (func.getArguments ());

    llvm::append_range (all, collect<memref::AllocaOp> (func));
    unroll (func);

    for (Value v : all)
    {
        if (get_part_bits (v) < 8 && failed (convert (v)))
            return failure ();
    }

    func.setFunctionType (FunctionType::get (
        func.getContext (), func.getBody ().getArgumentTypes (), {}));

    return success ();
}

}
