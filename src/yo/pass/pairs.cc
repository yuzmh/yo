/* pairs.cc - Sums of products of small integers.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   Processors of the x86 family have an instruction that multiplies numbers
   of 16 bits, and adds the products of neighbors to one number of 32 bits.
   This pass takes two iterations of the innermost loop of a matrix product
   at once to use it, which halves the arithmetic:

     sum[i][j] += a[i][k] * b[k][j] + a[i][k + 1] * b[k + 1][j]  */

#include "llvm/TargetParser/Triple.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "pass/pass.h"
#include "pass/shapes.h"

using namespace mlir;

namespace yo
{

namespace
{

/* Return the instruction for vectors of TARGET, or an empty string.  */
StringRef
find_instruction (const yo_target_t &target)
{
    if (!llvm::Triple (target.triple).isX86 ())
        return "";

    switch (target.vectorbits)
    {
    case 128:
        return "llvm.x86.sse2.pmadd.wd";
    case 256:
        return "llvm.x86.avx2.pmadd.wd";
    case 512:
        return StringRef (target.features).contains ("+avx512bw")
                   ? "llvm.x86.avx512.pmaddw.d.512"
                   : "";
    default:
        return "";
    }
}

/* A factor of the products: what is read, and how it becomes larger.  */
struct factor
{
    vector::TransferReadOp read;
    bool is_signed = false;
};

/* Return where V comes from if it is read from memory, and has a value of
   16 bits with a sign.  */
std::optional<factor>
find_factor (Value v)
{
    factor f;
    bool extended = false;

    while (Operation *op = v.getDefiningOp ())
    {
        if (auto read = dyn_cast<vector::TransferReadOp> (op))
        {
            f.read = read;
            break;
        }

        if (isa<arith::ExtSIOp, arith::ExtUIOp> (op))
        {
            if (extended)
                return std::nullopt;

            extended = true;
            f.is_signed = isa<arith::ExtSIOp> (op);
        }
        else if (!isa<vector::BroadcastOp> (op))
        {
            return std::nullopt;
        }

        v = op->getOperand (0);
    }

    if (!extended || !f.read || f.read.getMask () || f.read.hasOutOfBoundsDim ()
        || !isa<MemRefType> (f.read.getBase ().getType ()))
        return std::nullopt;

    unsigned bits = f.read.getVectorType ().getElementTypeBitWidth ();

    return bits == 8 || (bits == 16 && f.is_signed) ? std::optional (f)
                                                    : std::nullopt;
}

/* A loop that adds the products of the rows of one factor, whose neighbors
   along the loop are neighbors in memory, and of one row of the other
   factor.  */
struct product_loop
{
    scf::ForOp loop;
    factor tall, wide;
    int64_t height, width;

    static std::optional<product_loop> find (scf::ForOp loop, int64_t lanes);
    void run_pairs (StringRef instruction, int64_t lanes);
};

/* Return whether READ has the rows of LOOP in its first dimension, and one
   number for all lanes, with its neighbor in the next iteration behind it.  */
bool
is_tall (vector::TransferReadOp read, scf::ForOp loop)
{
    AffineMap map = read.getPermutationMap ();
    OperandRange at = read.getIndices ();
    Value counter = loop.getInductionVar ();
    auto row = dyn_cast<AffineDimExpr> (map.getResult (0));

    return map.getNumResults () == 2 && row
           && row.getPosition () + 1 < map.getNumDims ()
           && isa<AffineConstantExpr> (map.getResult (1))
           && at.back () == counter
           && llvm::all_of (at.drop_back (), [&] (Value v)
                            { return loop.isDefinedOutsideOfLoop (v); });
}

std::optional<product_loop>
product_loop::find (scf::ForOp loop, int64_t lanes)
{
    auto trips = loop.getStaticTripCount ();

    if (loop.getNumRegionIterArgs () != 1
        || getConstantIntValue (loop.getStep ()) != 1
        || (trips && trips->ult (2)))
        return std::nullopt;

    auto ty = dyn_cast<VectorType> (loop.getResult (0).getType ());

    if (!ty || ty.getRank () != 2 || ty.isScalable ()
        || !ty.getElementType ().isInteger (32) || ty.getDimSize (1) % lanes)
        return std::nullopt;

    /* All else in the loop can run twice.  */
    for (Operation &op : loop.getBody ()->without_terminator ())
    {
        if (op.getNumRegions ()
            || (!isa<memref::PrefetchOp> (op) && !isMemoryEffectFree (&op)
                && !isa<vector::TransferReadOp> (op)))
            return std::nullopt;
    }

    Value sum = loop.getRegionIterArg (0);
    auto add = loop.getYieldedValues ()[0].getDefiningOp<arith::AddIOp> ();

    if (!add || !sum.hasOneUse ()
        || (add.getLhs () != sum && add.getRhs () != sum))
        return std::nullopt;

    Value rest = add.getLhs () == sum ? add.getRhs () : add.getLhs ();
    auto product = rest.getDefiningOp<arith::MulIOp> ();

    if (!product)
        return std::nullopt;

    auto x = find_factor (product.getLhs ()),
         y = find_factor (product.getRhs ());

    if (!x || !y)
        return std::nullopt;

    if (!is_tall (x->read, loop))
        std::swap (x, y);

    if (!is_tall (x->read, loop) || y->read.getVectorType ().getRank () != 1
        || !y->read.getPermutationMap ().isMinorIdentity ()
        || y->read.getVectorType ().getDimSize (0) != ty.getDimSize (1))
        return std::nullopt;

    return product_loop{ loop, *x, *y, ty.getDimSize (0), ty.getDimSize (1) };
}

/* Extend V to 16 bits.  */
Value
extend (OpBuilder &b, Location loc, Value v, bool is_signed)
{
    auto ty = cast<VectorType> (v.getType ());
    auto to = ty.clone (b.getI16Type ());

    if (ty == to)
        return v;

    if (is_signed)
        return arith::ExtSIOp::create (b, loc, to, v);

    return arith::ExtUIOp::create (b, loc, to, v);
}

/* Replace the loop by one with half of the iterations.  An odd one is left
   to the old loop.  */
void
product_loop::run_pairs (StringRef instruction, int64_t lanes)
{
    OpBuilder b (loop);
    Location loc = loop.getLoc ();
    int64_t parts = width / lanes;
    auto part_ty = VectorType::get (lanes, b.getI32Type ());

    /* Each register has a sum of its own.  */
    SmallVector<Value> sums;

    for (int64_t row = 0; row < height; ++row)
    {
        Value all
            = vector::ExtractOp::create (b, loc, loop.getInitArgs ()[0], row);

        for (int64_t part = 0; part < parts; ++part)
            sums.push_back (vector::ExtractStridedSliceOp::create (
                b, loc, all, part * lanes, lanes, 1));
    }

    Value first = loop.getLowerBound (), last = loop.getUpperBound ();
    Value two = get_index (b, loc, 2);
    Value trips = b.createOrFold<arith::SubIOp> (loc, last, first);
    Value rest = b.createOrFold<arith::RemUIOp> (loc, trips, two);
    Value middle = b.createOrFold<arith::SubIOp> (loc, last, rest);

    auto pairs
        = scf::ForOp::create (b, loc, loop.getLowerBound (), middle, two, sums);

    b.setInsertionPointToStart (pairs.getBody ());
    Value one = get_index (b, loc, 1);

    Value counters[]
        = { pairs.getInductionVar (),
            arith::AddIOp::create (b, loc, pairs.getInductionVar (), one) };

    Value rows[2];
    vector::TransferReadOp tails;

    for (int i : { 0, 1 })
    {
        IRMapping map;

        map.map (loop.getInductionVar (), counters[i]);
        map.map (loop.getRegionIterArg (0), loop.getInitArgs ()[0]);

        for (Operation &op : loop.getBody ()->without_terminator ())
            b.clone (op, map);

        rows[i] = map.lookup (wide.read.getResult ());

        if (!i)
            tails = map.lookup (tall.read.getResult ())
                        .getDefiningOp<vector::TransferReadOp> ();
    }

    /* Both numbers of a pair are read at once, and repeated together.  */
    Type small = tall.read.getVectorType ().getElementType ();
    unsigned bits = small.getIntOrFloatBitWidth ();
    AffineMap old = tails.getPermutationMap ();
    auto map = AffineMap::get (
        old.getNumDims (), 0,
        { old.getResult (0), b.getAffineDimExpr (old.getNumDims () - 1) },
        b.getContext ());

    Value numbers = vector::TransferReadOp::create (
        b, loc, VectorType::get ({ height, 2 }, small), tails.getBase (),
        tails.getIndices (), tails.getPadding (), map,
        ArrayRef<bool>{ true, true });

    /* The lanes of the two rows alternate.  */
    SmallVector<Value> mixed;

    for (int64_t part = 0; part < parts; ++part)
    {
        SmallVector<int64_t> order;

        for (int64_t lane = 0; lane < lanes; ++lane)
            order.append ({ part * lanes + lane, width + part * lanes + lane });

        Value lines
            = vector::ShuffleOp::create (b, loc, rows[0], rows[1], order);

        mixed.push_back (extend (b, loc, lines, wide.is_signed));
    }

    Type twice = b.getIntegerType (2 * bits);
    SmallVector<Value> next;

    for (int64_t row = 0; row < height; ++row)
    {
        Value pair = vector::ExtractOp::create (b, loc, numbers, row);

        pair = vector::BitCastOp::create (b, loc, VectorType::get (1, twice),
                                          pair);

        pair = vector::ExtractOp::create (b, loc, pair, 0);
        pair = vector::BroadcastOp::create (
            b, loc, VectorType::get (lanes, twice), pair);

        pair = vector::BitCastOp::create (
            b, loc, VectorType::get (2 * lanes, small), pair);

        pair = extend (b, loc, pair, tall.is_signed);

        for (int64_t part = 0; part < parts; ++part)
        {
            Value products = LLVM::CallIntrinsicOp::create (
                                 b, loc, part_ty, b.getStringAttr (instruction),
                                 ValueRange{ pair, mixed[size_t (part)] })
                                 .getResults ();

            Value sum = pairs.getRegionIterArg (unsigned (row * parts + part));

            next.push_back (arith::AddIOp::create (b, loc, sum, products));
        }
    }

    scf::YieldOp::create (b, loc, next);

    /* Join the registers.  */
    b.setInsertionPoint (loop);
    auto ty = cast<VectorType> (loop.getResult (0).getType ());
    Value out = ub::PoisonOp::create (b, loc, ty);

    for (int64_t row = 0; row < height; ++row)
    {
        Value all = ub::PoisonOp::create (
            b, loc, VectorType::get (width, b.getI32Type ()));

        for (int64_t part = 0; part < parts; ++part)
            all = vector::InsertStridedSliceOp::create (
                b, loc, pairs.getResult (unsigned (row * parts + part)), all,
                part * lanes, 1);

        out = vector::InsertOp::create (b, loc, all, out, row);
    }

    if (!isConstantIntValue (rest, 0))
    {
        loop.setLowerBound (middle);
        loop.getInitArgsMutable ().assign (out);

        return;
    }

    loop.getResult (0).replaceAllUsesWith (out);
    loop.erase ();
}

}

LogicalResult
pair_products (func::FuncOp func, const yo_target_t &target)
{
    StringRef instruction = find_instruction (target);

    if (instruction.empty ())
        return success ();

    int64_t lanes = target.vectorbits / 32;
    SmallVector<product_loop> all;

    func.walk (
        [&] (scf::ForOp loop)
        {
            if (auto found = product_loop::find (loop, lanes))
                all.push_back (*found);
        });

    for (product_loop &loop : all)
        loop.run_pairs (instruction, lanes);

    return success ();
}

}
