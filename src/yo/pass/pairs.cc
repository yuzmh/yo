/* pairs.cc - Sums of products of small integers.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   Processors of the x86 family have an instruction that multiplies numbers
   of 16 bits, and adds the products of neighbors to one number of 32 bits.
   This pass takes two iterations of a loop with a sum of products at once to
   use it, which halves the arithmetic:

     sum += a[k] * b[k] + a[k + 1] * b[k + 1]  */

#include "llvm/TargetParser/Triple.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "pass/num.h"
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
    default:
        return StringRef (target.features).contains ("+avx512bw")
                   ? "llvm.x86.avx512.pmaddw.d.512"
                   : "";
    }
}

/* The sum of BEFORE and of the product of FACTORS, or nothing.  */
struct product_sum
{
    Value before, factors[2];
};

typedef struct product_sum product_sum_t;

/* What becomes a row of a factor, before it was extended: a number for all
   lanes, or a vector.  */
struct factor_row
{
    Value v;
    bool issigned;
};

typedef struct factor_row factor_row_t;

/* Return the parts of V if it adds a product.  */
product_sum_t
find_sum (Value v)
{
    auto sum = v.getDefiningOp<arith::AddIOp> ();

    for (unsigned i = 0; sum && i < 2; ++i)
    {
        if (auto product = sum->getOperand (i).getDefiningOp<arith::MulIOp> ())
            return { sum->getOperand (1 - i),
                     { product.getLhs (), product.getRhs () } };
    }

    return {};
}

/* Return where the row number ROW of the factor V comes from.  */
factor_row_t
find_row (Value v, int64_t row)
{
    std::optional<bool> issigned;

    while (Operation *op = v.getDefiningOp ())
    {
        auto insert = dyn_cast<vector::InsertOp> (op);

        if (insert
            && (insert.hasDynamicPosition ()
                || insert.getDestVectorType ().getRank () != 2))
            break;

        if (insert && insert.getStaticPosition () == ArrayRef (row))
        {
            v = insert.getValueToStore ();
            continue;
        }

        if (isa<arith::ExtSIOp, arith::ExtUIOp> (op) && !issigned)
            issigned = isa<arith::ExtSIOp> (op);
        else if (!isa<vector::BroadcastOp> (op) && !insert)
            break;

        v = insert ? insert.getDest () : op->getOperand (0);
    }

    return { v, issigned.value_or (false) };
}

/* Return whether the products of ONE and TWO can be added in vectors of LANES
   numbers: all factors are values of 16 bits with a sign, and those of both
   have the same type.  */
bool
can_pair (const product_sum_t &one, const product_sum_t &two, int64_t lanes)
{
    if (!one.before || !two.before)
        return false;

    auto ty = dyn_cast<VectorType> (one.before.getType ());

    if (!ty || ty.getRank () > 2 || !ty.getElementType ().isInteger (32)
        || ty.getShape ().back () % lanes)
        return false;

    int64_t width = ty.getShape ().back ();

    for (int64_t i = 0; i < 2 * ty.getNumElements () / width; ++i)
    {
        factor_row_t x = find_row (one.factors[i % 2], i / 2);
        factor_row_t y = find_row (two.factors[i % 2], i / 2);
        auto numbers = dyn_cast<VectorType> (x.v.getType ());
        unsigned bits = getElementTypeOrSelf (x.v).getIntOrFloatBitWidth ();

        if (x.v.getType () != y.v.getType () || x.issigned != y.issigned
            || (numbers && numbers.getShape () != ArrayRef (width))
            || (bits != 8 && (bits != 16 || !x.issigned)))
            return false;
    }

    return true;
}

/* Return the numbers of X and Y in turn, each with 16 bits, for the LANES of a
   sum from number FIRST on.  */
Value
mix (OpBuilder &b, Location loc, factor_row_t x, factor_row_t y, int64_t first,
     int64_t lanes)
{
    Type small = getElementTypeOrSelf (x.v);
    unsigned bits = small.getIntOrFloatBitWidth ();
    Value out;

    if (auto ty = dyn_cast<VectorType> (x.v.getType ()))
    {
        SmallVector<int64_t> order;

        for (int64_t i = first; i < first + lanes; ++i)
            order.append ({ i, ty.getNumElements () + i });

        out = vector::ShuffleOp::create (b, loc, x.v, y.v, order);
    }
    else
    {
        /* LLVM reads neighbors in memory at once.  */
        Type both = b.getIntegerType (2 * bits);
        num_t low = convert<arith::ExtUIOp> (num_t (b, x.v), both);
        num_t high = convert<arith::ExtUIOp> (num_t (b, y.v), both);

        out = vector::BroadcastOp::create (
            b, loc, VectorType::get (lanes, both), low | (high << bits));

        out = vector::BitCastOp::create (
            b, loc, VectorType::get (2 * lanes, small), out);
    }

    if (bits == 16)
        return out;

    return x.issigned
               ? convert<arith::ExtSIOp> (num_t (b, out), b.getI16Type ())
               : convert<arith::ExtUIOp> (num_t (b, out), b.getI16Type ());
}

/* Return the sum ONE with the products of ONE and TWO.  INSTRUCTION adds them,
   and has so many LANES.  */
Value
add_pairs (OpBuilder &b, Location loc, const product_sum_t &one,
           const product_sum_t &two, StringRef instruction, int64_t lanes)
{
    auto ty = cast<VectorType> (one.before.getType ());
    auto part_ty = VectorType::get (lanes, ty.getElementType ());
    int64_t width = ty.getShape ().back ();
    Value sums = ub::PoisonOp::create (b, loc, ty);

    for (int64_t row = 0; row < ty.getNumElements () / width; ++row)
    {
        SmallVector<Value> pairs[2];

        for (int64_t i = 0; i < 2 * width; i += lanes)
        {
            int k = i >= width;

            pairs[k].push_back (mix (b, loc, find_row (one.factors[k], row),
                                     find_row (two.factors[k], row), i % width,
                                     lanes));
        }

        for (auto [i, x, y] : llvm::enumerate (pairs[0], pairs[1]))
        {
            Value sum = LLVM::CallIntrinsicOp::create (
                            b, loc, part_ty, b.getStringAttr (instruction),
                            ValueRange{ x, y })
                            .getResults ();

            SmallVector<int64_t> place (size_t (ty.getRank () - 1), row);

            place.push_back (int64_t (i) * lanes);
            sums = vector::InsertStridedSliceOp::create (b, loc, sum, sums,
                                                         place, 1);
        }
    }

    return arith::AddIOp::create (b, loc, one.before, sums);
}

}

/* Add products of small integers in pairs in the loops of FUNC, if TARGET has
   an instruction for it.  This never fails.  */
LogicalResult
pair_products (func::FuncOp func, const yo_target_t &target)
{
    StringRef instruction = find_instruction (target);
    int64_t lanes = target.vectorbits / 32;

    if (instruction.empty ())
        return success ();

    for (auto loop : collect<scf::ForOp> (func))
    {
        auto trips = loop.getStaticTripCount ();
        bool issum = loop.getNumResults () && !(trips && trips->ult (2));

        for (Value v : loop.getYieldedValues ())
            issum &= can_pair (find_sum (v), find_sum (v), lanes);

        if (issum)
            (void)loopUnrollByFactor (loop, 2);
    }

    auto sums = collect<arith::AddIOp> (func);

    /* The last products of a sum come first.  */
    for (auto sum : llvm::reverse (sums))
    {
        product_sum_t two = find_sum (sum), one = {};

        if (two.before)
            one = find_sum (two.before);

        if (sum->use_empty () || !can_pair (one, two, lanes))
            continue;

        OpBuilder b (sum);

        sum.replaceAllUsesWith (
            add_pairs (b, sum.getLoc (), one, two, instruction, lanes));

        sum.erase ();
    }

    return success ();
}

}
