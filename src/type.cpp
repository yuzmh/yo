/* Element types of the interface in MLIR and in memory.
   SPDX-License-Identifier: MIT  */

#include "llvm/Support/MathExtras.h"

#include "core.h"

using namespace mlir;

namespace yo {

/* The most bytes of a tensor, so that sums of sizes never overflow.  */
constexpr uint64_t mostbytes = uint64_t(1) << 46;

Type typeof(MLIRContext *c, yo_dtype t)
{
    unsigned bits = YO_BITSOF(t);

    if (!storebits(t))
        return {};

    switch (YO_KINDOF(t)) {
    case YO_KIND_UINT:
        return IntegerType::get(c, bits, IntegerType::Unsigned);
    case YO_KIND_INT:
        return IntegerType::get(c, bits, IntegerType::Signed);
    case YO_KIND_FLOAT:
        return bits == 16   ? Type(Float16Type::get(c))
               : bits == 32 ? Type(Float32Type::get(c))
               : bits == 64 ? Type(Float64Type::get(c))
               : bits == 80 ? Type(Float80Type::get(c))
                            : Type(Float128Type::get(c));
    case YO_KIND_BFLOAT:
        return BFloat16Type::get(c);
    case YO_KIND_E5M2:
        return Float8E5M2Type::get(c);
    case YO_KIND_E4M3:
        return Float8E4M3Type::get(c);
    case YO_KIND_E3M4:
        return Float8E3M4Type::get(c);
    case YO_KIND_E4M3FN:
        return Float8E4M3FNType::get(c);
    case YO_KIND_E5M2FNUZ:
        return Float8E5M2FNUZType::get(c);
    case YO_KIND_E4M3FNUZ:
        return Float8E4M3FNUZType::get(c);
    case YO_KIND_E4M3B11FNUZ:
        return Float8E4M3B11FNUZType::get(c);
    case YO_KIND_E8M0FNU:
        return Float8E8M0FNUType::get(c);
    case YO_KIND_E3M2FN:
        return Float6E3M2FNType::get(c);
    case YO_KIND_E2M3FN:
        return Float6E2M3FNType::get(c);
    case YO_KIND_E2M1FN:
        return Float4E2M1FNType::get(c);
    default:
        return IndexType::get(c);
    }
}

unsigned storebits(yo_dtype t)
{
    unsigned bits = YO_BITSOF(t);
    bool good = false;

    switch (YO_KINDOF(t)) {
    case YO_KIND_UINT:
    case YO_KIND_INT:
        good = bits >= 1 && bits <= 128;
        break;
    case YO_KIND_FLOAT:
        good = bits == 16 || bits == 32 || bits == 64 || bits == 80 ||
               bits == 128;
        break;
    case YO_KIND_BFLOAT:
        good = bits == 16;
        break;
    case YO_KIND_INDEX:
        good = bits == 64;
        break;
    case YO_KIND_E3M2FN:
    case YO_KIND_E2M3FN:
        good = bits == 6;
        break;
    case YO_KIND_E2M1FN:
        good = bits == 4;
        break;
    default:
        good = YO_KINDOF(t) >= YO_KIND_E5M2 && YO_KINDOF(t) < YO_KIND_E3M2FN &&
               bits == 8;
        break;
    }

    return good ? unsigned(llvm::PowerOf2Ceil(bits)) : 0;
}

size_t bytesof(yo_dtype t, ArrayRef<int64_t> shape)
{
    uint64_t bits = storebits(t);

    for (int64_t n : shape) {
        if (!bits || n <= 0 || uint64_t(n) > 8 * mostbytes / bits)
            return 0;
        bits *= uint64_t(n);
    }

    return size_t(llvm::divideCeil(bits, 8));
}

} // namespace yo
