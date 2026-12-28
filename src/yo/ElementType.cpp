//===- ElementType.cpp - Element types in MLIR ----------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yo/ElementType.h"
#include "yo/Impl.h"
#include "yo/Support/Size.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using namespace yo;

/// The most bytes of a tensor, so that sums of sizes never overflow.
static constexpr uint64_t MaxBytes = uint64_t(1) << 46;

Type yo::convertType(MLIRContext *Ctx, ElementType Ty) {
  if (!getStorageBits(Ty))
    return {};

  unsigned Width = Ty.getWidth();
  switch (Ty.getKind()) {
  case ElementType::Invalid:
    return {};
  case ElementType::Unsigned:
    return IntegerType::get(Ctx, Width, IntegerType::Unsigned);
  case ElementType::Signed:
    return IntegerType::get(Ctx, Width, IntegerType::Signed);
  case ElementType::IEEE:
    switch (Width) {
    case 16:
      return Float16Type::get(Ctx);
    case 32:
      return Float32Type::get(Ctx);
    case 64:
      return Float64Type::get(Ctx);
    case 80:
      return Float80Type::get(Ctx);
    default:
      return Float128Type::get(Ctx);
    }
  case ElementType::Brain:
    return BFloat16Type::get(Ctx);
  case ElementType::Position:
    return IndexType::get(Ctx);
  case ElementType::E5M2:
    return Float8E5M2Type::get(Ctx);
  case ElementType::E4M3:
    return Float8E4M3Type::get(Ctx);
  case ElementType::E3M4:
    return Float8E3M4Type::get(Ctx);
  case ElementType::E4M3FN:
    return Float8E4M3FNType::get(Ctx);
  case ElementType::E5M2FNUZ:
    return Float8E5M2FNUZType::get(Ctx);
  case ElementType::E4M3FNUZ:
    return Float8E4M3FNUZType::get(Ctx);
  case ElementType::E4M3B11FNUZ:
    return Float8E4M3B11FNUZType::get(Ctx);
  case ElementType::E8M0FNU:
    return Float8E8M0FNUType::get(Ctx);
  case ElementType::E3M2FN:
    return Float6E3M2FNType::get(Ctx);
  case ElementType::E2M3FN:
    return Float6E2M3FNType::get(Ctx);
  case ElementType::E2M1FN:
    return Float4E2M1FNType::get(Ctx);
  }
  return {};
}

static bool isValid(ElementType Ty) {
  unsigned Width = Ty.getWidth();
  switch (Ty.getKind()) {
  case ElementType::Unsigned:
  case ElementType::Signed:
    return Width >= 1 && Width <= 128;
  case ElementType::IEEE:
    return Width == 16 || Width == 32 || Width == 64 || Width == 80 ||
           Width == 128;
  case ElementType::Brain:
    return Width == 16;
  case ElementType::Position:
    return Width == 64;
  case ElementType::E3M2FN:
  case ElementType::E2M3FN:
    return Width == 6;
  case ElementType::E2M1FN:
    return Width == 4;
  default:
    return Ty.getKind() >= ElementType::E5M2 &&
           Ty.getKind() <= ElementType::E8M0FNU && Width == 8;
  }
}

unsigned yo::getStorageBits(ElementType Ty) {
  return isValid(Ty) ? unsigned(llvm::PowerOf2Ceil(Ty.getWidth())) : 0;
}

std::string ElementType::getText() const {
  if (!isValid(*this))
    return "invalid";
  // The names are those of MLIR.
  MLIRContext Ctx(MLIRContext::Threading::DISABLED);
  std::string Text;
  llvm::raw_string_ostream(Text) << convertType(&Ctx, *this);
  return Text;
}

int64_t yo::getNumElements(ArrayRef<int64_t> Shape) {
  if (hasDynamicSize(Shape))
    return -1;
  int64_t Count = 1;
  for (int64_t N : Shape)
    Count *= N;
  return Count;
}

size_t yo::getNumBytes(ElementType Ty, ArrayRef<int64_t> Shape) {
  uint64_t Bits = getStorageBits(Ty);
  for (int64_t N : Shape) {
    if (isDynamicSize(N))
      continue;
    if (!Bits || N <= 0 || uint64_t(N) > 8 * MaxBytes / Bits)
      return 0;
    Bits *= uint64_t(N);
  }
  return size_t(llvm::divideCeil(Bits, 8));
}
