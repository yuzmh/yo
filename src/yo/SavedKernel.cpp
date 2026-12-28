//===- SavedKernel.cpp - Kernels as bytes ---------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// A saved kernel has a header, the name of the target, the types and shapes of
// the arguments, and the compiled code. All numbers have 64 bits.
//
//===----------------------------------------------------------------------===//

#include "yo/Impl.h"
#include "yo/Pipeline.h"
#include "yo/Stamp.h"
#include "yo/Support/Error.h"
#include "yo/Support/Size.h"
#include "llvm/Support/xxhash.h"
#include <cstring>

using namespace mlir;
using namespace yo;
using namespace yo::detail;

/// What saved kernels start with. The stamp stands for the version of Yo.
static constexpr llvm::StringLiteral Magic = "yo kernel " YO_STAMP;

namespace {

/// Takes numbers and bytes off the front of a list, until one is missing.
struct ByteReader {
  ArrayRef<char> Bytes;
  bool Good = true;

  ArrayRef<char> take(uint64_t Size) {
    if (Size > Bytes.size())
      Good = false;
    if (!Good)
      return {};
    ArrayRef<char> Part = Bytes.take_front(size_t(Size));
    Bytes = Bytes.drop_front(size_t(Size));
    return Part;
  }

  uint64_t number() {
    uint64_t N = 0;
    if (ArrayRef<char> Part = take(sizeof(N)); Good)
      memcpy(&N, Part.data(), sizeof(N));
    return N;
  }

  StringRef text() {
    ArrayRef<char> Part = take(number());
    return StringRef(Part.data(), Part.size());
  }
};

} // namespace

static void addNumber(std::vector<char> &To, uint64_t N) {
  auto *Bytes = reinterpret_cast<const char *>(&N);
  To.insert(To.end(), Bytes, Bytes + sizeof(N));
}

static void addText(std::vector<char> &To, StringRef Text) {
  addNumber(To, Text.size());
  To.insert(To.end(), Text.begin(), Text.end());
}

static uint64_t checksum(ArrayRef<char> Bytes) {
  return llvm::xxh3_64bits(StringRef(Bytes.data(), Bytes.size()));
}

std::vector<char> Kernel::save() {
  if (!compile())
    return {};

  std::vector<char> Rest;
  addText(Rest, getTargetName(Impl->Ctx.Dev->Target));
  addNumber(Rest, Impl->NumSizes);
  addNumber(Rest, Impl->ArgTys.size());
  for (auto [Ty, Shape] : llvm::zip(Impl->ArgTys, Impl->ArgShapes)) {
    addNumber(Rest, Ty.getRaw());
    addNumber(Rest, Shape.size());
    for (int64_t Dim : Shape)
      addNumber(Rest, uint64_t(Dim));
  }
  addNumber(Rest, Impl->Limits.size());
  for (auto [Last, Size] : Impl->Limits) {
    addNumber(Rest, uint64_t(Last));
    addNumber(Rest, uint64_t(Size));
  }
  std::vector<char> Code = pack(*Impl->Program);
  Rest.insert(Rest.end(), Code.begin(), Code.end());

  std::vector<char> All;
  addText(All, Magic);
  addNumber(All, checksum(Rest));
  All.insert(All.end(), Rest.begin(), Rest.end());
  return All;
}

Kernel Context::loadKernel(ListRef<char> Bytes) {
  ByteReader R{{Bytes.data(), Bytes.size()}};
  if (R.text() != Magic) {
    (void)reportError("this is not a kernel that this version of Yo saved");
    return {};
  }
  if (R.number() != checksum(R.Bytes) || !R.Good) {
    (void)reportError("the saved kernel is damaged");
    return {};
  }
  if (R.text() != getTargetName(Impl->Dev->Target)) {
    (void)reportError("the kernel was saved for another kind of device");
    return {};
  }

  Kernel K = createKernel();
  K.getImpl()->NumSizes =
      unsigned(std::min<uint64_t>(R.number(), MaxUnknownSizes));
  for (uint64_t Left = R.number(); Left && R.Good; --Left) {
    auto Ty = ElementType::getFromRaw(uint32_t(R.number()));
    SmallVector<int64_t, MaxRank> Shape;
    for (uint64_t Dims = R.number(); Dims && R.Good; --Dims)
      Shape.push_back(int64_t(R.number()));
    if (!K.addArgument(Ty, Shape))
      return {};
  }
  for (uint64_t Left = R.number(); Left && R.Good; --Left) {
    int64_t Last = int64_t(R.number());
    K.getImpl()->Limits.push_back({Last, int64_t(R.number())});
  }
  auto Program = R.Good ? unpack(R.Bytes) : nullptr;
  if (!Program) {
    (void)reportError("the saved kernel is damaged");
    return {};
  }

  // The body is not known, so nothing can be added.
  FunctionImpl &F = *K.getImpl();
  if (failed(F.close()) || failed(install(*Impl, *Program)))
    return {};
  F.Program = Program.get();
  Impl->Programs.push_back(std::move(Program));
  return K;
}
