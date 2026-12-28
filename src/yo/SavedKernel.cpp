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
#include "yo/Support/Bytes.h"
#include "yo/Support/Error.h"
#include "yo/Support/Size.h"
#include "llvm/Support/xxhash.h"

using namespace mlir;
using namespace yo;
using namespace yo::detail;

/// What saved kernels start with. The stamp stands for the version of Yo.
static constexpr llvm::StringLiteral Magic = "yo kernel " YO_STAMP;

static uint64_t checksum(ArrayRef<char> Bytes) {
  return llvm::xxh3_64bits(StringRef(Bytes.data(), Bytes.size()));
}

std::vector<char> Kernel::save() {
  if (!compile())
    return {};

  ByteWriter Rest;
  Rest.text(get_target_name(Impl->Ctx.Dev->Target));
  Rest.number(Impl->NumSizes);
  Rest.number(Impl->ArgTys.size());
  for (auto [Ty, Shape] : llvm::zip(Impl->ArgTys, Impl->ArgShapes)) {
    Rest.number(Ty.getRaw());
    Rest.number(Shape.size());
    for (int64_t Dim : Shape)
      Rest.number(uint64_t(Dim));
  }
  Rest.number(Impl->Limits.size());
  for (auto [Last, Size] : Impl->Limits) {
    Rest.number(uint64_t(Last));
    Rest.number(uint64_t(Size));
  }
  std::vector<char> Code = pack(*Impl->Program);
  Rest.append(Code.data(), Code.size());

  ByteWriter All;
  All.text(Magic);
  All.number(checksum(Rest.Bytes));
  All.append(Rest.Bytes.data(), Rest.Bytes.size());
  return All.Bytes;
}

Kernel Context::loadKernel(ListRef<char> Bytes) {
  ByteReader R{{Bytes.data(), Bytes.size()}};
  if (R.text() != Magic)
    return reportError("this is not a kernel that this version of Yo saved");
  if (R.number() != checksum(R.Bytes) || !R.Good)
    return reportError("the saved kernel is damaged");
  if (R.text() != get_target_name(Impl->Dev->Target))
    return reportError("the kernel was saved for another kind of device");

  Kernel K = createKernel();
  K.getImpl()->NumSizes =
      unsigned(std::min<uint64_t>(R.number(), MaxDynamicSizes));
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
  if (!Program)
    return reportError("the saved kernel is damaged");

  // The body is not known, so nothing can be added.
  FunctionImpl &F = *K.getImpl();
  if (failed(F.close()) || failed(install(*Impl, *Program)))
    return {};
  F.Program = Program.get();
  Impl->Programs.push_back(std::move(Program));
  return K;
}
