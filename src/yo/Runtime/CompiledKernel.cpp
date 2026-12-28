//===- CompiledKernel.cpp - Kernels as bytes ------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yo/Runtime/CompiledKernel.h"
#include <cstring>
#include <type_traits>

namespace yo {

namespace {

/// Appends numbers and lists to bytes.
struct BlobWriter {
  std::vector<char> Bytes;

  void writeBytes(const void *From, size_t Size) {
    auto *P = static_cast<const char *>(From);
    Bytes.insert(Bytes.end(), P, P + Size);
  }

  void number(uint64_t V) { writeBytes(&V, sizeof V); }

  template <typename T> void list(const T *From, size_t Count) {
    static_assert(std::is_trivially_copyable_v<T>);
    number(Count);
    writeBytes(From, Count * sizeof(T));
  }
};

/// Takes them again. After the first problem, all results are empty.
struct BlobReader {
  llvm::ArrayRef<char> Bytes;
  bool Good = true;

  void readBytes(void *To, size_t Size) {
    if (!Good || Size > Bytes.size()) {
      Good = false;
      return;
    }
    if (Size)
      memcpy(To, Bytes.data(), Size);
    Bytes = Bytes.drop_front(Size);
  }

  uint64_t number() {
    uint64_t V = 0;
    readBytes(&V, sizeof V);
    return Good ? V : 0;
  }

  template <typename List> void list(List &To) {
    using T = typename List::value_type;
    uint64_t Count = number();

    if (Count > Bytes.size() / sizeof(T)) {
      Good = false;
      return;
    }
    To.resize(Count);
    readBytes(To.data(), Count * sizeof(T));
  }
};

/// Return whether all numbers of \p P point to something that exists.
bool isValid(const CompiledKernel &P, size_t Depth = 0) {
  size_t Slots = P.Slots.size();

  // The loops around a command that skips others have to be those around the
  // one after them.
  std::vector<size_t> Depths;
  for (const Command &C : P.Commands) {
    Depths.push_back(Depth);
    Depth += C.Kind == CommandKind::Loop;
    Depth -= C.Kind == CommandKind::End && Depth;
  }
  Depths.push_back(Depth);
  Depth = 0;

  for (const auto &[I, C] : llvm::enumerate(P.Commands)) {
    bool UsesPair = C.Kind == CommandKind::Copy || C.Kind == CommandKind::Swap;

    if (C.Kind > CommandKind::Else ||
        (UsesPair && (C.A >= Slots || C.B >= Slots)))
      return false;
    if (C.Kind == CommandKind::Step && C.A >= P.Names.size())
      return false;
    if (C.Kind == CommandKind::Loop)
      Depth++;
    if (C.Kind == CommandKind::End && !Depth--)
      return false;

    bool HasFlag =
        C.Kind == CommandKind::If ||
        ((C.Kind == CommandKind::Loop || C.Kind == CommandKind::End) &&
         C.A != NoFlag);
    if (HasFlag && C.A >= P.NumFlags)
      return false;
    if (C.Kind == CommandKind::Test && (C.A >= Slots || C.B >= P.NumFlags))
      return false;
    if (C.Kind == CommandKind::If || C.Kind == CommandKind::Else) {
      if (C.Size >= P.Commands.size() - I)
        return false;
      auto Skipped = llvm::ArrayRef(Depths).slice(I + 1, C.Size + 1);
      if (Skipped.back() != Depth ||
          llvm::any_of(Skipped, [&](size_t D) { return D < Depth; }))
        return false;
    }

    for (uint32_t S : C.Slots) {
      if (S >= Slots)
        return false;
    }
    for (uint32_t L : C.Loops) {
      if (L >= Depth)
        return false;
    }
  }

  return Depth == 0;
}

} // namespace

std::vector<char> pack(const CompiledKernel &P) {
  BlobWriter W;

  W.number(P.ArenaSize);
  W.number(P.NumFlags);
  W.list(P.Slots.data(), P.Slots.size());

  W.number(P.Commands.size());
  for (const Command &C : P.Commands) {
    W.number(uint64_t(C.Kind));
    W.number(C.A);
    W.number(C.B);
    W.number(C.Size);
    W.writeBytes(&C.Extent, sizeof C.Extent);
    W.list(C.Slots.data(), C.Slots.size());
    W.list(C.Loops.data(), C.Loops.size());
    W.list(C.Pieces.data(), C.Pieces.size());
  }

  W.number(P.Names.size());
  for (const std::string &Name : P.Names)
    W.list(Name.data(), Name.size());
  for (const std::vector<char> &Object : P.Objects)
    W.list(Object.data(), Object.size());

  W.list(P.Constants.data(), P.Constants.size());

  return std::move(W.Bytes);
}

std::unique_ptr<CompiledKernel> unpack(llvm::ArrayRef<char> Bytes) {
  auto P = std::make_unique<CompiledKernel>();
  BlobReader R{Bytes};

  P->ArenaSize = R.number();
  P->NumFlags = uint32_t(R.number());
  R.list(P->Slots);

  for (uint64_t Left = R.number(); Left && R.Good; Left--) {
    Command C;
    C.Kind = CommandKind(R.number());
    C.A = uint32_t(R.number());
    C.B = uint32_t(R.number());
    C.Size = R.number();
    R.readBytes(&C.Extent, sizeof C.Extent);
    R.list(C.Slots);
    R.list(C.Loops);
    R.list(C.Pieces);
    P->Commands.push_back(std::move(C));
  }

  for (uint64_t Left = R.number(); Left && R.Good; Left--)
    R.list(P->Names.emplace_back());
  for (size_t I = 0; I < P->Names.size() && R.Good; ++I)
    R.list(P->Objects.emplace_back());

  R.list(P->Constants);

  return R.Good && R.Bytes.empty() && isValid(*P) ? std::move(P) : nullptr;
}

} // namespace yo
