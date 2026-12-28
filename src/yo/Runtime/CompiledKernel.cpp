//===- CompiledKernel.cpp - Kernels as bytes ------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yo/Runtime/CompiledKernel.h"
#include "yo/Support/Bytes.h"
#include "yo/Support/Size.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>

namespace yo {

namespace {

/// Return whether all numbers of \p P point to something that exists.
bool isValid(const CompiledKernel &P, size_t Depth = 0) {
  size_t Slots = P.Slots.size();
  if (P.Objects.size() != P.Names.size())
    return false;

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
    for (const StepNumber &N : C.Numbers) {
      if (N.Origin > StepNumber::Units ||
          (N.Origin == StepNumber::Iteration && uint64_t(N.Value) >= Depth))
        return false;
    }
  }

  // A file may be damaged in any place, and the terms must not lead outside.
  for (const Command &C : P.Commands) {
    llvm::ArrayRef<int64_t> Terms = C.WorkTerms;
    while (!Terms.empty()) {
      if (Terms.size() < 2 || Terms[1] < 0 ||
          uint64_t(Terms[1]) > Terms.size() - 2)
        return false;
      Terms = Terms.drop_front(2 + size_t(Terms[1]));
    }
    if (C.UnitTerms.size() % 2 || C.MostUnits < 1)
      return false;
    for (size_t I = 1; I < C.UnitTerms.size(); I += 2) {
      if (C.UnitTerms[I] <= 0)
        return false;
    }
  }
  for (const DerivedSize &Size : P.Derived) {
    if (Size.Divisor <= 0)
      return false;
  }
  if (P.HasDynamic) {
    for (const MemorySlot &Slot : P.Slots) {
      if (Slot.Origin == SlotOrigin::Arena && Slot.Value >= P.Ranges.size())
        return false;
    }
  }

  return Depth == 0;
}

/// Let \p A write or read all of \p P that does not depend on the process.
template <typename Archive, typename Kernel>
void transfer(Archive &A, Kernel &P) {
  A.value(P.ArenaSize);
  A.value(P.HasDynamic);
  A.value(P.NumFlags);
  A.list(P.Derived);
  A.each(P.Ranges, [&](auto &Range) {
    A.value(Range.Size);
    A.value(Range.First);
    A.value(Range.Last);
    A.list(Range.Lengths);
  });
  A.list(P.Slots);
  A.each(P.Commands, [&](auto &C) {
    A.value(C.Kind);
    A.value(C.A);
    A.value(C.B);
    A.value(C.Size);
    A.value(C.Extent);
    A.list(C.Slots);
    A.list(C.Numbers);
    A.list(C.Lengths);
    A.list(C.WorkTerms);
    A.list(C.UnitTerms);
    A.value(C.MostUnits);
    A.list(C.Pieces);
  });
  A.each(P.Names, [&](auto &Name) { A.list(Name); });
  A.each(P.Objects, [&](auto &Object) { A.list(Object); });
  A.list(P.Constants);
}

} // namespace

std::vector<char> pack(const CompiledKernel &P) {
  ByteWriter W;
  transfer(W, P);
  return std::move(W.Bytes);
}

std::unique_ptr<CompiledKernel> unpack(llvm::ArrayRef<char> Bytes) {
  auto P = std::make_unique<CompiledKernel>();
  ByteReader R{Bytes};
  transfer(R, *P);
  if (!R.Good || !R.Bytes.empty() || !isValid(*P))
    return nullptr;
  return P;
}

/// Give each range an offset. Large ranges come first, and each takes the
/// smallest gap that is free as long as it lives.
uint64_t placeRanges(std::vector<LiveRange> &Ranges) {
  std::vector<LiveRange *> Order;
  for (LiveRange &Range : Ranges) {
    if (Range.Size && Range.First != SIZE_MAX)
      Order.push_back(&Range);
  }
  llvm::stable_sort(
      Order, [](LiveRange *A, LiveRange *B) { return A->Size > B->Size; });

  uint64_t All = 0;
  std::vector<LiveRange *> Placed;
  for (LiveRange *Range : Order) {
    uint64_t Best = 0, BestGap = UINT64_MAX, End = 0;

    for (LiveRange *Other : Placed) {
      if (Other->Last < Range->First || Other->First > Range->Last)
        continue;
      uint64_t Gap = Other->Offset > End ? Other->Offset - End : 0;
      if (Gap >= Range->Size && Gap < BestGap) {
        Best = End;
        BestGap = Gap;
      }
      End = std::max(End, Other->Offset + Other->Size);
    }

    Range->Offset = BestGap == UINT64_MAX ? End : Best;
    All = std::max(All, Range->Offset + Range->Size);

    auto After = llvm::partition_point(
        Placed, [&](LiveRange *X) { return X->Offset < Range->Offset; });
    Placed.insert(After, Range);
  }
  return All;
}

LaunchPlan resolve(const CompiledKernel &P, llvm::SmallVector<int64_t> Known,
                   bool IsGPU) {
  LaunchPlan Plan = P;
  for (const DerivedSize &Size : P.Derived) {
    int64_t N = getActualSize(Size.Length, Known);
    Known.push_back(N / Size.Divisor * Size.Factor + N * Size.Keep);
  }

  auto GetBytes = [&](uint64_t Bits, llvm::ArrayRef<int64_t> Lengths) {
    for (int64_t N : Lengths)
      Bits *= uint64_t(getActualSize(N, Known));
    return llvm::divideCeil(Bits, 8);
  };

  std::vector<LiveRange> Ranges = P.Ranges;
  for (LiveRange &Range : Ranges) {
    if (!Range.Lengths.empty())
      Range.Size = llvm::alignTo(GetBytes(Range.Size, Range.Lengths), 64);
  }
  Plan.ArenaSize = placeRanges(Ranges);
  for (MemorySlot &Slot : Plan.Slots) {
    if (Slot.Origin == SlotOrigin::Arena)
      Slot.Value = Ranges[size_t(Slot.Value)].Offset;
  }

  for (Command &C : Plan.Commands) {
    if (!C.Lengths.empty())
      C.Size = GetBytes(C.Size, C.Lengths);

    llvm::ArrayRef<int64_t> Terms = C.WorkTerms;
    while (!Terms.empty()) {
      double Work = double(Terms[0]) / 32;
      for (int64_t N : Terms.slice(2, size_t(Terms[1])))
        Work *= double(getActualSize(N, Known));
      C.Extent.Work += int64_t(std::min(Work, 1e15)) + 1;
      Terms = Terms.drop_front(2 + size_t(Terms[1]));
    }
    for (size_t I = 0; I < C.UnitTerms.size(); I += 2)
      C.Extent.Units *= int64_t(
          llvm::divideCeil(uint64_t(getActualSize(C.UnitTerms[I], Known)),
                           uint64_t(C.UnitTerms[I + 1])));

    // The compiler made the smallest units that are possible. As many as with
    // known lengths are enough.
    int64_t Together = 1;
    if (!C.UnitTerms.empty() && !IsGPU) {
      int64_t Want = std::clamp<int64_t>(C.Extent.Work / 500, 1, C.MostUnits);
      Together =
          std::max<int64_t>(int64_t(llvm::divideCeil(C.Extent.Units, Want)), 1);
      C.Extent.Units = int64_t(llvm::divideCeil(C.Extent.Units, Together));
    }
    for (StepNumber &N : C.Numbers) {
      if (N.Origin == StepNumber::Length)
        N.Value = getActualSize(N.Value, Known);
      else if (N.Origin == StepNumber::Units)
        N.Value = IsGPU ? C.Extent.Units : Together;
    }
  }
  return Plan;
}

} // namespace yo
