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

} // namespace

std::vector<char> pack(const CompiledKernel &P) {
  ByteWriter W;

  W.number(P.ArenaSize);
  W.number(P.HasDynamic);
  W.list(P.Derived.data(), P.Derived.size());
  W.number(P.Ranges.size());
  for (const LiveRange &Range : P.Ranges) {
    W.number(Range.Size);
    W.number(Range.First);
    W.number(Range.Last);
    W.list(Range.Lengths.data(), Range.Lengths.size());
  }
  W.number(P.NumFlags);
  W.list(P.Slots.data(), P.Slots.size());

  W.number(P.Commands.size());
  for (const Command &C : P.Commands) {
    W.number(uint64_t(C.Kind));
    W.number(C.A);
    W.number(C.B);
    W.number(C.Size);
    W.append(&C.Extent, sizeof C.Extent);
    W.list(C.Slots.data(), C.Slots.size());
    W.list(C.Numbers.data(), C.Numbers.size());
    W.list(C.Lengths.data(), C.Lengths.size());
    W.list(C.WorkTerms.data(), C.WorkTerms.size());
    W.list(C.UnitTerms.data(), C.UnitTerms.size());
    W.number(uint64_t(C.MostUnits));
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
  ByteReader R{Bytes};

  P->ArenaSize = R.number();
  P->HasDynamic = R.number();
  R.list(P->Derived);
  for (uint64_t Left = R.number(); Left && R.Good; Left--) {
    LiveRange Range;
    Range.Size = R.number();
    Range.First = size_t(R.number());
    Range.Last = size_t(R.number());
    R.list(Range.Lengths);
    P->Ranges.push_back(std::move(Range));
  }
  P->NumFlags = uint32_t(R.number());
  R.list(P->Slots);

  for (uint64_t Left = R.number(); Left && R.Good; Left--) {
    Command C;
    C.Kind = CommandKind(R.number());
    C.A = uint32_t(R.number());
    C.B = uint32_t(R.number());
    C.Size = R.number();
    R.value(C.Extent);
    R.list(C.Slots);
    R.list(C.Numbers);
    R.list(C.Lengths);
    R.list(C.WorkTerms);
    R.list(C.UnitTerms);
    C.MostUnits = int64_t(R.number());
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
