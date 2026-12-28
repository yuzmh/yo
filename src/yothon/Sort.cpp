//===- Sort.cpp - Sorting and scans on a processor ------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The numbers are sorted by their digits, from the lowest one to the highest.
// This takes the same time for all numbers, and keeps equal ones in order.
//
// A scan goes over the memory once, whatever its axis is.
//
//===----------------------------------------------------------------------===//

#include "Array.h"
#include <barrier>
#include <thread>

using namespace yothon;

namespace {

/// How the bits of a number become an integer without a sign that has the same
/// order. NaN comes last.
struct Order {
  bool IsFloat, IsSigned;

  template <typename T> T encode(T X) const {
    constexpr T Sign = T(T(1) << (8 * sizeof(T) - 1));
    if (IsFloat)
      return X & Sign ? T(~X) : T(X | Sign);
    return IsSigned ? T(X ^ Sign) : X;
  }
  template <typename T> T decode(T X) const {
    constexpr T Sign = T(T(1) << (8 * sizeof(T) - 1));
    if (IsFloat)
      return X & Sign ? T(X ^ Sign) : T(~X);
    return IsSigned ? T(X ^ Sign) : X;
  }
};

template <typename T> struct Item {
  T Id;
  int32_t Position;
};

} // namespace

template <typename T> static T getId(T X) { return X; }
template <typename T> static T getId(Item<T> X) { return X.Id; }

/// Call \p Fn on \p Count threads with the number of each.
template <typename Fn> static void runThreads(size_t Count, Fn Run) {
  std::vector<std::jthread> Others;
  for (size_t I = 1; I < Count; ++I)
    Others.emplace_back(Run, I);
  Run(0);
}

/// Sort \p Data by the digits of its keys, with the memory \p Other. Return
/// where the result is. Each thread moves its own part of the elements, and
/// there is a place for each digit of each thread.
template <typename T, typename E>
static E *sortDigits(E *Data, E *Other, size_t Count, size_t Threads) {
  constexpr unsigned Bits = 8, Size = 1 << Bits;
  std::vector<std::array<size_t, Size>> Starts(Threads);
  unsigned Shift = 0;
  bool Skips = false;

  auto GetDigit = [&](E X) { return size_t(getId(X) >> Shift) % Size; };
  auto SetStarts = [&]() noexcept {
    size_t Next = 0;
    Skips = false;
    for (unsigned Digit = 0; Digit < Size; ++Digit) {
      size_t First = Next;
      for (auto &Start : Starts)
        Next += std::exchange(Start[Digit], Next);
      // All numbers may have the same digit.
      Skips |= Next - First == Count;
    }
  };
  auto Turn = [&]() noexcept {
    if (!Skips)
      std::swap(Data, Other);
    Shift += Bits;
  };
  std::barrier Counted(ptrdiff_t(Threads), SetStarts);
  std::barrier Moved(ptrdiff_t(Threads), Turn);

  runThreads(Threads, [&](size_t Thread) {
    const size_t Begin = Count * Thread / Threads;
    const size_t End = Count * (Thread + 1) / Threads;
    auto &Start = Starts[Thread];
    while (Shift < 8 * sizeof(T)) {
      Start.fill(0);
      for (size_t I = Begin; I < End; ++I)
        ++Start[GetDigit(Data[I])];
      Counted.arrive_and_wait();
      if (!Skips)
        for (size_t I = Begin; I < End; ++I)
          Other[Start[GetDigit(Data[I])]++] = Data[I];
      Moved.arrive_and_wait();
    }
  });
  return Data;
}

/// Sort a row of elements with the memory \p Other. Return where they are.
template <typename T, typename E>
static E *sortRow(E *Data, E *Other, size_t Count, size_t Threads) {
  // Few elements are faster with comparisons.
  if (Count >= 64 * sizeof(T))
    return sortDigits<T>(Data, Other, Count, Threads);
  std::stable_sort(Data, Data + Count,
                   [](E A, E B) { return getId(A) < getId(B); });
  return Data;
}

/// Sort each row of \p From to \p To, or write the positions that do.
template <typename T>
static void sortRows(const void *From, void *To, size_t Rows, size_t Count,
                     Order O, bool WantPositions, size_t Threads) {
  // A thread has to be worth its start.
  Threads = std::clamp<size_t>(Rows * Count / 32768, 1, Threads);
  const size_t Parts = std::min(Rows, Threads);
  const size_t Each = Rows == 1 ? Threads : 1;

  auto Sort = [&]<typename E>(auto Encode, auto Decode, auto *Out, E *) {
    runThreads(Parts, [&](size_t Part) {
      auto Memory = std::make_unique_for_overwrite<E[]>(2 * Count);
      for (size_t Row = Rows * Part / Parts; Row < Rows * (Part + 1) / Parts;
           ++Row) {
        const T *In = static_cast<const T *>(From) + Row * Count;
        for (size_t I = 0; I < Count; ++I)
          Memory[I] = Encode(In[I], I);
        E *Done = sortRow<T>(&Memory[0], &Memory[Count], Count, Each);
        for (size_t I = 0; I < Count; ++I)
          Out[Row * Count + I] = Decode(Done[I]);
      }
    });
  };
  if (WantPositions)
    Sort([&](T X, size_t I) { return Item<T>{O.encode(X), int32_t(I)}; },
         [](Item<T> X) { return X.Position; }, static_cast<int32_t *>(To),
         static_cast<Item<T> *>(nullptr));
  else
    Sort([&](T X, size_t) { return O.encode(X); },
         [&](T X) { return O.decode(X); }, static_cast<T *>(To),
         static_cast<T *>(nullptr));
}

/// Combine each of \p N rows of \p Inner elements with all rows before it.
template <typename T, typename Fn>
static void scanRows(const T *In, T *Out, size_t N, size_t Inner, Fn Combine) {
  if (Inner == 1) {
    T Now = Out[0] = In[0];
    for (size_t I = 1; I < N; ++I)
      Out[I] = Now = Combine(Now, In[I]);
    return;
  }
  std::copy_n(In, Inner, Out);
  for (size_t I = Inner; I < N * Inner; I += Inner)
    for (size_t J = 0; J < Inner; ++J)
      Out[I + J] = Combine(Out[I + J - Inner], In[I + J]);
}

template <typename T>
static void scan(const void *From, void *To, const Shape &Dims,
                 std::string_view Op) {
  auto Run = [&](auto Combine) {
    const size_t Size = size_t(Dims[1] * Dims[2]);
    for (size_t I = 0; I < size_t(Dims[0]) * Size; I += Size)
      scanRows(static_cast<const T *>(From) + I, static_cast<T *>(To) + I,
               size_t(Dims[1]), size_t(Dims[2]), Combine);
  };
  // Integers wrap around, and NaN stays until the end.
  using Wide = std::conditional_t<std::is_integral_v<T>, uint64_t, T>;
  if (Op == "add")
    Run([](T A, T B) { return T(Wide(A) + Wide(B)); });
  else if (Op == "mul")
    Run([](T A, T B) { return T(Wide(A) * Wide(B)); });
  else if (Op == "min")
    Run([](T A, T B) { return A < B || A != A ? A : B; });
  else
    Run([](T A, T B) { return A > B || A != A ? A : B; });
}

Ref yothon::scanArray(PyObject *, PyObject *const *Args, Py_ssize_t Count) {
  if (Count != 2)
    fail(PyExc_TypeError, "scan() takes 2 arguments, not %zd", Count);
  NodeRef In = toMemory(Args[0]);
  const char *Op = PyUnicode_AsUTF8(Args[1]);
  if (!Op)
    throw Failure();
  Info Facts = In->Facts;
  unsigned Width = Facts.Ty.getWidth();
  bool IsSigned = Facts.Ty.isSigned();
  auto Run = Facts.Ty == yo::F32   ? scan<float>
             : Facts.Ty == yo::F64 ? scan<double>
             : Facts.Ty.isFloat()  ? nullptr
             : Width == 8          ? (IsSigned ? scan<int8_t> : scan<uint8_t>)
             : Width == 16         ? (IsSigned ? scan<int16_t> : scan<uint16_t>)
             : Width == 32         ? (IsSigned ? scan<int32_t> : scan<uint32_t>)
             : Width == 64         ? (IsSigned ? scan<int64_t> : scan<uint64_t>)
                                   : nullptr;
  // The others have a kernel for this.
  if (!Run)
    return Ref::share(Py_None);
  NodeRef Out = allocate(In->Dev, Facts);
  Run(In->Memory->Data.getData(), Out->Memory->Data.getData(), Facts.Dims, Op);
  return wrap(Out);
}

Ref yothon::sortArray(PyObject *, PyObject *const *Args, Py_ssize_t Count) {
  if (Count != 2)
    fail(PyExc_TypeError, "sort() takes 2 arguments, not %zd", Count);
  NodeRef In = toMemory(Args[0]);
  bool WantPositions = check(PyObject_IsTrue(Args[1]));
  Info Facts = In->Facts;
  Order O = {Facts.Ty.isFloat(), Facts.Ty.isSigned()};
  const Shape &Dims = Facts.Dims;
  size_t Length = size_t(Dims[Dims.Rank - 1]);
  size_t Rows = size_t(Dims.getNumElements()) / Length;
  unsigned Width = Facts.Ty.getWidth();
  if (WantPositions)
    Facts.Ty = yo::I32;
  NodeRef Out = allocate(In->Dev, Facts);
  const void *From = In->Memory->Data.getData();
  void *To = Out->Memory->Data.getData();
  auto Run = Width == 8    ? sortRows<uint8_t>
             : Width == 16 ? sortRows<uint16_t>
             : Width == 32 ? sortRows<uint32_t>
             : Width == 64 ? sortRows<uint64_t>
                           : nullptr;
  if (!Run || !From || Length > INT32_MAX)
    fail(PyExc_TypeError, "arrays of this type or device cannot be sorted");
  Run(From, To, Rows, Length, O, WantPositions,
      Box<Device>::get(In->Dev).Ctx->getDevice().NumCores);
  return wrap(Out);
}
