//===- Sort.cpp - Sorting and scans on a processor ------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The elements become integers without a sign that have the same order. The
// highest bits that differ tell to which part of the result an element belongs.
// The threads move all elements to their parts, and sort one part after another
// with vectors.
//
//===----------------------------------------------------------------------===//

#include "Array.h"
#include <bit>
#include <hwy/contrib/sort/vqsort.h>
#include <omp.h>

using namespace yothon;

/// Rows below this length are a single part, which fits into a cache.
static constexpr size_t PartSize = 1 << 14;

/// How the bits \p T of a number become an integer. NaN comes last. There are
/// no branches, as nobody can foresee the signs.
template <typename T> struct Order {
  /// All bits of floats, which change if these are negative, and the sign of
  /// numbers that have one, which always changes.
  T Float, Sign;

  explicit Order(ElementType Ty)
      : Float(Ty.isFloat() ? T(-1) : T(0)),
        Sign(Ty.isUnsigned() ? T(0) : T(T(1) << (8 * sizeof(T) - 1))) {}

  /// Return all bits if the highest one of \p X is set.
  static T spread(T X) {
    return T(std::make_signed_t<T>(X) >> (8 * sizeof(T) - 1));
  }
  T encode(T X) const { return T(X ^ ((spread(X) & Float) | Sign)); }
  T decode(T X) const { return T(X ^ ((spread(T(~X)) & Float) | Sign)); }
};

/// Return the bits of a key without the lower half of the longest ones, which
/// is a position.
static uint64_t getHigh(uint64_t X) { return X; }
static uint64_t getHigh(hwy::uint128_t X) { return X.hi; }

/// Returns keys that are in memory.
template <typename KeyT> struct Reader {
  const KeyT *Keys;
  KeyT operator()(size_t I) const { return Keys[I]; }
};

/// Sort the \p Count keys that \p Get returns into \p Out.
template <typename KeyT, typename FnTy>
static void sortParts(KeyT *Out, size_t Count, int Threads, FnTy Get) {
  constexpr int BinBits = 12, NumBins = 1 << BinBits;
  uint64_t Least = UINT64_MAX, Most = 0;
#pragma omp parallel for simd num_threads(Threads) reduction(min : Least)      \
    reduction(max : Most)
  for (size_t I = 0; I < Count; ++I) {
    Least = std::min(Least, getHigh(Get(I)));
    Most = std::max(Most, getHigh(Get(I)));
  }
  const int Shift = std::max(0, int(std::bit_width(Most - Least)) - BinBits);
  auto GetBin = [&](KeyT X) { return (getHigh(X) - Least) >> Shift; };

  // The number of elements of each thread in each bin, and then the place of
  // the next one.
  std::vector<std::array<size_t, NumBins>> Next(static_cast<size_t>(Threads));
  std::vector<size_t> Parts = {0};
#pragma omp parallel num_threads(Threads)
  {
    auto &Places = Next[size_t(omp_get_thread_num())];
#pragma omp for schedule(static)
    for (size_t I = 0; I < Count; ++I)
      ++Places[GetBin(Get(I))];
#pragma omp single
    for (size_t Bin = 0, Now = 0; Bin < NumBins; ++Bin) {
      const size_t Begin = Now;
      for (auto &Of : Next)
        Now += std::exchange(Of[Bin], Now);
      // A large bin is a part of its own. The numbers in it differ less than
      // all of them, so cutting it again comes to an end.
      if (Now - Begin >= PartSize)
        Parts.push_back(Begin);
      if (Now >= Parts.back() + PartSize || Bin + 1 == NumBins)
        Parts.push_back(Now);
    }
#pragma omp for schedule(static)
    for (size_t I = 0; I < Count; ++I) {
      KeyT X = Get(I);
      Out[Places[GetBin(X)]++] = X;
    }
  }
  // Each bin has equal elements, which are still in their order.
  if (!Shift)
    return;

  auto IsLarge = [&](size_t Size) { return Size > Count / 2 && Threads > 1; };
#pragma omp parallel for num_threads(Threads) schedule(dynamic)
  for (size_t I = 1; I < Parts.size(); ++I) {
    if (size_t Size = Parts[I] - Parts[I - 1]; !IsLarge(Size))
      hwy::VQSort(Out + Parts[I - 1], Size, hwy::SortAscending());
  }
  // A few very different elements may leave all others together.
  for (size_t I = 1; I < Parts.size(); ++I) {
    KeyT *Part = Out + Parts[I - 1];
    if (size_t Size = Parts[I] - Parts[I - 1]; IsLarge(Size)) {
      auto Copy = std::make_unique_for_overwrite<KeyT[]>(Size);
      std::copy_n(Part, Size, Copy.get());
      sortParts(Part, Size, Threads, Reader<KeyT>{Copy.get()});
    }
  }
}

/// Sort \p Rows rows of \p Count elements at \p From to \p To. If the results
/// \p OutT are not of the type of the elements, they are positions.
template <typename T, typename OutT>
static void sortRows(const void *From, void *To, size_t Rows, size_t Count,
                     Order<T> By, int Threads) {
  constexpr bool WantPositions = !std::is_same_v<T, OutT>;
  using KeyT = std::conditional_t<
      WantPositions,
      std::conditional_t<sizeof(T) == 8, hwy::uint128_t, uint64_t>,
      std::conditional_t<sizeof(T) == 1, uint16_t, T>>;
  auto *In = static_cast<const T *>(From);
  auto *Out = static_cast<OutT *>(To);
  const size_t Total = Rows * Count;
  Threads = int(std::clamp<size_t>(Total / 8192, 1, size_t(Threads)));

  std::unique_ptr<KeyT[]> Memory;
  KeyT *Keys;
  if constexpr (std::is_same_v<KeyT, OutT>) {
    Keys = Out;
  } else {
    Memory = std::make_unique_for_overwrite<KeyT[]>(Total);
    Keys = Memory.get();
  }
  auto Get = [=](size_t Row) {
    return [=, Row = In + Row * Count](size_t I) -> KeyT {
      T X = By.encode(Row[I]);
      if constexpr (sizeof(KeyT) == 16)
        return {.lo = I, .hi = X};
      else
        return WantPositions ? KeyT(uint64_t(X) << 32 | I) : KeyT(X);
    };
  };
  auto Finish = [=](size_t I) {
    if constexpr (sizeof(KeyT) == 16)
      Out[I] = OutT(Keys[I].lo);
    else
      Out[I] = WantPositions ? OutT(Keys[I]) : OutT(By.decode(T(Keys[I])));
  };

  if (Rows < size_t(Threads) && Count >= 2 * PartSize) {
    for (size_t Row = 0; Row < Rows; ++Row)
      sortParts(Keys + Row * Count, Count, Threads, Get(Row));
#pragma omp parallel for simd num_threads(Threads)
    for (size_t I = 0; I < Total; ++I)
      Finish(I);
    return;
  }
#pragma omp parallel for num_threads(Threads) if (Threads > 1)
  for (size_t Row = 0; Row < Rows; ++Row) {
    auto GetKey = Get(Row);
    KeyT *Own = Keys + Row * Count;
    for (size_t I = 0; I < Count; ++I)
      Own[I] = GetKey(I);
    hwy::VQSort(Own, Count, hwy::SortAscending());
    for (size_t I = Row * Count; I < (Row + 1) * Count; ++I)
      Finish(I);
  }
}

/// Combine each element along the axis in the middle with all before it.
template <typename T, typename FnTy>
static void scanRows(const T *In, T *Out, const Shape &Dims, int Threads,
                     FnTy Combine) {
  const auto Rows = size_t(Dims[0]), N = size_t(Dims[1]);
  const auto Inner = size_t(Dims[2]), Size = N * Inner;
  Threads = int(std::clamp<size_t>(Rows * Size / 32768, 1, size_t(Threads)));

  // Without anything before them, the parts of a long row have to be read
  // twice.
  if (Inner == 1 && Rows < size_t(Threads) && Threads > 2) {
    std::vector<T> Before(size_t(Threads) + 1);
    for (size_t Row = 0; Row < Rows; ++Row, In += N, Out += N) {
#pragma omp parallel num_threads(Threads)
      {
        const auto Part = size_t(omp_get_thread_num());
        const auto Begin = N * Part / size_t(Threads);
        const auto End = N * (Part + 1) / size_t(Threads);
        T Now = In[Begin];
        for (size_t I = Begin + 1; I < End; ++I)
          Now = Combine(Now, In[I]);
        Before[Part + 1] = Now;
#pragma omp barrier
#pragma omp single
        for (size_t I = 2; I < size_t(Threads); ++I)
          Before[I] = Combine(Before[I - 1], Before[I]);
        Now = Part ? Combine(Before[Part], In[Begin]) : In[Begin];
        Out[Begin] = Now;
        for (size_t I = Begin + 1; I < End; ++I)
          Out[I] = Now = Combine(Now, In[I]);
      }
    }
    return;
  }
#pragma omp parallel for num_threads(Threads) if (Threads > 1)
  for (size_t Row = 0; Row < Rows; ++Row) {
    const T *From = In + Row * Size;
    T *To = Out + Row * Size;
    std::copy_n(From, Inner, To);
    if (T Now = From[0]; Inner == 1)
      for (size_t I = 1; I < N; ++I)
        To[I] = Now = Combine(Now, From[I]);
    else
      for (size_t I = Inner; I < Size; I += Inner)
        for (size_t J = 0; J < Inner; ++J)
          To[I + J] = Combine(To[I + J - Inner], From[I + J]);
  }
}

template <typename T>
static void scanWith(BinaryOp Code, const void *From, void *To,
                     const Shape &Dims, int Threads) {
  // Integers wrap around, and NaN stays until the end.
  using Wide = std::conditional_t<std::is_integral_v<T>, uint64_t, T>;
  auto Run = [&](auto Combine) {
    scanRows(static_cast<const T *>(From), static_cast<T *>(To), Dims, Threads,
             Combine);
  };
  if (Code == BinaryOp::Add)
    Run([](T A, T B) { return T(Wide(A) + Wide(B)); });
  else if (Code == BinaryOp::Mul)
    Run([](T A, T B) { return T(Wide(A) * Wide(B)); });
  else if (Code == BinaryOp::Min)
    Run([](T A, T B) { return A < B || A != A ? A : B; });
  else
    Run([](T A, T B) { return A > B || A != A ? A : B; });
}

/// Call \p Run with a zero that is as wide as \p Ty: an integer without a sign,
/// or a number of this type if \p Exact is true. Return false if there is none.
template <bool Exact, typename FnTy>
static bool visit(ElementType Ty, FnTy Run) {
  auto Pick = [&](auto Signed, auto Unsigned) {
    if constexpr (Exact) {
      if (Ty.isSigned())
        return Run(Signed), true;
    }
    return Run(Unsigned), true;
  };
  if constexpr (Exact) {
    if (Ty.isFloat())
      return Ty == yo::F32   ? (Run(float()), true)
             : Ty == yo::F64 ? (Run(double()), true)
                             : false;
  }
  switch (Ty.getWidth()) {
  case 8:
    return Pick(int8_t(), uint8_t());
  case 16:
    return Pick(int16_t(), uint16_t());
  case 32:
    return Pick(int32_t(), uint32_t());
  case 64:
    return Pick(int64_t(), uint64_t());
  default:
    return false;
  }
}

static int getNumThreads(const NodeRef &N) {
  return int(DeviceBox::get(N->Dev).Ctx->getDevice().NumCores);
}

/// Sort the last axis of an array, or return the positions that do.
static Ref sortArray(PyObject *, PyObject *const *Args, Py_ssize_t Count) {
  auto [Data, WantPositions] = take<2>(Args, Count);
  NodeRef In = toMemory(Data);
  Info Facts = In->Facts;
  const ElementType Ty = Facts.Ty;
  const Shape &Dims = Facts.Dims;
  const auto Length = size_t(Dims[Dims.Rank - 1]);
  const size_t Rows = size_t(Dims.getNumElements()) / Length;
  const bool IsArg = PyObject_IsTrue(WantPositions);
  if (IsArg)
    Facts.Ty = yo::I32;
  NodeRef Out = allocate(In->Dev, Facts);
  const void *From = In->Memory->Data.getData();
  void *To = Out->Memory->Data.getData();
  bool IsKnown = visit<false>(Ty, [&]<typename T>(T) {
    Order<T> By(Ty);
    if (IsArg)
      sortRows<T, int32_t>(From, To, Rows, Length, By, getNumThreads(In));
    else
      sortRows<T, T>(From, To, Rows, Length, By, getNumThreads(In));
  });
  if (!IsKnown)
    fail(PyExc_TypeError, "arrays of %s cannot be sorted", getName(Ty).c_str());
  return wrap(Out);
}

/// Scan the second of three axes. Return None if this needs a kernel.
static Ref scanArray(PyObject *, PyObject *const *Args, Py_ssize_t Count) {
  auto [Data, Code] = take<2>(Args, Count);
  NodeRef In = toMemory(Data);
  NodeRef Out = allocate(In->Dev, In->Facts);
  auto Op = BinaryOp(toSize(Code));
  bool IsKnown = visit<true>(In->Facts.Ty, [&]<typename T>(T) {
    scanWith<T>(Op, In->Memory->Data.getData(), Out->Memory->Data.getData(),
                In->Facts.Dims, getNumThreads(In));
  });
  return IsKnown ? wrap(Out) : none();
}

void yothon::addSort(PyObject *Module) {
  static PyMethodDef Functions[] = {
      method<sortArray>("_sort"), method<scanArray>("_scan"), {}};
  check(PyModule_AddFunctions(Module, Functions));
}
