//===- ListRef.h - Reference to a list --------------------------*- C++ -*-===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YOPI_LISTREF_H
#define YOPI_LISTREF_H

#include <cstddef>
#include <initializer_list>
#include <type_traits>
#include <utility>

namespace yopi {

/// A constant reference to elements that lie one after another. It does not own
/// them, so it is only meant for parameters. This is a small llvm::ArrayRef, so
/// that users of the library do not need the headers of LLVM.
template <typename T> class ListRef {
public:
  ListRef() = default;
  ListRef(const T *Data, size_t Size) : Data(Data), Size(Size) {}

  // The list lives as long as the call that this is a parameter of.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Winit-list-lifetime"
#endif
  ListRef(std::initializer_list<T> List)
      : Data(List.begin()), Size(List.size()) {}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

  template <size_t N> ListRef(const T (&Array)[N]) : Data(Array), Size(N) {}

  /// Refer to a container like std::vector.
  template <typename C,
            typename = std::enable_if_t<std::is_convertible_v<
                decltype(std::declval<const C &>().data()), const T *>>>
  ListRef(const C &List) : Data(List.data()), Size(List.size()) {}

  const T *data() const { return Data; }
  size_t size() const { return Size; }
  bool empty() const { return !Size; }
  const T *begin() const { return Data; }
  const T *end() const { return Data + Size; }
  const T &operator[](size_t I) const { return Data[I]; }

private:
  const T *Data = nullptr;
  size_t Size = 0;
};

} // namespace yopi

#endif // YOPI_LISTREF_H
