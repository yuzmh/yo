//===- Bytes.h - Numbers and lists as bytes ---------------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YO_SUPPORT_BYTES_H
#define YO_SUPPORT_BYTES_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include <cstring>
#include <type_traits>
#include <vector>

namespace yo {

/// Appends numbers and lists to bytes.
struct ByteWriter {
  std::vector<char> Bytes;

  void append(const void *From, size_t Size) {
    auto *P = static_cast<const char *>(From);
    Bytes.insert(Bytes.end(), P, P + Size);
  }

  void number(uint64_t N) { append(&N, sizeof N); }

  template <typename T> void value(const T &From) {
    static_assert(std::is_trivially_copyable_v<T>);
    append(&From, sizeof From);
  }

  template <typename List> void list(const List &From) {
    static_assert(std::is_trivially_copyable_v<typename List::value_type>);
    number(From.size());
    append(From.data(), From.size() * sizeof(*From.data()));
  }

  /// Append a list, of which \p Visit appends each element.
  template <typename List, typename Fn> void each(const List &From, Fn Visit) {
    number(From.size());
    for (const auto &X : From)
      Visit(X);
  }

  void text(llvm::StringRef Text) { list(Text); }
};

/// Takes them again. After the first problem, all results are empty.
struct ByteReader {
  llvm::ArrayRef<char> Bytes;
  bool Good = true;

  llvm::ArrayRef<char> take(uint64_t Size) {
    if (Size > Bytes.size())
      Good = false;
    if (!Good)
      return {};
    llvm::ArrayRef<char> Part = Bytes.take_front(size_t(Size));
    Bytes = Bytes.drop_front(size_t(Size));
    return Part;
  }

  template <typename T> void value(T &To) {
    static_assert(std::is_trivially_copyable_v<T>);
    if (llvm::ArrayRef<char> Part = take(sizeof To); Good)
      memcpy(&To, Part.data(), sizeof To);
  }

  void value(bool &To) { To = take(1) == llvm::ArrayRef<char>{1}; }

  uint64_t number() {
    uint64_t N = 0;
    value(N);
    return N;
  }

  template <typename List> void list(List &To) {
    using T = typename List::value_type;
    uint64_t Count = number();
    if (Count > Bytes.size() / sizeof(T))
      Good = false;
    llvm::ArrayRef<char> Part = take(Good ? Count * sizeof(T) : 0);
    To.resize(Part.size() / sizeof(T));
    if (!Part.empty())
      memcpy(To.data(), Part.data(), Part.size());
  }

  template <typename List, typename Fn> void each(List &To, Fn Visit) {
    for (uint64_t Left = number(); Left && Good; --Left)
      Visit(To.emplace_back());
  }

  llvm::StringRef text() {
    llvm::ArrayRef<char> Part = take(number());
    return llvm::StringRef(Part.data(), Part.size());
  }
};

} // namespace yo

#endif // YO_SUPPORT_BYTES_H
