//===- ElementType.h - Types of elements ------------------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YO_ELEMENTTYPE_H
#define YO_ELEMENTTYPE_H

#include "yo/Compiler.h"
#include <cstdint>
#include <string>

namespace yo {

/// The type of an element: a kind and a width in bits. In memory, an element
/// takes the next power of two of its width. Elements with less than 8 bits are
/// packed, the first one in the lowest bits.
class YO_ABI ElementType {
public:
  enum Kind : uint8_t {
    Invalid,
    UInt,  ///< Integers without a sign, from 1 to 128 bits.
    SInt,  ///< Integers in two's complement, from 1 to 128 bits.
    IEEE,  ///< Floats of IEEE 754, and the one of x86 with 80 bits.
    Brain, ///< Floats with the exponent of 32 bits.
    Index, ///< Axes and positions, 64 bits with a sign.

    // Small floats, which only casts compute with. The names tell the bits of
    // the exponent and of the digits. FN has no infinity, FNUZ no negative zero
    // either, and B11 another bias. A device that cannot convert them can still
    // store them.
    E5M2,
    E4M3,
    E3M4,
    E4M3FN,
    E5M2FNUZ,
    E4M3FNUZ,
    E4M3B11FNUZ,
    E8M0FNU, ///< Powers of two, without a sign.
    E3M2FN,
    E2M3FN,
    E2M1FN
  };

  constexpr ElementType() = default;
  constexpr ElementType(Kind K, unsigned Width)
      : Raw(uint32_t(K) << 24 | Width) {}

  /// Return the type of integers with \p Width bits, with or without a sign.
  static constexpr ElementType getSInt(unsigned Width) {
    return ElementType(SInt, Width);
  }
  static constexpr ElementType getUInt(unsigned Width) {
    return ElementType(UInt, Width);
  }

  /// Return the name of the type, such as "si32", "ui1", "f32" or "index", or
  /// "invalid".
  std::string str() const;

  /// Convert from and to the number that the C interface uses.
  static constexpr ElementType getFromOpaqueValue(uint32_t Raw) {
    ElementType Ty;
    Ty.Raw = Raw;
    return Ty;
  }
  constexpr uint32_t getAsOpaqueValue() const { return Raw; }

  constexpr Kind getKind() const { return Kind(Raw >> 24); }
  constexpr unsigned getBitWidth() const { return Raw & 0xffffff; }

  constexpr bool isSignedInteger() const { return getKind() == SInt; }
  constexpr bool isUnsignedInteger() const { return getKind() == UInt; }
  constexpr bool isInteger() const {
    return isSignedInteger() || isUnsignedInteger();
  }
  constexpr bool isFloat() const {
    return getKind() >= IEEE && getKind() != Index;
  }
  constexpr bool isIndex() const { return getKind() == Index; }

  constexpr bool operator==(ElementType Ty) const { return Raw == Ty.Raw; }
  constexpr bool operator!=(ElementType Ty) const { return Raw != Ty.Raw; }

private:
  uint32_t Raw = 0;
};

inline constexpr ElementType Bool = ElementType::getUInt(1);
inline constexpr ElementType UI8 = ElementType::getUInt(8);
inline constexpr ElementType UI16 = ElementType::getUInt(16);
inline constexpr ElementType UI32 = ElementType::getUInt(32);
inline constexpr ElementType UI64 = ElementType::getUInt(64);
inline constexpr ElementType SI8 = ElementType::getSInt(8);
inline constexpr ElementType SI16 = ElementType::getSInt(16);
inline constexpr ElementType SI32 = ElementType::getSInt(32);
inline constexpr ElementType SI64 = ElementType::getSInt(64);

inline constexpr ElementType F16(ElementType::IEEE, 16);
inline constexpr ElementType F32(ElementType::IEEE, 32);
inline constexpr ElementType F64(ElementType::IEEE, 64);
inline constexpr ElementType F80(ElementType::IEEE, 80);
inline constexpr ElementType F128(ElementType::IEEE, 128);
inline constexpr ElementType BF16(ElementType::Brain, 16);

inline constexpr ElementType F8E5M2(ElementType::E5M2, 8);
inline constexpr ElementType F8E4M3(ElementType::E4M3, 8);
inline constexpr ElementType F8E3M4(ElementType::E3M4, 8);
inline constexpr ElementType F8E4M3FN(ElementType::E4M3FN, 8);
inline constexpr ElementType F8E5M2FNUZ(ElementType::E5M2FNUZ, 8);
inline constexpr ElementType F8E4M3FNUZ(ElementType::E4M3FNUZ, 8);
inline constexpr ElementType F8E4M3B11FNUZ(ElementType::E4M3B11FNUZ, 8);
inline constexpr ElementType F8E8M0FNU(ElementType::E8M0FNU, 8);
inline constexpr ElementType F6E3M2FN(ElementType::E3M2FN, 6);
inline constexpr ElementType F6E2M3FN(ElementType::E2M3FN, 6);
inline constexpr ElementType F4E2M1FN(ElementType::E2M1FN, 4);

inline constexpr ElementType Index(ElementType::Index, 64);

} // namespace yo

#endif // YO_ELEMENTTYPE_H
