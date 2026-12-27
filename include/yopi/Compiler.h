//===- Compiler.h - Compiler abstraction ------------------------*- C++ -*-===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YOPI_COMPILER_H
#define YOPI_COMPILER_H

/// A symbol that the shared library exports. All others are hidden.
#if defined(__GNUC__) && !defined(_WIN32) && !defined(__CYGWIN__)
#define YOPI_ABI __attribute__((visibility("default")))
#elif defined(_WIN32) || defined(__CYGWIN__)
#define YOPI_ABI __attribute__((dllexport))
#else
#define YOPI_ABI
#endif

#endif // YOPI_COMPILER_H
