//===- Compiler.h - Version and exported symbols ----------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YO_COMPILER_H
#define YO_COMPILER_H

#define YO_VERSION_MAJOR 0
#define YO_VERSION_MINOR 2

/// A symbol that the shared library exports. All others are hidden.
#if defined(__GNUC__) && !defined(_WIN32) && !defined(__CYGWIN__)
#define YO_ABI __attribute__((visibility("default")))
#elif defined(_WIN32) || defined(__CYGWIN__)
#define YO_ABI __attribute__((dllexport))
#else
#define YO_ABI
#endif

#endif // YO_COMPILER_H
