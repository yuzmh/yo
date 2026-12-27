/* Macros for compiler attributes.
   SPDX-License-Identifier: MIT

   Each macro expands to nothing if the compiler lacks the attribute, so that
   the headers work with any C17 compiler.  */

#ifndef YO_ATTR_H
#define YO_ATTR_H

/* Whether the compiler knows the GNU attribute X.  */
#ifdef __has_attribute
#define YO_HAS(x) __has_attribute(x)
#else
#define YO_HAS(x) 0
#endif

/* C linkage for the declarations in between.  */
#ifdef __cplusplus
#define YO_BEGIN extern "C" {
#define YO_END }
#else
#define YO_BEGIN
#define YO_END
#endif

/* A pointer that no other pointer in scope aliases.  */
#if defined(__GNUC__) || defined(__clang__)
#define YO_RESTRICT __restrict__
#elif !defined(__cplusplus)
#define YO_RESTRICT restrict
#else
#define YO_RESTRICT
#endif

/* A small function in a header, which is always inlined.  */
#if YO_HAS(always_inline)
#define YO_INLINE static inline __attribute__((always_inline))
#else
#define YO_INLINE static inline
#endif

/* A symbol that the shared library exports.  All others are hidden.  */
#if YO_HAS(visibility)
#define YO_API __attribute__((visibility("default")))
#else
#define YO_API
#endif

/* A result that the caller has to use.  */
#if YO_HAS(warn_unused_result)
#define YO_CHECK __attribute__((warn_unused_result))
#else
#define YO_CHECK
#endif

/* A function without effects, whose result depends on its arguments and on
   memory.  */
#if YO_HAS(pure)
#define YO_PURE __attribute__((pure))
#else
#define YO_PURE
#endif

/* A function whose result depends only on its arguments.  */
#if YO_HAS(const)
#define YO_CONST __attribute__((const))
#else
#define YO_CONST
#endif

/* A function that rarely runs, such as one for errors.  */
#if YO_HAS(cold)
#define YO_COLD __attribute__((cold))
#else
#define YO_COLD
#endif

/* A function with a format like printf in argument F, and its values from
   argument A on.  */
#if YO_HAS(format)
#define YO_PRINTF(f, a) __attribute__((format(printf, f, a)))
#else
#define YO_PRINTF(f, a)
#endif

/* The alignment N of an object.  */
#if YO_HAS(aligned)
#define YO_ALIGN(n) __attribute__((aligned(n)))
#else
#define YO_ALIGN(n)
#endif

/* The likely or unlikely outcome of a condition.  */
#if defined(__GNUC__) || defined(__clang__)
#define YO_LIKELY(x) __builtin_expect(!!(x), 1)
#define YO_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define YO_LIKELY(x) (x)
#define YO_UNLIKELY(x) (x)
#endif

#endif /* YO_ATTR_H */
