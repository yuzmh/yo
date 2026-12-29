/* ops.h - Operators for the tests.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   Each function only calls the one of yo.h with a similar name.  */

#ifndef OPS_H
#define OPS_H

#include "yo.h"
#include <string>
#include <vector>

struct val;
typedef struct val val_t;
typedef std::vector<int64_t> dims_t;
typedef std::vector<val_t> vals_t;
typedef std::vector<yo_buf_t *> bufs_t;

/* A number without a type, which gets that of the other operand.  */
struct lit
{
    bool isreal;
    int64_t i;
    double x;

    lit (int n) : isreal (false), i (n), x (0)
    {
    }

    lit (long n) : isreal (false), i (n), x (0)
    {
    }

    lit (double n) : isreal (true), i (0), x (n)
    {
    }
};

typedef struct lit lit_t;

inline std::vector<yo_val_t> ids (const vals_t &in);

/* A value.  An element also knows its tensor and its position there, so that
   it can be the target of a store.  */
struct val
{
    yo_kern_t *f = nullptr;
    yo_val_t v = {}, a = {};
    std::vector<yo_val_t> at = {};

    /* Return whether there is a value.  */
    explicit
    operator bool () const
    {
        return v.id;
    }

    /* Return the type, or 0 without a value.  */
    yo_type_t
    type () const
    {
        return yo_typeof (f, v);
    }

    /* Return the number of dimensions, or -1 without a value.  */
    int
    rank () const
    {
        return yo_rank (f, v);
    }

    /* Return the length of dimension I, or -1 if there is none.  */
    int64_t
    dim (int i) const
    {
        return yo_dim (f, v, i);
    }

    /* The element at some positions.  */
    val_t
    get (const vals_t &in) const
    {
        std::vector<yo_val_t> all = ids (in);

        return { f, yo_loadv (f, v, all.size (), all.data ()), v, all };
    }

    /* Return the element at the positions IN.  */
    template <typename... T>
    val_t
    operator() (T... in) const
    {
        return get ({ val_t (in)... });
    }

    /* Return the number of elements, 0 without a value, or -1 if a
       length is known only at the launch.  */
    int64_t
    count () const
    {
        int64_t n = rank () < 0 ? 0 : 1;

        for (int i = 0; i < rank (); i++)
            n = yo_isdyn (dim (i)) ? -1 : n * dim (i);

        return n;
    }

    /* Return the number N in the type of this value.  */
    val_t num (lit_t n) const;
};

/* Return the numbers by which the library knows the values IN.  */
inline std::vector<yo_val_t>
ids (const vals_t &in)
{
    std::vector<yo_val_t> out;

    for (const val_t &x : in)
        out.push_back (x.v);

    return out;
}

/* Kernels and functions.  */

inline val_t
num (yo_kern_t *f, yo_type_t type, lit_t n)
{
    return { f, n.isreal ? yo_real (f, type, n.x) : yo_int (f, type, n.i) };
}

inline val_t
val_t::num (lit_t n) const
{
    return ::num (f, type (), n);
}

/* Add to F an argument of TYPE with SHAPE, or one number.  */
inline val_t
arg (yo_kern_t *f, yo_type_t type, const dims_t &shape = {})
{
    return { f, yo_argv (f, type, shape.size (), shape.data ()) };
}

/* Add to F memory of one launch, of TYPE with SHAPE.  */
inline val_t
var (yo_kern_t *f, yo_type_t type, const dims_t &shape = {})
{
    return { f, yo_varv (f, type, shape.size (), shape.data ()) };
}

/* Return the elements FROM as a constant of F, of TYPE with SHAPE.  */
inline val_t
data (yo_kern_t *f, yo_type_t type, const dims_t &shape, const void *from)
{
    return { f, yo_datav (f, from, type, shape.size (), shape.data ()) };
}

/* Return a new axis of F with length N.  */
inline val_t
axis (yo_kern_t *f, int64_t n)
{
    return { f, yo_axis (f, n) };
}

/* Return the length N of F as a value.  */
inline val_t
len (yo_kern_t *f, int64_t n)
{
    return { f, yo_len (f, n) };
}

/* Begin a loop of F that runs N times, and return the number of the
   iteration.  */
inline val_t
loop (yo_kern_t *f, int64_t n)
{
    return { f, yo_loop (f, n) };
}

/* Begin a loop that runs while COND is true, at most MOST times, and
   return the number of the iteration.  */
inline val_t
whilst (val_t cond, int64_t most = INT64_MAX)
{
    return { cond.f, yo_while (cond.f, cond.v, most) };
}

/* Call F, inside of the function of the first value.  */
inline val_t
call (yo_kern_t *f, const vals_t &in)
{
    yo_kern_t *caller = in.empty () ? nullptr : in[0].f;
    std::vector<yo_val_t> all = ids (in);

    return { caller, yo_callv (caller, f, all.size (), all.data ()) };
}

/* Values.  */

/* Return OP of A.  */
inline val_t
unary (yo_unop_t op, val_t a)
{
    return { a.f, yo_unary (a.f, op, a.v) };
}

/* Return A OP B.  One of them may have no function, as a missing value
   has none.  */
inline val_t
binary (yo_binop_t op, val_t a, val_t b)
{
    yo_kern_t *f = a.f ? a.f : b.f;

    return { f, yo_binary (f, op, a.v, b.v) };
}

/* Define NAME (A), which returns the operation OP of A.  */
#define unop(name, op)                                                         \
    inline val_t name (val_t a)                                                \
    {                                                                          \
        return unary (op, a);                                                  \
    }

unop (operator-,
      yo_op_neg) unop (operator~,
                       yo_op_not) unop (neg, yo_op_neg) unop (abs, yo_op_abs)
    unop (sqrt, yo_op_sqrt) unop (exp, yo_op_exp) unop (log, yo_op_log)
#undef unop

/* Define NAME (X, Y), which returns A OP B, also with a number without a type
   on either side.  */
#define operation(name, op, a, b)                                              \
    inline val_t name (val_t x, val_t y)                                       \
    {                                                                          \
        return binary (op, a, b);                                              \
    }                                                                          \
    inline val_t name (val_t x, lit_t n)                                       \
    {                                                                          \
        return name (x, x.num (n));                                            \
    }                                                                          \
    inline val_t name (lit_t n, val_t y)                                       \
    {                                                                          \
        return name (y.num (n), y);                                            \
    }

        operation (operator+, yo_op_add, x,
                   y) operation (operator-, yo_op_sub, x,
                                 y) operation (operator*, yo_op_mul, x, y)
            operation (operator/, yo_op_div, x,
                       y) operation (operator%, yo_op_rem, x,
                                     y) operation (operator&, yo_op_and, x, y)
                operation (operator|, yo_op_or, x,
                           y) operation (operator^, yo_op_xor, x, y)
                    operation (operator<<, yo_op_shl, x,
                               y) operation (operator>>, yo_op_shr, x, y)
                        operation (operator<, yo_op_lt, x,
                                   y) operation (operator<=, yo_op_le, x, y)
                            operation (operator>, yo_op_lt, y, x)
                                operation (operator>=, yo_op_le, y, x)
                                    operation (eq, yo_op_eq, x, y)
                                        operation (ne, yo_op_ne, x, y)
                                            operation (min, yo_op_min, x, y)
                                                operation (max, yo_op_max, x, y)
#undef operation

    /* Return A where COND is true, and B elsewhere.  */
    inline val_t select (val_t cond, val_t a, val_t b)
{
    yo_kern_t *f = cond.f ? cond.f : a.f;

    return { f, yo_select (f, cond.v, a.v, b.v) };
}

/* Return A * B + C, rounded once.  */
inline val_t
fma (val_t a, val_t b, val_t c)
{
    return { a.f, yo_fma (a.f, a.v, b.v, c.v) };
}

/* Return A, but at least LOW and at most HIGH.  */
inline val_t
clamp (val_t a, val_t low, val_t high)
{
    return { a.f, yo_clamp (a.f, a.v, low.v, high.v) };
}

/* Return the number A in TYPE.  */
inline val_t
cast (val_t a, yo_type_t type)
{
    return { a.f, yo_cast (a.f, a.v, type) };
}

/* Return the bits of A as TYPE.  */
inline val_t
bitcast (val_t a, yo_type_t type)
{
    return { a.f, yo_bitcast (a.f, a.v, type) };
}

/* Return the tensor whose element at AXES is V.  */
inline val_t
bind (val_t v, const vals_t &axes)
{
    std::vector<yo_val_t> all = ids (axes);

    return { v.f, yo_bindv (v.f, v.v, all.size (), all.data ()) };
}

/* Return V combined with OP over AXES.  */
inline val_t
reduce (yo_binop_t op, val_t v, const vals_t &axes)
{
    std::vector<yo_val_t> all = ids (axes);

    return { v.f, yo_reducev (v.f, op, v.v, all.size (), all.data ()) };
}

/* Return the sum of V over AXES.  */
inline val_t
sum (val_t v, const vals_t &axes)
{
    return reduce (yo_op_add, v, axes);
}

/* Stores.  */

/* Return the tensor that a store to TO changes.  */
inline yo_val_t
target (const val_t &to)
{
    return to.at.empty () ? to.v : to.a;
}

/* Store V into TO, which is an element or a whole tensor.  */
inline void
store (val_t to, val_t v)
{
    yo_storev (to.f, target (to), v.v, to.at.size (), to.at.data ());
}

/* Store V into TO where COND is true.  */
inline void
storeif (val_t cond, val_t to, val_t v)
{
    yo_storeifv (to.f, cond.v, target (to), v.v, to.at.size (), to.at.data ());
}

/* Combine TO with V by OP.  */
inline void
update (yo_binop_t op, val_t to, val_t v)
{
    yo_updatev (to.f, op, target (to), v.v, to.at.size (), to.at.data ());
}

/* Combine TO with V by OP where COND is true.  */
inline void
updateif (yo_binop_t op, val_t cond, val_t to, val_t v)
{
    yo_updateifv (to.f, op, cond.v, target (to), v.v, to.at.size (),
                  to.at.data ());
}

/* Buffers.  All of these return whether they worked.  */

/* Return a new buffer of C with TYPE and SHAPE, or nullptr.  */
inline yo_buf_t *
bufnew (yo_ctx_t *c, yo_type_t type, const dims_t &shape)
{
    return yo_bufnewv (c, type, shape.size (), shape.data ());
}

/* Return the bytes of B, or 0 for nullptr.  */
inline size_t
bufsize (yo_buf_t *b)
{
    return b ? yo_bufsize (b) : 0;
}

/* Fill B with the bytes at FROM, and return whether it worked.  */
inline bool
bufput (yo_buf_t *b, const void *from)
{
    return !yo_bufwrite (b, 0, from, bufsize (b));
}

/* Copy all of B to TO, and return whether it worked.  */
inline bool
bufget (yo_buf_t *b, void *to)
{
    return !yo_bufread (b, 0, to, bufsize (b));
}

/* Run F with the buffers ALL, and return whether it worked.  */
inline bool
launch (yo_kern_t *f, const bufs_t &all)
{
    return !yo_launchv (f, all.size (), all.data ());
}

/* Kernels as bytes.  */

/* Add the SIZE bytes at BYTES to the string USER, for the library, and
   return 0.  */
inline int
append (void *user, const void *bytes, size_t size)
{
    std::string *all = static_cast<std::string *> (user);

    all->append (static_cast<const char *> (bytes), size);

    return 0;
}

/* Return the compiled kernel F as bytes, or "" if it cannot be saved.  */
inline std::string
tobytes (yo_kern_t *f)
{
    std::string all;

    yo_ksave (f, append, &all);

    return all;
}

#endif /* OPS_H */
