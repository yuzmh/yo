/* ops.h - Operators for tests and measurements.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   Each function only calls the one of yo.h with a similar name.  */

#ifndef OPS_H
#define OPS_H

#include "yo.h"
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

struct dims : std::vector<int64_t>
{
    using std::vector<int64_t>::vector;

    dims (const std::vector<int64_t> &in) : std::vector<int64_t> (in)
    {
    }

    dims (const int64_t *in, size_t n) : std::vector<int64_t> (in, in + n)
    {
    }

    template <size_t N> dims (const int64_t (&in)[N]) : dims (in, in + N)
    {
    }
};

/* A value.  An element also knows its tensor and its position there, so that
   it can be the target of a store.  */
struct val
{
    yo_fn_t *f = nullptr;
    yo_val_t v = {};
    yo_val_t a = {};
    std::vector<yo_val_t> at = {};

    explicit
    operator bool () const
    {
        return v.id;
    }

    yo_type_t
    type () const
    {
        return f ? yo_typeof (f, v) : 0;
    }

    int
    rank () const
    {
        return f ? yo_rank (f, v) : -1;
    }

    int64_t
    dim (int i) const
    {
        return f ? yo_dim (f, v, i) : -1;
    }

    /* The element at some positions.  */
    val
    get (const std::vector<yo_val_t> &all) const
    {
        return { f, yo_loadv (f, v, int (all.size ()), all.data ()), v, all };
    }

    template <typename... T>
    val
    operator() (T... in) const
    {
        return get ({ val (in).v... });
    }

    int64_t
    count () const
    {
        int64_t n = rank () < 0 ? 0 : 1;

        for (int i = 0; i < rank (); i++)
            n = yo_isdyn (dim (i)) ? -1 : n * dim (i);

        return n;
    }

    template <typename T>
    val
    num (T n) const
    {
        if constexpr (std::is_floating_point_v<T>)
            return { f, yo_real (f, type (), n) };
        else
            return { f, yo_int (f, type (), int64_t (n)) };
    }
};

/* A list, also from an array and a length.  */
template <typename T> struct listof : std::vector<T>
{
    using std::vector<T>::vector;

    listof (const T *in, size_t n) : std::vector<T> (in, in + n)
    {
    }

    template <size_t N> listof (const T (&in)[N]) : listof (in, N)
    {
    }
};

using vals = listof<val>;

inline std::vector<yo_val_t>
ids (const vals &in)
{
    std::vector<yo_val_t> out;

    for (const val &x : in)
        out.push_back (x.v);

    return out;
}

/* Four names of C are operators in C++.  */
#define x(name, op)                                                            \
    inline val name (val a)                                                    \
    {                                                                          \
        return { a.f, yo_unary (a.f, op, a.v) };                               \
    }
#define y(name) x (name, yo_op_##name)
x (bnot, yo_op_not) y (neg) y (abs) y (popcount) y (sqrt) y (exp) y (log)
    y (sin) y (cos) y (tanh) y (floor) y (ceil) y (round) y (trunc) y (rsqrt)
        y (cbrt) y (exp2) y (expm1) y (log2) y (log10) y (log1p) y (tan)
            y (asin) y (acos) y (atan) y (sinh) y (cosh) y (asinh) y (acosh)
                y (atanh) y (erf) y (erfc) y (clz) y (ctz) y (isnan) y (isinf)
                    y (isfinite)
#undef x
#define x(name, op)                                                            \
    inline val name (val a, val b)                                             \
    {                                                                          \
        yo_fn_t *f = a.f ? a.f : b.f;                                          \
        return { f, yo_binary (f, op, a.v, b.v) };                             \
    }
                        x (band, yo_op_and) x (bor, yo_op_or)
                            x (bxor, yo_op_xor) y (add) y (mul) y (min) y (max)
                                y (sub) y (div) y (rem) y (shl) y (shr)
                                    y (mulhi) y (pow) y (atan2) y (copysign)
                                        y (eq) y (ne) y (lt) y (le)
#undef x
#undef y

                                            inline val gt (val a, val b)
{
    return lt (b, a);
}

inline val
ge (val a, val b)
{
    return le (b, a);
}

inline val
unary (yo_unop_t op, val a)
{
    return { a.f, yo_unary (a.f, op, a.v) };
}

inline val
binary (yo_binop_t op, val a, val b)
{
    return { a.f, yo_binary (a.f, op, a.v, b.v) };
}

inline val
select (val cond, val a, val b)
{
    yo_fn_t *f = cond.f ? cond.f : a.f;

    return { f, yo_select (f, cond.v, a.v, b.v) };
}

inline val
fma (val a, val b, val c)
{
    return { a.f, yo_fma (a.f, a.v, b.v, c.v) };
}

inline val
clamp (val a, val low, val high)
{
    return { a.f, yo_clamp (a.f, a.v, low.v, high.v) };
}

inline val
cast (val a, yo_type_t type)
{
    return { a.f, yo_cast (a.f, a.v, type) };
}

inline val
bitcast (val a, yo_type_t type)
{
    return { a.f, yo_bitcast (a.f, a.v, type) };
}

inline val
bind (val v, const vals &axes)
{
    return { v.f, yo_bindv (v.f, v.v, int (axes.size ()), ids (axes).data ()) };
}

inline val
reduce (yo_binop_t op, val v, const vals &axes)
{
    return { v.f, yo_reducev (v.f, op, v.v, int (axes.size ()),
                              ids (axes).data ()) };
}

inline val
sum (val v, const vals &axes)
{
    return reduce (yo_op_add, v, axes);
}

inline void
store (val to, val v)
{
    yo_storev (to.f, to.at.empty () ? to.v : to.a, v.v, int (to.at.size ()),
               to.at.data ());
}

inline void
storeif (val cond, val to, val v)
{
    yo_storeifv (to.f, cond.v, to.at.empty () ? to.v : to.a, v.v,
                 int (to.at.size ()), to.at.data ());
}

inline void
update (yo_binop_t op, val to, val v)
{
    yo_updatev (to.f, op, to.at.empty () ? to.v : to.a, v.v,
                int (to.at.size ()), to.at.data ());
}

inline void
updateif (yo_binop_t op, val cond, val to, val v)
{
    yo_updateifv (to.f, op, cond.v, to.at.empty () ? to.v : to.a, v.v,
                  int (to.at.size ()), to.at.data ());
}

inline val
operator- (val a)
{
    return neg (a);
}

inline val
operator~(val a)
{
    return bnot (a);
}

#define x(symbol, name)                                                        \
    inline val operator symbol (val a, val b)                                  \
    {                                                                          \
        return name (a, b);                                                    \
    }                                                                          \
    template <typename T,                                                      \
              typename = std::enable_if_t<std::is_arithmetic_v<T>>>            \
    val operator symbol (val a, T b)                                           \
    {                                                                          \
        return name (a, a.num (b));                                            \
    }                                                                          \
    template <typename T,                                                      \
              typename = std::enable_if_t<std::is_arithmetic_v<T>>>            \
    val operator symbol (T a, val b)                                           \
    {                                                                          \
        return name (b.num (a), b);                                            \
    }
x (+, add) x (-, sub) x (*, mul) x (/, div) x (%, rem) x (&, band) x (|, bor)
    x (^, bxor) x (<<, shl) x (>>, shr) x (<, lt) x (<=, le) x (>, gt)
        x (>=, ge)
#undef x

            struct buf
{
    yo_buf_t *b = nullptr;

    explicit
    operator bool () const
    {
        return b;
    }

    bool
    operator== (buf o) const
    {
        return b == o.b;
    }

    size_t
    size () const
    {
        return b ? yo_bufsize (b) : 0;
    }

    bool
    write (const void *from)
    {
        return write (from, 0, size ());
    }

    bool
    write (const void *from, size_t at, size_t n)
    {
        return !yo_bufwrite (b, at, from, n);
    }

    bool
    read (void *to) const
    {
        return read (to, 0, size ());
    }

    bool
    read (void *to, size_t at, size_t n) const
    {
        return !yo_bufread (b, at, to, n);
    }

    bool
    copy (buf from)
    {
        return copy (from, 0, 0, size ());
    }

    bool
    copy (buf from, size_t fromat, size_t at, size_t n)
    {
        return !yo_bufcopy (b, at, from.b, fromat, n);
    }

    bool
    fill (uint8_t byte)
    {
        return !yo_buffill (b, byte);
    }

    buf
    sub (int64_t first, int64_t count) const
    {
        return { yo_bufsub (b, first, count) };
    }

    void *
    data () const
    {
        return yo_bufdata (b);
    }

    void *
    ptr () const
    {
        return yo_bufptr (b);
    }

    yo_type_t
    type () const
    {
        return b ? yo_buftype (b) : 0;
    }

    int
    rank () const
    {
        return b ? yo_bufrank (b) : -1;
    }

    int64_t
    dim (int i) const
    {
        return b ? yo_bufdim (b, i) : -1;
    }

    int64_t
    count () const
    {
        return b ? yo_bufcount (b) : 0;
    }

    void
    free ()
    {
        yo_buffree (b);
        b = nullptr;
    }
};

inline int
append (void *user, const void *bytes, size_t size)
{
    static_cast<std::string *> (user)->append (
        static_cast<const char *> (bytes), size);

    return 0;
}

struct fn
{
    yo_fn_t *f = nullptr;

    explicit
    operator bool () const
    {
        return f;
    }

    val
    arg (yo_type_t type, const dims &shape = {})
    {
        return { f, yo_argv (f, type, int (shape.size ()), shape.data ()) };
    }

    val
    var (yo_type_t type, const dims &shape = {})
    {
        return { f, yo_varv (f, type, int (shape.size ()), shape.data ()) };
    }

    val
    data (yo_type_t type, const dims &shape, const void *from)
    {
        return { f,
                 yo_datav (f, from, type, int (shape.size ()), shape.data ()) };
    }

    template <typename T>
    val
    num (yo_type_t type, T n)
    {
        if constexpr (std::is_floating_point_v<T>)
            return { f, yo_real (f, type, n) };
        else
            return { f, yo_int (f, type, int64_t (n)) };
    }

    val
    axis (int64_t n)
    {
        return { f, yo_axis (f, n) };
    }

    int64_t
    dyn ()
    {
        return yo_dyn (f);
    }

    val
    len (int64_t n)
    {
        return { f, yo_len (f, n) };
    }

    void
    ret (val v)
    {
        yo_return (f, v.v);
    }

    val
    loop (int64_t n)
    {
        return { f, yo_loop (f, n) };
    }

    template <typename T>
    void
    loop (int64_t n, T &&body)
    {
        body (loop (n));
        endloop ();
    }

    val
    whilst (val cond, int64_t most = INT64_MAX)
    {
        return { f, yo_while (f, cond.v, most) };
    }

    void
    endloop ()
    {
        yo_endloop (f);
    }

    void
    endwhile (val cond)
    {
        yo_endwhile (f, cond.v);
    }

    void
    begin (val cond)
    {
        yo_if (f, cond.v);
    }

    void
    other ()
    {
        yo_else (f);
    }

    void
    end ()
    {
        yo_endif (f);
    }

    template <typename T>
    void
    whilst (val cond, T &&body)
    {
        body (whilst (cond));
        endloop ();
    }

    template <typename T>
    void
    when (val cond, T &&then)
    {
        begin (cond);
        then ();
        end ();
    }

    template <typename T, typename U>
    void
    when (val cond, T &&then, U &&otherwise)
    {
        begin (cond);
        then ();
        other ();
        otherwise ();
        end ();
    }

    val
    call (const vals &in)
    {
        yo_fn_t *caller = in.empty () ? nullptr : in[0].f;

        return { caller,
                 yo_callv (caller, f, int (in.size ()), ids (in).data ()) };
    }

    template <typename... T>
    val
    operator() (val a, T... rest)
    {
        return call ({ a, val (rest)... });
    }

    template <typename... T>
    bool
    operator() (buf a, T... rest)
    {
        return launch ({ a, buf (rest)... });
    }

    bool
    compile ()
    {
        return !yo_compile (f);
    }

    bool
    launch (const listof<buf> &in)
    {
        std::vector<yo_buf_t *> all;

        for (buf b : in)
            all.push_back (b.b);

        return !yo_launchv (f, int (all.size ()), all.data ());
    }

    std::string
    text () const
    {
        std::string all;

        yo_fndump (f, append, &all);

        return all;
    }

    std::string
    save ()
    {
        std::string all;

        yo_fnsave (f, append, &all);

        return all;
    }

    unsigned
    steps () const
    {
        return yo_fnsteps (f);
    }

    size_t
    tmp () const
    {
        return yo_fntmp (f);
    }
};

struct ctx
{
    yo_ctx_t *c;

    explicit ctx (yo_ctx_t *c) : c (c)
    {
    }

    ctx (const ctx &) = delete;

    ~ctx ()
    {
        yo_close (c);
    }

    static std::unique_ptr<ctx>
    open (const char *name, unsigned threads = 0, unsigned flags = 0)
    {
        yo_ctx_t *c = yo_openx (name, threads, flags);

        return c ? std::make_unique<ctx> (c) : nullptr;
    }

    fn
    kernel (const char *name = nullptr)
    {
        return { yo_kernel (c, name) };
    }

    fn
    func (const char *name = nullptr)
    {
        return { yo_func (c, name) };
    }

    fn
    load (const std::string &bytes)
    {
        return { yo_fnload (c, bytes.data (), bytes.size ()) };
    }

    buf
    bufnew (yo_type_t type, const dims &shape)
    {
        return { yo_bufnewv (c, type, int (shape.size ()), shape.data ()) };
    }

    buf
    bufwrap (yo_type_t type, const dims &shape, void *ptr)
    {
        return { yo_bufwrapv (c, ptr, type, int (shape.size ()),
                              shape.data ()) };
    }

    bool
    sync ()
    {
        return !yo_sync (c);
    }

    bool
    idle ()
    {
        return yo_idle (c);
    }

    bool
    supports (yo_type_t type)
    {
        return yo_supports (c, type);
    }
};

#endif /* OPS_H */
