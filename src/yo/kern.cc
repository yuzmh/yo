/* kern.cc - Builds kernels and functions.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "body.h"
#include "ir/ir.h"
#include "llvm/ADT/SmallBitVector.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "pass/pass.h"

using namespace mlir;
using namespace yo;

/* What a list of positions or arguments becomes.  */
using values_t = SmallVector<Value>;

/* Contexts and types.  */

yo_ir::yo_ir () : mlir (get_dialects (), MLIRContext::Threading::DISABLED)
{
    mlir.loadDialect<YoDialect> ();
}

yo_ir_t &
yo_irof (yo_ctx_t *c)
{
    if (!c->ir)
        c->ir = new yo_ir_t;

    return *c->ir;
}

void
yo_irfree (yo_ctx_t *c)
{
    delete c->ir;
}

/* Return the type TYPE of MLIR, or null if it is wrong.  */
static Type
converttype (MLIRContext *c, yo_type_t type)
{
    if (!yo_typebits (type))
        return {};

    switch (type)
    {
#define x(name, kind)                                                          \
    case yo_##name:                                                            \
        return kind::get (c);
        x (index, IndexType);
        x (bf16, BFloat16Type);
        x (f16, Float16Type);
        x (f32, Float32Type);
        x (f64, Float64Type);
        x (f80, Float80Type);
        x (f128, Float128Type);
        x (f8e5m2, Float8E5M2Type);
        x (f8e4m3, Float8E4M3Type);
        x (f8e3m4, Float8E3M4Type);
        x (f8e4m3fn, Float8E4M3FNType);
        x (f8e5m2fnuz, Float8E5M2FNUZType);
        x (f8e4m3fnuz, Float8E4M3FNUZType);
        x (f8e4m3b11fnuz, Float8E4M3B11FNUZType);
        x (f8e8m0fnu, Float8E8M0FNUType);
        x (f6e3m2fn, Float6E3M2FNType);
        x (f6e2m3fn, Float6E2M3FNType);
        x (f4e2m1fn, Float4E2M1FNType);
#undef x
    }

    return IntegerType::get (c, yo_width (type),
                             type >> 24 == 1 ? IntegerType::Unsigned
                                             : IntegerType::Signed);
}

/* Return whether TYPE is a type of floats.  */
static bool
isfloat (yo_type_t type)
{
    return type >> 24 > 2 && type != yo_index;
}

bool
yo_typeok (yo_ctx_t *c, yo_type_t type)
{
    return is_supported (c->dev->target, converttype (&yo_irof (c).mlir, type));
}

/* Mistakes.  Later ones often follow from the first, which is kept.  */

/* Set the last error, and the mistake of F if it is the first.  Return the
   value of a mistake.  */
__attribute__ ((format (printf, 2, 3))) static yo_val_t
fail (yo_kern_t *f, const char *format, ...)
{
    va_list args;

    va_start (args, format);
    yo_failv (format, args);
    va_end (args);

    if (f->body->fault.empty ())
        f->body->fault = yo_lasterr ();

    return {};
}

/* Return whether something can be added to F.  */
static bool
isopen (yo_kern_t *f)
{
    if (!f || !f->body)
        yo_fail ("only a new function can change");
    else if (f->body->isclosed)
        fail (f, "a function cannot change after its first use");
    else
        return true;

    return false;
}

/* The same, if F is a kernel.  */
static bool
iskernel (yo_kern_t *f, const char *what)
{
    if (!isopen (f))
        return false;

    if (!f->body->iskernel)
        fail (f, "only a kernel has %s", what);

    return f->body->iskernel;
}

/* Values.  The upper bits of an id tell the function.  */

#define idbits 24
#define indexof(v) ((v).id & ((1u << idbits) - 1))

/* Add V to the values of F, and return its id.  PLACE is the number of its
   memory if V is all of an argument or a variable of a kernel.  */
static yo_val_t
add (yo_kern_t *f, yo_type_t type, Value v, int32_t place = -1)
{
    yo_body_t &k = *f->body;
    uint32_t i = k.vals.size ();

    if (i >> idbits)
        return fail (f, "a function has too many values");

    k.vals.push_back ({ v, type, place });

    return { k.tag << idbits | i };
}

/* Add the value V of new memory.  */
static yo_val_t
addplace (yo_kern_t *f, yo_type_t type, Value v)
{
    int32_t place = f->body->places.size ();

    f->body->places.push_back (v);

    return add (f, type, v, place);
}

/* Add V, unless its operation is not valid.  */
static yo_val_t
addchecked (yo_kern_t *f, yo_type_t type, Value v)
{
    std::string text;

    ScopedDiagnosticHandler catcher (v.getContext (),
                                     [&] (Diagnostic &problem)
                                     {
                                         text = problem.str ();

                                         return success ();
                                     });

    if (failed (verify (v.getDefiningOp ())))
        return fail (f, "%s", text.c_str ());

    return add (f, type, v);
}

/* Return what V is now.  */
static Value
whole (yo_kern_t *f, const yo_value_t &v)
{
    return v.place < 0 ? v.v : f->body->places[v.place];
}

/* Return the value V of F, or NULL after a mistake.  */
static const yo_value_t *
find (yo_kern_t *f, yo_val_t v)
{
    yo_body_t &k = *f->body;
    uint32_t i = indexof (v);
    const yo_value_t *found = nullptr;

    if (!v.id)
    {
        if (k.fault.empty ())
            fail (f, "a value is missing");
    }
    else if (v.id >> idbits != k.tag || i >= k.vals.size ())
        fail (f, "a value belongs to another function");
    else if (!whole (f, k.vals[i])
                  .getParentRegion ()
                  ->isAncestor (k.b.getInsertionBlock ()->getParent ()))
        fail (f, "a value of a loop or a condition is used after its end");
    else
        found = &k.vals[i];

    return found;
}

/* Return V as operations use it, or null after a mistake.  A tensor with a
   single element is like a scalar.  */
static Value
use (yo_kern_t *f, yo_val_t v)
{
    const yo_value_t *x = find (f, v);

    if (!x)
        return {};

    Value now = whole (f, *x);
    auto shaped = dyn_cast<ShapedType> (now.getType ());

    if (shaped && !shaped.getRank ())
        return LoadOp::create (f->body->b, now.getLoc (), now, ValueRange{});

    return now;
}

/* Append the COUNT values IN to OUT, and return whether all are good.  */
static bool
useall (yo_kern_t *f, int count, const yo_val_t *in, values_t &out)
{
    for (yo_val_t v : ArrayRef (in, count))
    {
        out.push_back (use (f, v));

        if (!out.back ())
            return false;
    }

    return true;
}

/* The same for positions.  */
static bool
useplaces (yo_kern_t *f, int count, const yo_val_t *in, values_t &out)
{
    if (!useall (f, count, in, out))
        return false;

    for (Value v : out)
        if (!isa<IndexType> (v.getType ()))
        {
            fail (f, "a position needs the type of an index; cast it");

            return false;
        }

    return true;
}

/* Return the lengths of V, or none for a scalar.  */
static ArrayRef<int64_t>
shapeof (Value v)
{
    if (!isa<ShapedType> (v.getType ()))
        return {};

    return get_lengths (v.getType ());
}

/* Return a builder at the start, whose operations can be used everywhere.  */
static OpBuilder
atstart (yo_kern_t *f)
{
    return OpBuilder::atBlockBegin (f->body->block);
}

/* Return a value to answer questions about it, or an empty one.  */
static yo_value_t
peek (const yo_kern_t *f, yo_val_t v)
{
    uint32_t i = indexof (v);

    return f && f->body && i < f->body->vals.size () ? f->body->vals[i]
                                                     : yo_value_t{};
}

yo_type_t
yo_typeof (const yo_kern_t *f, yo_val_t v)
{
    return peek (f, v).type;
}

int
yo_rank (const yo_kern_t *f, yo_val_t v)
{
    Value x = peek (f, v).v;

    return x ? shapeof (x).size () : -1;
}

int64_t
yo_dim (const yo_kern_t *f, yo_val_t v, int i)
{
    return i >= 0 && i < yo_rank (f, v) ? shapeof (peek (f, v).v)[i] : -1;
}

int
yo_axesof (const yo_kern_t *f, yo_val_t v, int most, yo_val_t *axes)
{
    Value x = peek (f, v).v;

    if (!x)
        return -1;

    auto &vals = f->body->vals;
    int count = 0;

    for (AxisOp axis : get_axes (x))
    {
        auto *found = llvm::find_if (vals, [&] (const yo_value_t &known)
                                     { return known.v == axis; });

        /* An axis that yo_select or its like made for itself is bound.  */
        if (found == vals.end ())
            continue;

        if (count < most)
            axes[count]
                = { f->body->tag << idbits | uint32_t (found - vals.begin ()) };

        count++;
    }

    return count;
}

/* Functions.  */

/* Return a new kernel or function with an empty body, or NULL.  */
static yo_kern_t *
newkern (yo_ctx_t *c, const char *name, bool iskernel)
{
    yo_kern_t *f = yo_knew (c, name);

    if (!f)
        return nullptr;

    yo_body_t &k = *(f->body = new yo_body_t (yo_irof (c), iskernel));

    auto func = func::FuncOp::create (k.b, k.loc, iskernel ? "k0" : "d0",
                                      k.b.getFunctionType ({}, {}));

    k.func = func;
    k.block = func.addEntryBlock ();
    k.b.setInsertionPointToEnd (k.block);

    /* No value has the id 0.  */
    k.vals.push_back ({});

    return f;
}

yo_kern_t *
yo_kernel (yo_ctx_t *c, const char *name)
{
    return newkern (c, name, true);
}

yo_kern_t *
yo_func (yo_ctx_t *c, const char *name)
{
    return newkern (c, name, false);
}

void
yo_bodyfree (yo_kern_t *f)
{
    f->body->func->erase ();
    delete f->body;
}

/* Add the terminator.  */
static void
finish (yo_body_t &k, ValueRange results)
{
    func::ReturnOp::create (k.b, k.loc, results);
    k.func.setType (k.b.getFunctionType (k.block->getArgumentTypes (),
                                         results.getTypes ()));
}

int
yo_kclose (yo_kern_t *f)
{
    yo_body_t &k = *f->body;

    if (!k.isclosed && !k.open.empty ())
        fail (f, "a loop or a condition of the kernel has no end");
    else if (!k.isclosed && !k.iskernel && !k.result)
        fail (f, "the function has no result");

    /* The launch finds dynamic lengths in the shapes of the buffers.  */
    llvm::SmallBitVector found (f->ndyn);

    for (const yo_arginfo_t &arg : k.args)
        for (int64_t n : ArrayRef (arg.dims, arg.rank))
            if (yo_isdyn (n))
                found.set (yo_dynindex (n));

    if (!found.all ())
        fail (f, "no argument has the dynamic length %d",
              found.find_first_unset ());

    if (!k.fault.empty ())
        return yo_fail ("%s%s%s", f->name, *f->name ? ": " : "",
                        k.fault.c_str ());

    /* A kernel returns what its arguments contain in the end.  */
    if (!k.isclosed && k.iskernel)
        finish (k, ArrayRef (k.places).take_front (f->nargs));

    k.isclosed = true;

    return 0;
}

/* Return whether F can use the length N.  */
static bool
islength (yo_kern_t *f, int64_t n)
{
    /* The difference of two dynamic lengths is a multiple of the step.  */
    if (!yo_isdyn (n))
        return n > 0 && n < yo_dynstep / 2;

    return yo_dynindex (n) >= 0 && yo_dynindex (n) < f->ndyn;
}

/* Return the element type TYPE, or null after a mistake.  */
static Type
elementtype (yo_kern_t *f, yo_type_t type)
{
    Type element = converttype (&f->body->ir.mlir, type);

    if (!element)
        fail (f, "0x%x is not a type of elements", type);

    return element;
}

/* Return the type of a tensor of F, or null after a mistake.  */
static RankedTensorType
tensortype (yo_kern_t *f, yo_type_t type, int rank, const int64_t *shape)
{
    Type element = elementtype (f, type);

    if (!element)
        return {};

    if (rank < 0 || rank > yo_maxrank)
    {
        fail (f, "a tensor cannot have %d dimensions", rank);

        return {};
    }

    ArrayRef dims (shape, rank);

    if (!llvm::all_of (dims, [&] (int64_t n) { return islength (f, n); })
        || !yo_shapesize (type, rank, shape))
    {
        fail (f, "a dimension is not positive, or the tensor is too large");

        return {};
    }

    return get_tensor_type (dims, element);
}

yo_val_t
yo_argv (yo_kern_t *f, yo_type_t type, int rank, const int64_t *shape)
{
    if (!isopen (f))
        return {};

    yo_body_t &k = *f->body;
    RankedTensorType tensor = tensortype (f, type, rank, shape);

    if (!tensor)
        return {};

    if (k.places.size () > k.args.size ())
        return fail (f, "arguments have to come before variables");

    if (!k.open.empty ())
        return fail (f, "arguments have to come before loops and conditions");

    yo_arginfo_t &arg = k.args.emplace_back ();

    arg.type = type;
    arg.rank = rank;
    std::copy_n (shape, rank, arg.dims);
    f->args = k.args.data ();
    f->nargs++;

    if (k.iskernel)
        return addplace (f, type, k.block->addArgument (tensor, k.loc));

    /* Functions take single elements as scalars.  */
    Type whole = tensor;

    return add (
        f, type,
        k.block->addArgument (rank ? whole : tensor.getElementType (), k.loc));
}

yo_val_t
yo_varv (yo_kern_t *f, yo_type_t type, int rank, const int64_t *shape)
{
    if (!iskernel (f, "variables"))
        return {};

    yo_body_t &k = *f->body;
    RankedTensorType tensor = tensortype (f, type, rank, shape);

    if (!tensor)
        return {};

    if (!k.open.empty ())
        return fail (f,
                     "variables have to come before the loops that use them");

    return addplace (f, type, EmptyOp::create (k.b, k.loc, tensor));
}

/* Return the elements DATA, of which each takes BITS bits.  */
static DenseElementsAttr
getelements (RankedTensorType tensor, unsigned bits, const void *data)
{
    auto *bytes = static_cast<const char *> (data);
    size_t count = tensor.getNumElements ();
    Type element = tensor.getElementType ();
    auto real = dyn_cast<FloatType> (element);

    unsigned width
        = isa<IndexType> (element) ? 64 : element.getIntOrFloatBitWidth ();

    if (bits >= 8 && bits == width && !isa<IndexType> (element))
        return DenseElementsAttr::getFromRawBuffer (
            tensor, ArrayRef (bytes, count * bits / 8));

    SmallVector<APInt> ints;
    SmallVector<APFloat> reals;

    for (size_t i = 0; i < count; i++)
    {
        uint64_t words[2] = { 0, 0 };

        memcpy (words, bytes + i * bits / 8, std::max (bits / 8, 1u));
        words[0] >>= i * bits % 8;

        APInt v = APInt (128, words).trunc (width);

        if (real)
            reals.push_back (APFloat (real.getFloatSemantics (), v));
        else
            ints.push_back (v);
    }

    return real ? DenseElementsAttr::get (tensor, reals)
                : DenseElementsAttr::get (tensor, ints);
}

/* Add the number or the numbers ATTR.  */
static yo_val_t
addconst (yo_kern_t *f, yo_type_t type, TypedAttr attr)
{
    OpBuilder b = atstart (f);

    return add (f, type, ConstOp::create (b, f->body->loc, attr));
}

yo_val_t
yo_datav (yo_kern_t *f, const void *data, yo_type_t type, int rank,
          const int64_t *shape)
{
    if (!isopen (f))
        return {};

    RankedTensorType tensor = tensortype (f, type, rank, shape);

    if (!tensor)
        return {};

    if (!data)
        return fail (f, "a constant needs data");

    if (!tensor.hasStaticShape ())
        return fail (f, "a constant needs known lengths");

    return addconst (f, type, getelements (tensor, yo_typebits (type), data));
}

yo_val_t
yo_int (yo_kern_t *f, yo_type_t type, int64_t n)
{
    Type element = isopen (f) ? elementtype (f, type) : Type ();

    if (!element)
        return {};

    if (isa<FloatType> (element))
        return addconst (f, type, FloatAttr::get (element, n));

    if (isa<IndexType> (element))
        return addconst (f, type, IntegerAttr::get (element, n));

    APInt bits = APInt (64, n, true).sextOrTrunc (yo_width (type));

    return addconst (f, type, IntegerAttr::get (element, bits));
}

yo_val_t
yo_real (yo_kern_t *f, yo_type_t type, double n)
{
    Type element = isopen (f) ? elementtype (f, type) : Type ();

    if (!element)
        return {};

    if (!isa<FloatType> (element))
        return fail (f, "a number with a fraction needs a type of floats");

    return addconst (f, type, FloatAttr::get (element, n));
}

yo_val_t
yo_num (yo_kern_t *f, yo_val_t v, double n)
{
    if (!isopen (f) || !find (f, v))
        return {};

    yo_type_t type = yo_typeof (f, v);

    /* This also refuses what does not fit into 64 bits.  */
    if (isfloat (type) || n != trunc (n) || fabs (n) >= 0x1p63)
        return yo_real (f, type, n);

    return yo_int (f, type, n);
}

/* Return an axis of the length N, which is valid.  */
static AxisOp
newaxis (yo_kern_t *f, int64_t n)
{
    OpBuilder b = atstart (f);

    return AxisOp::create (b, f->body->loc, f->body->ir.naxes++, n);
}

yo_val_t
yo_axis (yo_kern_t *f, int64_t n)
{
    if (!isopen (f))
        return {};

    if (!islength (f, n))
        return fail (f, "an axis needs a positive length");

    return add (f, yo_index, newaxis (f, n));
}

int64_t
yo_dyn (yo_kern_t *f)
{
    if (!iskernel (f, "dynamic lengths"))
        return 0;

    if (f->ndyn < yo_maxdyn)
        return yo_dynsize (f->ndyn++);

    fail (f, "a kernel cannot have more dynamic lengths");

    return 0;
}

yo_val_t
yo_len (yo_kern_t *f, int64_t n)
{
    if (!isopen (f))
        return {};

    if (!islength (f, n))
        return fail (f, "this is not a length of the kernel");

    if (!yo_isdyn (n))
        return yo_int (f, yo_index, n);

    OpBuilder b = atstart (f);

    return add (f, yo_index, SizeOp::create (b, f->body->loc, n));
}

void
yo_return (yo_kern_t *f, yo_val_t v)
{
    Value result = isopen (f) ? use (f, v) : Value ();

    if (!result)
        return;

    if (f->body->iskernel)
        fail (f, "a kernel has no result; store into its arguments");
    else if (f->body->result)
        fail (f, "a function has only one result");
    else if (!get_axes (result).empty ())
        fail (f, "the result depends on an axis; bind the axis first");
    else
    {
        finish (*f->body, result);
        f->body->result = yo_typeof (f, v);
    }
}

/* Return a mistake in a call of the kernel F by another one, or NULL.  */
static const char *
findmistake (const yo_kern_t *f)
{
    if (f->ndyn)
        return "a kernel with dynamic lengths is launched, not called";

    for (int i = 0; i < f->nargs; i++)
        if (f->args[i].isout != (i == f->nargs - 1))
            return "only a kernel that stores into its last argument, and no "
                   "other, can be called";

    return f->nargs ? nullptr : "a kernel without arguments cannot be called";
}

yo_val_t
yo_callv (yo_kern_t *f, yo_kern_t *callee, int count, const yo_val_t *args)
{
    values_t in;

    if (!isopen (f) || !useall (f, count, args, in))
        return {};

    if (!callee || !callee->body)
        return fail (f, "a call needs a function");

    yo_body_t &g = *callee->body;

    if (callee == f)
        return fail (f, "a function cannot call itself");

    if (g.iskernel)
        if (const char *mistake = findmistake (callee))
            return fail (f, "%s", mistake);

    if (callee->c != f->c)
        return fail (f, "the function belongs to another context");

    if (yo_kclose (callee))
        return fail (f, "%s", g.fault.c_str ());

    int want = callee->nargs - g.iskernel;

    if (count != want)
        return fail (f, "the function takes %d arguments, not %d", want, count);

    OpBuilder &b = f->body->b;

    for (int i = 0; i < count; i++)
    {
        Type type = g.block->getArgument (i).getType ();
        auto whole = dyn_cast<RankedTensorType> (type);

        /* Kernels have single elements in memory.  */
        if (whole && !whole.getRank ()
            && in[i].getType () == whole.getElementType ())
            in[i] = StoreOp::create (b, f->body->loc, in[i],
                                     EmptyOp::create (b, f->body->loc, whole),
                                     ValueRange{});

        if (in[i].getType () != type)
            return fail (f, "argument %d has the wrong type or shape", i);
    }

    yo_type_t type = g.result;

    if (g.iskernel)
    {
        auto tensor
            = cast<RankedTensorType> (g.block->getArgument (count).getType ());

        in.push_back (EmptyOp::create (b, f->body->loc, tensor));
        type = callee->args[count].type;
    }

    /* The function becomes a part of this one.  */
    IRMapping now;

    now.map (g.block->getArguments (), in);

    for (Operation &op : g.block->without_terminator ())
        b.clone (op, now);

    Value result = g.block->getTerminator ()->getOperands ().back ();

    return add (f, type, now.lookupOrDefault (result));
}

int
yo_ktext (yo_kern_t *f, yo_writer_t write, void *user)
{
    std::string text;

    if (!f || !f->body)
        return yo_fail ("a loaded kernel has no text");

    llvm::raw_string_ostream (text) << *f->body->func;

    if (write (user, text.data (), text.size ()))
        return yo_fail ("the text could not be written");

    return 0;
}

/* Loops and conditions.  */

/* Return the condition COND, which is a single number, or null after a
   mistake.  */
static Value
condition (yo_kern_t *f, yo_val_t cond)
{
    Value v = use (f, cond);

    if (!v
        || (yo_typeof (f, cond) == yo_bool && !isa<ShapedType> (v.getType ())))
        return v;

    fail (f, "a condition needs to be a single bool");

    return {};
}

/* The same for a block, where it is the same for all axes.  */
static Value
blockcondition (yo_kern_t *f, yo_val_t cond)
{
    Value v = condition (f, cond);

    if (!v || get_axes (v).empty ())
        return v;

    fail (f, "the condition of a block needs to be a single bool");

    return {};
}

/* Return the scalar V as a tensor, which is how conditions get to the program
   that launches the steps.  */
static Value
astensor (yo_body_t &k, Value v)
{
    return BindOp::create (k.b, k.loc, RankedTensorType::get ({}, v.getType ()),
                           v, ValueRange{});
}

/* Compute V again with the values that NOW has for others.  Return V itself if
   it depends on none of them.  */
static Value
repeat (yo_body_t &k, Value v, IRMapping &now)
{
    Operation *op = v.getDefiningOp ();
    bool changed = false;

    if (now.contains (v))
        return now.lookup (v);

    if (op && !isa<ForOp, IfOp> (op))
        for (Value operand : op->getOperands ())
            changed |= repeat (k, operand, now) != operand;

    if (changed)
        k.b.clone (*op, now);
    else
        now.map (v, v);

    return now.lookup (v);
}

/* Return A and B, or B alone if A is null.  */
static Value
both (yo_body_t &k, Value a, Value b)
{
    return a ? AndOp::create (k.b, k.loc, a.getType (), a, b) : b;
}

/* Begin a loop of at most N iterations.  With COND, it only begins if this is
   1, and goes on while the same condition holds.  */
static yo_val_t
addloop (yo_kern_t *f, int64_t n, Value cond)
{
    yo_body_t &k = *f->body;

    yo_val_t last = {};

    /* The count of a loop is known, so a dynamic one becomes a condition.  */
    if (yo_isdyn (n))
    {
        last = yo_len (f, n);

        Value any
            = blockcondition (f, yo_lt (f, yo_int (f, yo_index, 0), last));

        if (!any)
            return {};

        cond = both (k, cond, any);
        n = INT64_MAX;
    }

    if (n < 0 || (n >= yo_dynstep / 2 && n < INT64_MAX))
        return fail (f, "a loop cannot run %" PRId64 " times", n);

    if (k.open.size () == yo_maxdepth)
        return fail (f, "there are too many loops in each other");

    /* Any place may change in the loop.  Those that do not are removed after
       lowering.  */
    auto loop = ForOp::create (k.b, k.loc, n, k.places,
                               cond ? astensor (k, cond) : Value ());

    Block &body = loop.getBody ().front ();

    k.open.push_back ({ loop, cond, k.places, {} });

    k.b.setInsertionPointToEnd (&body);
    llvm::copy (body.getArguments ().drop_front (), k.places.begin ());

    yo_val_t step = add (f, yo_index, body.getArgument (0));

    k.open.back ().step = step;
    k.open.back ().last = last;

    return step;
}

yo_val_t
yo_loop (yo_kern_t *f, int64_t n)
{
    return iskernel (f, "loops") ? addloop (f, n, {}) : yo_val_t{};
}

/* Return whether V is computed from memory of F as it is now.  */
static bool
readsmemory (yo_kern_t *f, Value v)
{
    llvm::SetVector<Value> parts;

    parts.insert (v);

    for (size_t i = 0; i < parts.size (); i++)
    {
        if (llvm::is_contained (f->body->places, parts[i]))
            return true;

        if (Operation *op = parts[i].getDefiningOp ())
            parts.insert_range (op->getOperands ());
    }

    return false;
}

yo_val_t
yo_while (yo_kern_t *f, yo_val_t cond, int64_t most)
{
    Value first = iskernel (f, "loops") ? blockcondition (f, cond) : Value ();

    if (!first)
        return {};

    /* Such a loop would never end.  */
    if (!readsmemory (f, first))
        return fail (f, "the condition of a loop does not depend on the "
                        "present value of any memory");

    return addloop (f, most, first);
}

/* Return the innermost block if it is a loop, or else a condition.  */
static yo_frame_t *
innermost (yo_kern_t *f, bool isloop)
{
    if (!isopen (f))
        return nullptr;

    auto &open = f->body->open;

    if (!open.empty () && isa<ForOp> (open.back ().op) == isloop)
        return &open.back ();

    if (isloop)
        fail (f, "there is no loop to end");
    else
        fail (f, "there is no condition to end or to continue");

    return nullptr;
}

/* End the loop O of F, which goes on while NEXT is 1, or for all its iterations
   if NEXT is null.  */
static void
finishloop (yo_kern_t *f, yo_frame_t &o, Value next)
{
    yo_body_t &k = *f->body;
    auto loop = llvm::cast<ForOp> (o.op);

    if (o.last.id)
    {
        yo_val_t count = yo_add (f, o.step, yo_int (f, yo_index, 1));

        next = both (k, next, blockcondition (f, yo_lt (f, count, o.last)));
    }

    if (o.cond)
    {
        IRMapping now;

        now.map (o.before, k.places);

        next = both (k, next, repeat (k, o.cond, now));
    }

    values_t last = llvm::to_vector (k.places);

    if (next)
    {
        last.push_back (astensor (k, next));
        loop.setTested (true);
    }

    YieldOp::create (k.b, k.loc, last);
    k.b.setInsertionPointAfter (loop);
    llvm::copy (loop.getResults (), k.places.begin ());
    k.open.pop_back ();
}

void
yo_endloop (yo_kern_t *f)
{
    if (yo_frame_t *o = innermost (f, true))
        finishloop (f, *o, {});
}

void
yo_endwhile (yo_kern_t *f, yo_val_t cond)
{
    yo_frame_t *o = innermost (f, true);

    if (!o)
        return;

    if (Value next = blockcondition (f, cond))
        finishloop (f, *o, next);
}

void
yo_if (yo_kern_t *f, yo_val_t cond)
{
    Value v = iskernel (f, "conditions") ? blockcondition (f, cond) : Value ();

    if (!v)
        return;

    yo_body_t &k = *f->body;
    auto branch = IfOp::create (k.b, k.loc, astensor (k, v),
                                TypeRange (ValueRange (k.places)));

    k.b.setInsertionPointToEnd (&branch.getThen ().front ());
    k.open.push_back ({ branch, {}, k.places, {} });
}

void
yo_else (yo_kern_t *f)
{
    yo_frame_t *o = innermost (f, false);

    if (!o)
        return;

    if (o->haselse)
    {
        fail (f, "a condition has only one other block");

        return;
    }

    yo_body_t &k = *f->body;

    o->haselse = true;
    o->then = std::move (k.places);
    k.places = std::move (o->before);
    k.b.setInsertionPointToEnd (&llvm::cast<IfOp> (o->op).getElse ().front ());
}

void
yo_endif (yo_kern_t *f)
{
    yo_frame_t *o = innermost (f, false);

    if (!o)
        return;

    if (!o->haselse)
        yo_else (f);

    yo_body_t &k = *f->body;
    auto branch = llvm::cast<IfOp> (o->op);

    YieldOp::create (k.b, k.loc, k.places);
    k.b.setInsertionPointToEnd (&branch.getThen ().front ());
    YieldOp::create (k.b, k.loc, o->then);
    k.b.setInsertionPointAfter (branch);
    llvm::copy (branch.getResults (), k.places.begin ());
    k.open.pop_back ();
}

/* Operations on elements.  */

/* Return the tensor with the shape of LIKE that contains the scalar V
   everywhere.  */
static Value
spread (yo_kern_t *f, Value v, RankedTensorType like)
{
    values_t axes;

    for (int64_t n : get_lengths (like))
        axes.push_back (newaxis (f, n));

    return BindOp::create (f->body->b, f->body->loc, like.clone (v.getType ()),
                           v, axes);
}

/* Add the operation NAME on IN, whose result has the element type TYPE.  With
   ISALL, all its operands need the same shape.  */
static yo_val_t
addop (yo_kern_t *f, StringRef name, yo_type_t type, values_t &in,
       bool isall = false)
{
    yo_body_t &k = *f->body;
    RankedTensorType shaped;

    for (Value v : in)
    {
        auto tensor = dyn_cast<RankedTensorType> (v.getType ());

        if (tensor && shaped && get_lengths (tensor) != get_lengths (shaped))
            return fail (f, "two tensors have different shapes");

        if (tensor)
            shaped = tensor;
    }

    for (Value &v : in)
    {
        if (!shaped || isa<ShapedType> (v.getType ()))
            continue;

        if (!get_axes (v).empty ())
            return fail (f, "a scalar that depends on axes is used with a "
                            "tensor; use an element of the tensor");

        if (isall)
            v = spread (f, v, shaped);
    }

    Type element = converttype (&k.ir.mlir, type);

    if (shaped)
        element = shaped.clone (element);

    OperationState state (k.loc, name, in, element);

    return addchecked (f, type, k.b.create (state)->getResult (0));
}

/* The names of the operations.  */
#define x(name) "yo." #name,
static constexpr StringLiteral unops[] = { yo_unops (x) };
static constexpr StringLiteral binops[] = { yo_binops (x) };
#undef x

yo_val_t
yo_unary (yo_kern_t *f, yo_unop_t op, yo_val_t a)
{
    values_t in;

    if (!isopen (f) || !useall (f, 1, &a, in))
        return {};

    if (op < 0 || op >= std::size (unops))
        return fail (f, "there is no unary operation %d", op);

    yo_type_t type = yo_typeof (f, a);

    if (op >= yo_op_isnan)
        type = yo_bool;

    return addop (f, unops[op], type, in);
}

/* Divide A by B and round down.  Return the quotient, or the rest with ISREST.
   Both have the type TYPE, and are IN.  */
static yo_val_t
floordiv (yo_kern_t *f, yo_type_t type, yo_val_t a, yo_val_t b,
          const values_t &in, bool isrest)
{
    if (isfloat (type) && !isrest)
        return yo_floor (f, yo_div (f, a, b));

    /* Rounding to zero is the same without negative numbers.  */
    bool isplain = type == yo_index ? is_natural (in[0]) && is_natural (in[1])
                                    : type >> 24 == 1;

    if (isplain)
        return isrest ? yo_rem (f, a, b) : yo_div (f, a, b);

    auto known = getConstantIntValue (in[1]);

    if (type >> 24 == 2 && known && *known > 0 && llvm::isPowerOf2_64 (*known))
        return isrest ? yo_and (f, a, yo_int (f, type, *known - 1))
                      : yo_shr (f, a, yo_int (f, type, llvm::Log2_64 (*known)));

    yo_val_t zero = yo_num (f, a, 0), rest = yo_rem (f, a, b);
    yo_val_t isleft = yo_ne (f, rest, zero);
    yo_val_t differs = yo_ne (f, yo_lt (f, rest, zero), yo_lt (f, b, zero));
    yo_val_t v = isrest ? rest : yo_div (f, a, b);
    yo_val_t moved
        = isrest ? yo_add (f, v, b) : yo_sub (f, v, yo_num (f, v, 1));

    return yo_select (f, yo_and (f, isleft, differs), moved, v);
}

yo_val_t
yo_binary (yo_kern_t *f, yo_binop_t op, yo_val_t a, yo_val_t b)
{
    const yo_val_t list[] = { a, b };
    values_t in;

    if (!isopen (f) || !useall (f, 2, list, in))
        return {};

    if (op < 0 || op >= std::size (binops))
        return fail (f, "there is no binary operation %d", op);

    yo_type_t type = yo_typeof (f, a);

    if (type != yo_typeof (f, b))
        return fail (f, "two operands have different types; cast one of them");

    if (op == yo_op_floordiv || op == yo_op_mod)
        return floordiv (f, type, a, b, in, op == yo_op_mod);

    if (op >= yo_op_eq)
        type = yo_bool;

    return addop (f, binops[op], type, in);
}

yo_val_t
yo_select (yo_kern_t *f, yo_val_t cond, yo_val_t a, yo_val_t b)
{
    const yo_val_t list[] = { cond, a, b };
    values_t in;

    if (!isopen (f) || !useall (f, 3, list, in))
        return {};

    yo_type_t type = yo_typeof (f, a);

    if (yo_typeof (f, cond) != yo_bool || type != yo_typeof (f, b))
        return fail (f, "a selection needs a bool and two equal types");

    return addop (f, "yo.select", type, in, true);
}

yo_val_t
yo_fma (yo_kern_t *f, yo_val_t a, yo_val_t b, yo_val_t c)
{
    const yo_val_t list[] = { a, b, c };
    values_t in;

    if (!isopen (f) || !useall (f, 3, list, in))
        return {};

    yo_type_t type = yo_typeof (f, a);

    if (!isfloat (type) || type != yo_typeof (f, b) || type != yo_typeof (f, c))
        return fail (f, "a fused product needs three floats of one type");

    return addop (f, "yo.fma", type, in, true);
}

yo_val_t
yo_cast (yo_kern_t *f, yo_val_t v, yo_type_t type)
{
    values_t in;

    if (!isopen (f) || !useall (f, 1, &v, in) || !elementtype (f, type))
        return {};

    return addop (f, "yo.cast", type, in);
}

yo_val_t
yo_bitcast (yo_kern_t *f, yo_val_t v, yo_type_t type)
{
    values_t in;

    if (!isopen (f) || !useall (f, 1, &v, in) || !elementtype (f, type))
        return {};

    yo_type_t from = yo_typeof (f, v);

    if (yo_width (type) != yo_width (from))
        return fail (f, "a cast of bits needs a type of the same width");

    if (type == yo_index || from == yo_index)
        return fail (f, "the bits of a position cannot be used; cast it");

    return addop (f, "yo.bits", type, in);
}

/* Loads and axes.  */

/* Note that the position I has to stay below N, if only the launch can check
   it.  */
static void
addlimit (yo_kern_t *f, Value i, int64_t n)
{
    auto &limits = f->body->limits;
    auto range = get_index_range (i);

    if (!range || (!yo_isdyn (range->hi) && !yo_isdyn (n)))
        return;

    for (const yo_limit_t &old : limits)
        if (old.last == range->hi && old.size == n)
            return;

    limits.push_back ({ range->hi, n });
}

yo_val_t
yo_loadv (yo_kern_t *f, yo_val_t a, int count, const yo_val_t *at)
{
    const yo_value_t *x = isopen (f) ? find (f, a) : nullptr;
    values_t in;

    if (!x)
        return {};

    yo_type_t type = x->type;
    Value all = whole (f, *x);

    if (!count)
        return add (f, type, all);

    if (!useplaces (f, count, at, in))
        return {};

    ArrayRef<int64_t> shape = shapeof (all);

    if (shape.size () != in.size ())
        return fail (f, "the tensor needs %zu positions, not %d", shape.size (),
                     count);

    for (auto [i, n] : llvm::zip (in, shape))
        addlimit (f, i, n);

    return addchecked (f, type,
                       LoadOp::create (f->body->b, f->body->loc, all, in));
}

yo_val_t
yo_bindv (yo_kern_t *f, yo_val_t v, int count, const yo_val_t *axes)
{
    values_t at;
    SmallVector<int64_t> shape;
    Value scalar = isopen (f) ? use (f, v) : Value ();

    if (!scalar || !useplaces (f, count, axes, at))
        return {};

    if (isa<ShapedType> (scalar.getType ()))
        return fail (f, "only a scalar can be bound to axes");

    for (Value x : at)
    {
        auto axis = x.getDefiningOp<AxisOp> ();

        if (!axis)
            return fail (f, "a value can only be bound to axes");

        shape.push_back (axis.getSize ());
    }

    for (AxisOp axis : get_axes (scalar))
        if (!llvm::is_contained (at, axis.getResult ()))
            return fail (f, "the value depends on an axis that is not bound");

    auto tensor = get_tensor_type (shape, scalar.getType ());

    return addchecked (
        f, yo_typeof (f, v),
        BindOp::create (f->body->b, f->body->loc, tensor, scalar, at));
}

/* Return whether numbers of a type can be combined by OP in any order.  */
static bool
isreduction (yo_binop_t op, yo_type_t type)
{
    static_assert (int (yo_op_add) == int (ReductionKind::Add)
                   && int (yo_op_mul) == int (ReductionKind::Mul)
                   && int (yo_op_min) == int (ReductionKind::Min)
                   && int (yo_op_max) == int (ReductionKind::Max)
                   && int (yo_op_and) == int (ReductionKind::And)
                   && int (yo_op_or) == int (ReductionKind::Or)
                   && int (yo_op_xor) == int (ReductionKind::Xor));

    return op >= 0 && op <= yo_op_xor && type != yo_index
           && (!isfloat (type) || op < yo_op_and);
}

yo_val_t
yo_reducev (yo_kern_t *f, yo_binop_t op, yo_val_t v, int count,
            const yo_val_t *axes)
{
    values_t at;
    Value scalar = isopen (f) ? use (f, v) : Value ();

    if (!scalar || !useplaces (f, count, axes, at))
        return {};

    if (isa<ShapedType> (scalar.getType ()))
        return fail (
            f, "a reduction needs a scalar; use an element of the tensor");

    if (!isreduction (op, yo_typeof (f, v)))
        return fail (f, "a reduction does not exist for its type");

    return addchecked (f, yo_typeof (f, v),
                       ReduceOp::create (f->body->b, f->body->loc,
                                         ReductionKind (op), scalar, at));
}

/* Stores.  */

/* A change of memory: store V at the positions AT of TO, or combine both by OP
   if ISUPDATE.  With COND, only do so where it is true.  */
struct change
{
    yo_val_t to, v;
    int count;
    const yo_val_t *at;
    bool isupdate;
    yo_binop_t op;
    const yo_val_t *cond;
};

typedef struct change change_t;

/* Return whether all axes of V are in the positions AT.  */
static bool
iscovered (Value v, ValueRange at)
{
    llvm::SmallPtrSet<Operation *, 8> have;

    for (Value i : at)
        for (AxisOp axis : get_axes (i))
            have.insert (axis);

    return llvm::all_of (get_axes (v),
                         [&] (AxisOp axis) { return have.contains (axis); });
}

/* Store the tensor or scalar V into all of the place NOW.  */
static void
storewhole (yo_kern_t *f, Value &now, Value v)
{
    auto want = llvm::cast<RankedTensorType> (now.getType ());
    auto have = dyn_cast<RankedTensorType> (v.getType ());

    if (have && get_lengths (have) != get_lengths (want))
        fail (f, "the value and its memory have different shapes");
    else if (!have && !get_axes (v).empty ())
        fail (f, "the value depends on an axis that the place does not have");
    else if (!have)
        now = spread (f, v, want);
    else if (llvm::is_contained (f->body->places, v))
        now = CopyOp::create (f->body->b, f->body->loc, v);
    else
        now = v;
}

/* Do C for some elements of the place NOW, which has the type TYPE.  */
static void
storepart (yo_kern_t *f, const change_t &c, yo_type_t type, Value &now)
{
    yo_body_t &k = *f->body;
    Value v = use (f, c.v), mask;
    values_t in;

    if (!v || !useplaces (f, c.count, c.at, in))
        return;

    if (shapeof (now).size () != in.size ())
    {
        fail (f, "the memory needs %zu positions, not %d",
              shapeof (now).size (), c.count);

        return;
    }

    if (isa<ShapedType> (v.getType ()))
    {
        fail (f, "a tensor does not fit into one element; use an element of "
                 "it");

        return;
    }

    if (c.cond && !(mask = condition (f, *c.cond)))
        return;

    bool covered = iscovered (v, in) && (!mask || iscovered (mask, in));

    if (!c.isupdate && !covered)
    {
        fail (f, "the value depends on an axis that the place does not have; "
                 "use a reduction or an update");

        return;
    }

    /* This also checks the positions.  */
    yo_val_t old = yo_loadv (f, c.to, c.count, c.at), fresh = c.v;

    if (!old.id)
        return;

    if (!covered || !is_distinct (in))
    {
        ReductionKindAttr kind;

        if (c.isupdate)
            kind = ReductionKindAttr::get (&k.ir.mlir, ReductionKind (c.op));

        Value next = UpdateOp::create (k.b, k.loc, now.getType (), kind, v, now,
                                       in, mask);

        if (addchecked (f, type, next).id)
            now = next;

        return;
    }

    /* Each index has a place of its own, so this is a load and a store.  */
    if (c.isupdate)
        fresh = yo_binary (f, c.op, old, fresh);

    if (c.cond)
        fresh = yo_select (f, *c.cond, fresh, old);

    if (Value all = use (f, fresh))
        now = StoreOp::create (k.b, k.loc, all, now, in);
}

/* Do C, or note why it is a mistake.  */
static void
apply (yo_kern_t *f, const change_t &c)
{
    const yo_value_t *to = isopen (f) ? find (f, c.to) : nullptr;

    if (!to || !find (f, c.v))
        return;

    yo_type_t type = to->type;
    int place = to->place;

    if (place < 0)
        fail (f, "only the memory of a kernel can be changed");
    else if (type != yo_typeof (f, c.v))
        fail (f, "a value has another type than its memory; cast it");
    else if (c.isupdate && !isreduction (c.op, type))
        fail (f, "an update does not exist for its type");
    else
    {
        Value &now = f->body->places[place];

        if (place < f->nargs)
            f->body->args[place].isout = 1;

        if (c.count || c.isupdate)
            storepart (f, c, type, now);
        else if (Value v
                 = use (f, c.cond ? yo_select (f, *c.cond, c.v, c.to) : c.v))
            storewhole (f, now, v);
    }
}

void
yo_storev (yo_kern_t *f, yo_val_t a, yo_val_t v, int count, const yo_val_t *at)
{
    apply (f, { a, v, count, at, false, {}, nullptr });
}

void
yo_storeifv (yo_kern_t *f, yo_val_t cond, yo_val_t a, yo_val_t v, int count,
             const yo_val_t *at)
{
    apply (f, { a, v, count, at, false, {}, &cond });
}

void
yo_updatev (yo_kern_t *f, yo_binop_t op, yo_val_t a, yo_val_t v, int count,
            const yo_val_t *at)
{
    apply (f, { a, v, count, at, true, op, nullptr });
}

void
yo_updateifv (yo_kern_t *f, yo_binop_t op, yo_val_t cond, yo_val_t a,
              yo_val_t v, int count, const yo_val_t *at)
{
    apply (f, { a, v, count, at, true, op, &cond });
}
