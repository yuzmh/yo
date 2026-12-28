/* fn.cc - Builds kernels and functions.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "body.h"
#include "ir/ir.h"
#include "llvm/ADT/SmallBitVector.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "pass/pass.h"

using namespace mlir;
using namespace yo;

/* Contexts and types.  */

yo_ir::yo_ir () : mlir (get_dialects (), MLIRContext::Threading::DISABLED)
{
    mlir.loadDialect<YoDialect> ();
    module = ModuleOp::create (UnknownLoc::get (&mlir));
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

static Type
convert_type (MLIRContext *c, yo_type_t type)
{
    unsigned width = yo_width (type);

    if (!yo_typebits (type))
        return {};

    switch (type)
    {
#define x(name, kind)                                                          \
    case yo_##name:                                                            \
        return kind::get (c);
        x (index, IndexType) x (bf16, BFloat16Type) x (f16, Float16Type)
            x (f32, Float32Type) x (f64, Float64Type) x (f80, Float80Type)
                x (f128, Float128Type) x (f8e5m2, Float8E5M2Type)
                    x (f8e4m3, Float8E4M3Type) x (f8e3m4, Float8E3M4Type)
                        x (f8e4m3fn, Float8E4M3FNType) x (f8e5m2fnuz,
                                                          Float8E5M2FNUZType)
                            x (f8e4m3fnuz, Float8E4M3FNUZType)
                                x (f8e4m3b11fnuz, Float8E4M3B11FNUZType)
                                    x (f8e8m0fnu, Float8E8M0FNUType)
                                        x (f6e3m2fn, Float6E3M2FNType)
                                            x (f6e2m3fn, Float6E2M3FNType)
                                                x (f4e2m1fn, Float4E2M1FNType)
#undef x
                                                    default
            : return IntegerType::get (c, width,
                                       type >> 24 == 1 ? IntegerType::Unsigned
                                                       : IntegerType::Signed);
    }
}

static bool
isfloat (yo_type_t type)
{
    return type >> 24 > 2 && type != yo_index;
}

bool
yo_typeok (yo_ctx_t *c, yo_type_t type)
{
    return is_supported (c->dev->target,
                         convert_type (&yo_irof (c).mlir, type));
}

/* Mistakes.  Later ones often follow from the first, which is kept.  */

static yo_val_t
fail (yo_fn_t *f, const char *format, ...)
{
    va_list args;

    va_start (args, format);
    yo_failv (format, args);
    va_end (args);

    if (f->body->fault.empty ())
        f->body->fault = yo_error ();

    return {};
}

/* Return whether something can be added to F.  */
static bool
isopen (yo_fn_t *f)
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
iskernel (yo_fn_t *f, const char *what)
{
    if (!isopen (f))
        return false;

    if (!f->body->iskernel)
        fail (f, "only a kernel has %s", what);

    return f->body->iskernel;
}

/* Values.  The upper bits of an id tell the function.  */

#define idbits 24

static yo_val_t
add (yo_fn_t *f, yo_type_t type, Value v, int32_t place = -1)
{
    yo_body_t &k = *f->body;

    if (k.vals.size () >> idbits)
        return fail (f, "a function has too many values");

    k.vals.push_back ({ v, type, place });

    return { uint32_t (k.tag) << idbits | uint32_t (k.vals.size () - 1) };
}

static yo_val_t
addplace (yo_fn_t *f, yo_type_t type, Value v)
{
    f->body->places.push_back (v);

    return add (f, type, v, int32_t (f->body->places.size () - 1));
}

/* Add V, unless its operation is not valid.  */
static yo_val_t
addchecked (yo_fn_t *f, yo_type_t type, Value v)
{
    std::string text;

    ScopedDiagnosticHandler catcher (v.getContext (),
                                     [&] (Diagnostic &problem)
                                     {
                                         if (problem.getSeverity ()
                                             == DiagnosticSeverity::Error)
                                             text = problem.str ();

                                         return success ();
                                     });

    if (Operation *op = v.getDefiningOp (); op && failed (verify (op)))
        return fail (f, "%s", text.c_str ());

    return add (f, type, v);
}

/* Return what V is now, or null.  */
static Value
whole (yo_fn_t *f, const yo_value_t &v)
{
    return v.place < 0 ? v.v : f->body->places[size_t (v.place)];
}

/* Return the value V of F, or NULL after a mistake.  */
static const yo_value_t *
find (yo_fn_t *f, yo_val_t v)
{
    yo_body_t &k = *f->body;
    uint32_t i = v.id & ((1u << idbits) - 1);

    if (!v.id && k.fault.empty ())
        fail (f, "a value is missing");

    if (!v.id)
        return nullptr;

    if (v.id >> idbits != k.tag || i >= k.vals.size ())
        return fail (f, "a value belongs to another function"), nullptr;

    Region *here = k.b.getInsertionBlock ()->getParent ();

    if (!whole (f, k.vals[i]).getParentRegion ()->isAncestor (here))
        return fail (f,
                     "a value of a loop or a condition is used after its end"),
               nullptr;

    return &k.vals[i];
}

/* Return V as operations use it, or null after a mistake.  A tensor with a
   single element is like a scalar.  */
static Value
use (yo_fn_t *f, yo_val_t v)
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

/* Append the COUNT values IN to OUT.  */
static bool
useall (yo_fn_t *f, int count, const yo_val_t *in, SmallVectorImpl<Value> &out,
        bool ispositions)
{
    for (int i = 0; i < count; i++)
    {
        Value v = use (f, in[i]);

        if (!v)
            return false;

        if (ispositions && !isa<IndexType> (v.getType ()))
            return fail (f, "a position needs the type of an index; cast it"),
                   false;

        out.push_back (v);
    }

    return true;
}

static ArrayRef<int64_t>
shapeof (Value v)
{
    Type ty = v.getType ();

    return isa<ShapedType> (ty) ? get_lengths (ty) : ArrayRef<int64_t> ();
}

/* Return a builder at the start, whose operations can be used everywhere.  */
static OpBuilder
atstart (yo_fn_t *f)
{
    return OpBuilder::atBlockBegin (f->body->block);
}

yo_type_t
yo_typeof (yo_fn_t *f, yo_val_t v)
{
    uint32_t i = v.id & ((1u << idbits) - 1);

    return v.id && f->body && i < f->body->vals.size () ? f->body->vals[i].type
                                                        : 0;
}

int
yo_rank (yo_fn_t *f, yo_val_t v)
{
    if (!yo_typeof (f, v))
        return -1;

    return int (shapeof (f->body->vals[v.id & ((1u << idbits) - 1)].v).size ());
}

int64_t
yo_dim (yo_fn_t *f, yo_val_t v, int i)
{
    if (i < 0 || i >= yo_rank (f, v))
        return -1;

    return shapeof (f->body->vals[v.id & ((1u << idbits) - 1)].v)[size_t (i)];
}

/* Functions.  */

static yo_fn_t *
addfn (yo_ctx_t *c, const char *name, bool iskernel)
{
    yo_ir_t &ir = yo_irof (c);
    yo_fn_t *f = yo_fnnew (c, name);

    if (!f)
        return nullptr;

    yo_body_t &k = *(f->body = new yo_body_t (ir, iskernel));
    std::string symbol = "f" + std::to_string (ir.nfns);
    Location loc = k.b.getUnknownLoc ();

    k.tag = uint8_t (ir.nfns++ % 255 + 1);
    k.b.setInsertionPointToEnd (ir.module->getBody ());

    if (iskernel)
        k.func = KernOp::create (k.b, loc, symbol);
    else
        k.func = DefOp::create (k.b, loc, symbol);

    k.block = &k.func.getFunctionBody ().front ();
    k.b.setInsertionPointToEnd (k.block);
    k.vals.push_back ({});

    return f;
}

yo_fn_t *
yo_kernel (yo_ctx_t *c, const char *name)
{
    return addfn (c, name, true);
}

yo_fn_t *
yo_func (yo_ctx_t *c, const char *name)
{
    return addfn (c, name, false);
}

void
yo_bodyfree (yo_fn_t *f)
{
    f->body->func->erase ();
    delete f->body;
}

/* Add the terminator.  */
static void
finish (yo_body_t &k, ValueRange results)
{
    RetOp::create (k.b, k.func.getLoc (), results);
    k.func.setType (k.b.getFunctionType (k.block->getArgumentTypes (),
                                         results.getTypes ()));
}

int
yo_fnclose (yo_fn_t *f)
{
    yo_body_t &k = *f->body;

    if (!k.isclosed && !k.open.empty ())
        fail (f, "a loop or a condition of the kernel has no end");
    else if (!k.isclosed && !k.iskernel && !k.result)
        fail (f, "the function has no result");

    /* The launch finds dynamic lengths in the shapes of the buffers.  */
    llvm::SmallBitVector found (f->ndyn);

    for (yo_arginfo_t &arg : MutableArrayRef (f->args, f->nargs))
        for (int64_t n : ArrayRef (arg.dims, arg.rank))
            if (yo_isdyn (n))
                found.set (yo_dynindex (n));

    if (!found.all ())
        fail (f, "no argument has the dynamic length %d",
              found.find_first_unset ());

    if (!k.fault.empty ())
        return f->name ? yo_fail ("%s: %s", f->name, k.fault.c_str ())
                       : yo_fail ("%s", k.fault.c_str ());

    /* A kernel returns what its arguments contain in the end.  */
    if (!k.isclosed && k.iskernel)
        finish (k, ArrayRef (k.places).take_front (f->nargs));

    k.isclosed = true;

    return 0;
}

/* Return whether F can use the length N.  */
static bool
islength (yo_fn_t *f, int64_t n)
{
    return n > 0 || (yo_isdyn (n) && yo_dynindex (n) < f->ndyn);
}

/* Return the type of a tensor of F, or null after a mistake.  */
static RankedTensorType
tensortype (yo_fn_t *f, yo_type_t type, int rank, const int64_t *shape)
{
    Type element = convert_type (&f->body->ir.mlir, type);

    ArrayRef<int64_t> dims (shape, size_t (rank));

    if (!element)
        fail (f, "0x%x is not a type of elements", type);
    else if (rank < 0 || rank > yo_maxrank)
        fail (f, "a tensor cannot have %d dimensions", rank);
    else if (!llvm::all_of (dims, [&] (int64_t n) { return islength (f, n); })
             || !yo_shapesize (type, rank, shape))
        fail (f, "a dimension is not positive, or the tensor is too large");
    else
        return get_tensor_type (dims, element);

    return {};
}

yo_val_t
yo_argv (yo_fn_t *f, yo_type_t type, int rank, const int64_t *shape)
{
    if (!isopen (f))
        return {};

    yo_body_t &k = *f->body;
    RankedTensorType tensor = tensortype (f, type, rank, shape);

    if (!tensor)
        return {};

    if (k.places.size () > f->nargs)
        return fail (f, "arguments have to come before variables");

    if (!k.open.empty ())
        return fail (f, "arguments have to come before loops and conditions");

    /* There is room up to the next power of two.  */
    if (!(f->nargs & (f->nargs - 1)))
    {
        size_t room = f->nargs ? 2 * size_t (f->nargs) : 1;
        void *more = realloc (f->args, room * sizeof *f->args);

        if (!more)
            return fail (f, "there is no memory for an argument");

        f->args = static_cast<yo_arginfo_t *> (more);
    }

    yo_arginfo_t &arg = f->args[f->nargs++];

    arg = { type, uint16_t (rank), 0, {} };
    std::copy_n (shape, rank, arg.dims);

    /* Functions take single elements as scalars.  */
    bool isscalar = !k.iskernel && !rank;
    Value v = k.block->addArgument (
        isscalar ? tensor.getElementType () : Type (tensor), k.func.getLoc ());

    return k.iskernel ? addplace (f, type, v) : add (f, type, v);
}

yo_val_t
yo_varv (yo_fn_t *f, yo_type_t type, int rank, const int64_t *shape)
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

    return addplace (f, type, EmptyOp::create (k.b, k.func.getLoc (), tensor));
}

/* Return the elements DATA, of which each takes BITS bits.  */
static DenseElementsAttr
getelements (RankedTensorType ty, unsigned bits, const void *data)
{
    size_t count = size_t (ty.getNumElements ());
    auto *bytes = static_cast<const char *> (data);
    Type element = ty.getElementType ();

    if (element.isIntOrFloat () && bits >= 8
        && element.getIntOrFloatBitWidth () == bits)
        return DenseElementsAttr::getFromRawBuffer (
            ty, ArrayRef (bytes, count * bits / 8));

    auto real = dyn_cast<FloatType> (element);

    unsigned width
        = isa<IndexType> (element) ? 64 : element.getIntOrFloatBitWidth ();

    std::vector<APInt> ints;
    std::vector<APFloat> reals;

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

    return real ? DenseElementsAttr::get (ty, reals)
                : DenseElementsAttr::get (ty, ints);
}

yo_val_t
yo_datav (yo_fn_t *f, const void *data, yo_type_t type, int rank,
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

    OpBuilder b = atstart (f);

    return add (
        f, type,
        ConstOp::create (b, f->body->func.getLoc (),
                         getelements (tensor, yo_typebits (type), data)));
}

/* Return the number ATTR.  */
static yo_val_t
addnumber (yo_fn_t *f, yo_type_t type, TypedAttr attr)
{
    OpBuilder b = atstart (f);

    return add (f, type, ConstOp::create (b, f->body->func.getLoc (), attr));
}

yo_val_t
yo_int (yo_fn_t *f, yo_type_t type, int64_t n)
{
    if (!isopen (f))
        return {};

    Type ty = convert_type (&f->body->ir.mlir, type);

    if (!ty)
        return fail (f, "0x%x is not a type of elements", type);

    if (isa<FloatType> (ty))
        return addnumber (f, type, FloatAttr::get (ty, double (n)));

    if (isa<IndexType> (ty))
        return addnumber (f, type, IntegerAttr::get (ty, n));

    return addnumber (
        f, type,
        IntegerAttr::get (ty, APInt (64, uint64_t (n), true)
                                  .sextOrTrunc (ty.getIntOrFloatBitWidth ())));
}

yo_val_t
yo_real (yo_fn_t *f, yo_type_t type, double n)
{
    if (!isopen (f))
        return {};

    if (!yo_typebits (type) || !isfloat (type))
        return fail (f, "a number with a fraction needs a type of floats");

    return addnumber (
        f, type, FloatAttr::get (convert_type (&f->body->ir.mlir, type), n));
}

yo_val_t
yo_num (yo_fn_t *f, yo_val_t v, double n)
{
    if (!isopen (f) || !find (f, v))
        return {};

    yo_type_t type = yo_typeof (f, v);
    bool iswhole = n >= -0x1p63 && n < 0x1p63 && n == double (int64_t (n));

    return isfloat (type) || !iswhole ? yo_real (f, type, n)
                                      : yo_int (f, type, int64_t (n));
}

yo_val_t
yo_axis (yo_fn_t *f, int64_t n)
{
    if (!isopen (f))
        return {};

    if (!islength (f, n))
        return fail (f, "an axis needs a positive length");

    OpBuilder b = atstart (f);

    return add (f, yo_index,
                AxisOp::create (b, f->body->func.getLoc (), f->body->ir.naxes++,
                                uint64_t (n)));
}

int64_t
yo_dyn (yo_fn_t *f)
{
    if (!iskernel (f, "dynamic lengths"))
        return 0;

    if (f->ndyn == yo_maxdyn)
        return fail (f, "a kernel cannot have more dynamic lengths"), 0;

    return yo_dynsize (f->ndyn++);
}

yo_val_t
yo_len (yo_fn_t *f, int64_t n)
{
    if (!isopen (f))
        return {};

    if (!islength (f, n))
        return fail (f, "this is not a length of the kernel");

    if (!yo_isdyn (n))
        return yo_int (f, yo_index, n);

    OpBuilder b = atstart (f);

    return add (f, yo_index, SizeOp::create (b, f->body->func.getLoc (), n));
}

void
yo_return (yo_fn_t *f, yo_val_t v)
{
    if (!isopen (f))
        return;

    yo_body_t &k = *f->body;
    Value result = use (f, v);

    if (!result)
        return;

    if (k.iskernel)
        fail (f, "a kernel has no result; store into its arguments");
    else if (k.result)
        fail (f, "a function has only one result");
    else if (!get_axes (result).empty ())
        fail (f, "the result depends on an axis; bind the axis first");
    else
    {
        finish (k, result);
        k.result = yo_typeof (f, v);
    }
}

yo_val_t
yo_callv (yo_fn_t *f, yo_fn_t *callee, int count, const yo_val_t *args)
{
    SmallVector<Value> in;

    if (!isopen (f) || !useall (f, count, args, in, false))
        return {};

    yo_body_t &k = *f->body;

    if (!callee || !callee->body)
        return fail (f, "a call needs a function");

    if (callee == f)
        return fail (f, "a function cannot call itself");

    if (callee->body->iskernel)
        return fail (f, "a kernel is launched, not called");

    if (callee->c != f->c)
        return fail (f, "the function belongs to another context");

    if (yo_fnclose (callee))
        return fail (f, "%s", callee->body->fault.c_str ());

    if (uint32_t (count) != callee->nargs)
        return fail (f, "the function takes %u arguments, not %d",
                     callee->nargs, count);

    for (int i = 0; i < count; i++)
        if (in[size_t (i)].getType ()
            != callee->body->block->getArgument (unsigned (i)).getType ())
            return fail (f, "argument %d has the wrong type or shape", i);

    /* The function becomes a part of this one.  */
    Block &from = *callee->body->block;
    IRMapping now;

    now.map (from.getArguments (), in);

    for (Operation &op : from.without_terminator ())
        k.b.clone (op, now);

    return add (f, callee->body->result,
                now.lookupOrDefault (from.getTerminator ()->getOperand (0)));
}

int
yo_fndump (yo_fn_t *f, yo_writer_t write, void *user)
{
    std::string text;

    if (!f || !f->body)
        return yo_fail ("a loaded kernel has no text");

    llvm::raw_string_ostream (text) << *f->body->func;

    return write (user, text.data (), text.size ())
               ? yo_fail ("the text could not be written")
               : 0;
}

/* Loops and conditions.  */

/* Return the condition COND, which is a single number, or null after a
   mistake.  */
static Value
condition (yo_fn_t *f, yo_val_t cond)
{
    Value v = use (f, cond);

    if (v && (yo_typeof (f, cond) != yo_bool || isa<ShapedType> (v.getType ())))
        return fail (f, "a condition needs to be a single bool"), Value ();

    return v;
}

/* The same for a block, where it is the same for all axes.  */
static Value
blockcondition (yo_fn_t *f, yo_val_t cond)
{
    Value v = condition (f, cond);

    if (v && !get_axes (v).empty ())
        return fail (f, "the condition of a block needs to be a single bool"),
               Value ();

    return v;
}

/* Return the scalar V as a tensor, which is how conditions get to the program
   that launches the steps.  */
static Value
astensor (yo_body_t &k, Value v)
{
    return BindOp::create (k.b, k.func.getLoc (),
                           RankedTensorType::get ({}, v.getType ()), v,
                           ValueRange{});
}

/* Compute V again with the values that NOW has for others.  Return V itself if
   it depends on none of them.  */
static Value
repeat (yo_body_t &k, Value v, IRMapping &now)
{
    if (now.contains (v))
        return now.lookup (v);

    Operation *op = v.getDefiningOp ();
    bool changed = false;

    if (op && !isa<ForOp, IfOp> (op))
        for (Value operand : op->getOperands ())
            changed |= repeat (k, operand, now) != operand;

    if (changed)
        k.b.clone (*op, now);
    else
        now.map (v, v);

    return now.lookup (v);
}

/* Begin a loop of at most N iterations.  With COND, it only begins if this is
   1, and goes on while the same condition holds.  */
static yo_val_t
addloop (yo_fn_t *f, int64_t n, Value cond)
{
    if (n < 0)
        return fail (f, "a loop cannot run %lld times", (long long)n);

    yo_body_t &k = *f->body;

    if (k.open.size () == yo_maxdepth)
        return fail (f, "there are too many loops in each other");

    /* Any place may change in the loop.  Those that do not are removed after
       lowering.  */
    auto loop = ForOp::create (k.b, k.func.getLoc (), n, k.places,
                               cond ? astensor (k, cond) : Value ());

    Block &body = loop.getBody ().front ();

    k.open.push_back ({ loop, cond, k.places, {} });

    k.b.setInsertionPointToEnd (&body);
    llvm::copy (body.getArguments ().drop_front (), k.places.begin ());

    return add (f, yo_index, body.getArgument (0));
}

yo_val_t
yo_loop (yo_fn_t *f, int64_t n)
{
    return iskernel (f, "loops") ? addloop (f, n, {}) : yo_val_t{};
}

yo_val_t
yo_while (yo_fn_t *f, yo_val_t cond, int64_t most)
{
    if (!iskernel (f, "loops"))
        return {};

    Value first = blockcondition (f, cond);

    if (!first)
        return {};

    /* Without memory in the condition, the loop would never end.  */
    llvm::SmallPtrSet<Value, 8> memory (llvm::from_range, f->body->places);
    llvm::SetVector<Value> parts;

    parts.insert (first);
    bool changes = false;

    for (size_t i = 0; i < parts.size () && !changes; i++)
    {
        changes = memory.contains (parts[i]);

        if (Operation *op = parts[i].getDefiningOp ())
            parts.insert_range (op->getOperands ());
    }

    if (!changes)
        return fail (f,
                     "the condition of a loop does not depend on the present "
                     "value of any memory");

    return addloop (f, most, first);
}

/* Return the innermost block if it is a loop, or else a condition.  */
static yo_frame_t *
innermost (yo_fn_t *f, bool isloop)
{
    if (!isopen (f))
        return nullptr;

    yo_body_t &k = *f->body;

    if (!k.open.empty () && isa<ForOp> (k.open.back ().op) == isloop)
        return &k.open.back ();

    fail (f, isloop ? "there is no loop to end"
                    : "there is no condition to end or to continue");

    return nullptr;
}

/* End the loop O, which goes on while NEXT is 1, or for all its iterations if
   NEXT is null.  */
static void
finishloop (yo_body_t &k, yo_frame_t &o, Value next)
{
    auto loop = llvm::cast<ForOp> (o.op);

    if (o.cond)
    {
        IRMapping now;

        now.map (o.before, k.places);
        next = repeat (k, o.cond, now);
    }

    SmallVector<Value> last (ArrayRef<Value> (k.places));

    if (next)
        last.push_back (astensor (k, next));

    loop.setTested (bool (next));
    YieldOp::create (k.b, k.func.getLoc (), last);
    k.b.setInsertionPointAfter (loop);
    llvm::copy (loop.getResults (), k.places.begin ());
    k.open.pop_back ();
}

void
yo_endloop (yo_fn_t *f)
{
    if (yo_frame_t *o = innermost (f, true))
        finishloop (*f->body, *o, {});
}

void
yo_endwhile (yo_fn_t *f, yo_val_t cond)
{
    yo_frame_t *o = innermost (f, true);

    if (!o)
        return;

    if (o->cond)
        fail (f, "the loop has a condition at its beginning");
    else if (Value next = blockcondition (f, cond))
        finishloop (*f->body, *o, next);
}

void
yo_if (yo_fn_t *f, yo_val_t cond)
{
    if (!iskernel (f, "conditions"))
        return;

    yo_body_t &k = *f->body;
    Value v = blockcondition (f, cond);

    if (!v)
        return;

    auto branch = IfOp::create (k.b, k.func.getLoc (), astensor (k, v),
                                TypeRange (ValueRange (k.places)));

    k.b.setInsertionPointToEnd (&branch.getThen ().front ());
    k.open.push_back ({ branch, {}, k.places, {} });
}

void
yo_else (yo_fn_t *f)
{
    yo_frame_t *o = innermost (f, false);

    if (!o)
        return;

    if (o->haselse)
        return void (fail (f, "a condition has only one other block"));

    yo_body_t &k = *f->body;

    o->haselse = true;
    o->then = std::move (k.places);
    k.places = std::move (o->before);
    k.b.setInsertionPointToEnd (&llvm::cast<IfOp> (o->op).getElse ().front ());
}

void
yo_endif (yo_fn_t *f)
{
    yo_frame_t *o = innermost (f, false);

    if (!o)
        return;

    if (!o->haselse)
        yo_else (f);

    yo_body_t &k = *f->body;
    auto branch = llvm::cast<IfOp> (o->op);

    YieldOp::create (k.b, k.func.getLoc (), k.places);
    k.b.setInsertionPointToEnd (&branch.getThen ().front ());
    YieldOp::create (k.b, k.func.getLoc (), o->then);
    k.b.setInsertionPointAfter (branch);
    llvm::copy (branch.getResults (), k.places.begin ());
    k.open.pop_back ();
}

/* Operations on elements.  */

/* Return the tensor with the shape of LIKE that contains the scalar V
   everywhere.  */
static Value
spread (yo_fn_t *f, Value v, RankedTensorType like)
{
    OpBuilder b = atstart (f);
    SmallVector<Value> axes;

    for (int64_t n : get_lengths (like))
        axes.push_back (
            AxisOp::create (b, v.getLoc (), f->body->ir.naxes++, uint64_t (n)));

    return BindOp::create (f->body->b, v.getLoc (), like.clone (v.getType ()),
                           v, axes);
}

/* Add the operation NAME, whose result has the element type TYPE.  With ISALL,
   all its operands need the same shape.  */
static yo_val_t
addop (yo_fn_t *f, StringRef name, yo_type_t type, MutableArrayRef<Value> in,
       bool isall = false)
{
    yo_body_t &k = *f->body;
    RankedTensorType shaped;

    for (Value v : in)
    {
        auto ty = dyn_cast<RankedTensorType> (v.getType ());

        if (ty && shaped && get_lengths (ty) != get_lengths (shaped))
            return fail (f, "two tensors have different shapes");

        if (ty)
            shaped = ty;
    }

    for (Value &v : in)
    {
        if (!shaped || isa<ShapedType> (v.getType ()))
            continue;

        if (!get_axes (v).empty ())
            return fail (f,
                         "a scalar that depends on axes is used with a tensor; "
                         "use an element of the tensor");

        if (isall)
            v = spread (f, v, shaped);
    }

    Type ty = convert_type (&k.ir.mlir, type);

    OperationState state (k.func.getLoc (), name, in,
                          shaped ? Type (shaped.clone (ty)) : ty);

    return addchecked (f, type, k.b.create (state)->getResult (0));
}

yo_val_t
yo_unary (yo_fn_t *f, yo_unop_t op, yo_val_t a)
{
#define x(name) "yo." #name,
    static const char *const names[] = { yo_unops (x) };
    Value in = isopen (f) ? use (f, a) : Value ();

    if (!in)
        return {};

    if (size_t (op) >= std::size (names))
        return fail (f, "there is no unary operation %d", int (op));

    return addop (f, names[op],
                  op >= yo_op_isnan ? yo_type_t (yo_bool) : yo_typeof (f, a),
                  in);
}

yo_val_t
yo_binary (yo_fn_t *f, yo_binop_t op, yo_val_t a, yo_val_t b)
{
    static const char *const names[] = { yo_binops (x) };
#undef x
    if (!isopen (f))
        return {};

    Value in[] = { use (f, a), use (f, b) };

    if (!in[0] || !in[1])
        return {};

    yo_type_t type = yo_typeof (f, a);

    if (size_t (op) >= std::size (names))
        return fail (f, "there is no binary operation %d", int (op));

    if (type != yo_typeof (f, b))
        return fail (f, "two operands have different types; cast one of them");

    return addop (f, names[op], op >= yo_op_eq ? yo_type_t (yo_bool) : type,
                  in);
}

yo_val_t
yo_select (yo_fn_t *f, yo_val_t cond, yo_val_t a, yo_val_t b)
{
    if (!isopen (f))
        return {};

    Value in[] = { use (f, cond), use (f, a), use (f, b) };

    if (!in[0] || !in[1] || !in[2])
        return {};

    yo_type_t type = yo_typeof (f, a);

    if (yo_typeof (f, cond) != yo_bool || type != yo_typeof (f, b))
        return fail (f, "a selection needs a bool and two equal types");

    return addop (f, "yo.select", type, in, true);
}

yo_val_t
yo_fma (yo_fn_t *f, yo_val_t a, yo_val_t b, yo_val_t c)
{
    if (!isopen (f))
        return {};

    Value in[] = { use (f, a), use (f, b), use (f, c) };

    if (!in[0] || !in[1] || !in[2])
        return {};

    yo_type_t type = yo_typeof (f, a);

    if (!isfloat (type) || type != yo_typeof (f, b) || type != yo_typeof (f, c))
        return fail (f, "a fused product needs three floats of one type");

    return addop (f, "yo.fma", type, in, true);
}

yo_val_t
yo_cast (yo_fn_t *f, yo_val_t v, yo_type_t type)
{
    Value in = isopen (f) ? use (f, v) : Value ();

    if (!in)
        return {};

    if (!yo_typebits (type))
        return fail (f, "0x%x is not a type of elements", type);

    return addop (f, "yo.cast", type, in);
}

yo_val_t
yo_bitcast (yo_fn_t *f, yo_val_t v, yo_type_t type)
{
    Value in = isopen (f) ? use (f, v) : Value ();

    if (!in)
        return {};

    yo_type_t from = yo_typeof (f, v);

    if (!yo_typebits (type) || yo_width (type) != yo_width (from))
        return fail (f, "a cast of bits needs a type of the same width");

    if (type == yo_index || from == yo_index)
        return fail (f, "the bits of a position cannot be used; cast it");

    return addop (f, "yo.bits", type, in);
}

/* Loads and axes.  */

yo_val_t
yo_loadv (yo_fn_t *f, yo_val_t a, int count, const yo_val_t *at)
{
    const yo_value_t *x = isopen (f) ? find (f, a) : nullptr;

    if (!x)
        return {};

    yo_type_t type = x->type;
    Value all = whole (f, *x);

    if (!count)
        return add (f, type, all);

    SmallVector<Value> in;

    if (!useall (f, count, at, in, true))
        return {};

    ArrayRef<int64_t> shape = shapeof (all);

    if (shape.size () != in.size ())
        return fail (f, "the tensor needs %zu positions, not %d", shape.size (),
                     count);

    /* What only the launch can check.  */
    auto &limits = f->body->limits;

    for (auto [v, size] : llvm::zip (in, shape))
    {
        auto range = get_index_range (v);

        if (range && (yo_isdyn (range->hi) || yo_isdyn (size))
            && llvm::none_of (
                limits, [&] (yo_limit_t &l)
                { return l.last == range->hi && l.size == size; }))
            limits.push_back ({ range->hi, size });
    }

    return addchecked (
        f, type, LoadOp::create (f->body->b, f->body->func.getLoc (), all, in));
}

yo_val_t
yo_bindv (yo_fn_t *f, yo_val_t v, int count, const yo_val_t *axes)
{
    SmallVector<Value> at;
    SmallVector<int64_t> shape;
    Value scalar = isopen (f) ? use (f, v) : Value ();

    if (!scalar || !useall (f, count, axes, at, true))
        return {};

    if (isa<ShapedType> (scalar.getType ()))
        return fail (f, "only a scalar can be bound to axes");

    for (Value x : at)
    {
        auto axis = x.getDefiningOp<AxisOp> ();

        if (!axis)
            return fail (f, "a value can only be bound to axes");

        shape.push_back (int64_t (axis.getSize ()));
    }

    for (AxisOp axis : get_axes (scalar))
        if (!llvm::is_contained (at, axis.getResult ()))
            return fail (f, "the value depends on an axis that is not bound");

    return addchecked (
        f, yo_typeof (f, v),
        BindOp::create (f->body->b, scalar.getLoc (),
                        get_tensor_type (shape, scalar.getType ()), scalar,
                        at));
}

/* Return OP for reductions of numbers of a type.  */
static std::optional<ReductionKind>
reductionkind (yo_binop_t op, yo_type_t type)
{
    static_assert (int (yo_op_add) == int (ReductionKind::Add)
                   && int (yo_op_mul) == int (ReductionKind::Mul)
                   && int (yo_op_min) == int (ReductionKind::Min)
                   && int (yo_op_max) == int (ReductionKind::Max)
                   && int (yo_op_and) == int (ReductionKind::And)
                   && int (yo_op_or) == int (ReductionKind::Or)
                   && int (yo_op_xor) == int (ReductionKind::Xor));

    if (unsigned (op) > yo_op_xor || type == yo_index
        || (isfloat (type) && op >= yo_op_and))
        return std::nullopt;

    return ReductionKind (op);
}

yo_val_t
yo_reducev (yo_fn_t *f, yo_binop_t op, yo_val_t v, int count,
            const yo_val_t *axes)
{
    SmallVector<Value> at;
    Value scalar = isopen (f) ? use (f, v) : Value ();

    if (!scalar || !useall (f, count, axes, at, true))
        return {};

    if (isa<ShapedType> (scalar.getType ()))
        return fail (
            f, "a reduction needs a scalar; use an element of the tensor");

    auto kind = reductionkind (op, yo_typeof (f, v));

    if (!kind)
        return fail (f, "a reduction does not exist for its type");

    return addchecked (f, yo_typeof (f, v),
                       ReduceOp::create (f->body->b, f->body->func.getLoc (),
                                         *kind, scalar, at));
}

/* Stores.  */

/* Return whether all axes of V are in the positions AT.  */
static bool
iscovered (Value v, ArrayRef<Value> at)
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
storewhole (yo_fn_t *f, Value &now, Value v)
{
    auto want = cast<RankedTensorType> (now.getType ());
    auto have = dyn_cast<RankedTensorType> (v.getType ());

    if (have && get_lengths (have) != get_lengths (want))
        fail (f, "the value and its memory have different shapes");
    else if (!have && !get_axes (v).empty ())
        fail (f, "the value depends on an axis that the place does not have");
    else if (!have)
        now = spread (f, v, want);
    else if (llvm::is_contained (f->body->places, v))
        now = CopyOp::create (f->body->b, f->body->func.getLoc (), v);
    else
        now = v;
}

/* Store V at AT of A, or combine both by OP if it is not negative.  With COND,
   only do so where it is true.  */
static void
change (yo_fn_t *f, int op, const yo_val_t *cond, yo_val_t a, yo_val_t v,
        int count, const yo_val_t *at)
{
    if (!isopen (f))
        return;

    const yo_value_t *to = find (f, a);

    if (!to)
        return;

    yo_body_t &k = *f->body;
    yo_type_t type = to->type;
    int32_t place = to->place;

    if (place < 0)
        return void (fail (f, "only the memory of a kernel can be changed"));

    Value now = k.places[size_t (place)], val = use (f, v), mask;

    if (!val)
        return;

    if (type != yo_typeof (f, v))
        return void (
            fail (f, "a value has another type than its memory; cast it"));

    auto kind = op < 0 ? std::nullopt : reductionkind (yo_binop_t (op), type);

    if (op >= 0 && !kind)
        return void (fail (f, "an update does not exist for its type"));

    if (place < int32_t (f->nargs))
        f->args[place].isout = 1;

    if (!count && op < 0)
    {
        if (cond && !(val = use (f, yo_select (f, *cond, v, a))))
            return;

        return storewhole (f, k.places[size_t (place)], val);
    }

    SmallVector<Value> in;

    if (!useall (f, count, at, in, true))
        return;

    if (shapeof (now).size () != in.size ())
        return void (fail (f, "the memory needs %zu positions, not %d",
                           shapeof (now).size (), count));

    if (isa<ShapedType> (val.getType ()))
        return void (fail (f, "a tensor does not fit into one element; use an "
                              "element of it"));

    if (cond && !(mask = condition (f, *cond)))
        return;

    bool covered = iscovered (val, in) && (!mask || iscovered (mask, in));

    if (op < 0 && !covered)
        return void (fail (f,
                           "the value depends on an axis that the place does "
                           "not have; use a reduction or an update"));

    Location loc = k.func.getLoc ();
    Value next;

    /* This also checks the positions.  */
    yo_val_t old = yo_loadv (f, a, count, at);

    if (count && !old.id)
        return;

    if (covered && is_distinct (in))
    {
        /* Each index has a place of its own, so this is a load and a store.  */
        yo_val_t fresh = op < 0 ? v : yo_binary (f, yo_binop_t (op), old, v);

        if (cond)
            fresh = yo_select (f, *cond, fresh, old);

        val = use (f, fresh);

        if (!val)
            return;

        next = StoreOp::create (k.b, loc, val, now, in);
    }
    else
        next = UpdateOp::create (
            k.b, loc, now.getType (),
            kind ? ReductionKindAttr::get (k.b.getContext (), *kind)
                 : ReductionKindAttr (),
            val, now, in, mask);

    if (addchecked (f, type, next).id)
        k.places[size_t (place)] = next;
}

void
yo_storev (yo_fn_t *f, yo_val_t a, yo_val_t v, int count, const yo_val_t *at)
{
    change (f, -1, nullptr, a, v, count, at);
}

void
yo_storeifv (yo_fn_t *f, yo_val_t cond, yo_val_t a, yo_val_t v, int count,
             const yo_val_t *at)
{
    change (f, -1, &cond, a, v, count, at);
}

void
yo_updatev (yo_fn_t *f, yo_binop_t op, yo_val_t a, yo_val_t v, int count,
            const yo_val_t *at)
{
    change (f, int (op), nullptr, a, v, count, at);
}

void
yo_updateifv (yo_fn_t *f, yo_binop_t op, yo_val_t cond, yo_val_t a, yo_val_t v,
              int count, const yo_val_t *at)
{
    change (f, int (op), &cond, a, v, count, at);
}
