/* Operations on symbolic values.
   SPDX-License-Identifier: MIT  */

#include "llvm/ADT/STLExtras.h"
#include "mlir/IR/Verifier.h"

#include "core.h"
#include "err.h"

using namespace mlir;
using namespace yo;

yo_def *yo::common(int n, yo_ten *const *in)
{
    for (int i = 0; i < n; i++) {
        if (!in[i])
            return nullptr;
    }

    yo_def *d = opened(in[0]->def);
    if (!d)
        return nullptr;

    Region *here = d->build.getInsertionBlock()->getParent();

    for (int i = 0; i < n; i++) {
        if (in[i]->def != d) {
            wrong(d, "a value belongs to another definition");
            return nullptr;
        }

        bool whole = in[i]->place >= 0 && !in[i]->element;
        Value v = whole ? d->places[size_t(in[i]->place)].now : in[i]->value;

        if (!v.getParentRegion()->isAncestor(here)) {
            wrong(d, "a value of a loop is used after the end of the loop");
            return nullptr;
        }
    }

    return d;
}

static bool isfloat(yo_dtype t)
{
    return YO_KINDOF(t) >= YO_KIND_FLOAT && t != YO_INDEX;
}

/* Return a new value of D with the element type T, unless the operation of V is
   not valid.  */
static yo_ten *checked(yo_def *d, yo_dtype t, Value v)
{
    std::string text;
    ScopedDiagnosticHandler catcher(&d->ctx->mlir, [&](Diagnostic &problem) {
        if (problem.getSeverity() == DiagnosticSeverity::Error)
            text = problem.str();
        return success();
    });

    if (Operation *op = v.getDefiningOp(); op && failed(verify(op)))
        return wrong(d, "%s", text.c_str());

    return newten(d, t, v);
}

/* Return whether the values IN of D can be the operands of one operation.  */
static bool fits(yo_def *d, ArrayRef<Value> in)
{
    RankedTensorType shape;

    for (Value v : in) {
        auto type = dyn_cast<RankedTensorType>(v.getType());

        if (type && shape && type.getShape() != shape.getShape()) {
            wrong(d, "two tensors have different shapes");
            return false;
        }
        if (type)
            shape = type;
    }

    for (Value v : in) {
        if (shape && !isa<ShapedType>(v.getType()) && !axesof(v).empty()) {
            wrong(d, "a scalar that depends on axes is used with a tensor; "
                     "use yo_at on the tensor");
            return false;
        }
    }

    return true;
}

/* Return the tensor with the shape LIKE that contains the scalar V
   everywhere.  */
static Value spread(yo_def *d, Value v, RankedTensorType like)
{
    OpBuilder b = OpBuilder::atBlockBegin(d->body);
    SmallVector<Value> axes;

    for (int64_t n : like.getShape())
        axes.push_back(
            AxisOp::create(b, v.getLoc(), d->ctx->axes++, uint64_t(n)));

    return BindOp::create(d->build, v.getLoc(), like.clone(v.getType()), v,
                          axes);
}

/* Give all of IN the shape that one of them has.  */
static void spreadall(yo_def *d, MutableArrayRef<Value> in)
{
    for (Value like : llvm::to_vector(in)) {
        auto shape = dyn_cast<RankedTensorType>(like.getType());
        for (Value &v : in) {
            if (shape && !isa<ShapedType>(v.getType()))
                v = spread(d, v, shape);
        }
    }
}

/* Add the operation NAME of the dialect with the operands IN.  Return its
   result with the element type T.  */
static yo_ten *newop(yo_def *d, const char *name, yo_dtype t, ValueRange in)
{
    Type element = typeof(&d->ctx->mlir, t);
    Type type = element;

    for (Value v : in) {
        if (auto shaped = dyn_cast<ShapedType>(v.getType()))
            type = shaped.clone(element);
    }

    OperationState state(d->func.getLoc(), name, in, type);

    return checked(d, t, d->build.create(state)->getResult(0));
}

yo_ten *yo_unary(enum yo_un op, yo_ten *a)
{
    /* In the order of enum yo_un.  */
    static const char *const names[] = {
        "yo.neg", "yo.not", "yo.abs", "yo.popcnt", "yo.sqrt",
        "yo.exp", "yo.log", "yo.sin", "yo.cos",    "yo.tanh",
        "yo.floor", "yo.ceil", "yo.round", "yo.trunc", "yo.rsqrt", "yo.cbrt", "yo.exp2", "yo.expm1", "yo.log2", "yo.log10", "yo.log1p", "yo.tan", "yo.asin", "yo.acos", "yo.atan", "yo.sinh", "yo.cosh", "yo.asinh", "yo.acosh", "yo.atanh", "yo.erf", "yo.erfc",
        "yo.clz", "yo.ctz", "yo.isnan", "yo.isinf", "yo.isfinite"};

    yo_def *d = common(1, &a);

    if (!d)
        return nullptr;
    if (unsigned(op) >= std::size(names))
        return wrong(d, "there is no unary operation %d", int(op));

    return newop(d, names[op], op >= YO_ISNAN ? YO_BOOL : a->type, valueof(a));
}

yo_ten *yo_binary(enum yo_bin op, yo_ten *a, yo_ten *b)
{
    /* In the order of enum yo_bin.  */
    static const char *const names[] = {
        "yo.add", "yo.mul", "yo.min", "yo.max", "yo.and", "yo.or",
        "yo.xor", "yo.sub", "yo.div", "yo.rem", "yo.shl", "yo.shr",
        "yo.mulhi", "yo.pow", "yo.atan2", "yo.copysign",
        "yo.eq",  "yo.ne",  "yo.lt",  "yo.le"};

    yo_ten *both[] = {a, b};
    yo_def *d = common(2, both);

    if (!d)
        return nullptr;
    if (unsigned(op) >= std::size(names))
        return wrong(d, "there is no binary operation %d", int(op));
    if (a->type != b->type)
        return wrong(d, "two operands have different types; use yo_cast");

    Value in[] = {valueof(a), valueof(b)};
    if (!fits(d, in))
        return nullptr;

    return newop(d, names[op], op >= YO_EQ ? YO_BOOL : a->type, in);
}

yo_ten *yo_select(yo_ten *c, yo_ten *a, yo_ten *b)
{
    yo_ten *all[] = {c, a, b};
    yo_def *d = common(3, all);

    if (!d)
        return nullptr;
    if (c->type != YO_BOOL || a->type != b->type)
        return wrong(d, "yo_select needs a YO_BOOL and two equal types");

    Value in[] = {valueof(c), valueof(a), valueof(b)};
    if (!fits(d, in))
        return nullptr;

    spreadall(d, in);

    return newop(d, "yo.select", a->type, in);
}

yo_ten *yo_fma(yo_ten *a, yo_ten *b, yo_ten *c)
{
    yo_ten *all[] = {a, b, c};
    yo_def *d = common(3, all);

    if (!d)
        return nullptr;
    if (!isfloat(a->type) || a->type != b->type || a->type != c->type)
        return wrong(d, "yo_fma needs three floats of one type");

    Value in[] = {valueof(a), valueof(b), valueof(c)};
    if (!fits(d, in))
        return nullptr;
    spreadall(d, in);

    return newop(d, "yo.fma", a->type, in);
}

yo_ten *yo_cast(yo_ten *a, yo_dtype t)
{
    yo_def *d = common(1, &a);

    if (!d)
        return nullptr;
    if (!typeof(&d->ctx->mlir, t))
        return wrong(d, "0x%x is not a type of elements", t);

    return newop(d, "yo.cast", t, valueof(a));
}

yo_ten *yo_bits(yo_ten *a, yo_dtype t)
{
    yo_def *d = common(1, &a);

    if (!d)
        return nullptr;
    if (!typeof(&d->ctx->mlir, t) || YO_BITSOF(t) != YO_BITSOF(a->type))
        return wrong(d, "yo_bits needs a type of the same width");
    if (t == YO_INDEX || a->type == YO_INDEX)
        return wrong(d, "yo_bits does not take positions; use yo_cast");

    return newop(d, "yo.bits", t, valueof(a));
}

/* Return a number with the type of LIKE.  */
static yo_ten *newnumber(yo_ten *like, TypedAttr (*make)(Type, const void *),
                         const void *from)
{
    yo_def *d = common(1, &like);
    if (!d)
        return nullptr;

    /* At the start, a constant can be used everywhere.  */
    OpBuilder b = OpBuilder::atBlockBegin(d->body);
    Type type = typeof(&d->ctx->mlir, like->type);
    Value v = ConstOp::create(b, d->func.getLoc(), make(type, from));

    return newten(d, like->type, v);
}

yo_ten *yo_int(yo_ten *like, int64_t v)
{
    auto make = [](Type type, const void *from) -> TypedAttr {
        int64_t x = *static_cast<const int64_t *>(from);

        if (isa<FloatType>(type))
            return FloatAttr::get(type, double(x));
        if (isa<IndexType>(type))
            return IntegerAttr::get(type, x);

        APInt bits(64, uint64_t(x), true);
        return IntegerAttr::get(type,
                                bits.sextOrTrunc(type.getIntOrFloatBitWidth()));
    };

    return newnumber(like, make, &v);
}

yo_ten *yo_float(yo_ten *like, double v)
{
    if (like && !isfloat(like->type))
        return wrong(like->def, "yo_float needs a type of floats");

    auto make = [](Type type, const void *from) -> TypedAttr {
        return FloatAttr::get(type, *static_cast<const double *>(from));
    };

    return newnumber(like, make, &v);
}

/* Append the values of the N positions IDX of D to OUT.  */
static bool positions(yo_def *d, int n, yo_ten *const *idx,
                      SmallVectorImpl<Value> &out)
{
    if (n && common(n, idx) != d)
        return false;

    for (int i = 0; i < n; i++) {
        if (idx[i]->type != YO_INDEX) {
            wrong(d, "a position needs the type YO_INDEX; use yo_cast");
            return false;
        }
        out.push_back(valueof(idx[i]));
    }

    return true;
}

yo_ten *yo_atn(yo_ten *a, int n, yo_ten *const *idx)
{
    yo_def *d = common(1, &a);
    SmallVector<Value> index;

    if (!d || !positions(d, n, idx, index))
        return nullptr;
    if (yo_rank(a) != n || n == 0)
        return wrong(d, "yo_at needs %d positions, not %d", yo_rank(a), n);

    Value whole = valueof(a);
    Value v = LoadOp::create(d->build, d->func.getLoc(), whole, index);

    yo_ten *out = checked(d, a->type, v);
    if (out && a->place >= 0) {
        out->place = a->place;
        out->element = true;
        out->index = index;
    }

    return out;
}

yo_ten *yo_bindn(yo_ten *v, int n, yo_ten *const *axes)
{
    yo_def *d = common(1, &v);
    SmallVector<Value> index;
    SmallVector<int64_t> shape;

    if (!d || !positions(d, n, axes, index))
        return nullptr;
    if (yo_rank(v) != 0)
        return wrong(d, "yo_bind needs a scalar");

    for (Value x : index) {
        auto axis = x.getDefiningOp<AxisOp>();
        if (!axis)
            return wrong(d, "yo_bind needs axes");
        shape.push_back(int64_t(axis.getSize()));
    }

    Value scalar = valueof(v);
    for (AxisOp axis : axesof(scalar)) {
        if (!llvm::is_contained(index, axis.getResult()))
            return wrong(d, "the value depends on an axis that yo_bind does "
                            "not name");
    }

    auto type = RankedTensorType::get(shape, scalar.getType());

    return checked(d, v->type,
                   BindOp::create(d->build, scalar.getLoc(), type, scalar,
                                  index));
}

/* Return OP as an operation that reductions can use on numbers of type T.  */
static std::optional<Kind> kindof(enum yo_bin op, yo_dtype t)
{
    if (unsigned(op) > YO_XOR || t == YO_INDEX || (isfloat(t) && op >= YO_AND))
        return std::nullopt;

    static_assert(int(YO_ADD) == int(Kind::Add) && int(YO_MUL) == int(Kind::Mul));
    static_assert(int(YO_MIN) == int(Kind::Min) && int(YO_MAX) == int(Kind::Max));
    static_assert(int(YO_AND) == int(Kind::And) && int(YO_XOR) == int(Kind::Xor));

    return Kind(op);
}

yo_ten *yo_reducen(enum yo_bin op, yo_ten *v, int n, yo_ten *const *axes)
{
    yo_def *d = common(1, &v);
    SmallVector<Value> index;

    if (!d || !positions(d, n, axes, index))
        return nullptr;
    if (yo_rank(v) != 0)
        return wrong(d, "yo_reduce needs a scalar; use yo_at on the tensor");

    auto kind = kindof(op, v->type);
    if (!kind)
        return wrong(d, "a reduction does not exist for its type");

    return checked(d, v->type,
                   ReduceOp::create(d->build, d->func.getLoc(), *kind,
                                    valueof(v), index));
}

/* Return whether all axes of V are in the positions INDEX.  */
static bool iscovered(Value v, ArrayRef<Value> index)
{
    llvm::SmallPtrSet<Operation *, 8> have;

    for (Value i : index) {
        for (AxisOp axis : axesof(i))
            have.insert(axis);
    }

    return llvm::all_of(axesof(v),
                        [&](AxisOp axis) { return have.contains(axis); });
}

/* Replace the tensor of the place of A by V, if V is valid.  */
static void replace(yo_def *d, yo_ten *a, Value v)
{
    if (checked(d, a->type, v))
        d->places[size_t(a->place)].now = v;
}

/* Store the tensor or scalar V into the whole place of A.  */
static void storewhole(yo_def *d, yo_ten *a, Value v)
{
    Place &place = d->places[size_t(a->place)];
    auto want = cast<RankedTensorType>(place.now.getType());
    auto have = dyn_cast<RankedTensorType>(v.getType());

    if (have && have.getShape() != want.getShape()) {
        wrong(d, "yo_store needs a value with the shape of its memory");
        return;
    }

    if (!have && !axesof(v).empty()) {
        wrong(d, "the value depends on an axis that the place does not have");
        return;
    }

    if (!have)
        v = spread(d, v, want);

    place.now = v;
}

/* Return the definition of the place A and the value V if they fit.  */
static yo_def *forstore(yo_ten *a, yo_ten *v)
{
    yo_ten *both[] = {a, v};

    /* The mistake that made one of them NULL also belongs to the other.  */
    if (!a != !v) {
        std::string text = yo_error();
        wrong(a ? a->def : v->def, "%s",
              text.empty() ? "yo_store needs a place and a value"
                           : text.c_str());
    }

    yo_def *d = common(2, both);
    if (!d)
        return nullptr;

    if (!d->iskern || a->place < 0) {
        wrong(d, "only the memory of a kernel can be changed");
        return nullptr;
    }

    if (a->type != v->type) {
        wrong(d, "a value has another type than its memory; use yo_cast");
        return nullptr;
    }

    return d;
}

void yo_store(yo_ten *a, yo_ten *v)
{
    yo_def *d = forstore(a, v);
    if (!d)
        return;

    Value value = valueof(v);
    if (!a->element) {
        storewhole(d, a, value);
        return;
    }

    if (isa<ShapedType>(value.getType())) {
        wrong(d, "a tensor does not fit into one element");
        return;
    }

    if (!iscovered(value, a->index)) {
        wrong(d, "the value depends on an axis that the place does not have; "
                 "use yo_reduce or yo_update");
        return;
    }

    OpBuilder &b = d->build;
    Location loc = d->func.getLoc();
    Value now = d->places[size_t(a->place)].now;

    if (isdistinct(a->index))
        replace(d, a, StoreOp::create(b, loc, value, now, a->index));
    else
        replace(d, a, UpdateOp::create(b, loc, nullptr, value, now, a->index));
}

void yo_update(enum yo_bin op, yo_ten *a, yo_ten *v)
{
    yo_def *d = forstore(a, v);
    if (!d)
        return;

    auto kind = kindof(op, a->type);
    if (!kind) {
        wrong(d, "yo_update does not exist for its type");
        return;
    }

    Value value = valueof(v);
    if (isa<ShapedType>(value.getType())) {
        wrong(d, "yo_update needs a scalar; use yo_at on the tensor");
        return;
    }

    OpBuilder &b = d->build;
    Location loc = d->func.getLoc();
    Value now = d->places[size_t(a->place)].now;

    /* Without collisions, this is a load and a store.  */
    if (isdistinct(a->index) && iscovered(value, a->index)) {
        Value old = LoadOp::create(b, loc, now, a->index);
        yo_ten *next = yo_binary(op, newten(d, a->type, old), v);

        replace(d, a,
                StoreOp::create(b, loc, next->value, now, a->index));
        return;
    }

    auto how = KindAttr::get(b.getContext(), *kind);
    replace(d, a, UpdateOp::create(b, loc, how, value, now, a->index));
}

yo_dtype yo_typeof(const yo_ten *a)
{
    return a ? a->type : 0;
}

/* Return the shape of A.  */
static ArrayRef<int64_t> shapeof(const yo_ten *a)
{
    bool whole = a->place >= 0 && !a->element;
    Value v = whole ? a->def->places[size_t(a->place)].now : a->value;
    auto type = dyn_cast<ShapedType>(v.getType());

    return type ? type.getShape() : ArrayRef<int64_t>();
}

int yo_rank(const yo_ten *a)
{
    return a ? int(shapeof(a).size()) : -1;
}

int64_t yo_dim(const yo_ten *a, int i)
{
    if (!a || i < 0 || i >= yo_rank(a))
        return -1;

    return shapeof(a)[size_t(i)];
}
