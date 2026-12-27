/* Definitions, kernels, and the control flow in them.
   SPDX-License-Identifier: MIT  */

#include <cstdarg>
#include <cstring>

#include "core.h"
#include "err.h"

using namespace mlir;
using namespace yo;

namespace yo {

yo_ten *wrong(yo_def *d, const char *format, ...)
{
    va_list args;

    va_start(args, format);
    yo_failv(format, args);
    va_end(args);

    /* Later mistakes often follow from the first.  */
    if (d && d->fault.empty())
        d->fault = yo_error();

    return nullptr;
}

yo_ten *newten(yo_def *d, yo_dtype t, Value v)
{
    d->values.push_back({});

    yo_ten *out = &d->values.back();
    out->def = d;
    out->type = t;
    out->value = v;

    return out;
}

Value valueof(yo_ten *t)
{
    Value v = t->value;

    if (t->place >= 0 && !t->element)
        v = t->def->places[size_t(t->place)].now;

    /* A tensor with a single element is used like a scalar.  */
    auto type = dyn_cast<ShapedType>(v.getType());
    if (type && type.getRank() == 0)
        return LoadOp::create(t->def->build, v.getLoc(), v, ValueRange{});

    return v;
}

yo_def *opened(yo_def *d)
{
    if (!d)
        return nullptr;

    if (d->closed) {
        wrong(d, "a definition cannot change after its first use");
        return nullptr;
    }

    return d;
}

/* End D with the results LAST.  */
static void finish(yo_def *d, ValueRange last)
{
    RetOp::create(d->build, d->func.getLoc(), last);
    d->func.setType(d->build.getFunctionType(d->body->getArgumentTypes(),
                                             last.getTypes()));
}

int closedef(yo_def *d)
{
    if (!d->closed && d->fault.empty()) {
        if (!d->loops.empty())
            wrong(d, "a loop of the kernel has no yo_end");
        else if (!d->iskern && !d->result)
            wrong(d, "the definition has no yo_ret");
    }

    if (!d->fault.empty())
        return yo_fail("%s", d->fault.c_str());

    if (d->closed)
        return 0;

    d->closed = true;

    if (!d->iskern)
        return 0;

    /* A kernel returns what its arguments contain in the end.  */
    SmallVector<Value> last;
    for (size_t i = 0; i < d->args.size(); i++)
        last.push_back(d->places[i].now);

    finish(d, last);

    return 0;
}

} // namespace yo

yo_def::yo_def(yo_ctx *c, bool iskern)
    : ctx(c), iskern(iskern), build(c->module->getBodyRegion())
{
    /* The definition is the last one of the context while this runs.  */
    std::string name =
        (iskern ? "kern" : "def") + std::to_string(c->defs.size());
    Location loc = build.getUnknownLoc();

    build.setInsertionPointToEnd(c->module->getBody());

    if (iskern)
        func = KernOp::create(build, loc, name);
    else
        func = DefOp::create(build, loc, name);

    body = &func.getFunctionBody().front();
    build.setInsertionPointToEnd(body);
}

yo_def *yo_newdef(yo_ctx *c)
{
    return c ? &c->defs.emplace_back(c, false) : nullptr;
}

yo_kern *yo_newkern(yo_ctx *c)
{
    return c ? &c->defs.emplace_back(c, true) : nullptr;
}

/* Check the type T and the shape of a tensor for D.  */
static bool validshape(yo_def *d, yo_dtype t, int rank, const int64_t *shape)
{
    if (!typeof(&d->ctx->mlir, t)) {
        wrong(d, "0x%x is not a type of elements", t);
        return false;
    }

    if (rank < 0 || rank > YO_MAXRANK || (rank && !shape)) {
        wrong(d, "a tensor cannot have %d dimensions", rank);
        return false;
    }

    if (!bytesof(t, ArrayRef(shape, size_t(rank)))) {
        wrong(d, "a dimension is not positive, or the tensor is too large");
        return false;
    }

    return true;
}

/* Return a new place of D whose elements are V at first.  */
static yo_ten *newplace(yo_def *d, yo_dtype t, Value v)
{
    d->places.push_back({t, v});

    yo_ten *out = newten(d, t, v);
    out->place = int(d->places.size()) - 1;

    return out;
}

yo_ten *yo_arg(yo_def *d, yo_dtype t, int rank, const int64_t *shape)
{
    if (!opened(d) || !validshape(d, t, rank, shape))
        return nullptr;
    if (d->places.size() > d->args.size())
        return wrong(d, "arguments have to come before variables");
    if (!d->loops.empty())
        return wrong(d, "arguments have to come before loops");

    Type type = typeof(&d->ctx->mlir, t);

    /* Definitions take single elements as scalars.  */
    if (d->iskern || rank)
        type = RankedTensorType::get(ArrayRef(shape, size_t(rank)), type);

    Value v = d->body->addArgument(type, d->func.getLoc());
    d->args.push_back(t);

    return d->iskern ? newplace(d, t, v) : newten(d, t, v);
}

yo_ten *yo_var(yo_kern *k, yo_dtype t, int rank, const int64_t *shape)
{
    if (!opened(k) || !validshape(k, t, rank, shape))
        return nullptr;
    if (!k->iskern)
        return wrong(k, "a definition has no variables");
    if (!k->loops.empty())
        return wrong(k, "yo_var has to come before the loops that use it");

    auto type = RankedTensorType::get(ArrayRef(shape, size_t(rank)),
                                      typeof(&k->ctx->mlir, t));

    return newplace(k, t, EmptyOp::create(k->build, k->func.getLoc(), type));
}

/* Return the elements DATA, of which each takes BITS bits.  */
static DenseElementsAttr elements(RankedTensorType type, unsigned bits,
                                  const void *data)
{
    size_t count = size_t(type.getNumElements());
    auto *bytes = static_cast<const char *>(data);
    Type element = type.getElementType();

    auto real = dyn_cast<FloatType>(element);

    if (element.isIntOrFloat() && bits >= 8 &&
        element.getIntOrFloatBitWidth() == bits)
        return DenseElementsAttr::getFromRawBuffer(
            type, ArrayRef(bytes, count * bits / 8));

    unsigned width =
        isa<IndexType>(element) ? 64 : element.getIntOrFloatBitWidth();
    std::vector<APInt> all;
    std::vector<APFloat> reals;

    for (size_t i = 0; i < count; i++) {
        uint64_t words[2] = {0, 0};
        size_t first = i * bits;

        memcpy(words, bytes + first / 8, std::max(bits / 8, 1u));
        words[0] >>= first % 8;
        all.push_back(APInt(128, words).trunc(width));
        if (real)
            reals.push_back(APFloat(real.getFloatSemantics(), all.back()));
    }

    if (real)
        return DenseElementsAttr::get(type, reals);

    return DenseElementsAttr::get(type, all);
}

yo_ten *yo_const(yo_def *d, yo_dtype t, int rank, const int64_t *shape,
                 const void *data)
{
    if (!opened(d) || !validshape(d, t, rank, shape))
        return nullptr;
    if (!data)
        return wrong(d, "a constant needs data");

    auto type = RankedTensorType::get(ArrayRef(shape, size_t(rank)),
                                      typeof(&d->ctx->mlir, t));
    OpBuilder b = OpBuilder::atBlockBegin(d->body);

    return newten(d, t,
                  ConstOp::create(b, d->func.getLoc(),
                                  elements(type, storebits(t), data)));
}

yo_ten *yo_axis(yo_def *d, int64_t n)
{
    if (!opened(d))
        return nullptr;
    if (n <= 0)
        return wrong(d, "an axis needs a positive length");

    /* At the start, an axis can be used everywhere.  */
    OpBuilder b = OpBuilder::atBlockBegin(d->body);
    Value v = AxisOp::create(b, d->func.getLoc(), d->ctx->axes++, uint64_t(n));

    return newten(d, YO_INDEX, v);
}

yo_ten *yo_for(yo_kern *k, int64_t n)
{
    if (!opened(k))
        return nullptr;
    if (!k->iskern)
        return wrong(k, "only a kernel has loops");
    if (n < 0)
        return wrong(k, "a loop cannot run %lld times", (long long)n);

    /* Any place may change in the loop.  Those that do not are removed after
       lowering.  */
    SmallVector<Value> now;
    for (const Place &place : k->places)
        now.push_back(place.now);

    auto loop = ForOp::create(k->build, k->func.getLoc(), n, now);
    Block *body = &loop.getBody().front();

    k->loops.push_back({loop, k->places.size()});
    k->build.setInsertionPointToEnd(body);

    for (auto [place, in] : llvm::zip(k->places, body->getArguments().drop_front()))
        place.now = in;

    return newten(k, YO_INDEX, body->getArgument(0));
}

void yo_end(yo_kern *k)
{
    if (!opened(k))
        return;

    if (k->loops.empty()) {
        wrong(k, "yo_end without yo_for");
        return;
    }

    yo::Loop loop = k->loops.back();
    k->loops.pop_back();

    SmallVector<Value> last;
    for (size_t i = 0; i < loop.places; i++)
        last.push_back(k->places[i].now);

    YieldOp::create(k->build, k->func.getLoc(), last);
    k->build.setInsertionPointAfter(loop.op);

    for (size_t i = 0; i < loop.places; i++)
        k->places[i].now = loop.op.getResult(unsigned(i));
}

void yo_ret(yo_def *d, yo_ten *v)
{
    if (!opened(d) || !v)
        return;

    if (d->iskern || d->result || v->def != d) {
        wrong(d, d->iskern   ? "a kernel returns nothing; use yo_store"
                 : d->result ? "a definition has only one result"
                             : "the result belongs to another definition");
        return;
    }

    Value value = valueof(v);
    if (!axesof(value).empty()) {
        wrong(d, "the result depends on an axis; use yo_bind first");
        return;
    }

    finish(d, value);
    d->result = v->type;
}

/* Check the arguments of a call of D in USER.  */
static bool validcall(yo_def *user, yo_def *d, int n, yo_ten *const *args)
{
    if (user->ctx != d->ctx || d->iskern) {
        wrong(user, d->iskern ? "a kernel is launched, not called"
                              : "the definition belongs to another context");
        return false;
    }

    if (size_t(n) != d->args.size()) {
        wrong(user, "the definition takes %zu arguments, not %d",
              d->args.size(), n);
        return false;
    }

    for (int i = 0; i < n; i++) {
        Type want = d->body->getArgument(unsigned(i)).getType();

        if (args[i]->type != d->args[size_t(i)] ||
            valueof(args[i]).getType() != want) {
            wrong(user, "argument %d has the wrong type or shape", i);
            return false;
        }
    }

    return true;
}

yo_ten *yo_calln(yo_def *d, int n, yo_ten *const *args)
{
    if (n < 1) {
        yo_fail("a call needs an argument, which tells where it belongs");
        return nullptr;
    }

    yo_def *user = common(n, args);
    if (!user)
        return nullptr;
    if (!d || user == d)
        return wrong(user, "a definition cannot call %s",
                     d ? "itself" : "NULL");

    if (closedef(d))
        return wrong(user, "%s", std::string(yo_error()).c_str());
    if (!validcall(user, d, n, args))
        return nullptr;

    SmallVector<Value> values;
    for (int i = 0; i < n; i++)
        values.push_back(valueof(args[i]));

    return newten(user, d->result,
                  CallOp::create(user->build, d->func.getLoc(),
                                 d->func.getResultTypes()[0],
                                 SymbolTable::getSymbolName(d->func), values,
                                 nullptr, nullptr));
}
