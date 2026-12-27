/* From the dialect of YoPi to loops of linalg on tensors.
   SPDX-License-Identifier: MIT

   Each yo.bind, yo.reduce and yo.store becomes one linalg.generic, whose loops
   are the axes of its value.  Elements at positions that are sums of axes, like
   "2 * axis + other + shift", become operands, so that MLIR knows all about
   their access.  Other positions become
   tensor.extract in the body.

   Scalars have no place of their own in the result: each linalg.generic
   repeats those that it needs.  Tensors get the types that they have in
   memory.  */

#include "gen.h"

#include "ir.h"

#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace yo {

namespace {

/* What became of the values of a kernel.  Scalars from yo.reduce are here with
   the tensor of their results over the axes that are left.  */
using Known = llvm::DenseMap<Value, Value>;

/* Return the tensor type T with elements as in memory.  */
RankedTensorType storedtensor(Type t)
{
    auto shaped = cast<RankedTensorType>(t);

    return RankedTensorType::get(shaped.getShape(),
                                 stored(shaped.getElementType()));
}

/* Return the positions of the first tensor that V becomes a part of.  */
ValueRange placeof(Value v)
{
    for (Operation *user : v.getUsers()) {
        if (auto store = dyn_cast<StoreOp>(user))
            return store.getIndices();
        if (auto bind = dyn_cast<BindOp>(user))
            return bind.getAxes();
        if (isa<Elementwise>(user)) {
            ValueRange found = placeof(user->getResult(0));
            if (!found.empty())
                return found;
        }
    }

    return {};
}

/* Return the axes that are left of the reduction V, in the order in which its
   user has them, so that nobody has to transpose the results.  */
SmallVector<Value> layoutof(Value v)
{
    Axes axes = axesof(v);
    SmallVector<Value> out;

    for (Value index : placeof(v)) {
        auto spot = spotof(index);
        if (spot && spot->axis && llvm::is_contained(axes, spot->axis) &&
            !llvm::is_contained(out, spot->axis.getResult()))
            out.push_back(spot->axis);
    }
    for (AxisOp axis : axes) {
        if (!llvm::is_contained(out, axis.getResult()))
            out.push_back(axis);
    }

    return out;
}

SmallVector<AxisOp> toaxes(ValueRange values)
{
    return llvm::map_to_vector(
        values, [](Value v) { return v.getDefiningOp<AxisOp>(); });
}

/* Repeats the computation of scalars in the body of a loop.  */
class Cloner {
public:
    /* The values that exist already, with plain types.  */
    llvm::DenseMap<Value, Value> done;

    /* INDEX returns the index of an axis.  */
    Cloner(OpBuilder &b, const Known &known, function_ref<Value(AxisOp)> index)
        : b(b), known(known), index(index)
    {
    }

    Value clone(Value v);

private:
    OpBuilder &b;
    const Known &known;
    function_ref<Value(AxisOp)> index;

    Value number(ConstOp op);
    Value load(Value source, ValueRange positions, Type type);
};

Value Cloner::number(ConstOp op)
{
    TypedAttr value = op.getValue();

    if (auto integer = dyn_cast<IntegerAttr>(value))
        value = IntegerAttr::get(plain(op.getType()), integer.getValue());
    else if (issmall(op.getType()))
        value = IntegerAttr::get(
            plain(op.getType()),
            cast<FloatAttr>(value).getValue().bitcastToAPInt());

    return arith::ConstantOp::create(b, op.getLoc(), value);
}

/* Return the element of SOURCE at POSITIONS, which has type TYPE.  */
Value Cloner::load(Value source, ValueRange positions, Type type)
{
    SmallVector<Value> at;
    for (Value v : positions)
        at.push_back(clone(v));

    Value v = tensor::ExtractOp::create(b, source.getLoc(), source, at);

    return frommemory(b, v, type);
}

Value Cloner::clone(Value v)
{
    if (Value old = done.lookup(v))
        return old;

    Operation *op = v.getDefiningOp();
    Value out;

    if (!op) {
        /* The number of an iteration.  */
        out = known.lookup(v);
    } else if (auto axis = dyn_cast<AxisOp>(op)) {
        out = index(axis);
    } else if (auto constant = dyn_cast<ConstOp>(op)) {
        out = number(constant);
    } else if (auto element = dyn_cast<LoadOp>(op)) {
        out = load(known.lookup(element.getSource()), element.getIndices(),
                   v.getType());
    } else if (isa<ReduceOp>(op)) {
        out = load(known.lookup(v), layoutof(v), v.getType());
    } else {
        SmallVector<Value> in;
        for (Value operand : op->getOperands())
            in.push_back(clone(operand));
        out = cast<Elementwise>(op).emit(b, in);
    }

    return done[v] = out;
}

/* Builds the linalg.generic for one scalar and its loops.  */
class Nest {
public:
    Nest(OpBuilder &b, Location loc, const Known &known, ArrayRef<AxisOp> loops)
        : b(b), loc(loc), known(known), loops(loops)
    {
    }

    /* Return the loops of V over OUT, whose dimensions are the first loops.
       With KIND, the other loops combine V into OUT.  */
    Value build(Value v, Value out, std::optional<Kind> kind);

private:
    OpBuilder &b;
    Location loc;
    const Known &known;
    ArrayRef<AxisOp> loops;

    SmallVector<Value> loads;
    SmallVector<Value> inputs;
    SmallVector<AffineMap> maps;
    llvm::SmallPtrSet<Operation *, 16> seen;

    std::optional<unsigned> numberof(AxisOp axis) const;
    std::optional<AffineExpr> exprof(Value v) const;
    void collect(Value v);
    bool addload(Value v, Value source, ValueRange positions);
    void addshape(unsigned rank);
    Value body(OpBuilder &b, ValueRange args, Value v,
               std::optional<Kind> kind) const;
};

std::optional<unsigned> Nest::numberof(AxisOp axis) const
{
    const auto *it = llvm::find(loops, axis);
    if (it == loops.end())
        return std::nullopt;

    return unsigned(it - loops.begin());
}

/* Return the position V as a sum of loops that starts at 0, without its constant
   part.  There is none if V falls while a loop grows, or has another form.  */
std::optional<AffineExpr> Nest::exprof(Value v) const
{
    if (auto spot = spotof(v)) {
        if (!spot->axis)
            return b.getAffineConstantExpr(0);
        if (auto number = numberof(spot->axis))
            return b.getAffineDimExpr(*number);
        return std::nullopt;
    }

    Operation *op = v.getDefiningOp();
    if (!isa_and_nonnull<AddOp, SubOp, MulOp>(op))
        return std::nullopt;

    Value left = op->getOperand(0), right = op->getOperand(1);
    auto x = exprof(left), y = exprof(right);
    if (!x || !y)
        return std::nullopt;
    if (isa<AddOp>(op))
        return *x + *y;

    auto fixed = [](Value v) -> std::optional<int64_t> {
        auto span = spanof(v);
        return span && span->lo == span->hi ? std::optional(span->lo)
                                            : std::nullopt;
    };
    if (isa<SubOp>(op))
        return fixed(right) ? x : std::nullopt;

    /* The constant part of the other factor is left out, too.  */
    if (auto times = fixed(right); times && *times > 0)
        return *x * *times;
    if (auto times = fixed(left); times && *times > 0)
        return *y * *times;

    return std::nullopt;
}

/* Find the elements that V is computed from.  */
void Nest::collect(Value v)
{
    Operation *op = v.getDefiningOp();

    if (!op || isa<ShapedType>(v.getType()) || !seen.insert(op).second)
        return;

    if (isa<ReduceOp>(op)) {
        addload(v, known.lookup(v), layoutof(v));
        return;
    }

    if (auto load = dyn_cast<LoadOp>(op)) {
        if (addload(v, known.lookup(load.getSource()), load.getIndices()))
            return;
    }

    for (Value operand : op->getOperands())
        collect(operand);
}

/* Make the element V of SOURCE an operand, if its positions permit it.  */
bool Nest::addload(Value v, Value source, ValueRange positions)
{
    auto type = cast<RankedTensorType>(source.getType());
    SmallVector<OpFoldResult> offsets, sizes;
    SmallVector<OpFoldResult> strides(positions.size(), b.getIndexAttr(1));
    SmallVector<int64_t> kept;
    SmallVector<AffineExpr> exprs;

    for (Value position : positions) {
        auto expr = exprof(position);
        auto span = spanof(position);
        if (!expr || !span)
            return false;

        int64_t size = span->hi - span->lo + 1;
        offsets.push_back(b.getIndexAttr(span->lo));
        sizes.push_back(b.getIndexAttr(size));

        if (!isa<AffineConstantExpr>(*expr)) {
            kept.push_back(size);
            exprs.push_back(*expr);
        }
    }

    auto part = RankedTensorType::get(kept, type.getElementType());
    if (part != type)
        source = tensor::ExtractSliceOp::create(b, loc, part, source, offsets,
                                                sizes, strides);

    loads.push_back(v);
    inputs.push_back(source);
    maps.push_back(
        AffineMap::get(unsigned(loops.size()), 0, exprs, b.getContext()));

    return true;
}

/* Linalg takes the length of each loop from an operand.  Add one without use
   for the loops that no operand has.  */
void Nest::addshape(unsigned rank)
{
    llvm::SmallBitVector have(unsigned(loops.size()));
    have.set(0, rank);

    for (AffineMap map : maps) {
        for (AffineExpr expr : map.getResults()) {
            if (auto dim = dyn_cast<AffineDimExpr>(expr))
                have.set(dim.getPosition());
        }
    }

    SmallVector<int64_t> shape;
    SmallVector<AffineExpr> exprs;

    for (auto [i, axis] : llvm::enumerate(loops)) {
        if (have[unsigned(i)])
            continue;
        shape.push_back(int64_t(AxisOp(axis).getSize()));
        exprs.push_back(b.getAffineDimExpr(unsigned(i)));
    }

    if (shape.empty())
        return;

    inputs.push_back(tensor::EmptyOp::create(b, loc, shape, b.getI8Type()));
    maps.push_back(
        AffineMap::get(unsigned(loops.size()), 0, exprs, b.getContext()));
}

/* Permit another order for the sum or product that computes V.  */
void relax(Value v)
{
    auto op = v.getDefiningOp<arith::ArithFastMathInterface>();
    if (!op)
        return;

    auto flags = arith::FastMathFlags::contract | arith::FastMathFlags::reassoc;
    op->setAttr(op.getFastMathAttrName(),
                arith::FastMathFlagsAttr::get(v.getContext(), flags));
}

Value Nest::body(OpBuilder &b, ValueRange args, Value v,
                 std::optional<Kind> kind) const
{
    auto index = [&](AxisOp axis) -> Value {
        return linalg::IndexOp::create(b, loc, *numberof(axis));
    };
    Cloner cloner(b, known, index);

    for (auto [load, arg] : llvm::zip(loads, args))
        cloner.done[load] = frommemory(b, arg, load.getType());

    Value x = cloner.clone(v);
    if (!kind)
        return tomemory(b, x, v.getType());

    Value old = frommemory(b, args.back(), v.getType());
    x = arith::getReductionOp(kindof(*kind, v.getType()), b, loc, old, x);
    relax(x);

    return tomemory(b, x, v.getType());
}

Value Nest::build(Value v, Value out, std::optional<Kind> kind)
{
    unsigned rank = unsigned(cast<ShapedType>(out.getType()).getRank());

    collect(v);
    addshape(rank);

    SmallVector<AffineExpr> first;
    for (unsigned i = 0; i < rank; i++)
        first.push_back(b.getAffineDimExpr(i));
    maps.push_back(
        AffineMap::get(unsigned(loops.size()), 0, first, b.getContext()));

    SmallVector<utils::IteratorType> iterators(loops.size(),
                                               utils::IteratorType::reduction);
    std::fill_n(iterators.begin(), rank, utils::IteratorType::parallel);

    auto make = [&](OpBuilder &inner, Location, ValueRange args) {
        linalg::YieldOp::create(inner, loc, body(inner, args, v, kind));
    };

    return linalg::GenericOp::create(b, loc, out.getType(), inputs, out, maps,
                                     iterators, make)
        .getResult(0);
}

/* Lowers one kernel, operation by operation.  */
class Lowering {
public:
    explicit Lowering(OpBuilder &b) : b(b) {}

    void run(KernOp kern);

private:
    OpBuilder &b;
    Known known;

    Value empty(Location loc, ArrayRef<AxisOp> dims, Type element);
    void block(Block &block);
    void visit(ConstOp op);
    void visit(BindOp op);
    void visit(ReduceOp op);
    void visit(StoreOp op);
    void visit(UpdateOp op);
    void visit(ForOp op);
};

/* Return a tensor without values over the axes DIMS.  */
Value Lowering::empty(Location loc, ArrayRef<AxisOp> dims, Type element)
{
    SmallVector<int64_t> shape;
    for (AxisOp axis : dims)
        shape.push_back(int64_t(axis.getSize()));

    return tensor::EmptyOp::create(b, loc, shape, stored(element));
}

void Lowering::visit(ConstOp op)
{
    auto all = dyn_cast<DenseElementsAttr>(op.getValue());

    /* Scalars are repeated where they are used.  */
    if (!all)
        return;

    Type from = all.getElementType(), to = stored(from);
    if (issmall(from)) {
        all = all.mapValues(to, [&](const APFloat &x) {
            return x.bitcastToAPInt().zext(to.getIntOrFloatBitWidth());
        });
    } else if (isa<IntegerType, IndexType>(from)) {
        unsigned bits = to.getIntOrFloatBitWidth();
        bool sign = !from.isUnsignedInteger();

        all = all.mapValues(to, [&](const APInt &x) {
            return sign ? x.sextOrTrunc(bits) : x.zextOrTrunc(bits);
        });
    }

    known[op] = arith::ConstantOp::create(b, op.getLoc(), all);
}

void Lowering::visit(BindOp op)
{
    SmallVector<AxisOp> loops = toaxes(op.getAxes());
    Value out = empty(op.getLoc(), loops, op.getValue().getType());

    known[op] = Nest(b, op.getLoc(), known, loops)
                    .build(op.getValue(), out, std::nullopt);
}

/* A reduction is computed once for each index of the axes that are left, even
   if it is used in more loops.  */
void Lowering::visit(ReduceOp op)
{
    Location loc = op.getLoc();
    Type type = op.getType();
    SmallVector<AxisOp> loops = toaxes(layoutof(op.getResult()));

    Value start = arith::getIdentityValue(kindof(op.getKind(), type),
                                          plain(type), b, loc);
    Value out = empty(loc, loops, type);
    out = linalg::FillOp::create(b, loc, tomemory(b, start, type), out)
              .getResult(0);

    llvm::append_range(loops, toaxes(op.getAxes()));
    known[op] =
        Nest(b, loc, known, loops).build(op.getValue(), out, op.getKind());
}

void Lowering::visit(StoreOp op)
{
    Location loc = op.getLoc();
    Value dest = known.lookup(op.getDest());
    SmallVector<AxisOp> loops;
    SmallVector<OpFoldResult> offsets, sizes;
    SmallVector<OpFoldResult> strides(op.getIndices().size(),
                                      b.getIndexAttr(1));

    for (Value index : op.getIndices()) {
        Spot spot = *spotof(index);
        int64_t size = spot.axis ? int64_t(spot.axis.getSize()) : 1;

        offsets.push_back(b.getIndexAttr(spot.shift));
        sizes.push_back(b.getIndexAttr(size));
        if (spot.axis)
            loops.push_back(spot.axis);
    }

    Value out = empty(loc, loops, op.getValue().getType());
    Value part =
        Nest(b, loc, known, loops).build(op.getValue(), out, std::nullopt);

    if (part.getType() != dest.getType())
        part = tensor::InsertSliceOp::create(b, loc, part, dest, offsets, sizes,
                                             strides);
    known[op] = part;
}

void Lowering::visit(UpdateOp op)
{
    Location loc = op.getLoc();
    Value dest = known.lookup(op.getDest());
    llvm::SmallSetVector<Operation *, 4> axes;

    auto addaxes = [&](Value v) {
        for (AxisOp axis : axesof(v))
            axes.insert(axis);
    };
    for (Value index : op.getIndices())
        addaxes(index);
    addaxes(op.getValue());

    SmallVector<int64_t> sizes;
    for (Operation *axis : axes)
        sizes.push_back(int64_t(cast<AxisOp>(axis).getSize()));

    Type type = op.getValue().getType();
    auto scatter = ScatterOp::create(b, loc, dest.getType(), op.getKindAttr(),
                                     type, sizes, dest);

    OpBuilder::InsertionGuard guard(b);
    Block &body = scatter.getBody().emplaceBlock();
    b.setInsertionPointToEnd(&body);

    llvm::DenseMap<Operation *, Value> indices;
    for (Operation *axis : axes)
        indices[axis] = body.addArgument(b.getIndexType(), loc);

    auto index = [&](AxisOp axis) { return indices.lookup(axis); };
    Cloner cloner(b, known, index);
    SmallVector<Value> out;

    for (Value v : op.getIndices())
        out.push_back(cloner.clone(v));
    out.push_back(tomemory(b, cloner.clone(op.getValue()), type));
    YieldOp::create(b, loc, out);

    known[op] = scatter->getResult(0);
}

void Lowering::visit(ForOp op)
{
    Location loc = op.getLoc();
    Value zero = arith::ConstantIndexOp::create(b, loc, 0);
    Value one = arith::ConstantIndexOp::create(b, loc, 1);
    Value count =
        arith::ConstantIndexOp::create(b, loc, int64_t(op.getCount()));

    SmallVector<Value> starts;
    for (Value v : op.getStarts())
        starts.push_back(known.lookup(v));

    auto loop = scf::ForOp::create(b, loc, zero, count, one, starts);
    OpBuilder::InsertionGuard guard(b);
    Block &body = op.getBody().front();

    if (starts.empty())
        b.setInsertionPoint(loop.getBody()->getTerminator());
    else
        b.setInsertionPointToEnd(loop.getBody());

    for (auto [old, now] :
         llvm::zip(body.getArguments(), loop.getBody()->getArguments()))
        known[old] = now;

    block(body);

    if (!starts.empty()) {
        SmallVector<Value> last;
        for (Value v : body.getTerminator()->getOperands())
            last.push_back(known.lookup(v));
        scf::YieldOp::create(b, loc, last);
    }

    for (auto [old, now] : llvm::zip(op.getResults(), loop.getResults()))
        known[old] = now;
}

void Lowering::block(Block &block)
{
    for (Operation &op : block.without_terminator()) {
        llvm::TypeSwitch<Operation *>(&op)
            .Case<ConstOp, BindOp, ReduceOp, StoreOp, UpdateOp, ForOp>(
                [&](auto x) { visit(x); })
            .Case<EmptyOp>([&](EmptyOp x) {
                auto type = storedtensor(x.getType());
                known[x] = tensor::EmptyOp::create(
                    b, x.getLoc(), type.getShape(), type.getElementType());
            });
    }
}

void Lowering::run(KernOp kern)
{
    Location loc = kern.getLoc();
    SmallVector<Type> types;
    for (Type t : kern.getArgumentTypes())
        types.push_back(storedtensor(t));

    b.setInsertionPoint(kern);
    auto func = func::FuncOp::create(b, loc, kern.getSymName(),
                                     b.getFunctionType(types, types));
    Block *entry = func.addEntryBlock();
    Block &body = kern.getBody().front();
    b.setInsertionPointToStart(entry);

    for (auto [old, now] : llvm::zip(body.getArguments(), entry->getArguments()))
        known[old] = now;

    block(body);

    SmallVector<Value> last;
    for (Value v : body.getTerminator()->getOperands())
        last.push_back(known.lookup(v));
    func::ReturnOp::create(b, loc, last);

    kern.erase();
}

struct Lower : PassWrapper<Lower, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Lower)

    StringRef getArgument() const final { return "yo-lower"; }
    StringRef getDescription() const final { return "Turn axes into loops"; }

    void getDependentDialects(DialectRegistry &r) const final
    {
        r.insert<arith::ArithDialect, func::FuncDialect, linalg::LinalgDialect,
                 math::MathDialect, scf::SCFDialect, tensor::TensorDialect>();
    }

    void runOnOperation() final
    {
        ModuleOp module = getOperation();
        uint64_t nextid = 0;

        module.walk([&](AxisOp axis) {
            nextid = std::max(nextid, uint64_t(axis.getId()) + 1);
        });

        /* First, only elements are left in the dialect of YoPi itself.  */
        RewritePatternSet set(&getContext());
        addwhole(set, nextid);
        LoadOp::getCanonicalizationPatterns(set, &getContext());

        if (failed(applyPatternsGreedily(module, std::move(set))))
            return signalPassFailure();

        OpBuilder b(&getContext());
        for (KernOp kern : llvm::to_vector(module.getOps<KernOp>()))
            Lowering(b).run(kern);
    }
};

} // namespace

std::unique_ptr<Pass> newlower()
{
    return std::make_unique<Lower>();
}

} // namespace yo
