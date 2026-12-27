/* The dialect of YoPi: verification of its operations.
   SPDX-License-Identifier: MIT  */

#include "ir.h"

#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/FunctionImplementation.h"
#include "mlir/Transforms/InliningUtils.h"

using namespace mlir;

#include "ir-dialect.cpp.inc"
#include "ir-enums.cpp.inc"
#include "ir-iface.cpp.inc"

#define GET_OP_CLASSES
#include "ir-ops.cpp.inc"

namespace yo {

namespace {

/* Everything may be inlined, as nothing has effects.  */
struct Inliner : DialectInlinerInterface {
    using DialectInlinerInterface::DialectInlinerInterface;

    bool isLegalToInline(Operation *, Operation *, bool) const final
    {
        return true;
    }

    bool isLegalToInline(Region *, Region *, bool, IRMapping &) const final
    {
        return true;
    }

    bool isLegalToInline(Operation *, Region *, bool, IRMapping &) const final
    {
        return true;
    }

    void handleTerminator(Operation *op, ValueRange results) const final
    {
        for (auto [old, v] : llvm::zip(results, op->getOperands()))
            old.replaceAllUsesWith(v);
    }
};

} // namespace

void YoDialect::initialize()
{
    addOperations<
#define GET_OP_LIST
#include "ir-ops.cpp.inc"
        >();
    addInterfaces<Inliner>();
}

Operation *YoDialect::materializeConstant(OpBuilder &b, Attribute value,
                                          Type type, Location loc)
{
    auto typed = dyn_cast<TypedAttr>(value);
    if (!typed || typed.getType() != type)
        return nullptr;

    return ConstOp::create(b, loc, typed);
}

/* Elements.  */

LogicalResult infereach(std::optional<Location> loc, ValueRange operands,
                        bool iscompare, SmallVectorImpl<Type> &out)
{
    Type element = getElementTypeOrSelf(operands[0].getType());
    RankedTensorType shape;

    for (Value v : operands) {
        auto type = dyn_cast<RankedTensorType>(v.getType());

        if (getElementTypeOrSelf(v.getType()) != element)
            return emitOptionalError(loc, "two operands have different types");
        if (type && shape && type != shape)
            return emitOptionalError(loc, "two tensors have different shapes");
        if (type)
            shape = type;
    }

    if (iscompare)
        element = IntegerType::get(element.getContext(), 1,
                                   IntegerType::Unsigned);

    out.push_back(shape ? Type(shape.clone(element)) : element);

    return success();
}

LogicalResult SelectOp::verify()
{
    auto cond = dyn_cast<IntegerType>(getElementTypeOrSelf(getCond()));

    if (!cond || cond.getWidth() != 1)
        return emitOpError("needs a condition of type ui1");
    if (isa<ShapedType>(getCond().getType()) &&
        failed(verifyCompatibleShape(getCond().getType(), getType())))
        return emitOpError("needs operands of one shape");

    return success();
}

/* Axes and memory.  */

static LogicalResult checkaxes(Operation *op, ValueRange axes)
{
    llvm::SmallPtrSet<Operation *, 8> seen;

    for (Value v : axes) {
        auto axis = v.getDefiningOp<AxisOp>();

        if (!axis)
            return op->emitOpError("needs axes, not other positions");
        if (!seen.insert(axis).second)
            return op->emitOpError("has the same axis twice");
    }

    return success();
}

static LogicalResult checkplace(Operation *op, Type value, ShapedType shape,
                                ValueRange indices)
{
    if (int64_t(indices.size()) != shape.getRank())
        return op->emitOpError("needs one position for each dimension");
    if (value != shape.getElementType())
        return op->emitOpError("has a value of another type than its tensor");

    for (auto [index, size] : llvm::zip(indices, shape.getShape())) {
        auto span = spanof(index);

        if (span && (span->lo < 0 || span->hi >= size))
            return op->emitOpError("reaches position ")
                   << (span->lo < 0 ? span->lo : span->hi)
                   << " of a dimension of length " << size;
    }

    return success();
}

LogicalResult LoadOp::verify()
{
    return checkplace(*this, getType(), getSource().getType(), getIndices());
}

LogicalResult BindOp::verify()
{
    if (failed(checkaxes(*this, getAxes())))
        return failure();

    ShapedType type = getResult().getType();
    if (type.getRank() != int64_t(getAxes().size()) ||
        type.getElementType() != getValue().getType())
        return emitOpError("has a result of the wrong type");

    for (auto [axis, size] : llvm::zip(getAxes(), type.getShape())) {
        if (int64_t(axis.getDefiningOp<AxisOp>().getSize()) != size)
            return emitOpError("has a result of the wrong shape");
    }

    return success();
}

LogicalResult ReduceOp::verify()
{
    return checkaxes(*this, getAxes());
}

LogicalResult StoreOp::verify()
{
    if (!isdistinct(getIndices()))
        return emitOpError("needs a place of its own for each index");

    return checkplace(*this, getValue().getType(), getDest().getType(),
                      getIndices());
}

LogicalResult UpdateOp::verify()
{
    return checkplace(*this, getValue().getType(), getDest().getType(),
                      getIndices());
}

/* Functions and loops.  */

static ParseResult parsefunc(OpAsmParser &parser, OperationState &state,
                             StringAttr type, StringAttr args, StringAttr res)
{
    auto make = [](Builder &b, ArrayRef<Type> in, ArrayRef<Type> out,
                   function_interface_impl::VariadicFlag, std::string &) {
        return b.getFunctionType(in, out);
    };

    return function_interface_impl::parseFunctionOp(parser, state, false, type,
                                                    make, args, res);
}

template <typename Func>
static void buildfunc(OpBuilder &b, OperationState &state, StringRef name)
{
    state.addAttribute(SymbolTable::getSymbolAttrName(), b.getStringAttr(name));
    state.addAttribute(Func::getFunctionTypeAttrName(state.name),
                       TypeAttr::get(b.getFunctionType({}, {})));
    state.addRegion()->emplaceBlock();
}

#define YO_FUNC(Func)                                                          \
    ParseResult Func::parse(OpAsmParser &parser, OperationState &state)        \
    {                                                                          \
        return parsefunc(parser, state, getFunctionTypeAttrName(state.name),   \
                         getArgAttrsAttrName(state.name),                      \
                         getResAttrsAttrName(state.name));                     \
    }                                                                          \
                                                                               \
    void Func::print(OpAsmPrinter &p)                                          \
    {                                                                          \
        function_interface_impl::printFunctionOp(                              \
            p, *this, false, getFunctionTypeAttrName(), getArgAttrsAttrName(), \
            getResAttrsAttrName());                                            \
    }                                                                          \
                                                                               \
    void Func::build(OpBuilder &b, OperationState &state, StringRef name)      \
    {                                                                          \
        buildfunc<Func>(b, state, name);                                       \
    }

YO_FUNC(DefOp)
YO_FUNC(KernOp)

#undef YO_FUNC

CallInterfaceCallable CallOp::getCallableForCallee()
{
    return getCalleeAttr();
}

void CallOp::setCalleeFromCallable(CallInterfaceCallable callee)
{
    setCalleeAttr(cast<FlatSymbolRefAttr>(cast<SymbolRefAttr>(callee)));
}

Operation::operand_range CallOp::getArgOperands()
{
    return getValues();
}

MutableOperandRange CallOp::getArgOperandsMutable()
{
    return getValuesMutable();
}

LogicalResult CallOp::verifySymbolUses(SymbolTableCollection &table)
{
    auto def = table.lookupNearestSymbolFrom<DefOp>(*this, getCalleeAttr());

    if (!def)
        return emitOpError("calls an unknown definition");
    if (TypeRange(def.getArgumentTypes()) != TypeRange(getValues()) ||
        TypeRange(def.getResultTypes()) != TypeRange(getResult()))
        return emitOpError("does not fit to the type of the definition");

    return success();
}

void ForOp::build(OpBuilder &b, OperationState &state, int64_t count,
                  ValueRange starts)
{
    state.addAttribute(getCountAttrName(state.name), b.getI64IntegerAttr(count));
    state.addOperands(starts);
    state.addTypes(starts.getTypes());

    Block &body = state.addRegion()->emplaceBlock();
    body.addArgument(b.getIndexType(), state.location);
    for (Value v : starts)
        body.addArgument(v.getType(), v.getLoc());
}

/* Interfaces of steps.  */

LogicalResult StepOp::verifySymbolUses(SymbolTableCollection &table)
{
    if (!table.lookupNearestSymbolFrom(*this, getCalleeAttr()))
        return emitOpError("launches an unknown function");

    return success();
}

void StepOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>> &out)
{
    for (OpOperand &v : getInputsMutable()) {
        if (isa<MemRefType>(v.get().getType()))
            out.emplace_back(MemoryEffects::Read::get(), &v);
    }

    for (OpOperand &v : getOutputsMutable()) {
        if (!isa<MemRefType>(v.get().getType()))
            continue;
        if (getKeeps()[v.getOperandNumber() - getInputs().size()])
            out.emplace_back(MemoryEffects::Read::get(), &v);
        out.emplace_back(MemoryEffects::Write::get(), &v);
    }
}

/* Return the number of OPERAND among the outputs of STEP, or -1.  */
static int outputof(StepOp step, OpOperand &operand)
{
    int number = int(operand.getOperandNumber()) - int(step.getInputs().size());

    return number < int(step.getOutputs().size()) ? number : -1;
}

bool StepOp::bufferizesToMemoryRead(OpOperand &operand,
                                    const bufferization::AnalysisState &)
{
    int number = outputof(*this, operand);

    return number < 0 || getKeeps()[number];
}

bool StepOp::bufferizesToMemoryWrite(OpOperand &operand,
                                     const bufferization::AnalysisState &)
{
    return outputof(*this, operand) >= 0;
}

bufferization::AliasingValueList
StepOp::getAliasingValues(OpOperand &operand,
                          const bufferization::AnalysisState &)
{
    int number = outputof(*this, operand);
    if (number < 0)
        return {};

    return {{getResult(unsigned(number)),
             bufferization::BufferRelation::Equivalent}};
}

bool StepOp::bufferizesToElementwiseAccess(const bufferization::AnalysisState &,
                                           ArrayRef<OpOperand *> operands)
{
    return llvm::all_of(operands, [&](OpOperand *v) {
        return outputof(*this, *v) >= 0 || getAligned()[v->getOperandNumber()];
    });
}

LogicalResult
StepOp::bufferize(RewriterBase &b,
                  const bufferization::BufferizationOptions &options,
                  bufferization::BufferizationState &state)
{
    SmallVector<Value> inputs, outputs;

    auto collect = [&](ValueRange from, SmallVector<Value> &to) {
        for (Value v : from) {
            auto memory = bufferization::getBuffer(b, v, options, state);
            if (failed(memory))
                return failure();
            to.push_back(*memory);
        }
        return success();
    };

    if (failed(collect(getInputs(), inputs)) ||
        failed(collect(getOutputs(), outputs)))
        return failure();

    StepOp::create(b, getLoc(), TypeRange{}, getCallee(), inputs, outputs,
                   getScalars(), getKeeps(), getAligned());
    bufferization::replaceOpWithBufferizedValues(b, *this, outputs);

    return success();
}

void ScatterOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>> &out)
{
    if (isa<TensorType>(getDest().getType()))
        return;

    out.emplace_back(MemoryEffects::Read::get(), &getDestMutable());
    out.emplace_back(MemoryEffects::Write::get(), &getDestMutable());
}

bool ScatterOp::bufferizesToMemoryRead(OpOperand &,
                                       const bufferization::AnalysisState &)
{
    return true;
}

bool ScatterOp::bufferizesToMemoryWrite(OpOperand &,
                                        const bufferization::AnalysisState &)
{
    return true;
}

bufferization::AliasingValueList
ScatterOp::getAliasingValues(OpOperand &, const bufferization::AnalysisState &)
{
    return {{getResult(), bufferization::BufferRelation::Equivalent}};
}

LogicalResult
ScatterOp::bufferize(RewriterBase &b,
                     const bufferization::BufferizationOptions &options,
                     bufferization::BufferizationState &state)
{
    auto memory = bufferization::getBuffer(b, getDest(), options, state);
    if (failed(memory))
        return failure();

    auto op = ScatterOp::create(b, getLoc(), TypeRange{}, getKindAttr(),
                                getType(), getSizes(), *memory);
    op.getBody().takeBody(getBody());
    bufferization::replaceOpWithBufferizedValues(b, *this, *memory);

    return success();
}

} // namespace yo
