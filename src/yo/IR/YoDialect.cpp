//===- YoDialect.cpp - The dialect of Yo ----------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yo/IR/YoDialect.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/FunctionImplementation.h"
#include "mlir/Transforms/InliningUtils.h"
#include "yo/Support/Size.h"

using namespace mlir;

#include "yo/IR/YoDialect.cpp.inc"
#include "yo/IR/YoEnums.cpp.inc"
#include "yo/IR/YoInterfaces.cpp.inc"

#define GET_OP_CLASSES
#include "yo/IR/YoOps.cpp.inc"

namespace yo {

namespace {

/// Everything may be inlined, as nothing has effects.
struct yo_inliner : DialectInlinerInterface {
  using DialectInlinerInterface::DialectInlinerInterface;

  bool isLegalToInline(Operation *, Operation *, bool) const final {
    return true;
  }

  bool isLegalToInline(Region *, Region *, bool, IRMapping &) const final {
    return true;
  }

  bool isLegalToInline(Operation *, Region *, bool, IRMapping &) const final {
    return true;
  }

  void handleTerminator(Operation *op, ValueRange results) const final {
    for (auto [old, v] : llvm::zip(results, op->getOperands()))
      old.replaceAllUsesWith(v);
  }
};

} // namespace

void YoDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "yo/IR/YoOps.cpp.inc"
      >();
  addInterfaces<yo_inliner>();
}

Operation *YoDialect::materializeConstant(OpBuilder &b, Attribute val, Type ty,
                                          Location loc) {
  auto typed = dyn_cast<TypedAttr>(val);
  if (!typed || typed.getType() != ty)
    return nullptr;

  return ConstOp::create(b, loc, typed);
}

// Elements.

LogicalResult infer_elementwise_type(std::optional<Location> loc,
                                   ValueRange operands, bool is_compare,
                                   SmallVectorImpl<Type> &out) {
  Type element = getElementTypeOrSelf(operands[0].getType());
  RankedTensorType shape;

  for (Value v : operands) {
    auto ty = dyn_cast<RankedTensorType>(v.getType());

    if (getElementTypeOrSelf(v.getType()) != element)
      return emitOptionalError(loc, "two operands have different types");
    if (ty && shape && ty != shape)
      return emitOptionalError(loc, "two tensors have different shapes");
    if (ty)
      shape = ty;
  }

  if (is_compare)
    element = IntegerType::get(element.getContext(), 1, IntegerType::Unsigned);

  out.push_back(shape ? Type(shape.clone(element)) : element);

  return success();
}

LogicalResult SelectOp::verify() {
  auto cond = dyn_cast<IntegerType>(getElementTypeOrSelf(getCond()));

  if (!cond || cond.getWidth() != 1)
    return emitOpError("needs a condition of type ui1");
  if (isa<ShapedType>(getCond().getType()) &&
      failed(verifyCompatibleShape(getCond().getType(), getType())))
    return emitOpError("needs operands of one shape");

  return success();
}

// Axes and memory.

OpFoldResult CopyOp::fold(FoldAdaptor) { return getSource(); }

static LogicalResult check_axes(Operation *op, ValueRange axes) {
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

/// Return whether the order of the lengths \p A and \p B is known.
static bool can_compare(int64_t a, int64_t b) {
  return isDynamicSize(a) == isDynamicSize(b) &&
         (!isDynamicSize(a) || getDynamicNumber(a) == getDynamicNumber(b));
}

static std::string get_length_text(int64_t size) {
  if (!isDynamicSize(size))
    return std::to_string(size);
  int64_t offset = getDynamicOffset(size);
  std::string text = "N" + std::to_string(getDynamicNumber(size));
  return offset ? text + (offset > 0 ? "+" : "") + std::to_string(offset)
                : text;
}

LogicalResult AxisOp::verify() {
  int64_t size = int64_t(getSize());
  if (size <= 0 && !isDynamicSize(size))
    return emitOpError("needs a positive length");
  return success();
}

static LogicalResult check_place(Operation *op, Type val, ShapedType shape,
                                ValueRange indices) {
  if (int64_t(indices.size()) != shape.getRank())
    return op->emitOpError("needs one position for each dimension");
  if (val != shape.getElementType())
    return op->emitOpError("has a value of another type than its tensor");

  for (auto [idx, size] : llvm::zip(indices, get_lengths(shape))) {
    auto span = get_index_range(idx);

    // The launch checks what depends on two dynamic lengths.
    if (span && span->lo >= 0 && !can_compare(span->hi, size))
      continue;

    if (span && (span->lo < 0 || span->hi >= size))
      return op->emitOpError("reaches position ")
             << get_length_text(span->lo < 0 ? span->lo : span->hi)
             << " of a dimension of length " << get_length_text(size);
  }

  return success();
}

LogicalResult LoadOp::verify() {
  return check_place(*this, getType(), getSource().getType(), getIndices());
}

LogicalResult BindOp::verify() {
  if (failed(check_axes(*this, getAxes())))
    return failure();

  ShapedType ty = getResult().getType();
  if (ty.getRank() != int64_t(getAxes().size()) ||
      ty.getElementType() != getValue().getType())
    return emitOpError("has a result of the wrong type");

  for (auto [axis, size] : llvm::zip(getAxes(), get_lengths(ty))) {
    if (int64_t(axis.getDefiningOp<AxisOp>().getSize()) != size)
      return emitOpError("has a result of the wrong shape");
  }

  return success();
}

LogicalResult ReduceOp::verify() { return check_axes(*this, getAxes()); }

LogicalResult StoreOp::verify() {
  if (!is_distinct(getIndices()))
    return emitOpError("needs a place of its own for each index");

  return check_place(*this, getValue().getType(), getDest().getType(),
                    getIndices());
}

LogicalResult UpdateOp::verify() {
  if (Value mask = getMask()) {
    if (!mask.getType().isInteger(1))
      return emitOpError("needs a condition of type ui1");
    // Only the program knows which positions the mask leaves out.
    if (int64_t(getIndices().size()) != getDest().getType().getRank() ||
        getValue().getType() != getDest().getType().getElementType())
      return emitOpError("does not fit to its tensor");
    return success();
  }
  return check_place(*this, getValue().getType(), getDest().getType(),
                    getIndices());
}

// Functions and loops.

static ParseResult parseFunction(OpAsmParser &parser, OperationState &state,
                                 StringAttr ty, StringAttr args,
                                 StringAttr res) {
  auto make = [](Builder &b, ArrayRef<Type> in, ArrayRef<Type> out,
                 function_interface_impl::VariadicFlag,
                 std::string &) { return b.getFunctionType(in, out); };

  return function_interface_impl::parseFunctionOp(parser, state, false, ty,
                                                  make, args, res);
}

template <typename func>
static void buildFunction(OpBuilder &b, OperationState &state, StringRef name) {
  state.addAttribute(SymbolTable::getSymbolAttrName(), b.getStringAttr(name));
  state.addAttribute(func::getFunctionTypeAttrName(state.name),
                     TypeAttr::get(b.getFunctionType({}, {})));
  state.addRegion()->emplaceBlock();
}

#define YO_FUNC(Func)                                                          \
  ParseResult Func::parse(OpAsmParser &parser, OperationState &state) {        \
    return parseFunction(parser, state, getFunctionTypeAttrName(state.name),   \
                         getArgAttrsAttrName(state.name),                      \
                         getResAttrsAttrName(state.name));                     \
  }                                                                            \
                                                                               \
  void Func::print(OpAsmPrinter &p) {                                          \
    function_interface_impl::printFunctionOp(                                  \
        p, *this, false, getFunctionTypeAttrName(), getArgAttrsAttrName(),     \
        getResAttrsAttrName());                                                \
  }                                                                            \
                                                                               \
  void Func::build(OpBuilder &b, OperationState &state, StringRef name) {      \
    buildFunction<Func>(b, state, name);                                       \
  }

YO_FUNC(DefOp)
YO_FUNC(KernOp)

#undef YO_FUNC

CallInterfaceCallable CallOp::getCallableForCallee() { return getCalleeAttr(); }

void CallOp::setCalleeFromCallable(CallInterfaceCallable callee) {
  setCalleeAttr(cast<FlatSymbolRefAttr>(cast<SymbolRefAttr>(callee)));
}

Operation::operand_range CallOp::getArgOperands() { return getValues(); }

MutableOperandRange CallOp::getArgOperandsMutable() {
  return getValuesMutable();
}

LogicalResult CallOp::verifySymbolUses(SymbolTableCollection &table) {
  auto def = table.lookupNearestSymbolFrom<DefOp>(*this, getCalleeAttr());

  if (!def)
    return emitOpError("calls an unknown definition");
  if (TypeRange(def.getArgumentTypes()) != TypeRange(getValues()) ||
      TypeRange(def.getResultTypes()) != TypeRange(getResult()))
    return emitOpError("does not fit to the type of the definition");

  return success();
}

void ForOp::build(OpBuilder &b, OperationState &state, int64_t count,
                  ValueRange starts, Value first) {
  auto &props = state.getOrAddProperties<Properties>();
  props.count = b.getI64IntegerAttr(count);
  props.operandSegmentSizes = {int32_t(starts.size()), first ? 1 : 0};
  state.addOperands(starts);
  if (first)
    state.addOperands(first);
  state.addTypes(starts.getTypes());

  Block &body = state.addRegion()->emplaceBlock();
  body.addArgument(b.getIndexType(), state.location);
  for (Value v : starts)
    body.addArgument(v.getType(), v.getLoc());
}

void IfOp::build(OpBuilder &, OperationState &state, Value cond,
                 TypeRange results) {
  state.addOperands(cond);
  state.addTypes(results);
  state.addRegion()->emplaceBlock();
  state.addRegion()->emplaceBlock();
}

// Interfaces of steps.

LogicalResult StepOp::verifySymbolUses(SymbolTableCollection &table) {
  if (!table.lookupNearestSymbolFrom(*this, getCalleeAttr()))
    return emitOpError("launches an unknown function");

  return success();
}

/// Buffers are read or written, and tensors are values without effects.
template <typename op_t>
static void addEffects(
    op_t op,
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>> &out) {
  for (OpOperand &v : op->getOpOperands()) {
    if (!isa<MemRefType>(v.get().getType()))
      continue;
    if (op.reads(v))
      out.emplace_back(MemoryEffects::Read::get(), &v);
    if (op.isDpsInit(&v))
      out.emplace_back(MemoryEffects::Write::get(), &v);
  }
}

/// Replace \p Op by the same operation on buffers.
static LogicalResult
bufferizeOperands(RewriterBase &b, DestinationStyleOpInterface op,
                  const bufferization::BufferizationOptions &options,
                  bufferization::BufferizationState &state) {
  SmallVector<Value> operands;
  for (Value v : op->getOperands()) {
    if (isa<TensorType>(v.getType())) {
      auto memory = bufferization::getBuffer(b, v, options, state);
      if (failed(memory))
        return failure();
      v = *memory;
    }
    operands.push_back(v);
  }

  auto fresh = cast<DestinationStyleOpInterface>(
      cloneWithoutRegions(b, op, TypeRange{}, operands));
  for (auto [to, from] : llvm::zip(fresh->getRegions(), op->getRegions()))
    to.takeBody(from);
  bufferization::replaceOpWithBufferizedValues(
      b, op, SmallVector<Value>(fresh.getDpsInits()));
  return success();
}

#define YO_DESTINATION(Op)                                                     \
  void Op::getEffects(                                                         \
      SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>      \
          &Out) {                                                              \
    addEffects(*this, Out);                                                    \
  }                                                                            \
                                                                               \
  LogicalResult Op::bufferize(                                                 \
      RewriterBase &B, const bufferization::BufferizationOptions &Options,     \
      bufferization::BufferizationState &State) {                              \
    return bufferizeOperands(B, *this, Options, State);                        \
  }

YO_DESTINATION(ScatterOp)
YO_DESTINATION(WordsOp)
YO_DESTINATION(StepOp)

#undef YO_DESTINATION

bool ScatterOp::hasOwnRows() {
  Block &body = getBody().front();
  auto ty = cast<ShapedType>(getDest().getType());
  return body.getNumArguments() && ty.getRank() &&
         ty.getElementTypeBitWidth() >= 8 &&
         body.getTerminator()->getOperand(0) == body.getArgument(0);
}

void TestOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>> &out) {
  if (isa<MemRefType>(getSource().getType()))
    out.emplace_back(MemoryEffects::Read::get(), &getSourceMutable());
}

LogicalResult
TestOp::bufferize(RewriterBase &b,
                  const bufferization::BufferizationOptions &options,
                  bufferization::BufferizationState &state) {
  auto memory = bufferization::getBuffer(b, getSource(), options, state);
  if (failed(memory))
    return failure();
  bufferization::replaceOpWithNewBufferizedOp<TestOp>(b, *this, b.getI1Type(),
                                                      *memory);
  return success();
}

int64_t WordsOp::getNumParts() {
  auto ty = cast<ShapedType>(getSource().getType());
  int64_t last = ty.getRank() - 1;
  if (int64_t(getDim()) == last)
    return last ? ty.getDimSize(0) : 1;
  return ty.getDimSize(last) / 64;
}

} // namespace yo
