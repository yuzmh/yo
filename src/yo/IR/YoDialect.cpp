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
struct YoInliner : DialectInlinerInterface {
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

  void handleTerminator(Operation *Op, ValueRange Results) const final {
    for (auto [Old, V] : llvm::zip(Results, Op->getOperands()))
      Old.replaceAllUsesWith(V);
  }
};

} // namespace

void YoDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "yo/IR/YoOps.cpp.inc"
      >();
  addInterfaces<YoInliner>();
}

Operation *YoDialect::materializeConstant(OpBuilder &B, Attribute Val, Type Ty,
                                          Location Loc) {
  auto Typed = dyn_cast<TypedAttr>(Val);
  if (!Typed || Typed.getType() != Ty)
    return nullptr;

  return ConstOp::create(B, Loc, Typed);
}

// Elements.

LogicalResult inferElementwiseType(std::optional<Location> Loc,
                                   ValueRange Operands, bool IsCompare,
                                   SmallVectorImpl<Type> &Out) {
  Type Element = getElementTypeOrSelf(Operands[0].getType());
  RankedTensorType Shape;

  for (Value V : Operands) {
    auto Ty = dyn_cast<RankedTensorType>(V.getType());

    if (getElementTypeOrSelf(V.getType()) != Element)
      return emitOptionalError(Loc, "two operands have different types");
    if (Ty && Shape && Ty != Shape)
      return emitOptionalError(Loc, "two tensors have different shapes");
    if (Ty)
      Shape = Ty;
  }

  if (IsCompare)
    Element = IntegerType::get(Element.getContext(), 1, IntegerType::Unsigned);

  Out.push_back(Shape ? Type(Shape.clone(Element)) : Element);

  return success();
}

LogicalResult SelectOp::verify() {
  auto Cond = dyn_cast<IntegerType>(getElementTypeOrSelf(getCond()));

  if (!Cond || Cond.getWidth() != 1)
    return emitOpError("needs a condition of type ui1");
  if (isa<ShapedType>(getCond().getType()) &&
      failed(verifyCompatibleShape(getCond().getType(), getType())))
    return emitOpError("needs operands of one shape");

  return success();
}

// Axes and memory.

OpFoldResult CopyOp::fold(FoldAdaptor) { return getSource(); }

static LogicalResult checkAxes(Operation *Op, ValueRange Axes) {
  llvm::SmallPtrSet<Operation *, 8> Seen;

  for (Value V : Axes) {
    auto Axis = V.getDefiningOp<AxisOp>();

    if (!Axis)
      return Op->emitOpError("needs axes, not other positions");
    if (!Seen.insert(Axis).second)
      return Op->emitOpError("has the same axis twice");
  }

  return success();
}

/// Return whether the order of the lengths \p A and \p B is known.
static bool canCompare(int64_t A, int64_t B) {
  return isDynamicSize(A) == isDynamicSize(B) &&
         (!isDynamicSize(A) || getDynamicNumber(A) == getDynamicNumber(B));
}

static std::string getLengthText(int64_t Size) {
  if (!isDynamicSize(Size))
    return std::to_string(Size);
  int64_t Offset = getDynamicOffset(Size);
  std::string Text = "N" + std::to_string(getDynamicNumber(Size));
  return Offset ? Text + (Offset > 0 ? "+" : "") + std::to_string(Offset)
                : Text;
}

LogicalResult AxisOp::verify() {
  int64_t Size = int64_t(getSize());
  if (Size <= 0 && !isDynamicSize(Size))
    return emitOpError("needs a positive length");
  return success();
}

static LogicalResult checkPlace(Operation *Op, Type Val, ShapedType Shape,
                                ValueRange Indices) {
  if (int64_t(Indices.size()) != Shape.getRank())
    return Op->emitOpError("needs one position for each dimension");
  if (Val != Shape.getElementType())
    return Op->emitOpError("has a value of another type than its tensor");

  for (auto [Idx, Size] : llvm::zip(Indices, getLengths(Shape))) {
    auto Span = getIndexRange(Idx);

    // The launch checks what depends on two dynamic lengths.
    if (Span && Span->Lo >= 0 && !canCompare(Span->Hi, Size))
      continue;

    if (Span && (Span->Lo < 0 || Span->Hi >= Size))
      return Op->emitOpError("reaches position ")
             << getLengthText(Span->Lo < 0 ? Span->Lo : Span->Hi)
             << " of a dimension of length " << getLengthText(Size);
  }

  return success();
}

LogicalResult LoadOp::verify() {
  return checkPlace(*this, getType(), getSource().getType(), getIndices());
}

LogicalResult BindOp::verify() {
  if (failed(checkAxes(*this, getAxes())))
    return failure();

  ShapedType Ty = getResult().getType();
  if (Ty.getRank() != int64_t(getAxes().size()) ||
      Ty.getElementType() != getValue().getType())
    return emitOpError("has a result of the wrong type");

  for (auto [Axis, Size] : llvm::zip(getAxes(), getLengths(Ty))) {
    if (int64_t(Axis.getDefiningOp<AxisOp>().getSize()) != Size)
      return emitOpError("has a result of the wrong shape");
  }

  return success();
}

LogicalResult ReduceOp::verify() { return checkAxes(*this, getAxes()); }

LogicalResult StoreOp::verify() {
  if (!isDistinct(getIndices()))
    return emitOpError("needs a place of its own for each index");

  return checkPlace(*this, getValue().getType(), getDest().getType(),
                    getIndices());
}

LogicalResult UpdateOp::verify() {
  if (Value Mask = getMask()) {
    if (!Mask.getType().isInteger(1))
      return emitOpError("needs a condition of type ui1");
    // Only the program knows which positions the mask leaves out.
    if (int64_t(getIndices().size()) != getDest().getType().getRank() ||
        getValue().getType() != getDest().getType().getElementType())
      return emitOpError("does not fit to its tensor");
    return success();
  }
  return checkPlace(*this, getValue().getType(), getDest().getType(),
                    getIndices());
}

// Functions and loops.

static ParseResult parseFunction(OpAsmParser &Parser, OperationState &State,
                                 StringAttr Ty, StringAttr Args,
                                 StringAttr Res) {
  auto Make = [](Builder &B, ArrayRef<Type> In, ArrayRef<Type> Out,
                 function_interface_impl::VariadicFlag,
                 std::string &) { return B.getFunctionType(In, Out); };

  return function_interface_impl::parseFunctionOp(Parser, State, false, Ty,
                                                  Make, Args, Res);
}

template <typename Func>
static void buildFunction(OpBuilder &B, OperationState &State, StringRef Name) {
  State.addAttribute(SymbolTable::getSymbolAttrName(), B.getStringAttr(Name));
  State.addAttribute(Func::getFunctionTypeAttrName(State.name),
                     TypeAttr::get(B.getFunctionType({}, {})));
  State.addRegion()->emplaceBlock();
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

void CallOp::setCalleeFromCallable(CallInterfaceCallable Callee) {
  setCalleeAttr(cast<FlatSymbolRefAttr>(cast<SymbolRefAttr>(Callee)));
}

Operation::operand_range CallOp::getArgOperands() { return getValues(); }

MutableOperandRange CallOp::getArgOperandsMutable() {
  return getValuesMutable();
}

LogicalResult CallOp::verifySymbolUses(SymbolTableCollection &Table) {
  auto Def = Table.lookupNearestSymbolFrom<DefOp>(*this, getCalleeAttr());

  if (!Def)
    return emitOpError("calls an unknown definition");
  if (TypeRange(Def.getArgumentTypes()) != TypeRange(getValues()) ||
      TypeRange(Def.getResultTypes()) != TypeRange(getResult()))
    return emitOpError("does not fit to the type of the definition");

  return success();
}

void ForOp::build(OpBuilder &B, OperationState &State, int64_t Count,
                  ValueRange Starts, Value First) {
  auto &Props = State.getOrAddProperties<Properties>();
  Props.count = B.getI64IntegerAttr(Count);
  Props.operandSegmentSizes = {int32_t(Starts.size()), First ? 1 : 0};
  State.addOperands(Starts);
  if (First)
    State.addOperands(First);
  State.addTypes(Starts.getTypes());

  Block &Body = State.addRegion()->emplaceBlock();
  Body.addArgument(B.getIndexType(), State.location);
  for (Value V : Starts)
    Body.addArgument(V.getType(), V.getLoc());
}

void IfOp::build(OpBuilder &, OperationState &State, Value Cond,
                 TypeRange Results) {
  State.addOperands(Cond);
  State.addTypes(Results);
  State.addRegion()->emplaceBlock();
  State.addRegion()->emplaceBlock();
}

// Interfaces of steps.

LogicalResult StepOp::verifySymbolUses(SymbolTableCollection &Table) {
  if (!Table.lookupNearestSymbolFrom(*this, getCalleeAttr()))
    return emitOpError("launches an unknown function");

  return success();
}

/// Buffers are read or written, and tensors are values without effects.
template <typename OpT>
static void addEffects(
    OpT Op,
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>> &Out) {
  for (OpOperand &V : Op->getOpOperands()) {
    if (!isa<MemRefType>(V.get().getType()))
      continue;
    if (Op.reads(V))
      Out.emplace_back(MemoryEffects::Read::get(), &V);
    if (Op.isDpsInit(&V))
      Out.emplace_back(MemoryEffects::Write::get(), &V);
  }
}

/// Replace \p Op by the same operation on buffers.
static LogicalResult
bufferizeOperands(RewriterBase &B, DestinationStyleOpInterface Op,
                  const bufferization::BufferizationOptions &Options,
                  bufferization::BufferizationState &State) {
  SmallVector<Value> Operands;
  for (Value V : Op->getOperands()) {
    if (isa<TensorType>(V.getType())) {
      auto Memory = bufferization::getBuffer(B, V, Options, State);
      if (failed(Memory))
        return failure();
      V = *Memory;
    }
    Operands.push_back(V);
  }

  auto New = cast<DestinationStyleOpInterface>(
      cloneWithoutRegions(B, Op, TypeRange{}, Operands));
  for (auto [To, From] : llvm::zip(New->getRegions(), Op->getRegions()))
    To.takeBody(From);
  bufferization::replaceOpWithBufferizedValues(
      B, Op, SmallVector<Value>(New.getDpsInits()));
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
  Block &Body = getBody().front();
  auto Ty = cast<ShapedType>(getDest().getType());
  return Body.getNumArguments() && Ty.getRank() &&
         Ty.getElementTypeBitWidth() >= 8 &&
         Body.getTerminator()->getOperand(0) == Body.getArgument(0);
}

void TestOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>> &Out) {
  if (isa<MemRefType>(getSource().getType()))
    Out.emplace_back(MemoryEffects::Read::get(), &getSourceMutable());
}

LogicalResult
TestOp::bufferize(RewriterBase &B,
                  const bufferization::BufferizationOptions &Options,
                  bufferization::BufferizationState &State) {
  auto Memory = bufferization::getBuffer(B, getSource(), Options, State);
  if (failed(Memory))
    return failure();
  bufferization::replaceOpWithNewBufferizedOp<TestOp>(B, *this, B.getI1Type(),
                                                      *Memory);
  return success();
}

int64_t WordsOp::getNumParts() {
  auto Ty = cast<ShapedType>(getSource().getType());
  int64_t Last = Ty.getRank() - 1;
  if (int64_t(getDim()) == Last)
    return Last ? Ty.getDimSize(0) : 1;
  return Ty.getDimSize(Last) / 64;
}

} // namespace yo
