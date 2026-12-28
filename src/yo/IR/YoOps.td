//===- YoOps.td - The dialect of Yo ------------------------*- tablegen -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The dialect says all that the interface can say, and nothing about how it
// is computed. Its values are immutable: a store returns a new tensor. So a
// definition has no effects, and the usual passes of MLIR work on it.
//
// A scalar may depend on axes. It then stands for one value for each of their
// indices. yo.bind and yo.reduce take axes away, and yo.store and yo.update
// write a value for all indices of the axes that are left.
//
// Integers have a sign or not, as in si32 and ui8, so that one yo.div is
// enough. The other dialects only know integers without this difference.
//
//===----------------------------------------------------------------------===//

#ifndef YO_IR_YOOPS_TD
#define YO_IR_YOOPS_TD

include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/CallInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/DestinationStyleOpInterface.td"
include "mlir/Interfaces/FunctionInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Yo_Dialect : Dialect {
  let name = "yo";
  let cppNamespace = "::yo";
  let summary = "Computations over axes, and the steps that they become";
  let hasConstantMaterializer = 1;
}

//===----------------------------------------------------------------------===//
// Types, attributes and classes
//===----------------------------------------------------------------------===//

def Yo_Int : Type<
    Or<[AnySignedInteger.predicate, AnyUnsignedInteger.predicate]>,
    "integer with or without a sign">;

def Yo_Scalar : AnyTypeOf<[Yo_Int, AnyFloat, Index]>;
def Yo_Tensor : RankedTensorOf<[Yo_Scalar]>;
def Yo_Value : AnyTypeOf<[Yo_Scalar, Yo_Tensor]>;

// The operations of yo.reduce and yo.update.
def Yo_KindAttr : I32EnumAttr<"ReductionKind", "an operation without a fixed order", [
  I32EnumAttrCase<"Add", 0, "add">, I32EnumAttrCase<"Mul", 1, "mul">,
  I32EnumAttrCase<"Min", 2, "min">, I32EnumAttrCase<"Max", 3, "max">,
  I32EnumAttrCase<"And", 4, "and">, I32EnumAttrCase<"Or", 5, "or">,
  I32EnumAttrCase<"Xor", 6, "xor">
]> {
  let cppNamespace = "::yo";
}

// An operation that works on each element.
def Yo_Elementwise : OpInterface<"Elementwise"> {
  let cppNamespace = "::yo";

  let methods = [
    InterfaceMethod<[{
        Compute one element from IN with the dialects arith and math. The
        operands and the result have types without signs.
      }],
      "::mlir::Value", "emit",
      (ins "::mlir::OpBuilder &":$b, "::mlir::ValueRange":$in)>,

    InterfaceMethod<[{
        Return about how many cycles an element takes.
      }],
      "int", "cost", (ins), "", "return 1;">
  ];
}

class Yo_Op<string name, list<Trait> traits = []>
    : Op<Yo_Dialect, name, traits>;

// Operands are scalars, or tensors of one shape. Scalars that do not depend on
// axes go with tensors, and count for each element.
class Yo_Each<string name, int cycles, list<Trait> traits = []>
    : Yo_Op<name, !listconcat(traits, [
        Pure, DeclareOpInterfaceMethods<Yo_Elementwise, ["emit"]>])> {
  let extraClassDeclaration = "int cost() { return " # cycles # "; }";
}

class Yo_Unary<string name, Type type, int cycles = 1>
    : Yo_Each<name, cycles, [SameOperandsAndResultType]> {
  let arguments = (ins AnyTypeOf<[type, RankedTensorOf<[type]>]>:$a);
  let results = (outs AnyTypeOf<[type, RankedTensorOf<[type]>]>:$result);
  let assemblyFormat = "$a attr-dict `:` type($a)";
}

class Yo_Test<string name>
    : Yo_Each<name, 1, [SameOperandsAndResultShape]> {
  let arguments = (ins AnyTypeOf<[AnyFloat, RankedTensorOf<[AnyFloat]>]>:$a);
  let results = (outs Yo_Value:$result);
  let assemblyFormat = "$a attr-dict `:` type($a) `->` type($result)";
}

class Yo_Binary<string name, Type type, int cycles = 1, list<Trait> more = [],
                string iscompare = "false">
    : Yo_Each<name, cycles, !listconcat(more, [
        DeclareOpInterfaceMethods<InferTypeOpInterface>])> {
  let arguments = (ins AnyTypeOf<[type, RankedTensorOf<[type]>]>:$a,
                       AnyTypeOf<[type, RankedTensorOf<[type]>]>:$b);
  let results = (outs Yo_Value:$result);
  let assemblyFormat = "$a `,` $b attr-dict `:` type($a) `,` type($b)";

  let extraClassDefinition = [{
    ::llvm::LogicalResult $cppClass::inferReturnTypes(
        ::mlir::MLIRContext *, std::optional<::mlir::Location> loc,
        ::mlir::ValueRange operands, ::mlir::DictionaryAttr,
        ::mlir::PropertyRef, ::mlir::RegionRange,
        ::llvm::SmallVectorImpl<::mlir::Type> &out) {
      return ::yo::infer_elementwise_type(loc, operands, }] # iscompare # [{, out);
    }
  }];
}

class Yo_Compare<string name> : Yo_Binary<name, Yo_Scalar, 1, [], "true">;

//===----------------------------------------------------------------------===//
// Arithmetic
//===----------------------------------------------------------------------===//

def Yo_ConstOp : Yo_Op<"const", [Pure, ConstantLike,
    AllTypesMatch<["value", "result"]>]> {
  let summary = "A number, or a tensor of numbers";
  let arguments = (ins TypedAttrInterface:$value);
  let results = (outs Yo_Value:$result);
  let assemblyFormat = "$value attr-dict";
  let hasFolder = 1;
}

let hasFolder = 1 in {
def Yo_NegOp : Yo_Unary<"neg", Yo_Scalar>;
def Yo_NotOp : Yo_Unary<"not", Yo_Int>;
}

def Yo_AbsOp : Yo_Unary<"abs", Yo_Scalar>;
def Yo_PopcntOp : Yo_Unary<"popcnt", Yo_Int, 3>;
def Yo_SqrtOp : Yo_Unary<"sqrt", AnyFloat, 8>;
def Yo_ExpOp : Yo_Unary<"exp", AnyFloat, 20>;
def Yo_LogOp : Yo_Unary<"log", AnyFloat, 20>;
def Yo_SinOp : Yo_Unary<"sin", AnyFloat, 20>;
def Yo_CosOp : Yo_Unary<"cos", AnyFloat, 20>;
def Yo_TanhOp : Yo_Unary<"tanh", AnyFloat, 20>;
def Yo_FloorOp : Yo_Unary<"floor", AnyFloat>;
def Yo_CeilOp : Yo_Unary<"ceil", AnyFloat>;
def Yo_RoundOp : Yo_Unary<"round", AnyFloat>;
def Yo_TruncOp : Yo_Unary<"trunc", AnyFloat, 1>;
def Yo_RsqrtOp : Yo_Unary<"rsqrt", AnyFloat, 10>;
def Yo_CbrtOp : Yo_Unary<"cbrt", AnyFloat, 20>;
def Yo_Exp2Op : Yo_Unary<"exp2", AnyFloat, 20>;
def Yo_Expm1Op : Yo_Unary<"expm1", AnyFloat, 20>;
def Yo_Log2Op : Yo_Unary<"log2", AnyFloat, 20>;
def Yo_Log10Op : Yo_Unary<"log10", AnyFloat, 20>;
def Yo_Log1pOp : Yo_Unary<"log1p", AnyFloat, 20>;
def Yo_TanOp : Yo_Unary<"tan", AnyFloat, 20>;
def Yo_AsinOp : Yo_Unary<"asin", AnyFloat, 20>;
def Yo_AcosOp : Yo_Unary<"acos", AnyFloat, 20>;
def Yo_AtanOp : Yo_Unary<"atan", AnyFloat, 20>;
def Yo_SinhOp : Yo_Unary<"sinh", AnyFloat, 20>;
def Yo_CoshOp : Yo_Unary<"cosh", AnyFloat, 20>;
def Yo_AsinhOp : Yo_Unary<"asinh", AnyFloat, 20>;
def Yo_AcoshOp : Yo_Unary<"acosh", AnyFloat, 20>;
def Yo_AtanhOp : Yo_Unary<"atanh", AnyFloat, 20>;
def Yo_ErfOp : Yo_Unary<"erf", AnyFloat, 20>;
def Yo_ErfcOp : Yo_Unary<"erfc", AnyFloat, 20>;
def Yo_ClzOp : Yo_Unary<"clz", Yo_Int, 3>;
def Yo_CtzOp : Yo_Unary<"ctz", Yo_Int, 3>;
def Yo_IsnanOp : Yo_Test<"isnan">;
def Yo_IsinfOp : Yo_Test<"isinf">;
def Yo_IsfiniteOp : Yo_Test<"isfinite">;

let hasFolder = 1 in {
def Yo_AddOp : Yo_Binary<"add", Yo_Scalar, 1, [Commutative]>;
def Yo_MulOp : Yo_Binary<"mul", Yo_Scalar, 1, [Commutative]>;
def Yo_MinOp : Yo_Binary<"min", Yo_Scalar, 1, [Commutative]>;
def Yo_MaxOp : Yo_Binary<"max", Yo_Scalar, 1, [Commutative]>;
def Yo_AndOp : Yo_Binary<"and", Yo_Int, 1, [Commutative]>;
def Yo_OrOp : Yo_Binary<"or", Yo_Int, 1, [Commutative]>;
def Yo_XorOp : Yo_Binary<"xor", Yo_Int, 1, [Commutative]>;
def Yo_SubOp : Yo_Binary<"sub", Yo_Scalar>;
def Yo_DivOp : Yo_Binary<"div", Yo_Scalar, 10>;
def Yo_ShlOp : Yo_Binary<"shl", Yo_Int>;
def Yo_ShrOp : Yo_Binary<"shr", Yo_Int>;
}

def Yo_RemOp : Yo_Binary<"rem", Yo_Scalar, 10>;
def Yo_MulhiOp : Yo_Binary<"mulhi", Yo_Int, 4, [Commutative]>;
def Yo_PowOp : Yo_Binary<"pow", AnyFloat, 40>;
def Yo_Atan2Op : Yo_Binary<"atan2", AnyFloat, 30>;
def Yo_CopysignOp : Yo_Binary<"copysign", AnyFloat>;
def Yo_EqOp : Yo_Compare<"eq">;
def Yo_NeOp : Yo_Compare<"ne">;
def Yo_LtOp : Yo_Compare<"lt">;
def Yo_LeOp : Yo_Compare<"le">;

def Yo_SelectOp : Yo_Each<"select", 1, [
    AllTypesMatch<["a", "b", "result"]>]> {
  let summary = "The first value where the condition is 1, else the second";
  let arguments = (ins Yo_Value:$cond, Yo_Value:$a, Yo_Value:$b);
  let results = (outs Yo_Value:$result);
  let assemblyFormat =
      "$cond `,` $a `,` $b attr-dict `:` type($cond) `,` type($a)";
  let hasFolder = 1;
  let hasVerifier = 1;
}

def Yo_FmaOp : Yo_Each<"fma", 1, [SameOperandsAndResultType]> {
  let summary = "A product and a sum with one rounding";
  let arguments = (ins Yo_Value:$a, Yo_Value:$b, Yo_Value:$c);
  let results = (outs Yo_Value:$result);
  let assemblyFormat = "$a `,` $b `,` $c attr-dict `:` type($a)";
}

def Yo_CastOp : Yo_Each<"cast", 1, [SameOperandsAndResultShape]> {
  let summary = "The same number in another type";
  let arguments = (ins Yo_Value:$a);
  let results = (outs Yo_Value:$result);
  let assemblyFormat = "$a attr-dict `:` type($a) `->` type($result)";
  let hasFolder = 1;
}

def Yo_BitsOp : Yo_Each<"bits", 0, [SameOperandsAndResultShape]> {
  let summary = "The same bits in another type";
  let arguments = (ins Yo_Value:$a);
  let results = (outs Yo_Value:$result);
  let assemblyFormat = "$a attr-dict `:` type($a) `->` type($result)";
  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// Axes and memory
//===----------------------------------------------------------------------===//

def Yo_AxisOp : Yo_Op<"axis", [Pure]> {
  let summary = "All indices from 0 to size - 1";
  let description = [{
    Two axes are the same if and only if their `id` is. So it is correct to
    merge equal operations, as CSE does after inlining.
  }];

  let arguments = (ins I64Attr:$id, I64Attr:$size);
  let results = (outs Index:$result);
  let assemblyFormat = "$id `:` $size attr-dict";
  let hasVerifier = 1;
}

def Yo_SizeOp : Yo_Op<"size", [Pure]> {
  let summary = "A length that only the launch knows";
  let arguments = (ins I64Attr:$size);
  let results = (outs Index:$result);
  let assemblyFormat = "$size attr-dict";
}

def Yo_EmptyOp : Yo_Op<"empty", [Pure]> {
  let summary = "A tensor whose elements have no certain value";
  let results = (outs Yo_Tensor:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
}

def Yo_CopyOp : Yo_Op<"copy", [Pure, SameOperandsAndResultType]> {
  let summary = "The same tensor, as another value";
  let description = [{
    While a kernel grows, each of its places has a value of its own. The
    compiler removes this.
  }];
  let arguments = (ins Yo_Tensor:$source);
  let results = (outs Yo_Tensor:$result);
  let assemblyFormat = "$source attr-dict `:` type($source)";
  let hasFolder = 1;
}

def Yo_LoadOp : Yo_Op<"load", [
    Pure, TypesMatchWith<"the result is an element", "source", "result",
                         "::llvm::cast<::mlir::ShapedType>($_self)"
                         ".getElementType()">]> {
  let summary = "An element of a tensor";
  let arguments = (ins Yo_Tensor:$source, Variadic<Index>:$indices);
  let results = (outs Yo_Scalar:$result);
  let assemblyFormat = "$source `[` $indices `]` attr-dict `:` type($source)";
  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def Yo_BindOp : Yo_Op<"bind", [Pure]> {
  let summary = "A tensor from a scalar and the axes of its dimensions";
  let arguments = (ins Yo_Scalar:$value, Variadic<Index>:$axes);
  let results = (outs Yo_Tensor:$result);
  let hasVerifier = 1;
  let assemblyFormat = "$value `[` $axes `]` attr-dict `:` type($value) `->` "
                       "type($result)";
}

def Yo_ReduceOp : Yo_Op<"reduce", [Pure, AllTypesMatch<["value", "result"]>]> {
  let summary = "A scalar combined over all indices of axes, in any order";
  let arguments = (ins Yo_KindAttr:$kind, Yo_Scalar:$value,
                       Variadic<Index>:$axes);
  let results = (outs Yo_Scalar:$result);
  let assemblyFormat =
      "$kind $value `over` `[` $axes `]` attr-dict `:` type($value)";
  let hasVerifier = 1;
}

def Yo_StoreOp : Yo_Op<"store", [Pure, AllTypesMatch<["dest", "result"]>]> {
  let summary = "A tensor with some elements replaced";
  let description = [{
    Each index leads to a place of its own.
  }];

  let arguments = (ins Yo_Scalar:$value, Yo_Tensor:$dest,
                       Variadic<Index>:$indices);
  let results = (outs Yo_Tensor:$result);
  let assemblyFormat = "$value `,` $dest `[` $indices `]` attr-dict `:` "
                       "type($value) `,` type($dest)";
  let hasVerifier = 1;
}

def Yo_UpdateOp : Yo_Op<"update", [
    Pure, AttrSizedOperandSegments, AllTypesMatch<["dest", "result"]>]> {
  let summary = "A tensor with scalars combined into its elements";
  let description = [{
    Any number of indices may lead to the same element. Without `kind`, one of
    their values replaces the element. Indices for which `mask` is 0 change
    nothing, and their position may be outside of the tensor.
  }];

  let arguments = (ins OptionalAttr<Yo_KindAttr>:$kind, Yo_Scalar:$value,
                       Yo_Tensor:$dest, Variadic<Index>:$indices,
                       Optional<Yo_Scalar>:$mask);
  let results = (outs Yo_Tensor:$result);
  let assemblyFormat = "($kind^)? $value `,` $dest `[` $indices `]` "
                       "(`if` $mask^ `:` type($mask))? attr-dict "
                       "`:` type($value) `,` type($dest)";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Functions and loops
//===----------------------------------------------------------------------===//

class Yo_Func<string name> : Yo_Op<name, [
    IsolatedFromAbove, FunctionOpInterface, AutomaticAllocationScope]> {
  let arguments = (ins SymbolNameAttr:$sym_name,
                       TypeAttrOf<FunctionType>:$function_type,
                       OptionalAttr<StrAttr>:$sym_visibility,
                       OptionalAttr<DictArrayAttr>:$arg_attrs,
                       OptionalAttr<DictArrayAttr>:$res_attrs);
  let regions = (region SizedRegion<1>:$body);
  let hasCustomAssemblyFormat = 1;
  let skipDefaultBuilders = 1;
  let builders = [OpBuilder<(ins "::llvm::StringRef":$name)>];

  let extraClassDeclaration = [{
    ::llvm::ArrayRef<::mlir::Type> getArgumentTypes() {
      return getFunctionType().getInputs();
    }
    ::llvm::ArrayRef<::mlir::Type> getResultTypes() {
      return getFunctionType().getResults();
    }
    ::mlir::Region *getCallableRegion() { return &getBody(); }
  }];
}

def Yo_DefOp : Yo_Func<"def"> {
  let summary = "A function from values to a value";
}

def Yo_KernOp : Yo_Func<"kern"> {
  let summary = "A function that is launched";
  let description = [{
    The arguments are what the memory contains before the launch, and the
    results are what it contains after it.
  }];
}

def Yo_RetOp : Yo_Op<"ret", [Pure, ReturnLike, Terminator,
                             ParentOneOf<["DefOp", "KernOp"]>]> {
  let summary = "The end of a function, with its results";
  let arguments = (ins Variadic<Yo_Value>:$values);
  let assemblyFormat = "($values^ `:` type($values))? attr-dict";
}

def Yo_CallOp : Yo_Op<"call", [
    DeclareOpInterfaceMethods<CallOpInterface>, Pure,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "The result of a definition";
  let arguments = (ins FlatSymbolRefAttr:$callee, Variadic<Yo_Value>:$values,
                       OptionalAttr<DictArrayAttr>:$arg_attrs,
                       OptionalAttr<DictArrayAttr>:$res_attrs);
  let results = (outs Yo_Value:$result);
  let assemblyFormat =
      "$callee `(` $values `)` attr-dict `:` functional-type(operands, results)";
}

def Yo_ForOp : Yo_Op<"for", [
    RecursiveMemoryEffects, SingleBlock, AutomaticAllocationScope,
    AttrSizedOperandSegments, AllTypesMatch<["starts", "results"]>]> {
  let summary = "Iterations one after another";
  let description = [{
    The body gets the number of the iteration, and the values that the one
    before yielded. The first iteration gets `starts`.

    There is no iteration if `first` is 0. If `tested` is set, the body yields
    one more value, and the loop ends after an iteration where it is 0.
  }];

  let arguments = (ins I64Attr:$count, Variadic<Yo_Tensor>:$starts,
                       Optional<Yo_Tensor>:$first, UnitAttr:$tested);
  let results = (outs Variadic<Yo_Tensor>:$results);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "$count (`tested` $tested^)? `from` `(` $starts `)` "
                       "(`if` $first^ `:` type($first))? attr-dict `:` "
                       "type($starts) $body";
  let skipDefaultBuilders = 1;
  let builders = [OpBuilder<(ins "int64_t":$count,
                                 "::mlir::ValueRange":$starts,
                                 "::mlir::Value":$first)>];
}

def Yo_IfOp : Yo_Op<"if", [
    RecursiveMemoryEffects, SingleBlock, AutomaticAllocationScope]> {
  let summary = "One of two blocks, whose values are the results";
  let arguments = (ins Yo_Tensor:$cond);
  let results = (outs Variadic<Yo_Tensor>:$results);
  let regions = (region SizedRegion<1>:$then, SizedRegion<1>:$else);
  let assemblyFormat = "$cond attr-dict `:` type($cond) `->` "
                       "`(` type($results) `)` $then `else` $else";
  let skipDefaultBuilders = 1;
  let builders = [OpBuilder<(ins "::mlir::Value":$cond,
                                 "::mlir::TypeRange":$results)>];
}

def Yo_YieldOp : Yo_Op<"yield", [Pure, ReturnLike, Terminator,
                                 ParentOneOf<["ForOp", "IfOp", "ScatterOp"]>]> {
  let summary = "The values for what comes after a block";
  let arguments = (ins Variadic<AnyType>:$values);
  let assemblyFormat = "($values^ `:` type($values))? attr-dict";
}

//===----------------------------------------------------------------------===//
// Lowered operations
//===----------------------------------------------------------------------===//

/// An operation that changes tensors or buffers. It says which operands it
/// `reads`, and all about its memory follows from this.
class Yo_DestinationOp<string mnemonic, list<Trait> traits = []>
    : Yo_Op<mnemonic, traits # [
        DestinationStyleOpInterface, MemoryEffectsOpInterface,
        DeclareOpInterfaceMethods<BufferizableOpInterface, ["bufferize"]>]> {
  code destinationMethods = [{
    void getEffects(::llvm::SmallVectorImpl<::mlir::SideEffects::EffectInstance<
                        ::mlir::MemoryEffects::Effect>> &effects);

    bool bufferizesToMemoryRead(::mlir::OpOperand &operand,
                                const ::mlir::bufferization::AnalysisState &) {
      return reads(operand);
    }
    bool bufferizesToMemoryWrite(::mlir::OpOperand &operand,
                                 const ::mlir::bufferization::AnalysisState &) {
      return isDpsInit(&operand);
    }
    ::mlir::bufferization::AliasingValueList getAliasingValues(
        ::mlir::OpOperand &operand,
        const ::mlir::bufferization::AnalysisState &) {
      if (!isDpsInit(&operand))
        return {};
      return {{getTiedOpResult(&operand),
               ::mlir::bufferization::BufferRelation::Equivalent}};
    }
  }];
}

def Yo_ScatterOp : Yo_DestinationOp<"scatter", [
    SingleBlock, RecursiveMemoryEffects]> {
  let summary = "What yo.update becomes after lowering";
  let description = [{
    The body runs for all indices below `sizes`, in any order, and yields the
    positions in `dest` and the value for this place, as it is in memory. The
    elements are of `type`, which may have fewer bits than their memory. If
    `masked` is set, it also yields whether to change the place. `dynamic` has
    the sizes that are dynamic. With buffers, there is no result.
  }];

  let arguments = (ins OptionalAttr<Yo_KindAttr>:$kind, TypeAttr:$type,
                       DenseI64ArrayAttr:$sizes, UnitAttr:$masked,
                       AnyShaped:$dest, Variadic<Index>:$dynamic);
  let results = (outs Optional<AnyRankedTensor>:$result);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "($kind^)? (`masked` $masked^)? $sizes "
                       "(`with` $dynamic^)? `of` $type `into` $dest attr-dict "
                       "`:` "
                       "type($dest) (`->` type($result)^)? $body";

  let extraClassDeclaration = destinationMethods # [{
    ::mlir::MutableOperandRange getDpsInitsMutable() { return getDestMutable(); }

    bool reads(::mlir::OpOperand &) { return true; }

    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedSizes() {
      return ::mlir::getMixedValues(getSizes(), getDynamic(), getContext());
    }

    /// Return whether each iteration of the outer loop writes a row of its own,
    /// so that they can run at the same time.
    bool hasOwnRows();
  }];
}

def Yo_TestOp : Yo_Op<"test", [
    MemoryEffectsOpInterface,
    DeclareOpInterfaceMethods<BufferizableOpInterface, ["bufferize"]>]> {
  let summary = "The only element of a tensor, for the program that launches";
  let arguments = (ins AnyShaped:$source);
  let results = (outs I1:$result);
  let assemblyFormat = "$source attr-dict `:` type($source)";

  let extraClassDeclaration = [{
    void getEffects(::llvm::SmallVectorImpl<::mlir::SideEffects::EffectInstance<
                        ::mlir::MemoryEffects::Effect>> &effects);

    bool bufferizesToMemoryRead(::mlir::OpOperand &,
                                const ::mlir::bufferization::AnalysisState &) {
      return true;
    }
    bool bufferizesToMemoryWrite(::mlir::OpOperand &,
                                 const ::mlir::bufferization::AnalysisState &) {
      return false;
    }
    ::mlir::bufferization::AliasingValueList getAliasingValues(
        ::mlir::OpOperand &, const ::mlir::bufferization::AnalysisState &) {
      return {};
    }
  }];
}

def Yo_WhileOp : Yo_Op<"while", [
    AttrSizedOperandSegments, MemoryEffects<[MemWrite]>]> {
  let summary = "What decides about the iterations of the loop around it";
  let description = [{
    The loop does not run if `first` is 0, and it ends after an iteration where
    `next` is 0.
  }];
  let arguments = (ins Optional<I1>:$first, Optional<I1>:$next);
  let assemblyFormat = "(`first` $first^)? (`next` $next^)? attr-dict";
}

def Yo_WordsOp : Yo_DestinationOp<"words"> {
  let summary = "Bits along one dimension, as words";
  let description = [{
    The last dimension of `dest` has the bits of the dimension `dim` of
    `source`, 64 in each word and the first one in the lowest bit. The other
    dimensions keep their order. Bits after the end are 0. The last dimension of
    `source` divides by 64. With buffers, there is no result.
  }];

  let arguments = (ins AnyShaped:$source, AnyShaped:$dest, I64Attr:$dim);
  let results = (outs Optional<AnyRankedTensor>:$result);
  let assemblyFormat = "$source `into` $dest attr-dict `:` type($source) `,` "
                       "type($dest) (`->` type($result)^)?";

  let extraClassDeclaration = destinationMethods # [{
    ::mlir::MutableOperandRange getDpsInitsMutable() { return getDestMutable(); }

    bool reads(::mlir::OpOperand &operand) { return !isDpsInit(&operand); }

    /// Return how many parts of the operation can run at the same time.
    int64_t getNumParts();
  }];
}

def Yo_StepOp : Yo_DestinationOp<"step", [
    AttrSizedOperandSegments,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "A launch of one compiled function";
  let description = [{
    The function `callee` reads the `inputs`, writes the `outputs`, and gets the
    `scalars`. With tensors, the results are the outputs after the step. With
    buffers, there are no results.

    `keeps` lists the outputs whose old elements the step needs. `aligned`
    lists the inputs of which it reads only the elements at the position that it
    writes, so that an output may take the memory of the input.
  }];

  let arguments = (ins FlatSymbolRefAttr:$callee,
                       Variadic<AnyShaped>:$inputs, Variadic<AnyShaped>:$outputs,
                       Variadic<Index>:$scalars,
                       DenseBoolArrayAttr:$keeps, DenseBoolArrayAttr:$aligned);
  let results = (outs Variadic<AnyRankedTensor>:$results);
  let assemblyFormat = [{
    $callee `in` `(` $inputs `)` `out` `(` $outputs `)` `with` `(` $scalars `)`
    attr-dict `:` functional-type(operands, results)
  }];

  let extraClassDeclaration = destinationMethods # [{
    ::mlir::MutableOperandRange getDpsInitsMutable() { return getOutputsMutable(); }

    bool reads(::mlir::OpOperand &operand) {
      return !isDpsInit(&operand) ||
             getKeeps()[operand.getOperandNumber() - getInputs().size()];
    }

    bool bufferizesToElementwiseAccess(
        const ::mlir::bufferization::AnalysisState &,
        ::llvm::ArrayRef<::mlir::OpOperand *> operands) {
      return ::llvm::all_of(operands, [&](::mlir::OpOperand *operand) {
        return isDpsInit(operand) || getAligned()[operand->getOperandNumber()];
      });
    }
  }];
}

#endif // YO_IR_YOOPS_TD
