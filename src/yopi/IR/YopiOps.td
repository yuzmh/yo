//===- YopiOps.td - The dialect of YoPi --------------------*- tablegen -*-===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The dialect says all that the interface can say, and nothing about how it
// is computed. Its values are immutable: a store returns a new tensor. So a
// definition has no effects, and the usual passes of MLIR work on it.
//
// A scalar may depend on axes. It then stands for one value for each of their
// indices. yopi.bind and yopi.reduce take axes away, and yopi.store and yopi.update
// write a value for all indices of the axes that are left.
//
// Integers have a sign or not, as in si32 and ui8, so that one yopi.div is
// enough. The other dialects only know integers without this difference.
//
//===----------------------------------------------------------------------===//

#ifndef YOPI_IR_YOPIOPS_TD
#define YOPI_IR_YOPIOPS_TD

include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/CallInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/FunctionInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Yopi_Dialect : Dialect {
  let name = "yopi";
  let cppNamespace = "::yopi";
  let summary = "Computations over axes, and the steps that they become";
  let hasConstantMaterializer = 1;
}

//===----------------------------------------------------------------------===//
// Types, attributes and classes
//===----------------------------------------------------------------------===//

def Yopi_Int : Type<
    Or<[AnySignedInteger.predicate, AnyUnsignedInteger.predicate]>,
    "integer with or without a sign">;

def Yopi_Scalar : AnyTypeOf<[Yopi_Int, AnyFloat, Index]>;
def Yopi_Tensor : StaticShapeTensorOf<[Yopi_Scalar]>;
def Yopi_Value : AnyTypeOf<[Yopi_Scalar, Yopi_Tensor]>;

// The operations of yopi.reduce and yopi.update.
def Yopi_KindAttr : I32EnumAttr<"ReductionKind", "an operation without a fixed order", [
  I32EnumAttrCase<"Add", 0, "add">, I32EnumAttrCase<"Mul", 1, "mul">,
  I32EnumAttrCase<"Min", 2, "min">, I32EnumAttrCase<"Max", 3, "max">,
  I32EnumAttrCase<"And", 4, "and">, I32EnumAttrCase<"Or", 5, "or">,
  I32EnumAttrCase<"Xor", 6, "xor">
]> {
  let cppNamespace = "::yopi";
}

// An operation that works on each element.
def Yopi_Elementwise : OpInterface<"Elementwise"> {
  let cppNamespace = "::yopi";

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

class Yopi_Op<string name, list<Trait> traits = []>
    : Op<Yopi_Dialect, name, traits>;

// Operands are scalars, or tensors of one shape. Scalars that do not depend on
// axes go with tensors, and count for each element.
class Yopi_Each<string name, int cycles, list<Trait> traits = []>
    : Yopi_Op<name, !listconcat(traits, [
        Pure, DeclareOpInterfaceMethods<Yopi_Elementwise, ["emit"]>])> {
  let extraClassDeclaration = "int cost() { return " # cycles # "; }";
}

class Yopi_Unary<string name, Type type, int cycles = 1>
    : Yopi_Each<name, cycles, [SameOperandsAndResultType]> {
  let arguments = (ins AnyTypeOf<[type, StaticShapeTensorOf<[type]>]>:$a);
  let results = (outs AnyTypeOf<[type, StaticShapeTensorOf<[type]>]>:$result);
  let assemblyFormat = "$a attr-dict `:` type($a)";
}

class Yopi_Test<string name>
    : Yopi_Each<name, 1, [SameOperandsAndResultShape]> {
  let arguments = (ins AnyTypeOf<[AnyFloat, StaticShapeTensorOf<[AnyFloat]>]>:$a);
  let results = (outs Yopi_Value:$result);
  let assemblyFormat = "$a attr-dict `:` type($a) `->` type($result)";
}

class Yopi_Binary<string name, Type type, int cycles = 1, list<Trait> more = [],
                string iscompare = "false">
    : Yopi_Each<name, cycles, !listconcat(more, [
        DeclareOpInterfaceMethods<InferTypeOpInterface>])> {
  let arguments = (ins AnyTypeOf<[type, StaticShapeTensorOf<[type]>]>:$a,
                       AnyTypeOf<[type, StaticShapeTensorOf<[type]>]>:$b);
  let results = (outs Yopi_Value:$result);
  let assemblyFormat = "$a `,` $b attr-dict `:` type($a) `,` type($b)";

  let extraClassDefinition = [{
    ::llvm::LogicalResult $cppClass::inferReturnTypes(
        ::mlir::MLIRContext *, std::optional<::mlir::Location> loc,
        ::mlir::ValueRange operands, ::mlir::DictionaryAttr,
        ::mlir::PropertyRef, ::mlir::RegionRange,
        ::llvm::SmallVectorImpl<::mlir::Type> &out) {
      return ::yopi::inferElementwiseType(loc, operands, }] # iscompare # [{, out);
    }
  }];
}

class Yopi_Compare<string name> : Yopi_Binary<name, Yopi_Scalar, 1, [], "true">;

//===----------------------------------------------------------------------===//
// Arithmetic
//===----------------------------------------------------------------------===//

def Yopi_ConstOp : Yopi_Op<"const", [Pure, ConstantLike,
    AllTypesMatch<["value", "result"]>]> {
  let summary = "A number, or a tensor of numbers";
  let arguments = (ins TypedAttrInterface:$value);
  let results = (outs Yopi_Value:$result);
  let assemblyFormat = "$value attr-dict";
  let hasFolder = 1;
}

let hasFolder = 1 in {
def Yopi_NegOp : Yopi_Unary<"neg", Yopi_Scalar>;
def Yopi_NotOp : Yopi_Unary<"not", Yopi_Int>;
}

def Yopi_AbsOp : Yopi_Unary<"abs", Yopi_Scalar>;
def Yopi_PopcntOp : Yopi_Unary<"popcnt", Yopi_Int, 3>;
def Yopi_SqrtOp : Yopi_Unary<"sqrt", AnyFloat, 8>;
def Yopi_ExpOp : Yopi_Unary<"exp", AnyFloat, 20>;
def Yopi_LogOp : Yopi_Unary<"log", AnyFloat, 20>;
def Yopi_SinOp : Yopi_Unary<"sin", AnyFloat, 20>;
def Yopi_CosOp : Yopi_Unary<"cos", AnyFloat, 20>;
def Yopi_TanhOp : Yopi_Unary<"tanh", AnyFloat, 20>;
def Yopi_FloorOp : Yopi_Unary<"floor", AnyFloat>;
def Yopi_CeilOp : Yopi_Unary<"ceil", AnyFloat>;
def Yopi_RoundOp : Yopi_Unary<"round", AnyFloat>;
def Yopi_TruncOp : Yopi_Unary<"trunc", AnyFloat, 1>;
def Yopi_RsqrtOp : Yopi_Unary<"rsqrt", AnyFloat, 10>;
def Yopi_CbrtOp : Yopi_Unary<"cbrt", AnyFloat, 20>;
def Yopi_Exp2Op : Yopi_Unary<"exp2", AnyFloat, 20>;
def Yopi_Expm1Op : Yopi_Unary<"expm1", AnyFloat, 20>;
def Yopi_Log2Op : Yopi_Unary<"log2", AnyFloat, 20>;
def Yopi_Log10Op : Yopi_Unary<"log10", AnyFloat, 20>;
def Yopi_Log1pOp : Yopi_Unary<"log1p", AnyFloat, 20>;
def Yopi_TanOp : Yopi_Unary<"tan", AnyFloat, 20>;
def Yopi_AsinOp : Yopi_Unary<"asin", AnyFloat, 20>;
def Yopi_AcosOp : Yopi_Unary<"acos", AnyFloat, 20>;
def Yopi_AtanOp : Yopi_Unary<"atan", AnyFloat, 20>;
def Yopi_SinhOp : Yopi_Unary<"sinh", AnyFloat, 20>;
def Yopi_CoshOp : Yopi_Unary<"cosh", AnyFloat, 20>;
def Yopi_AsinhOp : Yopi_Unary<"asinh", AnyFloat, 20>;
def Yopi_AcoshOp : Yopi_Unary<"acosh", AnyFloat, 20>;
def Yopi_AtanhOp : Yopi_Unary<"atanh", AnyFloat, 20>;
def Yopi_ErfOp : Yopi_Unary<"erf", AnyFloat, 20>;
def Yopi_ErfcOp : Yopi_Unary<"erfc", AnyFloat, 20>;
def Yopi_ClzOp : Yopi_Unary<"clz", Yopi_Int, 3>;
def Yopi_CtzOp : Yopi_Unary<"ctz", Yopi_Int, 3>;
def Yopi_IsnanOp : Yopi_Test<"isnan">;
def Yopi_IsinfOp : Yopi_Test<"isinf">;
def Yopi_IsfiniteOp : Yopi_Test<"isfinite">;

let hasFolder = 1 in {
def Yopi_AddOp : Yopi_Binary<"add", Yopi_Scalar, 1, [Commutative]>;
def Yopi_MulOp : Yopi_Binary<"mul", Yopi_Scalar, 1, [Commutative]>;
def Yopi_MinOp : Yopi_Binary<"min", Yopi_Scalar, 1, [Commutative]>;
def Yopi_MaxOp : Yopi_Binary<"max", Yopi_Scalar, 1, [Commutative]>;
def Yopi_AndOp : Yopi_Binary<"and", Yopi_Int, 1, [Commutative]>;
def Yopi_OrOp : Yopi_Binary<"or", Yopi_Int, 1, [Commutative]>;
def Yopi_XorOp : Yopi_Binary<"xor", Yopi_Int, 1, [Commutative]>;
def Yopi_SubOp : Yopi_Binary<"sub", Yopi_Scalar>;
def Yopi_DivOp : Yopi_Binary<"div", Yopi_Scalar, 10>;
def Yopi_ShlOp : Yopi_Binary<"shl", Yopi_Int>;
def Yopi_ShrOp : Yopi_Binary<"shr", Yopi_Int>;
}

def Yopi_RemOp : Yopi_Binary<"rem", Yopi_Scalar, 10>;
def Yopi_MulhiOp : Yopi_Binary<"mulhi", Yopi_Int, 4, [Commutative]>;
def Yopi_PowOp : Yopi_Binary<"pow", AnyFloat, 40>;
def Yopi_Atan2Op : Yopi_Binary<"atan2", AnyFloat, 30>;
def Yopi_CopysignOp : Yopi_Binary<"copysign", AnyFloat>;
def Yopi_EqOp : Yopi_Compare<"eq">;
def Yopi_NeOp : Yopi_Compare<"ne">;
def Yopi_LtOp : Yopi_Compare<"lt">;
def Yopi_LeOp : Yopi_Compare<"le">;

def Yopi_SelectOp : Yopi_Each<"select", 1, [
    AllTypesMatch<["a", "b", "result"]>]> {
  let summary = "The first value where the condition is 1, else the second";
  let arguments = (ins Yopi_Value:$cond, Yopi_Value:$a, Yopi_Value:$b);
  let results = (outs Yopi_Value:$result);
  let assemblyFormat =
      "$cond `,` $a `,` $b attr-dict `:` type($cond) `,` type($a)";
  let hasFolder = 1;
  let hasVerifier = 1;
}

def Yopi_FmaOp : Yopi_Each<"fma", 1, [SameOperandsAndResultType]> {
  let summary = "A product and a sum with one rounding";
  let arguments = (ins Yopi_Value:$a, Yopi_Value:$b, Yopi_Value:$c);
  let results = (outs Yopi_Value:$result);
  let assemblyFormat = "$a `,` $b `,` $c attr-dict `:` type($a)";
}

def Yopi_CastOp : Yopi_Each<"cast", 1, [SameOperandsAndResultShape]> {
  let summary = "The same number in another type";
  let arguments = (ins Yopi_Value:$a);
  let results = (outs Yopi_Value:$result);
  let assemblyFormat = "$a attr-dict `:` type($a) `->` type($result)";
  let hasFolder = 1;
}

def Yopi_BitsOp : Yopi_Each<"bits", 0, [SameOperandsAndResultShape]> {
  let summary = "The same bits in another type";
  let arguments = (ins Yopi_Value:$a);
  let results = (outs Yopi_Value:$result);
  let assemblyFormat = "$a attr-dict `:` type($a) `->` type($result)";
  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// Axes and memory
//===----------------------------------------------------------------------===//

def Yopi_AxisOp : Yopi_Op<"axis", [Pure]> {
  let summary = "All indices from 0 to size - 1";
  let description = [{
    Two axes are the same if and only if their `id` is. So it is correct to
    merge equal operations, as CSE does after inlining.
  }];

  let arguments = (ins I64Attr:$id, ConfinedAttr<I64Attr, [IntPositive]>:$size);
  let results = (outs Index:$result);
  let assemblyFormat = "$id `:` $size attr-dict";
}

def Yopi_EmptyOp : Yopi_Op<"empty", [Pure]> {
  let summary = "A tensor whose elements have no certain value";
  let results = (outs Yopi_Tensor:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
}

def Yopi_LoadOp : Yopi_Op<"load", [
    Pure, TypesMatchWith<"the result is an element", "source", "result",
                         "::llvm::cast<::mlir::ShapedType>($_self)"
                         ".getElementType()">]> {
  let summary = "An element of a tensor";
  let arguments = (ins Yopi_Tensor:$source, Variadic<Index>:$indices);
  let results = (outs Yopi_Scalar:$result);
  let assemblyFormat = "$source `[` $indices `]` attr-dict `:` type($source)";
  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def Yopi_BindOp : Yopi_Op<"bind", [Pure]> {
  let summary = "A tensor from a scalar and the axes of its dimensions";
  let arguments = (ins Yopi_Scalar:$value, Variadic<Index>:$axes);
  let results = (outs Yopi_Tensor:$result);
  let hasVerifier = 1;
  let assemblyFormat = "$value `[` $axes `]` attr-dict `:` type($value) `->` "
                       "type($result)";
}

def Yopi_ReduceOp : Yopi_Op<"reduce", [Pure, AllTypesMatch<["value", "result"]>]> {
  let summary = "A scalar combined over all indices of axes, in any order";
  let arguments = (ins Yopi_KindAttr:$kind, Yopi_Scalar:$value,
                       Variadic<Index>:$axes);
  let results = (outs Yopi_Scalar:$result);
  let assemblyFormat =
      "$kind $value `over` `[` $axes `]` attr-dict `:` type($value)";
  let hasVerifier = 1;
}

def Yopi_StoreOp : Yopi_Op<"store", [Pure, AllTypesMatch<["dest", "result"]>]> {
  let summary = "A tensor with some elements replaced";
  let description = [{
    Each index leads to a place of its own.
  }];

  let arguments = (ins Yopi_Scalar:$value, Yopi_Tensor:$dest,
                       Variadic<Index>:$indices);
  let results = (outs Yopi_Tensor:$result);
  let assemblyFormat = "$value `,` $dest `[` $indices `]` attr-dict `:` "
                       "type($value) `,` type($dest)";
  let hasVerifier = 1;
}

def Yopi_UpdateOp : Yopi_Op<"update", [Pure, AllTypesMatch<["dest", "result"]>]> {
  let summary = "A tensor with scalars combined into its elements";
  let description = [{
    Any number of indices may lead to the same element. Without `kind`, one of
    their values replaces the element.
  }];

  let arguments = (ins OptionalAttr<Yopi_KindAttr>:$kind, Yopi_Scalar:$value,
                       Yopi_Tensor:$dest, Variadic<Index>:$indices);
  let results = (outs Yopi_Tensor:$result);
  let assemblyFormat = "($kind^)? $value `,` $dest `[` $indices `]` attr-dict "
                       "`:` type($value) `,` type($dest)";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Functions and loops
//===----------------------------------------------------------------------===//

class Yopi_Func<string name> : Yopi_Op<name, [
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

def Yopi_DefOp : Yopi_Func<"def"> {
  let summary = "A function from values to a value";
}

def Yopi_KernOp : Yopi_Func<"kern"> {
  let summary = "A function that is launched";
  let description = [{
    The arguments are what the memory contains before the launch, and the
    results are what it contains after it.
  }];
}

def Yopi_RetOp : Yopi_Op<"ret", [Pure, ReturnLike, Terminator,
                             ParentOneOf<["DefOp", "KernOp"]>]> {
  let summary = "The end of a function, with its results";
  let arguments = (ins Variadic<Yopi_Value>:$values);
  let assemblyFormat = "($values^ `:` type($values))? attr-dict";
}

def Yopi_CallOp : Yopi_Op<"call", [
    DeclareOpInterfaceMethods<CallOpInterface>, Pure,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "The result of a definition";
  let arguments = (ins FlatSymbolRefAttr:$callee, Variadic<Yopi_Value>:$values,
                       OptionalAttr<DictArrayAttr>:$arg_attrs,
                       OptionalAttr<DictArrayAttr>:$res_attrs);
  let results = (outs Yopi_Value:$result);
  let assemblyFormat =
      "$callee `(` $values `)` attr-dict `:` functional-type(operands, results)";
}

def Yopi_ForOp : Yopi_Op<"for", [
    RecursiveMemoryEffects, SingleBlock, AutomaticAllocationScope,
    AllTypesMatch<["starts", "results"]>]> {
  let summary = "Iterations one after another";
  let description = [{
    The body gets the number of the iteration, and the values that the one
    before yielded. The first iteration gets `starts`.
  }];

  let arguments = (ins I64Attr:$count, Variadic<Yopi_Tensor>:$starts);
  let results = (outs Variadic<Yopi_Tensor>:$results);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "$count `from` `(` $starts `)` attr-dict `:` "
                       "type($starts) $body";
  let skipDefaultBuilders = 1;
  let builders = [OpBuilder<(ins "int64_t":$count,
                                 "::mlir::ValueRange":$starts)>];
}

def Yopi_YieldOp : Yopi_Op<"yield", [Pure, ReturnLike, Terminator,
                                 ParentOneOf<["ForOp", "ScatterOp"]>]> {
  let summary = "The values for the next iteration";
  let arguments = (ins Variadic<AnyType>:$values);
  let assemblyFormat = "($values^ `:` type($values))? attr-dict";
}

//===----------------------------------------------------------------------===//
// Lowered operations
//===----------------------------------------------------------------------===//

def Yopi_ScatterOp : Yopi_Op<"scatter", [
    SingleBlock, MemoryEffectsOpInterface, RecursiveMemoryEffects,
    DeclareOpInterfaceMethods<BufferizableOpInterface, [
      "bufferizesToMemoryRead", "bufferizesToMemoryWrite",
      "getAliasingValues", "bufferize"]>]> {
  let summary = "What yopi.update becomes after lowering";
  let description = [{
    The body runs for all indices below `sizes`, in any order, and yields the
    positions in `dest` and the value for this place, as it is in memory. The
    elements are of `type`, which may have fewer bits than their memory. With
    buffers, there is no result.
  }];

  let arguments = (ins OptionalAttr<Yopi_KindAttr>:$kind, TypeAttr:$type,
                       DenseI64ArrayAttr:$sizes, AnyShaped:$dest);
  let results = (outs Optional<AnyRankedTensor>:$result);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "($kind^)? $sizes `of` $type `into` $dest attr-dict `:` "
                       "type($dest) (`->` type($result)^)? $body";

  let extraClassDeclaration = [{
    void getEffects(::llvm::SmallVectorImpl<::mlir::SideEffects::EffectInstance<
                        ::mlir::MemoryEffects::Effect>> &effects);
  }];
}

def Yopi_StepOp : Yopi_Op<"step", [
    AttrSizedOperandSegments, MemoryEffectsOpInterface,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>,
    DeclareOpInterfaceMethods<BufferizableOpInterface, [
      "bufferizesToMemoryRead", "bufferizesToMemoryWrite",
      "getAliasingValues", "bufferizesToElementwiseAccess", "bufferize"]>]> {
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

  let extraClassDeclaration = [{
    void getEffects(::llvm::SmallVectorImpl<::mlir::SideEffects::EffectInstance<
                        ::mlir::MemoryEffects::Effect>> &effects);
  }];
}

#endif // YOPI_IR_YOPIOPS_TD
