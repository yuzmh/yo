//===- ops.td - The dialect of Yo --------------------------*- tablegen -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The dialect says all that the interface can say, and nothing about how it
// is computed. Its values are immutable: a store returns a new tensor.
//
// A scalar may depend on axes. It then stands for one value for each of their
// indices. yo.bind and yo.reduce take axes away, and yo.store and yo.update
// write a value for all indices of the axes that are left.
//
// Integers have a sign or not, as in si32 and ui8, so that one yo.div is
// enough. The other dialects only know integers without this difference.
//
//===----------------------------------------------------------------------===//

include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/DestinationStyleOpInterface.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Yo_Dialect : Dialect {
  let name = "yo";
  let cppNamespace = "::yo";
  let dependentDialects = ["::mlir::func::FuncDialect"];
  let hasConstantMaterializer = 1;
}

def Yo_Int : Type<
    Or<[AnySignedInteger.predicate, AnyUnsignedInteger.predicate]>,
    "integer with or without a sign">;

def Yo_Scalar : AnyTypeOf<[Yo_Int, AnyFloat, Index]>;
def Yo_Tensor : RankedTensorOf<[Yo_Scalar]>;

class Yo_Any<Type type> : AnyTypeOf<[type, RankedTensorOf<[type]>]>;

// The operations of yo.reduce and yo.update.
def Yo_KindAttr : I32EnumAttr<"ReductionKind", "how to combine numbers", [
  I32EnumAttrCase<"Add", 0, "add">, I32EnumAttrCase<"Mul", 1, "mul">,
  I32EnumAttrCase<"Min", 2, "min">, I32EnumAttrCase<"Max", 3, "max">,
  I32EnumAttrCase<"And", 4, "and">, I32EnumAttrCase<"Or", 5, "or">,
  I32EnumAttrCase<"Xor", 6, "xor">
]> {
  let cppNamespace = "::yo";
}

class Yo_Op<string name, list<Trait> traits = []>
    : Op<Yo_Dialect, name, traits> {
  let assemblyFormat =
      "operands attr-dict `:` functional-type(operands, results)";
}

//===----------------------------------------------------------------------===//
// Operations on elements
//===----------------------------------------------------------------------===//

def Yo_Elementwise : OpInterface<"Elementwise"> {
  let cppNamespace = "::yo";

  let methods = [
    // Compute one element from the operands IN without signs.
    InterfaceMethod<"", "::mlir::Value", "emit",
                    (ins "::mlir::OpBuilder &":$b, "::mlir::ValueRange":$in)>,

    // About how many cycles an element takes.
    InterfaceMethod<"", "int", "cost", (ins), "", "return 1;">
  ];
}

// Operands are scalars, or tensors of one shape. Scalars that do not depend on
// axes go with tensors, and count for each element.
class Yo_Each<string name, dag args, int cycles, list<Trait> traits = []>
    : Yo_Op<name, traits # [Pure, DeclareOpInterfaceMethods<Yo_Elementwise>]> {
  let arguments = args;
  let results = (outs Yo_Any<Yo_Scalar>:$result);
  let extraClassDeclaration = "static int cost () { return " # cycles # "; }";
}

// The same operation in another dialect, for floats and for integers with and
// without a sign.
class Yo_Same<string name, dag args, int cycles, string real, string sign = real,
              string nosign = sign> : Yo_Each<name, args, cycles> {
  let extraClassDefinition = [{
    ::mlir::Value
    $cppClass::emit (::mlir::OpBuilder &b, ::mlir::ValueRange in)
    {
        return ::yo::emit_same (b, *this, in, "}] # real # [{", "}] # sign
                                # [{", "}] # nosign # [{");
    }
  }];
}

defvar one = (ins Yo_Any<Yo_Scalar>:$a);
defvar oneint = (ins Yo_Any<Yo_Int>:$a);
defvar onefloat = (ins Yo_Any<AnyFloat>:$a);
defvar two = (ins Yo_Any<Yo_Scalar>:$a, Yo_Any<Yo_Scalar>:$b);
defvar twoints = (ins Yo_Any<Yo_Int>:$a, Yo_Any<Yo_Int>:$b);
defvar twofloats = (ins Yo_Any<AnyFloat>:$a, Yo_Any<AnyFloat>:$b);

// A comparison with the predicates of arith, in the same order.
class Yo_Compare<string name, string real, string sign, string nosign = sign>
    : Yo_Each<name, two, 1> {
  let extraClassDefinition = [{
    ::mlir::Value
    $cppClass::emit (::mlir::OpBuilder &b, ::mlir::ValueRange in)
    {
        return ::yo::emit_compare (b, getA (), in,
                                   ::mlir::arith::CmpFPredicate::}] # real # [{,
                                   ::mlir::arith::CmpIPredicate::}] # sign # [{,
                                   ::mlir::arith::CmpIPredicate::}] # nosign
                                # [{);
    }
  }];
}

foreach f = ["exp", "exp2", "expm1", "log", "log2", "log10", "log1p", "sin",
             "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh",
             "asinh", "acosh", "atanh", "erf", "erfc", "cbrt"] in
  def "Yo_" # f # "Op" : Yo_Same<f, onefloat, 20, "math." # f>;

foreach f = ["floor", "ceil", "trunc", "isnan", "isfinite"] in
  def "Yo_" # f # "Op" : Yo_Same<f, onefloat, 1, "math." # f>;

def Yo_RoundOp : Yo_Same<"round", onefloat, 1, "math.roundeven">;
def Yo_SqrtOp : Yo_Same<"sqrt", onefloat, 8, "math.sqrt">;
def Yo_RsqrtOp : Yo_Same<"rsqrt", onefloat, 10, "math.rsqrt">;
def Yo_PopcountOp : Yo_Same<"popcount", oneint, 3, "math.ctpop">;
def Yo_ClzOp : Yo_Same<"clz", oneint, 3, "math.ctlz">;
def Yo_CtzOp : Yo_Same<"ctz", oneint, 3, "math.cttz">;

def Yo_NegOp : Yo_Each<"neg", one, 1>;
def Yo_AbsOp : Yo_Each<"abs", one, 1>;
def Yo_NotOp : Yo_Each<"not", oneint, 1>;
def Yo_IsinfOp : Yo_Each<"isinf", onefloat, 1>;
def Yo_BitsOp : Yo_Each<"bits", one, 0>;

def Yo_CastOp : Yo_Each<"cast", one, 1> {
  let hasFolder = 1;
}

def Yo_AddOp : Yo_Same<"add", two, 1,
                       "arith.addf", "arith.addi">;
def Yo_SubOp : Yo_Same<"sub", two, 1,
                       "arith.subf", "arith.subi">;
def Yo_MulOp : Yo_Same<"mul", two, 1,
                       "arith.mulf", "arith.muli">;
def Yo_DivOp : Yo_Same<"div", two, 10,
                       "arith.divf", "arith.divsi", "arith.divui">;
def Yo_MinOp : Yo_Same<"min", two, 1,
                       "arith.minimumf", "arith.minsi", "arith.minui">;
def Yo_MaxOp : Yo_Same<"max", two, 1,
                       "arith.maximumf", "arith.maxsi", "arith.maxui">;
def Yo_ShrOp : Yo_Same<"shr", twoints, 1,
                       "", "arith.shrsi", "arith.shrui">;
def Yo_AndOp : Yo_Same<"and", twoints, 1, "arith.andi">;
def Yo_OrOp : Yo_Same<"or", twoints, 1, "arith.ori">;
def Yo_XorOp : Yo_Same<"xor", twoints, 1, "arith.xori">;
def Yo_ShlOp : Yo_Same<"shl", twoints, 1, "arith.shli">;
def Yo_PowOp : Yo_Same<"pow", twofloats, 40, "math.powf">;
def Yo_Atan2Op : Yo_Same<"atan2", twofloats, 30, "math.atan2">;
def Yo_CopysignOp : Yo_Same<"copysign", twofloats, 1,
                            "math.copysign">;

def Yo_RemOp : Yo_Each<"rem", two, 10>;
def Yo_MulhiOp : Yo_Each<"mulhi", twoints, 4>;

def Yo_EqOp : Yo_Compare<"eq", "OEQ", "eq">;
def Yo_NeOp : Yo_Compare<"ne", "UNE", "ne">;
def Yo_LtOp : Yo_Compare<"lt", "OLT", "slt", "ult">;
def Yo_LeOp : Yo_Compare<"le", "OLE", "sle", "ule">;

// A where the condition is 1, else B.
def Yo_SelectOp : Yo_Same<"select", (ins Yo_Any<Yo_Int>:$cond,
                                         Yo_Any<Yo_Scalar>:$a,
                                         Yo_Any<Yo_Scalar>:$b), 1,
                          "arith.select">;

// A * B + C with one rounding.
def Yo_FmaOp : Yo_Same<"fma", (ins Yo_Any<AnyFloat>:$a, Yo_Any<AnyFloat>:$b,
                                   Yo_Any<AnyFloat>:$c), 1, "math.fma">;

//===----------------------------------------------------------------------===//
// Axes and memory
//===----------------------------------------------------------------------===//

def Yo_ConstOp : Yo_Op<"const", [Pure, ConstantLike,
                                 AllTypesMatch<["value", "result"]>]> {
  let arguments = (ins TypedAttrInterface:$value);
  let results = (outs Yo_Any<Yo_Scalar>:$result);
  let assemblyFormat = "$value attr-dict";
  let hasFolder = 1;
}

// All indices from 0 to SIZE - 1. Two axes are the same if their ID is.
def Yo_AxisOp : Yo_Op<"axis", [Pure]> {
  let arguments = (ins I64Attr:$id, I64Attr:$size);
  let results = (outs Index:$result);
  let assemblyFormat = "$id `:` $size attr-dict";
}

// A length that only the launch knows.
def Yo_SizeOp : Yo_Op<"size", [Pure]> {
  let arguments = (ins I64Attr:$size);
  let results = (outs Index:$result);
}

// A tensor whose elements have no certain value.
def Yo_EmptyOp : Yo_Op<"empty", [Pure]> {
  let results = (outs Yo_Tensor:$result);
}

// The same tensor. While a kernel grows, each place has a value of its own.
def Yo_CopyOp : Yo_Op<"copy", [Pure, AllTypesMatch<["source", "result"]>]> {
  let arguments = (ins Yo_Tensor:$source);
  let results = (outs Yo_Tensor:$result);
  let hasFolder = 1;
}

def Yo_LoadOp : Yo_Op<"load", [
    Pure, TypesMatchWith<"the result is an element", "source", "result",
                         "::llvm::cast<::mlir::ShapedType>($_self)"
                         ".getElementType()">]> {
  let arguments = (ins Yo_Tensor:$source, Variadic<Index>:$indices);
  let results = (outs Yo_Scalar:$result);
  let hasVerifier = 1;
}

// The tensor of a scalar, with one dimension for each of the axes.
def Yo_BindOp : Yo_Op<"bind", [Pure]> {
  let arguments = (ins Yo_Scalar:$value, Variadic<Index>:$axes);
  let results = (outs Yo_Tensor:$result);
  let hasVerifier = 1;
}

// A scalar combined over all indices of axes, in any order.
def Yo_ReduceOp : Yo_Op<"reduce", [Pure, AllTypesMatch<["value", "result"]>]> {
  let arguments = (ins Yo_KindAttr:$kind, Yo_Scalar:$value,
                       Variadic<Index>:$axes);
  let results = (outs Yo_Scalar:$result);
  let hasVerifier = 1;
}

// A tensor with some elements replaced, each of them once.
def Yo_StoreOp : Yo_Op<"store", [Pure, AllTypesMatch<["dest", "result"]>]> {
  let arguments = (ins Yo_Scalar:$value, Yo_Tensor:$dest,
                       Variadic<Index>:$indices);
  let results = (outs Yo_Tensor:$result);
}

// A tensor with scalars combined into its elements. Without KIND, one of the
// scalars replaces the element. Indices for which MASK is 0 change nothing, and
// their position may be outside of the tensor.
def Yo_UpdateOp : Yo_Op<"update", [
    Pure, AttrSizedOperandSegments, AllTypesMatch<["dest", "result"]>]> {
  let arguments = (ins OptionalAttr<Yo_KindAttr>:$kind, Yo_Scalar:$value,
                       Yo_Tensor:$dest, Variadic<Index>:$indices,
                       Optional<Yo_Int>:$mask);
  let results = (outs Yo_Tensor:$result);
}

//===----------------------------------------------------------------------===//
// Loops and conditions
//===----------------------------------------------------------------------===//

defvar withblocks =
    "operands attr-dict `:` functional-type(operands, results) regions";

// The body gets the number of the iteration and the values that the one before
// yielded, or STARTS. There is no iteration if FIRST is 0. If TESTED is set,
// the body yields one more value, and the loop ends after an iteration where it
// is 0.
def Yo_ForOp : Yo_Op<"for", [
    AttrSizedOperandSegments, RecursiveMemoryEffects]> {
  let arguments = (ins I64Attr:$count, Variadic<Yo_Tensor>:$starts,
                       Optional<Yo_Tensor>:$first, UnitAttr:$tested);
  let results = (outs Variadic<Yo_Tensor>:$results);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = withblocks;
  let builders = [OpBuilder<(ins "int64_t":$count, "::mlir::ValueRange":$starts,
                                 "::mlir::Value":$first)>];
}

def Yo_IfOp : Yo_Op<"if", [RecursiveMemoryEffects]> {
  let arguments = (ins Yo_Tensor:$cond);
  let results = (outs Variadic<Yo_Tensor>:$results);
  let regions = (region SizedRegion<1>:$then, SizedRegion<1>:$else);
  let assemblyFormat = withblocks;
  let builders = [OpBuilder<(ins "::mlir::Value":$cond,
                                 "::mlir::TypeRange":$results)>];
}

def Yo_YieldOp : Yo_Op<"yield", [Pure, Terminator]> {
  let arguments = (ins Variadic<AnyType>:$values);
}

//===----------------------------------------------------------------------===//
// Operations between tensors and buffers
//===----------------------------------------------------------------------===//

// An operation that changes DEST, which are tensors, or buffers if there are no
// results. READS tells whether it needs the old elements of an operand.
class Yo_Changes<string name, string dest, string reads,
                 list<Trait> traits = []>
    : Yo_Op<name, traits # [DestinationStyleOpInterface,
        DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
        DeclareOpInterfaceMethods<BufferizableOpInterface, [
            "bufferizesToMemoryRead", "bufferizesToMemoryWrite",
            "getAliasingValues", "bufferize"]>]> {
  code methods = "::mlir::MutableOperandRange getDpsInitsMutable () { return "
                 # dest # "Mutable (); }";

  let extraClassDeclaration = methods;

  let extraClassDefinition = [{
    bool
    $cppClass::bufferizesToMemoryRead (
        ::mlir::OpOperand &operand, const ::mlir::bufferization::AnalysisState &)
    {
        return }] # reads # [{;
    }

    bool
    $cppClass::bufferizesToMemoryWrite (
        ::mlir::OpOperand &operand, const ::mlir::bufferization::AnalysisState &)
    {
        return isDpsInit (&operand);
    }

    ::mlir::bufferization::AliasingValueList
    $cppClass::getAliasingValues (
        ::mlir::OpOperand &operand, const ::mlir::bufferization::AnalysisState &)
    {
        if (!isDpsInit (&operand))
            return {};

        return {{getTiedOpResult (&operand),
                 ::mlir::bufferization::BufferRelation::Equivalent}};
    }

    void
    $cppClass::getEffects (
        ::llvm::SmallVectorImpl<::mlir::MemoryEffects::EffectInstance> &out)
    {
        for (::mlir::OpOperand &operand : (*this)->getOpOperands ())
            if (::llvm::isa<::mlir::MemRefType> (operand.get ().getType ()))
                ::yo::add_effects (operand, }] # reads # [{,
                                   isDpsInit (&operand), out);
    }

    ::llvm::LogicalResult
    $cppClass::bufferize (::mlir::RewriterBase &b,
                          const ::mlir::bufferization::BufferizationOptions &how,
                          ::mlir::bufferization::BufferizationState &state)
    {
        return ::yo::bufferize_operands (b, *this, how, state);
    }
  }];
}

// What yo.update becomes. The body runs for all indices below SIZES, in any
// order, and yields the positions in DEST and the value for this place, as it
// is in memory. The elements are of TYPE, which may have fewer bits than their
// memory. If MASKED is set, it also yields whether to change the place. DYNAMIC
// has the sizes that are dynamic.
def Yo_ScatterOp : Yo_Changes<"scatter", "getDest", "true",
                              [RecursiveMemoryEffects]> {
  let arguments = (ins OptionalAttr<Yo_KindAttr>:$kind, TypeAttr:$type,
                       DenseI64ArrayAttr:$sizes, UnitAttr:$masked,
                       AnyShaped:$dest, Variadic<Index>:$dynamic);
  let results = (outs Optional<AnyRankedTensor>:$result);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = withblocks;

  let extraClassDeclaration = methods # [{
    ::llvm::SmallVector<::mlir::OpFoldResult>
    getMixedSizes ()
    {
        return ::mlir::getMixedValues (getSizes (), getDynamic (),
                                       getContext ());
    }

    /* Return whether each iteration of the outer loop writes a row of its own,
       so that they can run at the same time.  */
    bool hasOwnRows ();
  }];
}

// Bits as words. The last dimension of DEST has the bits of the dimension DIM of
// SOURCE, 64 in each word and the first one in the lowest bit. The other
// dimensions keep their order. Bits after the end are 0. The last dimension of
// SOURCE divides by 64.
def Yo_WordsOp : Yo_Changes<"words", "getDest", "!isDpsInit (&operand)"> {
  let arguments = (ins AnyShaped:$source, AnyShaped:$dest, I64Attr:$dim);
  let results = (outs Optional<AnyRankedTensor>:$result);

  let extraClassDeclaration = methods # [{
    /* Return how many parts of the operation can run at the same time.  */
    int64_t getNumParts ();
  }];
}

// A launch of the compiled function CALLEE. KEEPS lists the outputs whose old
// elements it needs. ALIGNED lists the inputs of which it reads only the
// elements at the position that it writes, so that an output may take the
// memory of the input.
def Yo_StepOp : Yo_Changes<"step", "getOutputs",
    "!isDpsInit (&operand)"
    " || getKeeps ()[operand.getOperandNumber () - getInputs ().size ()]",
    [AttrSizedOperandSegments]> {
  let arguments = (ins FlatSymbolRefAttr:$callee,
                       Variadic<AnyShaped>:$inputs, Variadic<AnyShaped>:$outputs,
                       Variadic<Index>:$scalars,
                       DenseBoolArrayAttr:$keeps, DenseBoolArrayAttr:$aligned);
  let results = (outs Variadic<AnyRankedTensor>:$results);

  let extraClassDeclaration = methods # [{
    bool
    bufferizesToElementwiseAccess (
        const ::mlir::bufferization::AnalysisState &,
        ::llvm::ArrayRef<::mlir::OpOperand *> operands)
    {
        return ::llvm::all_of (operands, [&] (::mlir::OpOperand *operand)
                               { return isDpsInit (operand)
                                        || getAligned ()[operand
                                               ->getOperandNumber ()]; });
    }
  }];
}

// The only element of a tensor, for the program that launches.
def Yo_TestOp : Yo_Op<"test", [
    DeclareOpInterfaceMethods<BufferizableOpInterface, ["bufferize"]>]> {
  let arguments = (ins Arg<AnyShaped, "", [MemRead]>:$source);
  let results = (outs I1:$result);

  let extraClassDeclaration = [{
    static bool
    bufferizesToMemoryRead (::mlir::OpOperand &,
                            const ::mlir::bufferization::AnalysisState &)
    {
        return true;
    }

    static bool
    bufferizesToMemoryWrite (::mlir::OpOperand &,
                             const ::mlir::bufferization::AnalysisState &)
    {
        return false;
    }

    static ::mlir::bufferization::AliasingValueList
    getAliasingValues (::mlir::OpOperand &,
                       const ::mlir::bufferization::AnalysisState &)
    {
        return {};
    }
  }];
}

// The loop around it does not run if FIRST is 0, and it ends after an iteration
// where NEXT is 0.
def Yo_WhileOp : Yo_Op<"while", [
    AttrSizedOperandSegments, MemoryEffects<[MemWrite]>]> {
  let arguments = (ins Optional<I1>:$first, Optional<I1>:$next);
}
