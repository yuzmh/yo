//===- YoDialect.h - The dialect of Yo --------------------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YO_IR_YODIALECT_H
#define YO_IR_YODIALECT_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "yo/IR/YoDialect.h.inc"
#include "yo/IR/YoEnums.h.inc"
#include "yo/IR/YoInterfaces.h.inc"
#include <optional>

#define GET_OP_CLASSES
#include "yo/IR/YoOps.h.inc"

namespace yo {

/// Return the tensor type with the lengths \p Shape, of which some may be
/// dynamic. The type keeps apart which is which.
mlir::RankedTensorType getTensorType(llvm::ArrayRef<int64_t> Shape,
                                     mlir::Type Element);

/// Return the lengths of the type \p T of a tensor of the dialect.
llvm::ArrayRef<int64_t> getLengths(mlir::Type T);

/// The axes that a scalar depends on, in the order of their creation.
using AxisList = llvm::SmallVector<AxisOp>;

/// Return the axes that \p V depends on. Tensors depend on none.
AxisList getAxes(mlir::Value V);

/// The smallest and the largest value that a position can have. The largest may
/// be a dynamic length plus a constant.
struct IndexRange {
  int64_t Lo, Hi;
};

/// Return the span of the position \p V, if all that it is made of is known.
std::optional<IndexRange> getIndexRange(mlir::Value V);

/// A position of the form "axis + shift". Axis is null for constants.
struct AxisOffset {
  AxisOp Axis;
  int64_t Shift;
};

/// Return \p V as a spot, or nothing if it has another form.
std::optional<AxisOffset> getAxisOffset(mlir::Value V);

/// Return whether each index leads to a place of its own.
bool isDistinct(mlir::ValueRange Indices);

/// Return whether an element of \p V is so cheap that computing it again is
/// better than storing it.
bool isCheap(mlir::Value V);

/// Add rewrites that turn operations on whole tensors into operations on their
/// elements. \p NextId is an identity for axes that is still free.
void populateWholeTensorPatterns(mlir::RewritePatternSet &Set,
                                 uint64_t &NextId);

/// Compute the type of an operation on elements for yo.add and others.
llvm::LogicalResult
inferElementwiseType(std::optional<mlir::Location> Loc,
                     mlir::ValueRange Operands, bool IsCompare,
                     llvm::SmallVectorImpl<mlir::Type> &Out);

/// Return whether \p T is a float with 8 bits or less. Steps carry these as
/// integers with the same bits, and only casts look at the number.
bool isSmallFloat(mlir::Type T);

/// Return the bits that an element of the type \p T of a step takes in memory.
unsigned getStorageWidth(mlir::Type T);

/// Return the element type \p T without a sign, as arith needs it.
mlir::Type getSignlessType(mlir::Type T);

/// Return the type without a sign that an element of type \p T has in memory.
/// Its width is a power of two.
mlir::Type getStoredType(mlir::Type T);

/// Convert the number \p V between the types \p From and \p To of the dialect.
/// \p V and the result have the types without signs.
mlir::Value convertNumber(mlir::OpBuilder &B, mlir::Value V, mlir::Type From,
                          mlir::Type To);

/// Convert \p V of type \p T to and from its form in memory.
mlir::Value convertToMemory(mlir::OpBuilder &B, mlir::Value V, mlir::Type T);
mlir::Value convertFromMemory(mlir::OpBuilder &B, mlir::Value V, mlir::Type T);

/// Return the name that arith has for \p Kind on numbers of type \p T.
mlir::arith::AtomicRMWKind getArithKind(ReductionKind Kind, mlir::Type T);

} // namespace yo

#endif // YO_IR_YODIALECT_H
