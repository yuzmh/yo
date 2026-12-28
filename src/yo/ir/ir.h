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
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "core.h"
#include "ir/dialect.h.inc"
#include "ir/enums.h.inc"
#include "ir/interfaces.h.inc"
#include <optional>

#define GET_OP_CLASSES
#include "ir/ops.h.inc"

namespace yo {

/// Whether some of the lengths \p shape are dynamic.
inline bool has_dyn(llvm::ArrayRef<int64_t> shape) {
  return llvm::any_of(shape, [](int64_t n) { return yo_isdyn(n); });
}

/// Return the tensor type with the lengths \p Shape, of which some may be
/// dynamic. The type keeps apart which is which.
mlir::RankedTensorType get_tensor_type(llvm::ArrayRef<int64_t> shape,
                                     mlir::Type element);

/// Return the lengths of the type \p T of a tensor of the dialect.
llvm::ArrayRef<int64_t> get_lengths(mlir::Type t);

/// The axes that a scalar depends on, in the order of their creation.
using axis_list = llvm::SmallVector<AxisOp>;

/// Return the axes that \p V depends on. Tensors depend on none.
axis_list get_axes(mlir::Value v);

/// The smallest and the largest value that a position can have. The largest may
/// be a dynamic length plus a constant.
struct index_range {
  int64_t lo, hi;
};

/// Return the span of the position \p V, if all that it is made of is known.
std::optional<index_range> get_index_range(mlir::Value v);

/// A position of the form "axis + shift". Axis is null for constants.
struct axis_offset {
  AxisOp axis;
  int64_t shift;
};

/// Return \p V as a spot, or nothing if it has another form.
std::optional<axis_offset> get_axis_offset(mlir::Value v);

/// Return whether each index leads to a place of its own.
bool is_distinct(mlir::ValueRange indices);

/// Return whether an element of \p V is so cheap that computing it again is
/// better than storing it.
bool is_cheap(mlir::Value v);

/// Add rewrites that turn operations on whole tensors into operations on their
/// elements. \p NextId is an identity for axes that is still free.
void populate_whole_tensor_patterns(mlir::RewritePatternSet &set,
                                 uint64_t &next_id);

/// Compute the type of an operation on elements for yo.add and others.
llvm::LogicalResult
infer_elementwise_type(std::optional<mlir::Location> loc,
                     mlir::ValueRange operands, bool is_compare,
                     llvm::SmallVectorImpl<mlir::Type> &out);

/// Return whether \p T is a float with 8 bits or less. Steps carry these as
/// integers with the same bits, and only casts look at the number.
bool is_small_float(mlir::Type t);

/// Return the bits that an element of the type \p T of a step takes in memory.
unsigned get_storage_width(mlir::Type t);

/// Return the element type \p T without a sign, as arith needs it.
mlir::Type get_signless_type(mlir::Type t);

/// Return the type without a sign that an element of type \p T has in memory.
/// Its width is a power of two.
mlir::Type get_stored_type(mlir::Type t);

/// Convert the number \p V between the types \p From and \p To of the dialect.
/// \p V and the result have the types without signs.
mlir::Value convert_number(mlir::OpBuilder &b, mlir::Value v, mlir::Type from,
                          mlir::Type to);

/// Convert \p V of type \p T to and from its form in memory.
mlir::Value convert_to_memory(mlir::OpBuilder &b, mlir::Value v, mlir::Type t);
mlir::Value convert_from_memory(mlir::OpBuilder &b, mlir::Value v, mlir::Type t);

/// Return the name that arith has for \p Kind on numbers of type \p T.
mlir::arith::AtomicRMWKind get_arith_kind(ReductionKind kind, mlir::Type t);

} // namespace yo

#endif // YO_IR_YODIALECT_H
