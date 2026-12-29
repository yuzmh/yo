/* ir.h - The dialect of Yo.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#ifndef YO_IR_H
#define YO_IR_H

#include "core.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include <optional>
#include "ir/dialect.h.inc"
#include "ir/enums.h.inc"
#include "ir/interfaces.h.inc"

#define GET_OP_CLASSES
#include "ir/ops.h.inc"

namespace yo
{

/* What functions like yo.exp cost at least.  Processors have no instructions
   for them, and GPUs only for smaller floats.  */
constexpr int math_cost = 20;

/* Whether some of the lengths SHAPE are dynamic.  */
inline bool
has_dyn (llvm::ArrayRef<int64_t> shape)
{
    return llvm::any_of (shape, [] (int64_t n) { return yo_isdyn (n); });
}

/* Return the tensor type with the lengths SHAPE, of which some may be
   dynamic.  The type keeps apart which is which.  */
mlir::RankedTensorType get_tensor_type (llvm::ArrayRef<int64_t> shape,
                                        mlir::Type element);

/* Return the lengths of the type T of a tensor of the dialect.  */
llvm::ArrayRef<int64_t> get_lengths (mlir::Type t);

/* Return the axes that the scalar V depends on, in the order of their creation.
   Tensors depend on none.  */
llvm::SmallVector<AxisOp> get_axes (mlir::Value v);

/* The smallest and the largest value that a position can have.  The
   largest may be a dynamic length plus a constant.  */
struct index_range
{
    int64_t lo, hi;
};

typedef struct index_range index_range_t;

/* Return the range of the position V, if all that it is made of is known.  */
std::optional<index_range_t> get_index_range (mlir::Value v);

/* Return whether the position V is never negative, if it does not overflow.  */
bool is_natural (mlir::Value v);

/* The positions from SHIFT on that some axes go through once.  The last axis
   takes single steps, and each other one those that are as long as all after
   it.  */
struct spot
{
    llvm::SmallVector<AxisOp, 2> axes;
    int64_t shift;
};

typedef struct spot spot_t;

/* Return the position V in this form, or nothing if it has another form.  */
std::optional<spot_t> get_spot (mlir::Value v);

/* Return whether each index leads to a place of its own.  */
bool is_distinct (mlir::ValueRange indices);

/* Return whether an element of V is so cheap that computing it again is
   better than storing it.  */
bool is_cheap (mlir::Value v);

/* Compare the elements IN, whose types are those of A without signs, with the
   predicate REAL for floats, and SIGN or NOSIGN for integers.  */
mlir::Value emit_compare (mlir::OpBuilder &b, mlir::Value a,
                          mlir::ValueRange in, mlir::arith::CmpFPredicate real,
                          mlir::arith::CmpIPredicate sign,
                          mlir::arith::CmpIPredicate nosign);

/* Turn operations on whole tensors into operations on their elements, and
   remove loads.  */
llvm::LogicalResult split_tensors (mlir::ModuleOp mod);

/* Compute an element of OP from the operands IN with the operation of another
   dialect that is REAL for floats, and SIGN or NOSIGN for integers.  */
mlir::Value emit_same (mlir::OpBuilder &b, mlir::Operation *op,
                       mlir::ValueRange in, llvm::StringRef real,
                       llvm::StringRef sign, llvm::StringRef nosign);

/* Return whether T is a float with 8 bits or less.  Steps carry these as
   integers with the same bits, and only casts look at the number.  */
bool is_small_float (mlir::Type t);

/* Return the bits that an element of the type T of a step takes in memory.  */
unsigned get_storage_width (mlir::Type t);

/* Return the element type T without a sign, as arith needs it.  */
mlir::Type get_signless_type (mlir::Type t);

/* Return the type without a sign that an element of type T has in memory.
   Its width is a power of two.  */
mlir::Type get_stored_type (mlir::Type t);

/* Convert the number V between the types FROM and TO of the dialect.  V
   and the result have the types without signs.  */
mlir::Value convert_number (mlir::OpBuilder &b, mlir::Value v, mlir::Type from,
                            mlir::Type to);

/* Convert V of type T to its form in memory.  */
mlir::Value convert_to_memory (mlir::OpBuilder &b, mlir::Value v, mlir::Type t);

/* Convert V from its form in memory to the type T.  */
mlir::Value convert_from_memory (mlir::OpBuilder &b, mlir::Value v,
                                 mlir::Type t);

/* Return the name that arith has for KIND on numbers of type T.  */
mlir::arith::AtomicRMWKind get_arith_kind (ReductionKind kind, mlir::Type t);

/* Add the EFFECTS of an operation whose OPERAND is a buffer that it READS and
   WRITES.  */
void add_effects (
    mlir::OpOperand &operand, bool reads, bool writes,
    llvm::SmallVectorImpl<mlir::MemoryEffects::EffectInstance> &effects);

/* Replace OP by the same operation on buffers.  */
llvm::LogicalResult
bufferize_operands (mlir::RewriterBase &b, mlir::DestinationStyleOpInterface op,
                    const mlir::bufferization::BufferizationOptions &options,
                    mlir::bufferization::BufferizationState &state);

}

#endif /* YO_IR_H */
