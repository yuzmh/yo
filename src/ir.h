/* The dialect of YoPi, and questions about its values.
   SPDX-License-Identifier: MIT  */

#ifndef YO_IR_H
#define YO_IR_H

#include <optional>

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
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "ir-dialect.h.inc"
#include "ir-enums.h.inc"
#include "ir-iface.h.inc"

#define GET_OP_CLASSES
#include "ir-ops.h.inc"

namespace yo {

/* The axes that a scalar depends on, in the order of their creation.  */
using Axes = llvm::SmallVector<AxisOp>;

/* Return the axes that V depends on.  Tensors depend on none.  */
Axes axesof(mlir::Value v);

/* The smallest and the largest value that a position can have.  */
struct Span {
    int64_t lo, hi;
};

/* Return the span of the position V, if all that it is made of is known.  */
std::optional<Span> spanof(mlir::Value v);

/* A position of the form "axis + shift".  AXIS is null for constants.  */
struct Spot {
    AxisOp axis;
    int64_t shift;
};

/* Return V as a spot, or nothing if it has another form.  */
std::optional<Spot> spotof(mlir::Value v);

/* Return whether each index leads to a place of its own.  */
bool isdistinct(mlir::ValueRange indices);

/* Return whether an element of V is so cheap that computing it again is better
   than storing it.  */
bool ischeap(mlir::Value v);

/* Add rewrites that turn operations on whole tensors into operations on their
   elements.  NEXTID is an identity for axes that is still free.  */
void addwhole(mlir::RewritePatternSet &set, uint64_t &nextid);

/* Compute the type of an operation on elements for yo.add and others.  */
llvm::LogicalResult infereach(std::optional<mlir::Location> loc,
                              mlir::ValueRange operands, bool iscompare,
                              llvm::SmallVectorImpl<mlir::Type> &out);

/* Return whether T is a float with 8 bits or less.  Steps carry these as
   integers with the same bits, and only casts look at the number.  */
bool issmall(mlir::Type t);

/* Return the bits that an element of the type T of a step takes in memory.  */
unsigned roomof(mlir::Type t);

/* Return the element type T without a sign, as arith needs it.  */
mlir::Type plain(mlir::Type t);

/* Return the type without a sign that an element of type T has in memory.  Its
   width is a power of two.  */
mlir::Type stored(mlir::Type t);

/* Convert the number V between the types FROM and TO of the dialect.  V and the
   result have the types without signs.  */
mlir::Value change(mlir::OpBuilder &b, mlir::Value v, mlir::Type from,
                   mlir::Type to);

/* Convert V of type T to and from its form in memory.  */
mlir::Value tomemory(mlir::OpBuilder &b, mlir::Value v, mlir::Type t);
mlir::Value frommemory(mlir::OpBuilder &b, mlir::Value v, mlir::Type t);

/* Return the name that arith has for KIND on numbers of type T.  */
mlir::arith::AtomicRMWKind kindof(Kind kind, mlir::Type t);

} // namespace yo

#endif /* YO_IR_H */
