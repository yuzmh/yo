//===- Impl.h - What is behind the handles ----------------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YO_IMPL_H
#define YO_IMPL_H

#include "mlir/IR/BuiltinOps.h"
#include "yo/Function.h"
#include "yo/IR/YoDialect.h"
#include "yo/Runtime/CompiledKernel.h"
#include "yo/Runtime/Device.h"
#include "yo/Support/Error.h"
#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace yo {
namespace detail {

/// A value of a function.
struct TensorImpl {
  FunctionImpl *Fn;
  ElementType Ty;

  /// The value, unless this is the whole of a place. Then it is the present
  /// value of that place.
  mlir::Value Val;

  /// The number of the place that this is, or is an element of, or -1.
  int Place = -1;

  /// The position in the place, for elements.
  bool IsElement = false;
  llvm::SmallVector<mlir::Value> Positions;

  /// Return the value without the conversion of tensors with one element.
  mlir::Value getWhole() const;

  /// Return the present value as it is used by operations.
  mlir::Value getValue() const;

  llvm::ArrayRef<int64_t> getShape() const;
};

/// Memory of a kernel: an argument or a variable. Its elements are a tensor
/// that each store replaces by a new one.
struct MemoryPlace {
  ElementType Ty;
  mlir::Value Now;
};

/// A loop or a condition that has not ended yet.
struct OpenBlock {
  mlir::Operation *Op;

  /// The values of all places before it.
  llvm::SmallVector<mlir::Value> Before;

  /// For loops, what decides about the first iteration, or null.
  mlir::Value Condition = {};

  /// For conditions, the values of all places after the first block, once the
  /// second has begun.
  bool HasElse = false;
  llvm::SmallVector<mlir::Value> Then = {};
};

struct BufferImpl;

struct FunctionImpl {
  ContextImpl &Ctx;
  bool IsKernel;

  /// The yo.def or yo.kern, its first block, and the end of the block that
  /// grows.
  mlir::FunctionOpInterface Func;
  mlir::Block *Body;
  mlir::OpBuilder Builder;

  /// What errors call the function, or an empty text.
  std::string Name;

  /// Whether nothing can be added any more.
  bool IsClosed = false;

  /// The first mistake, or an empty text.
  std::string Fault;

  ElementType ResultTy;
  std::vector<ElementType> ArgTys;
  std::vector<llvm::ArrayRef<int64_t>> ArgShapes;
  std::vector<Tensor> Args;
  std::vector<MemoryPlace> Places;
  std::vector<OpenBlock> Blocks;
  std::deque<TensorImpl> Values;

  /// How many lengths the launch has to find, and pairs of a position and the
  /// length that it has to stay below.
  unsigned NumSizes = 0;
  std::vector<std::pair<int64_t, int64_t>> Limits;

  /// The compiled kernel, which the context owns.
  CompiledKernel *Program = nullptr;

  /// The buffers of the last launch, which passed all checks, the memory of the
  /// slots for them, and the epoch of the context at that time.
  llvm::SmallVector<BufferImpl *, 8> LastArgs;
  llvm::SmallVector<void *, 16> LastSlots;
  uint64_t LastEpoch = 0;

  /// With dynamic lengths, what they were in the last launch, and its plan.
  llvm::SmallVector<int64_t> LastSizes;
  std::unique_ptr<LaunchPlan> OwnPlan;

  FunctionImpl(ContextImpl &Ctx, bool IsKernel);

  mlir::Location getLoc() { return Func.getLoc(); }

  /// Return a builder at the start, whose operations can be used everywhere.
  mlir::OpBuilder getStart() { return mlir::OpBuilder::atBlockBegin(Body); }

  /// Record a mistake.
  Failure setFault(const char *Format, ...)
      __attribute__((cold, format(printf, 2, 3)));

  /// Return a new value.
  Tensor createTensor(ElementType Ty, mlir::Value V);

  /// Return a new place whose elements are \p V at first.
  Tensor createPlace(ElementType Ty, mlir::Value V);

  /// Return a new value with the type \p Ty, unless the operation of \p V is
  /// not valid.
  Tensor createChecked(ElementType Ty, mlir::Value V);

  /// Return whether operations can be added.
  bool isOpen();

  /// End the function. This fails if it has a mistake.
  llvm::LogicalResult close();

  /// Add the terminator with the results \p Results.
  void finish(mlir::ValueRange Results);
};

struct BufferImpl {
  ContextImpl &Ctx;
  ElementType Ty;
  llvm::SmallVector<int64_t, 4> Shape;
  size_t Size;
  void *Memory;

  /// Whether the memory is freed with the buffer.
  bool IsOwner = true;
};

struct ContextImpl {
  mlir::MLIRContext MLIRCtx;
  mlir::OwningOpRef<mlir::ModuleOp> Module;
  std::unique_ptr<Device> Dev;
  bool UseDiskCache;

  std::deque<FunctionImpl> Functions;
  std::vector<std::unique_ptr<BufferImpl>> Buffers;
  std::vector<std::unique_ptr<CompiledKernel>> Programs;

  /// Memory for the temporary values of launches. All kernels share it, as they
  /// run one after another.
  void *Arena = nullptr;
  size_t ArenaSize = 0;

  /// This grows when memory goes away that a kernel may have used.
  uint64_t Epoch = 1;

  /// The number of axes so far, which is the identity of the next.
  uint64_t NumAxes = 0;

  ContextImpl(std::unique_ptr<Device> Dev, bool UseDiskCache);
  ~ContextImpl();
};

} // namespace detail

/// Return the type of the dialect for \p Ty, or null if it is not valid.
mlir::Type convertType(mlir::MLIRContext *Ctx, ElementType Ty);

/// Return the product of the lengths \p Shape, or -1 if one is dynamic.
int64_t getNumElements(llvm::ArrayRef<int64_t> Shape);

/// Return the bits that an element of type \p Ty takes in memory, or 0 if the
/// type is not valid.
unsigned getStorageBits(ElementType Ty);

/// Return the bytes of a tensor in memory, or 0 if there are too many.
size_t getNumBytes(ElementType Ty, llvm::ArrayRef<int64_t> Shape);

/// Return the function that the values \p In belong to, or null if one of them
/// is null or cannot be used now.
detail::FunctionImpl *getCommonFunction(ListRef<Tensor> In);

/// Return the condition \p Cond as a scalar of \p F, or null after a mistake.
mlir::Value getCondition(detail::FunctionImpl &F, Tensor Cond);

} // namespace yo

#endif // YO_IMPL_H
