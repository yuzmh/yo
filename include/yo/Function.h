//===- Function.h - Functions and kernels -----------------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// A function computes a value from its arguments, and has no effects. A kernel
// stores into its arguments. Kernels and functions call functions, and only
// kernels are launched.
//
// The first call, compilation or launch of a function closes it: nothing can be
// added after that.
//
//===----------------------------------------------------------------------===//

#ifndef YO_FUNCTION_H
#define YO_FUNCTION_H

#include "yo/Context.h"
#include "yo/Tensor.h"
#include <string>
#include <vector>

namespace yo {

namespace detail {
struct FunctionImpl;
} // namespace detail

/// A function on symbolic values. This is a handle: the context owns the
/// function.
class YO_ABI Function {
public:
  Function() = default;
  explicit Function(detail::FunctionImpl *Impl) : Impl(Impl) {}

  explicit operator bool() const { return Impl; }

  /// Add an argument, after those that there are already. The arguments of a
  /// kernel are memory, and those of a function are values.
  Tensor addArgument(ElementType Ty, ListRef<int64_t> Shape = {});

  /// Return the number of arguments so far, and argument \p I, which is null if
  /// there is none.
  unsigned getNumArguments() const;
  Tensor getArgument(unsigned I) const;

  /// Set or return the name, which errors tell. It is empty at first, and need
  /// not be unique.
  void setName(const std::string &Name);
  std::string getName() const;

  /// Return the tensor with the elements \p Data, in the order of rows. The
  /// data is copied, and has the layout of a buffer.
  Tensor createConstant(ElementType Ty, ListRef<int64_t> Shape,
                        const void *Data);

  /// Return a new axis, which stands for all indices from 0 to \p Size - 1. A
  /// value that depends on axes is computed for each of their indices, in any
  /// order and in parallel.
  Tensor createAxis(int64_t Size);

  /// Return the number \p V as a scalar of type \p Ty.
  Tensor getInt(ElementType Ty, int64_t V);
  Tensor getFloat(ElementType Ty, double V);

  /// Make \p V the result. Kernels have none.
  void setResult(Tensor V);

  /// Return the result for the arguments \p Args, of which there is at least
  /// one. A call costs nothing: the compiler optimizes the caller and the
  /// function together.
  Tensor call(ListRef<Tensor> Args);
  template <typename... Ts> Tensor operator()(Tensor First, Ts... Rest) {
    return call({First, Tensor(Rest)...});
  }

  /// Return the function as text, in the form of MLIR, to look at it.
  std::string getText() const;

  detail::FunctionImpl *getImpl() const { return Impl; }

protected:
  detail::FunctionImpl *Impl = nullptr;
};

/// A function that stores into its arguments and can be launched.
class YO_ABI Kernel : public Function {
public:
  Kernel() = default;
  explicit Kernel(detail::FunctionImpl *Impl) : Function(Impl) {}

  /// Return a length that only the launch knows, so that one compiled kernel
  /// runs for buffers of any size. All other lengths are known numbers, for
  /// which the code is the fastest. So this is only for a length that changes
  /// often.
  ///
  /// It can be used wherever a length can, also with a constant added, as in
  /// N - 2, but in no other computation. Each launch finds it in the shapes of
  /// the buffers, so at least one argument needs it.
  int64_t createDynamicSize();

  /// Return the length \p Size, known or dynamic, as a number that the kernel
  /// can compute with.
  Tensor getSizeValue(int64_t Size);

  /// Add memory that lives for one launch, outside of all loops. Its elements
  /// have no certain value before the first store.
  Tensor createVariable(ElementType Ty, ListRef<int64_t> Shape = {});

  /// Begin a loop that runs \p Count times, one iteration after another. Return
  /// the number of the iteration, starting with 0.
  Tensor beginLoop(int64_t Count);

  /// Begin a loop that goes on while \p Condition is true, but at most
  /// \p MaxCount times. Return the number of the iteration.
  ///
  /// The condition is a single Bool. It is computed again before each iteration
  /// from what the memory in it contains then, so it has to use the present
  /// value of some memory.
  Tensor beginWhile(Tensor Condition, int64_t MaxCount = INT64_MAX);

  /// End the innermost loop. With endLoopWhile, it only goes on after an
  /// iteration if \p Condition is true, which may use values of the loop.
  void endLoop();
  void endLoopWhile(Tensor Condition);

  /// Add a loop whose iterations consist of what \p Body adds.
  template <typename BodyFn> void loop(int64_t Count, BodyFn &&Body) {
    Body(beginLoop(Count));
    endLoop();
  }
  template <typename BodyFn> void loopWhile(Tensor Condition, BodyFn &&Body) {
    Body(beginWhile(Condition));
    endLoop();
  }

  /// Begin a block that only runs if \p Condition, a single Bool, is true.
  /// After beginElse, the block only runs if it is false.
  ///
  /// This decides about whole steps, so what does not run costs nothing. To
  /// choose for each element, use select, storeIf or updateIf. A launch on a
  /// GPU waits for the value of each condition of a block or a loop.
  void beginIf(Tensor Condition);
  void beginElse();
  void endIf();

  /// Add what \p Then adds for the case that \p Condition is true, and what
  /// \p Else adds for the other.
  template <typename ThenFn> void when(Tensor Condition, ThenFn &&Then) {
    beginIf(Condition);
    Then();
    endIf();
  }
  template <typename ThenFn, typename ElseFn>
  void when(Tensor Condition, ThenFn &&Then, ElseFn &&Else) {
    beginIf(Condition);
    Then();
    beginElse();
    Else();
    endIf();
  }

  /// Compile the kernel, or find it in the caches in memory and on disk. Return
  /// false if the kernel has a mistake or the device cannot run it.
  bool compile();

  /// Compile the kernel, and return it as bytes for Context::loadKernel. The
  /// list is empty on errors.
  std::vector<char> save();

  /// Return the number of steps that a compiled kernel runs one after another,
  /// each on all cores, and the bytes of its temporary memory. Both are 0
  /// before compile().
  unsigned getNumSteps() const;
  size_t getTempSize() const;

  /// Run the kernel with one buffer for each argument. Return true on success.
  ///
  /// The first launch compiles the kernel if compile() did not. Launches of a
  /// context take effect in their order. A GPU may still run when this returns,
  /// while a CPU has finished.
  ///
  /// A buffer that the kernel stores into must not be passed for another
  /// argument.
  bool launch(ListRef<Buffer> Args);
  template <typename... Ts> bool operator()(Buffer First, Ts... Rest) {
    return launch({First, Buffer(Rest)...});
  }
};

} // namespace yo

#endif // YO_FUNCTION_H
