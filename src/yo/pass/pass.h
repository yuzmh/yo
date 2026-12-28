//===- Pipeline.h - The stages of the compiler ------------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// A kernel passes through these stages, each of which is a file:
//
//   CheckTypes.cpp       refuses types that the device cannot compute with
//   LowerToLinalg.cpp    axes become loops of linalg.generic on tensors
//   Fuse.cpp             joins computations
//   CountBits.cpp        counts bits in words
//   PackOperands.cpp     copies what products read often
//   SplitSums.cpp        cuts long sums into pieces
//   Shapes.cpp           finds the lengths of tensors that a launch knows
//   CutSteps.cpp         cuts the kernel into steps, each a function of its own
//   Bufferize.cpp        gives tensors memory
//   TileLoops.cpp        cuts the loops of a step for a processor, with
//                        TileProducts.cpp, TileOpenProducts.cpp and
//                        TileSums.cpp
//   DistributeItems.cpp  cuts them for the work items of a GPU
//   Vectorize.cpp        turns the innermost loops into vectors
//   WriteCommands.cpp    writes the commands, and places memory in the arena
//   Flatten.cpp          turns what is left of linalg into loops
//   Prefetch.cpp         loads the next rows early
//   LowerMath.cpp        computes functions like exp in place
//   PackBits.cpp         packs elements that are smaller than a byte
//   PairProducts.cpp     adds products of small integers in pairs
//   EmitObject.cpp       translates the steps to LLVM and to object files
//   WrapSteps.cpp        adds the functions that the device calls
//   Pipeline.cpp         runs all of them, with the caches around
//
// After TileLoops.cpp or DistributeItems.cpp, a step has two more arguments,
// the first unit of work to do and the one after the last.
//
//===----------------------------------------------------------------------===//

#ifndef YO_PIPELINE_H
#define YO_PIPELINE_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/PatternMatch.h"
#include "core.h"
#include "llvm/IR/Function.h"
#include <memory>

namespace yo {

/// What a compiled kernel consists of, before it becomes an image.
struct draft {
  llvm::SmallVector<yo_slot_t, 0> slots;
  llvm::SmallVector<yo_cmd_t, 0> cmds;
  llvm::SmallVector<int64_t, 0> words;
  llvm::SmallVector<yo_range_t, 0> ranges;
  llvm::SmallVector<yo_derived_t, 0> derived;
  llvm::SmallVector<char, 0> data;

  /// The names of the steps, and their object files.
  llvm::SmallVector<llvm::StringRef, 0> steps;
  std::vector<llvm::SmallVector<char, 0>> objects;

  uint64_t tmp = 0;
  uint32_t nflags = 0;
  bool isopen = false;
};

// Names of attributes that one stage leaves for a later one.
namespace mark {

/// On functions: the function is a step, and not a kernel.
constexpr llvm::StringLiteral step = "yo.step";

/// On functions: the number of units of work, and the nanoseconds of the whole
/// step.
constexpr llvm::StringLiteral units = "yo.units";
constexpr llvm::StringLiteral work = "yo.work";

/// On functions: the offsets and then the sizes of the part of the output that
/// the step writes, without reading what was there.
constexpr llvm::StringLiteral box = "yo.box";

/// On functions: the number of outer loops that all operations of the step
/// share.
constexpr llvm::StringLiteral rows = "yo.rows";

/// On functions with dynamic lengths: the length that each of the last
/// arguments of a kernel is.
constexpr llvm::StringLiteral sizes = "yo.sizes";

/// On kernels: the lengths that follow from others, with four numbers for each
/// as in DerivedSize. They have the next numbers of dynamic lengths.
constexpr llvm::StringLiteral derived = "yo.derived";

/// On arguments: the lengths of the tensor. A negative number ~I stands for
/// argument I of the function.
constexpr llvm::StringLiteral shape = "yo.shape";

/// On steps with dynamic lengths: what comes on top of Work, as terms of a
/// factor, the number of its lengths, and these.
constexpr llvm::StringLiteral work_terms = "yo.workterms";

/// On steps with dynamic lengths: what to multiply Units with, as pairs of the
/// argument that is a length and of what a unit has of it. Such a step has one
/// more argument, before the units: for a processor, how many units make one,
/// and for a GPU, how many there are.
constexpr llvm::StringLiteral unit_terms = "yo.unitterms";

/// On steps with dynamic lengths: the most units that are worth it, if larger
/// ones save work.
constexpr llvm::StringLiteral most_units = "yo.mostunits";

/// On arguments of a step: the argument is the memory of the output, so that
/// the step works in place.
constexpr llvm::StringLiteral same = "yo.same";

/// On steps of a GPU that update memory: how many updates each item does in a
/// copy that its group shares, before this is added to the memory.
constexpr llvm::StringLiteral batch = "yo.batch";

/// On operations of linalg: they were cut to the size of registers.
constexpr llvm::StringLiteral small = "yo.small";

} // namespace mark

/// The number of the memory that the items of a group share, on a GPU.
constexpr int group_space = 3;

/// The most bytes of a temporary copy, which is on the stack of a thread.
constexpr int64_t max_stack_bytes = 256 << 10;

/// Return all dialects and interfaces that the compiler uses.
const mlir::DialectRegistry &get_dialects();

/// The stages, in their order. Each changes a kernel for the device \p Target,
/// or a function of it. They fail after an error that they emit.
llvm::LogicalResult check_types(mlir::ModuleOp mod, const yo_target_t &target);
llvm::LogicalResult lower_to_linalg(mlir::ModuleOp mod, const yo_target_t &target);
llvm::LogicalResult fuse_loops(mlir::func::FuncOp func,
                              const yo_target_t &target);
llvm::LogicalResult count_bits(mlir::func::FuncOp func,
                              const yo_target_t &target);
llvm::LogicalResult pack_operands(mlir::func::FuncOp func,
                                 const yo_target_t &target);
llvm::LogicalResult split_sums(mlir::func::FuncOp func,
                              const yo_target_t &target);
llvm::LogicalResult widen_sums(mlir::func::FuncOp func,
                              const yo_target_t &target);
llvm::LogicalResult cut_steps(mlir::ModuleOp mod, const yo_target_t &target);
llvm::LogicalResult bufferize_kernels(mlir::ModuleOp mod,
                                     const yo_target_t &target);
llvm::LogicalResult tile_loops(mlir::func::FuncOp func,
                              const yo_target_t &target);
llvm::LogicalResult distribute_items(mlir::func::FuncOp func,
                                    const yo_target_t &target);
llvm::LogicalResult vectorize_loops(mlir::func::FuncOp func,
                                   const yo_target_t &target);
llvm::LogicalResult bufferize_steps(mlir::func::FuncOp func,
                                   const yo_target_t &target);
llvm::LogicalResult flatten_loops(mlir::func::FuncOp func,
                                 const yo_target_t &target);
llvm::LogicalResult lower_math(mlir::func::FuncOp func,
                              const yo_target_t &target);
llvm::LogicalResult prefetch_rows(mlir::func::FuncOp func,
                                 const yo_target_t &target);
llvm::LogicalResult pack_bits(mlir::func::FuncOp func, const yo_target_t &target);
llvm::LogicalResult pair_products(mlir::func::FuncOp func,
                                 const yo_target_t &target);
llvm::LogicalResult split_vectors(mlir::func::FuncOp func,
                                 const yo_target_t &target);

/// Return whether \p Target can compute with \p T, or at least convert it if it
/// is a small float.
bool is_supported(const yo_target_t &target, mlir::Type t);

/// Write the commands of the kernel \p Func to \p d, and mark the steps that
/// work in place. This can fail.
llvm::LogicalResult write_commands(mlir::func::FuncOp func,
                                  const yo_target_t &target, draft &d);

/// Compile the steps in \p Mod, which work on memory, to object files in \p d.
/// This can fail.
llvm::LogicalResult emit_objects(mlir::ModuleOp mod, const yo_target_t &target,
                                draft &d);

/// Add the function \p Name, which runs the step \p Body. On a GPU, the step
/// has Units units of work. If this is 0, the argument before them tells it.
void wrap_for_cpu(llvm::Function &body, const std::string &name);
void wrap_for_gpu(llvm::Function &body, const std::string &name, int64_t units);

/// Whether results of dynamic length are too large for the caches is only known
/// at the launch. So add a copy of \p Body, which comes from \p Func, that
/// writes past them, and let its caller choose. The rows have to begin with a
/// cache line, which the copy counts on.
void add_far_copy(llvm::Function &body, mlir::Operation *func,
                const yo_target_t &target);

/// Let the steps of \p Mod whose results are too large for the caches write
/// past them.
void write_past_caches(llvm::Module &mod, const yo_target_t &target);

/// Print \p Op to stderr if YO_DUMP contains the word \p Stage or is "all".
void dump(mlir::Operation *op, llvm::StringRef stage);
bool should_dump(llvm::StringRef stage);

} // namespace yo

#endif // YO_PIPELINE_H
