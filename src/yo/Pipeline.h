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
#include "yo/Runtime/CompiledKernel.h"
#include "yo/Runtime/Device.h"
#include "llvm/IR/Function.h"
#include <memory>

namespace yo {

namespace detail {
struct ContextImpl;
struct FunctionImpl;
} // namespace detail

// Names of attributes that one stage leaves for a later one.
namespace mark {

/// On functions: the function is a step, and not a kernel.
constexpr llvm::StringLiteral Step = "yo.step";

/// On functions: the number of units of work, and the nanoseconds of the whole
/// step.
constexpr llvm::StringLiteral Units = "yo.units";
constexpr llvm::StringLiteral Work = "yo.work";

/// On functions: the offsets and then the sizes of the part of the output that
/// the step writes, without reading what was there.
constexpr llvm::StringLiteral Box = "yo.box";

/// On functions: the number of outer loops that all operations of the step
/// share.
constexpr llvm::StringLiteral Rows = "yo.rows";

/// On functions with dynamic lengths: the length that each of the last
/// arguments of a kernel is.
constexpr llvm::StringLiteral Sizes = "yo.sizes";

/// On kernels: the lengths that follow from others, with four numbers for each
/// as in DerivedSize. They have the next numbers of dynamic lengths.
constexpr llvm::StringLiteral Derived = "yo.derived";

/// On arguments: the lengths of the tensor. A negative number ~I stands for
/// argument I of the function.
constexpr llvm::StringLiteral Shape = "yo.shape";

/// On steps with dynamic lengths: what comes on top of Work, as terms of a
/// factor, the number of its lengths, and these.
constexpr llvm::StringLiteral WorkTerms = "yo.workterms";

/// On steps with dynamic lengths: what to multiply Units with, as pairs of the
/// argument that is a length and of what a unit has of it. Such a step has one
/// more argument, before the units: for a processor, how many units make one,
/// and for a GPU, how many there are.
constexpr llvm::StringLiteral UnitTerms = "yo.unitterms";

/// On steps with dynamic lengths: the most units that are worth it, if larger
/// ones save work.
constexpr llvm::StringLiteral MostUnits = "yo.mostunits";

/// On arguments of a step: the argument is the memory of the output, so that
/// the step works in place.
constexpr llvm::StringLiteral Same = "yo.same";

/// On steps of a GPU that update memory: how many updates each item does in a
/// copy that its group shares, before this is added to the memory.
constexpr llvm::StringLiteral Batch = "yo.batch";

/// On operations of linalg: they were cut to the size of registers.
constexpr llvm::StringLiteral Small = "yo.small";

} // namespace mark

/// The number of the memory that the items of a group share, on a GPU.
constexpr int GroupSpace = 3;

/// The most bytes of a temporary copy, which is on the stack of a thread.
constexpr int64_t MaxStackBytes = 256 << 10;

/// Return all dialects and interfaces that the compiler uses.
const mlir::DialectRegistry &getDialects();

/// The stages, in their order. Each changes a kernel for the device \p Target,
/// or a function of it. They fail after an error that they emit.
llvm::LogicalResult checkTypes(mlir::ModuleOp Mod, const TargetInfo &Target);
llvm::LogicalResult lowerToLinalg(mlir::ModuleOp Mod, const TargetInfo &Target);
llvm::LogicalResult fuseLoops(mlir::func::FuncOp Func,
                              const TargetInfo &Target);
llvm::LogicalResult countBits(mlir::func::FuncOp Func,
                              const TargetInfo &Target);
llvm::LogicalResult packOperands(mlir::func::FuncOp Func,
                                 const TargetInfo &Target);
llvm::LogicalResult splitSums(mlir::func::FuncOp Func,
                              const TargetInfo &Target);
llvm::LogicalResult widenSums(mlir::func::FuncOp Func,
                              const TargetInfo &Target);
llvm::LogicalResult cutSteps(mlir::ModuleOp Mod, const TargetInfo &Target);
llvm::LogicalResult bufferizeKernels(mlir::ModuleOp Mod,
                                     const TargetInfo &Target);
llvm::LogicalResult tileLoops(mlir::func::FuncOp Func,
                              const TargetInfo &Target);
llvm::LogicalResult distributeItems(mlir::func::FuncOp Func,
                                    const TargetInfo &Target);
llvm::LogicalResult vectorizeLoops(mlir::func::FuncOp Func,
                                   const TargetInfo &Target);
llvm::LogicalResult bufferizeSteps(mlir::func::FuncOp Func,
                                   const TargetInfo &Target);
llvm::LogicalResult flattenLoops(mlir::func::FuncOp Func,
                                 const TargetInfo &Target);
llvm::LogicalResult lowerMath(mlir::func::FuncOp Func,
                              const TargetInfo &Target);
llvm::LogicalResult prefetchRows(mlir::func::FuncOp Func,
                                 const TargetInfo &Target);
llvm::LogicalResult packBits(mlir::func::FuncOp Func, const TargetInfo &Target);
llvm::LogicalResult pairProducts(mlir::func::FuncOp Func,
                                 const TargetInfo &Target);
llvm::LogicalResult splitVectors(mlir::func::FuncOp Func,
                                 const TargetInfo &Target);

/// Return whether \p Target can compute with \p T, or at least convert it if it
/// is a small float.
bool isSupported(const TargetInfo &Target, mlir::Type T);

/// Return what code for \p Target needs to run on another device.
std::string getTargetName(const TargetInfo &Target);

/// Bring the code and the constants of \p P to the device of \p Ctx. This can
/// fail.
llvm::LogicalResult install(detail::ContextImpl &Ctx, CompiledKernel &P);

/// Write the commands of the kernel \p Func to \p P, and mark the steps that
/// work in place. This can fail.
llvm::LogicalResult writeCommands(mlir::func::FuncOp Func,
                                  const TargetInfo &Target, CompiledKernel &P);

/// Compile the steps in \p Mod, which work on memory, to object files in \p P.
/// This can fail.
llvm::LogicalResult emitObjects(mlir::ModuleOp Mod, const TargetInfo &Target,
                                CompiledKernel &P);

/// Add the function \p Name, which runs the step \p Body. On a GPU, the step
/// has Units units of work. If this is 0, the argument before them tells it.
void wrapForCPU(llvm::Function &Body, const std::string &Name);
void wrapForGPU(llvm::Function &Body, const std::string &Name, int64_t Units);

/// Whether results of dynamic length are too large for the caches is only known
/// at the launch. So add a copy of \p Body, which comes from \p Func, that
/// writes past them, and let its caller choose. The rows have to begin with a
/// cache line, which the copy counts on.
void addFarCopy(llvm::Function &Body, mlir::Operation *Func,
                const TargetInfo &Target);

/// Let the steps of \p Mod whose results are too large for the caches write
/// past them.
void writePastCaches(llvm::Module &Mod, const TargetInfo &Target);

/// Return the compiled kernel \p D, or null on errors.
CompiledKernel *compileKernel(detail::FunctionImpl &K);

/// Print \p Op to stderr if YO_DUMP contains the word \p Stage or is "all".
void dump(mlir::Operation *Op, llvm::StringRef Stage);
bool shouldDump(llvm::StringRef Stage);

} // namespace yo

#endif // YO_PIPELINE_H
