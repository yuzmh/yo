/* The compiler: from the dialect of YoPi to commands and machine code.
   SPDX-License-Identifier: MIT

   A kernel passes through these stages, each of which is a file:

     able.cpp    refuses types that the device cannot compute with
     lower.cpp   axes become loops of linalg.generic on tensors
     fuse.cpp    joins computations, and splits long reductions
     step.cpp    cuts the kernel into steps, each a function of its own
     mem.cpp     gives tensors memory
     tile.cpp    cuts the loops of a step for a processor
     item.cpp    cuts them for the work items of a GPU
     vec.cpp     turns the innermost loops into vectors
     order.cpp   writes the commands, and places memory in the arena
     flat.cpp    turns what is left of linalg into loops
     fetch.cpp   loads the next rows early
     func.cpp    computes functions like exp in place
     bits.cpp    packs elements that are smaller than a byte
     emit.cpp    translates the steps to LLVM and to an object file
     wrap.cpp    adds the functions that the device calls
     build.cpp   runs all of them, with the caches around

   After tile.cpp or item.cpp, a step has two more arguments, the first unit of work to do
   and the one after the last.  */

#ifndef YO_GEN_H
#define YO_GEN_H

#include <memory>

#include "llvm/IR/Function.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

#include "dev.h"
#include "plan.h"

struct yo_def;

namespace yo {

/* Names of attributes that one stage leaves for a later one.  */
namespace mark {

/* On functions: the function is a step, and not a kernel.  */
constexpr llvm::StringLiteral step = "yo.step";

/* On functions: the number of units of work, and the nanoseconds of the whole
   step.  */
constexpr llvm::StringLiteral units = "yo.units";
constexpr llvm::StringLiteral work = "yo.work";

/* On steps of a GPU: units may write different elements of the same byte.  */
constexpr llvm::StringLiteral shared = "yo.shared";

/* On arguments of a step: the argument is the memory of the output, so that
   the step works in place.  */
constexpr llvm::StringLiteral same = "yo.same";

/* On operations of linalg: they were cut to the size of registers.  */
constexpr llvm::StringLiteral small = "yo.small";

} // namespace mark

/* The most bytes of a temporary copy, which is on the stack of a thread.  */
constexpr int64_t moststack = 256 << 10;

/* Return all dialects and interfaces that the compiler uses.  */
const mlir::DialectRegistry &dialects();

/* The stages.  Those with a target depend on the device.  */
std::unique_ptr<mlir::Pass> newable(const Target &target);
std::unique_ptr<mlir::Pass> newlower();
std::unique_ptr<mlir::Pass> newfuse(const Target &target);
std::unique_ptr<mlir::Pass> newcut(const Target &target);
std::unique_ptr<mlir::Pass> newplace();
std::unique_ptr<mlir::Pass> newtile(const Target &target);
std::unique_ptr<mlir::Pass> newitem();
std::unique_ptr<mlir::Pass> newvector();
std::unique_ptr<mlir::Pass> newsettle();
std::unique_ptr<mlir::Pass> newflat(const Target &target);
std::unique_ptr<mlir::Pass> newfetch();
std::unique_ptr<mlir::Pass> newfunc(const Target &target);
std::unique_ptr<mlir::Pass> newbits();
std::unique_ptr<mlir::Pass> newlanes();

/* Write the commands of the kernel FUNC to P, and mark the steps that work in
   place.  Return 0 or -1.  */
int writeplan(mlir::func::FuncOp func, Program &p);

/* Compile the steps in MODULE, which work on memory, to an object file in P.
   Return 0 or -1.  */
int emit(mlir::ModuleOp module, const Target &target, Program &p);

/* Add the function NAME, which runs the step BODY.  On a GPU, the step has UNITS
   units of work.  */
void wrapcpu(llvm::Function &body, const std::string &name);
void wrapgpu(llvm::Function &body, const std::string &name, int64_t units);

/* Return the compiled kernel D, or NULL on errors.  */
Program *build(yo_def *d);

/* Print OP to stderr if YOPI_DUMP contains the word STAGE or is "all".  */
void dump(mlir::Operation *op, llvm::StringRef stage);
bool wantsdump(llvm::StringRef stage);

} // namespace yo

#endif /* YO_GEN_H */
