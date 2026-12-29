/* pass.h - The stages of the compiler.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A kernel passes through these stages, each of which is a file:

     types.cc     refuses types that the device cannot compute with
     lower.cc     axes become loops of linalg.generic on tensors
     fuse.cc      joins computations
     count.cc     counts bits in words
     pack.cc      copies what products read often
     split.cc     cuts long sums into pieces
     cut.cc       cuts the kernel into steps, each a function of its own
     memory.cc    gives tensors memory
     items.cc     cuts the loops of a step for the work items of a GPU
     tile.cc      cuts them for a processor, with products.cc, open.cc and
                  sums.cc
     plan.cc      writes the commands, and places memory in the arena
     vectors.cc   turns the innermost loops into vectors
     flat.cc      turns what is left of linalg into loops
     math.cc      computes functions like exp in place
     bits.cc      packs elements that are smaller than a byte
     pairs.cc     adds products of small integers in pairs

   Then emit/emit.cc translates the steps to LLVM and to object files, and
   emit/wrap.cc adds the functions that the device calls.  comp.cc has the order
   of all stages.  shapes.cc finds the lengths that a launch knows.

   After tile.cc or items.cc, a step has two more arguments: the first unit of
   work to do, and the one after the last.  */

#ifndef YO_PASS_H
#define YO_PASS_H

#include "core.h"
#include "llvm/IR/Function.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/PatternMatch.h"
#include <memory>

namespace yo
{

/* A function that is a step, or a phase of one that several share.  ARGS has
   the argument of the step for each of its own.  */
struct phase
{
    llvm::StringRef name;
    llvm::SmallVector<uint32_t, 8> args;

    bool operator== (const phase &) const = default;
};

typedef struct phase phase_t;

/* The phases of a step, of which most have one.  */
typedef llvm::SmallVector<phase_t, 1> phases_t;

/* What a compiled kernel consists of, before it becomes an image.  */
struct draft
{
    llvm::SmallVector<yo_slot_t, 0> slots;
    llvm::SmallVector<yo_cmd_t, 0> cmds;
    llvm::SmallVector<int64_t, 0> words;
    llvm::SmallVector<yo_range_t, 0> ranges;
    llvm::SmallVector<yo_derived_t, 0> derived;
    llvm::SmallVector<char, 0> data;

    /* The steps, and their object files.  If ISTEXT is set, these are assembly
       instead.  */
    llvm::SmallVector<phases_t, 0> steps;
    std::vector<llvm::SmallVector<char, 0>> objects;
    bool istext = false;

    uint64_t tmp = 0;
    uint32_t nflags = 0;
    bool isopen = false;
};

typedef struct draft draft_t;

/* Return whether TARGET is a GPU of NVIDIA.  */
inline bool
is_nvidia (const yo_target_t &target)
{
    return target.isgpu && llvm::StringRef (target.triple).starts_with ("nv");
}

/* Names of attributes that one stage leaves for a later one.  */
namespace mark
{

/* On functions: the function is a step, and not a kernel.  */
constexpr llvm::StringLiteral step = "yo.step";

/* On functions: the number of units of work, and the nanoseconds of the
   whole step.  */
constexpr llvm::StringLiteral units = "yo.units";
constexpr llvm::StringLiteral work = "yo.work";

/* On functions: the offsets and then the sizes of the part of the output
   that the step writes, without reading what was there.  */
constexpr llvm::StringLiteral box = "yo.box";

/* On functions: the number of outer loops that all operations of the step
   share.  */
constexpr llvm::StringLiteral rows = "yo.rows";

/* On functions with dynamic lengths: the length that each of the last
   arguments of a kernel is.  */
constexpr llvm::StringLiteral sizes = "yo.sizes";

/* On kernels: the lengths that follow from others, with four numbers for
   each as in yo_derived_t.  They have the next numbers of dynamic lengths.  */
constexpr llvm::StringLiteral derived = "yo.derived";

/* On arguments: the lengths of the tensor.  A negative number ~I stands
   for argument I of the function.  */
constexpr llvm::StringLiteral shape = "yo.shape";

/* On steps with dynamic lengths: what comes on top of the work, as terms of a
   factor, the number of its lengths, and these.  */
constexpr llvm::StringLiteral work_terms = "yo.workterms";

/* On steps with dynamic lengths: what to multiply the units with, as pairs of
   the argument that is a length and of what a unit has of it.  Such a step
   has one more argument, before the units: for a processor, how many units
   make one, and for a GPU, how many there are.  */
constexpr llvm::StringLiteral unit_terms = "yo.unitterms";

/* On steps with dynamic lengths: the most units that are worth it, if
   larger ones save work.  */
constexpr llvm::StringLiteral most_units = "yo.mostunits";

/* On arguments of a step: the argument is the memory of the output, so
   that the step works in place.  */
constexpr llvm::StringLiteral same = "yo.same";

/* On steps of a GPU that update memory: how many updates each item does in
   a copy that its group shares, before this is added to the memory.  */
constexpr llvm::StringLiteral batch = "yo.batch";

/* On steps of a GPU: how many units follow each other for each index of the
   first dimension, which is a row, and which arguments a unit only uses in its
   own row.  */
constexpr llvm::StringLiteral row_units = "yo.rowunits";
constexpr llvm::StringLiteral own_rows = "yo.ownrows";

/* On operations of linalg: they were cut to the size of registers.  */
constexpr llvm::StringLiteral small = "yo.small";

}

/* Return the numbers that a stage left at OP under NAME, or none.  */
inline llvm::ArrayRef<int64_t>
get_list (mlir::Operation *op, llvm::StringRef name)
{
    auto list = op->getAttrOfType<mlir::DenseI64ArrayAttr> (name);

    return list ? list.asArrayRef () : llvm::ArrayRef<int64_t> ();
}

/* Leave the numbers LIST at OP.  */
inline void
set_list (mlir::Operation *op, llvm::StringRef name,
          llvm::ArrayRef<int64_t> list)
{
    op->setAttr (name, mlir::DenseI64ArrayAttr::get (op->getContext (), list));
}

/* Return the number that a stage left at OP under NAME, or OTHER.  */
inline int64_t
get_number (mlir::Operation *op, llvm::StringRef name, int64_t other = 0)
{
    auto number = op->getAttrOfType<mlir::IntegerAttr> (name);

    return number ? number.getInt () : other;
}

/* Leave the number N at OP.  */
inline void
set_number (mlir::Operation *op, llvm::StringRef name, int64_t n)
{
    op->setAttr (name, mlir::Builder (op->getContext ()).getI64IntegerAttr (n));
}

/* The number of the memory that the items of a group share, on a GPU.  */
constexpr int group_space = 3;

/* The most bytes of a temporary copy, which is on the stack of a thread.  */
constexpr int64_t max_stack_bytes = 256 << 10;

/* Return all dialects and interfaces that the compiler uses.  */
const mlir::DialectRegistry &get_dialects ();

/* The stages, in their order.  Each changes a kernel, or a function of it, for
   the device TARGET, and fails after an error that it emits.  */

/* Refuse types that the device cannot compute with.  */
llvm::LogicalResult check_types (mlir::ModuleOp mod, const yo_target_t &target);

/* Turn the operations on axes into loops on tensors.  */
llvm::LogicalResult lower_to_linalg (mlir::ModuleOp mod,
                                     const yo_target_t &target);

/* Join loops, so that fewer results go through memory.  */
llvm::LogicalResult fuse_loops (mlir::func::FuncOp func,
                                const yo_target_t &target);

/* Count the bits of whole words in sums of single bits.  */
llvm::LogicalResult count_bits (mlir::func::FuncOp func,
                                const yo_target_t &target);

/* Copy what a product reads often, so that it lies in the order of the reads.
 */
llvm::LogicalResult pack_operands (mlir::func::FuncOp func,
                                   const yo_target_t &target);

/* Turn sums over all pairs of rows into products, and sums of these.  */
llvm::LogicalResult separate_sums (mlir::func::FuncOp func,
                                   const yo_target_t &target);

/* Cut long sums into pieces, which can run at the same time.  */
llvm::LogicalResult split_sums (mlir::func::FuncOp func,
                                const yo_target_t &target);

/* Add up counts of bits as wide as the processor makes them.  */
llvm::LogicalResult widen_sums (mlir::func::FuncOp func,
                                const yo_target_t &target);

/* Make each group of loops a step, a function of its own.  */
llvm::LogicalResult cut_steps (mlir::ModuleOp mod, const yo_target_t &target);

/* Give the tensors between the steps memory.  */
llvm::LogicalResult bufferize_kernels (mlir::ModuleOp mod,
                                       const yo_target_t &target);

/* Cut the loops of a step for the caches, registers and threads of a processor.
 */
llvm::LogicalResult tile_loops (mlir::func::FuncOp func,
                                const yo_target_t &target);

/* Share the loops of a step among the work items of a GPU.  */
llvm::LogicalResult distribute_items (mlir::func::FuncOp func,
                                      const yo_target_t &target);

/* Turn the innermost loops into operations on vectors.  */
llvm::LogicalResult vectorize_loops (mlir::func::FuncOp func,
                                     const yo_target_t &target);

/* Give the tensors in a step memory.  */
llvm::LogicalResult bufferize_steps (mlir::func::FuncOp func,
                                     const yo_target_t &target);

/* Turn the operations of linalg that are left into loops.  */
llvm::LogicalResult flatten_loops (mlir::func::FuncOp func,
                                   const yo_target_t &target);

/* Compute functions like exp in place.  */
llvm::LogicalResult lower_math (mlir::func::FuncOp func,
                                const yo_target_t &target);

/* Load and store elements below a byte as parts of bytes.  */
llvm::LogicalResult pack_bits (mlir::func::FuncOp func,
                               const yo_target_t &target);

/* Cut vectors with several dimensions into rows.  */
llvm::LogicalResult split_vectors (mlir::func::FuncOp func,
                                   const yo_target_t &target);

/* Add products of small integers in pairs, with one instruction of x86.  */
llvm::LogicalResult pair_products (mlir::func::FuncOp func,
                                   const yo_target_t &target);

/* Return whether TARGET can compute with T, or at least convert it if it
   is a small float.  */
bool is_supported (const yo_target_t &target, mlir::Type t);

/* Write the commands of the kernel FUNC to D, and mark the steps that work
   in place.  This can fail.  */
llvm::LogicalResult write_commands (mlir::func::FuncOp func,
                                    const yo_target_t &target, draft_t &d);

/* Compile the steps in MOD, which work on memory, to object files in D.
   This can fail.  */
llvm::LogicalResult emit_objects (mlir::ModuleOp mod, const yo_target_t &target,
                                  draft_t &d);

/* Add the function NAME, which runs the step BODY on a processor.  */
void wrap_for_cpu (llvm::Function &body, const std::string &name);

/* The same for a GPU.  The step has UNITS units of work.  If this is 0, the
   argument before them tells it.  */
void wrap_for_gpu (llvm::Function &body, const yo_target_t &target,
                   const std::string &name, int64_t units);

/* A phase as LLVM sees it, with the units that it has for each row.  */
struct row_phase
{
    llvm::Function *body;
    llvm::ArrayRef<uint32_t> args;
    int64_t units;
};

typedef struct row_phase row_phase_t;

/* Add the kernel NAME for a GPU, where each group runs all PHASES for one row,
   one after another.  */
void join_for_gpu (llvm::ArrayRef<row_phase_t> phases,
                   const yo_target_t &target, const std::string &name);

/* Whether results of dynamic length are too large for the caches is only
   known at the launch.  So add a copy of BODY, which comes from FUNC, that
   writes past them, and let its caller choose.  The rows have to begin
   with a cache line, which the copy counts on.  */
void add_far_copy (llvm::Function &body, mlir::Operation *func,
                   const yo_target_t &target);

/* Let the steps of MOD whose results are too large for the caches write
   past them.  */
void write_past_caches (llvm::Module &mod);

/* Print OP to stderr if YO_DUMP contains the word STAGE or is "all".  */
void dump (mlir::Operation *op, llvm::StringRef stage);

/* Return whether dump prints something for STAGE.  */
bool should_dump (llvm::StringRef stage);

}

#endif /* YO_PASS_H */
