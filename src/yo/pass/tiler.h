/* tiler.h - The loops of a step for a processor.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#ifndef YO_PASS_TILER_H
#define YO_PASS_TILER_H

#include "mlir/IR/PatternMatch.h"
#include "pass/pass.h"
#include "pass/shapes.h"
#include "pass/tiling.h"

namespace yo
{

/* On the operation of linalg with the result of the step.  */
constexpr llvm::StringLiteral is_root = "yo.root";

/* A loop, as the number of its dimension, that runs in tiles of so many
   iterations.  Lists of them begin with the outermost loop.  */
struct cut
{
    int dim;
    int64_t size;
};

typedef struct cut cut_t;
typedef llvm::SmallVector<cut_t> cuts_t;

/* A step whose loops are cut.  */
struct tiler
{
    mlir::func::FuncOp func;
    const yo_target_t &target;
    mlir::IRRewriter b;

    /* The first unit of work of a call, and the one after its last.  */
    mlir::Value lo = {}, hi = {};

    /* How many units run as one, if lengths are dynamic.  */
    mlir::Value together = {};

    /* The operation with the result, and the one that takes the time.  */
    mlir::linalg::LinalgOp root = {}, core = {};

    /* The loop whose tiles become units until it is cut, the elements in a
       unit, and the size of the tiles if it is only known at the launch.  */
    int spread = -1;
    int64_t grain = 1;
    mlir::Value stride = {};
};

typedef struct tiler tiler_t;

/* How to cut the loops of a product for registers.  Dimensions are -1 if
   there are none.  */
struct kernel
{
    /* The dimension of vectors, and its elements at once.  */
    int wide = -1;
    int64_t width = 0;

    /* The dimensions that count panels of an operand that is copied already. */
    llvm::SmallVector<int> panels;

    /* The dimension that shares what it reads, its elements at once, those
       of a unit, and the most whose data fits into the second cache.  */
    int tall = -1;
    int64_t height = 0;
    int64_t many = 0;
    int64_t most = 0;

    /* The largest reduction, and the length of its pieces.  If there are
       some, they run one after another, each for all vectors.  */
    int deep = -1;
    int64_t depth = 0;
    bool pieces = false;
};

typedef struct kernel kernel_t;

/* Return whether the length of the loop DIM of OP is not known.  */
inline bool
is_dynamic (mlir::linalg::LinalgOp op, int dim)
{
    return mlir::ShapedType::isDynamic (op.getStaticLoopRanges ()[dim]);
}

/* Return the elements of the result of OP in a vector of TARGET.  */
inline int64_t
get_lanes (const yo_target_t &target, mlir::linalg::LinalgOp op)
{
    return target.vectorbits / get_bit_width (op.getDpsInits ()[0]);
}

/* Return all parallel loops of OP but those in SKIP, in tiles of one.  */
cuts_t cut_singles (mlir::linalg::LinalgOp op, llvm::ArrayRef<int> skip = {});

/* Choose the distributed loop among CUTS of the root, and the units.  */
void choose_spread (tiler_t &t, llvm::ArrayRef<cut_t> cuts);

/* Cut the operations with the attribute MARK as CUTS tell.  What the root
   reads from moves into its loops.  With PEEL, tiles get a known size.  */
llvm::LogicalResult cut_loops (tiler_t &t, llvm::StringRef mark,
                               llvm::ArrayRef<cut_t> cuts, bool peel = true);

/* Limit distributed loops to the units of a call, and simplify all.  */
llvm::LogicalResult finish_loops (tiler_t &t, bool peel = true);

/* Give the results of panels two dimensions.  */
void split_panels (tiler_t &t);

/* Choose the loops of a product, and return whether T is one.  */
bool find_kernel (tiler_t &t, kernel_t &k);

/* Cut the loops of a product as K says.  */
llvm::LogicalResult run_kernel (tiler_t &t, const kernel_t &k);

/* Return whether a product has dynamic lengths, or incomplete blocks that would
   cost much.  */
bool is_open (tiler_t &t, const kernel_t &k);

/* Cut the loops of such a product.  */
llvm::LogicalResult run_open_kernel (tiler_t &t, const kernel_t &k);

/* Run the sums of all blocks step by step, and mark what is small.  */
llvm::LogicalResult cut_blocks (tiler_t &t);

/* Return the dimension of the results if each is a sum along contiguous
   operands, and some of these are the same for all results.  Return -1 for
   others.  */
int find_shared_row (tiler_t &t);

/* Compute a few of the results along ROW at once.  */
llvm::LogicalResult run_sums (tiler_t &t, int row);

}

#endif /* YO_PASS_TILER_H */
