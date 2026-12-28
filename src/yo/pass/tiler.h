/* tiler.h - The loops of a step for a processor.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#ifndef YO_TRANSFORMS_TILER_H
#define YO_TRANSFORMS_TILER_H

#include "mlir/IR/PatternMatch.h"
#include "pass/pass.h"
#include "pass/shapes.h"
#include "pass/tiling.h"

namespace yo
{

/* On the operation of linalg with the result of the step.  */
constexpr llvm::StringLiteral is_root = "yo.root";

/* The loops of an operation, as numbers of dimensions.  */
struct loop_nest : loop_dims
{
    llvm::SmallVector<int64_t> sizes;

    explicit loop_nest (mlir::linalg::LinalgOp op)
        : loop_dims (get_dims (op)), sizes (get_loop_sizes (op))
    {
    }

    /* Return tiles of single elements for all loops without a sum.  */
    llvm::SmallVector<int64_t>
    get_singles () const
    {
        llvm::SmallVector<int64_t> tiles (sizes.size (), 0);

        for (unsigned dim : parallel)
            tiles[dim] = sizes[dim] > 1;

        return tiles;
    }

    /* Return all loops, with those of sums inside.  */
    llvm::SmallVector<int64_t>
    get_order () const
    {
        llvm::SmallVector<int64_t> order (parallel.begin (), parallel.end ());
        llvm::append_range (order, reduced);

        return order;
    }
};

/* How to cut the loops for registers.  Dimensions are -1 if there are
   none.  */
struct micro_kernel
{
    /* The dimension of vectors, and its elements at once.  */
    int wide = -1;
    int64_t width = 0;

    /* The dimensions that count panels of an operand that is copied already. */
    llvm::SmallVector<int> panels;

    /* The dimension that shares what it reads, its elements at once, and
       those for which the data stays in the cache.  */
    int tall = -1;
    int64_t height = 0;
    int64_t many = 0;

    /* The most elements of Tall whose data fits into the second cache.  */
    int64_t most = 0;

    /* The largest reduction, and the length of its pieces.  */
    int deep = -1;
    int64_t depth = 0;

    /* Whether the pieces of the reduction run one after another, each for
       all vectors.  */
    bool pieces = false;
};

/* Return whether the length of the loop DIM of OP is not known.  */
inline bool
is_dynamic (mlir::linalg::LinalgOp op, int dim)
{
    return mlir::ShapedType::isDynamic (
        op.getStaticLoopRanges ()[size_t (dim)]);
}

/* Cuts the loops of a step, and chooses its units of work.  */
class tiler
{
  public:
    tiler (mlir::func::FuncOp func, const yo_target_t &target)
        : func (func), target (target), b (func.getContext ())
    {
    }

    llvm::LogicalResult run ();

  private:
    mlir::func::FuncOp func;
    const yo_target_t &target;
    mlir::IRRewriter b;
    mlir::Value lo, hi;

    /* How many units run as one, if lengths are dynamic.  */
    mlir::Value together;

    /* The operation with the result, and the one that takes the time.  */
    mlir::linalg::LinalgOp root, core;

    /* The distributed dimension of a processor, and its elements in a unit.  */
    int spread = -1;
    int64_t grain = 1;

    llvm::LogicalResult split_panels ();
    std::optional<micro_kernel> find_kernel ();
    llvm::SmallVector<int> find_panels (const micro_kernel &k);
    int find_tall (int wide);
    bool has_far_rows (const micro_kernel &k);
    void set_depth (micro_kernel &k);
    void set_many (micro_kernel &k);
    bool is_transposed (int &row, int &column);

    bool set_open_units (mlir::Value length);
    void choose_spread (llvm::ArrayRef<int64_t> sizes);
    int64_t get_output_gap (int dim);

    llvm::LogicalResult tile (mlir::linalg::LinalgOp op,
                              llvm::ArrayRef<mlir::OpFoldResult> sizes,
                              llvm::ArrayRef<int64_t> order, bool fuse);

    llvm::LogicalResult tile_all (llvm::StringRef mark,
                                  llvm::ArrayRef<int64_t> sizes,
                                  llvm::ArrayRef<int64_t> order, bool fuse);

    llvm::LogicalResult peel_all ();
    void cut_spread ();

    bool is_packed (mlir::linalg::LinalgOp op, mlir::OpOperand *x,
                    const micro_kernel &k);

    void pack (const micro_kernel &k);
    llvm::LogicalResult run_kernel (micro_kernel k);
    bool is_open (const micro_kernel &k);
    mlir::Value pack_open (mlir::OpOperand *x, const micro_kernel &k);
    void cut_open (const micro_kernel &k);
    llvm::LogicalResult run_open_kernel (const micro_kernel &k);
    llvm::LogicalResult run_squares (int row, int column);
    int64_t find_bits ();
    llvm::LogicalResult run_bits (int64_t width);
    llvm::LogicalResult run_elements ();
    int find_shared_row ();
    int64_t get_rows_in_cache (unsigned row);
    llvm::LogicalResult run_sums (unsigned row);
    llvm::LogicalResult run_rows (unsigned rows);
};

}

#endif /* YO_TRANSFORMS_TILER_H */
