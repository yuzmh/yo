//===- Tiler.h - The loops of a step for a processor ------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YO_TRANSFORMS_TILER_H
#define YO_TRANSFORMS_TILER_H

#include "mlir/IR/PatternMatch.h"
#include "yo/Pipeline.h"
#include "yo/Transforms/Shapes.h"
#include "yo/Transforms/Tiling.h"

namespace yo {

/// On the operation of linalg with the result of the step.
constexpr llvm::StringLiteral IsRoot = "yo.root";

/// The loops of an operation, as numbers of dimensions.
struct LoopNest : LoopDims {
  llvm::SmallVector<int64_t> Sizes;

  explicit LoopNest(mlir::linalg::LinalgOp Op)
      : LoopDims(getDims(Op)), Sizes(getLoopSizes(Op)) {}

  /// Return tiles of single elements for all loops without a sum.
  llvm::SmallVector<int64_t> getSingles() const {
    llvm::SmallVector<int64_t> Tiles(Sizes.size(), 0);
    for (unsigned Dim : Parallel)
      Tiles[Dim] = Sizes[Dim] > 1;
    return Tiles;
  }

  /// Return all loops, with those of sums inside.
  llvm::SmallVector<int64_t> getOrder() const {
    llvm::SmallVector<int64_t> Order(Parallel.begin(), Parallel.end());
    llvm::append_range(Order, Reduced);
    return Order;
  }
};

/// How to cut the loops for registers. Dimensions are -1 if there are none.
struct MicroKernel {
  /// The dimension of vectors, and its elements at once.
  int Wide = -1;
  int64_t Width = 0;

  /// The dimensions that count panels of an operand that is copied already.
  llvm::SmallVector<int> Panels;

  /// The dimension that shares what it reads, its elements at once, and those
  /// for which the data stays in the cache.
  int Tall = -1;
  int64_t Height = 0;
  int64_t Many = 0;

  /// The most elements of Tall whose data fits into the second cache.
  int64_t Most = 0;

  /// The largest reduction, and the length of its pieces.
  int Deep = -1;
  int64_t Depth = 0;

  /// Whether the pieces of the reduction run one after another, each for all
  /// vectors.
  bool Pieces = false;
};

/// Return whether the length of the loop \p Dim of \p Op is not known.
inline bool isDynamic(mlir::linalg::LinalgOp Op, int Dim) {
  return mlir::ShapedType::isDynamic(Op.getStaticLoopRanges()[size_t(Dim)]);
}

/// Cuts the loops of a step, and chooses its units of work.
class Tiler {
public:
  Tiler(mlir::func::FuncOp Func, const TargetInfo &Target)
      : Func(Func), Target(Target), B(Func.getContext()) {}

  llvm::LogicalResult run();

private:
  mlir::func::FuncOp Func;
  const TargetInfo &Target;
  mlir::IRRewriter B;
  mlir::Value Lo, Hi;

  /// How many units run as one, if lengths are dynamic.
  mlir::Value Together;

  /// The operation with the result, and the one that takes the time.
  mlir::linalg::LinalgOp Root, Core;

  /// The distributed dimension of a processor, and its elements in a unit.
  int Spread = -1;
  int64_t Grain = 1;

  llvm::LogicalResult splitPanels();
  std::optional<MicroKernel> findKernel();
  llvm::SmallVector<int> findPanels(const MicroKernel &K);
  int findTall(int Wide);
  bool hasFarRows(const MicroKernel &K);
  void setDepth(MicroKernel &K);
  void setMany(MicroKernel &K);
  bool isTransposed(int &Row, int &Column);

  bool setOpenUnits(mlir::Value Length);
  void chooseSpread(llvm::ArrayRef<int64_t> Sizes);
  int64_t getOutputGap(int Dim);

  llvm::LogicalResult tile(mlir::linalg::LinalgOp Op,
                           llvm::ArrayRef<mlir::OpFoldResult> Sizes,
                           llvm::ArrayRef<int64_t> Order, bool Fuse);
  llvm::LogicalResult tileAll(llvm::StringRef Mark,
                              llvm::ArrayRef<int64_t> Sizes,
                              llvm::ArrayRef<int64_t> Order, bool Fuse);
  llvm::LogicalResult peelAll();
  void cutSpread();

  bool isPacked(mlir::linalg::LinalgOp Op, mlir::OpOperand *X,
                const MicroKernel &K);
  void pack(const MicroKernel &K);
  llvm::LogicalResult runKernel(MicroKernel K);
  bool isOpen(const MicroKernel &K);
  mlir::Value packOpen(mlir::OpOperand *X, const MicroKernel &K);
  void cutOpen(const MicroKernel &K);
  llvm::LogicalResult runOpenKernel(const MicroKernel &K);
  llvm::LogicalResult runSquares(int Row, int Column);
  int64_t findBits();
  llvm::LogicalResult runBits(int64_t Width);
  llvm::LogicalResult runElements();
  int findSharedRow();
  int64_t getRowsInCache(unsigned Row);
  llvm::LogicalResult runSums(unsigned Row);
  llvm::LogicalResult runRows(unsigned Rows);
};

} // namespace yo

#endif // YO_TRANSFORMS_TILER_H
