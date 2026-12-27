/* Loops of a step that fit the registers and caches of a processor.
   SPDX-License-Identifier: MIT

   There are three shapes of loops:

     - A sum of products like a matrix product computes a block of results at
       once that fills the registers, and copies what it reads most often
       to memory without gaps.
     - A transposition goes through squares as large as a vector.
     - All others run element by element, and LLVM makes vectors of them.

   One of the parallel loops is distributed: the step only runs the units of
   work between its two last arguments.  */

#include "gen.h"

#include "ir.h"

#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"

using namespace mlir;

namespace yo {

namespace {

using linalg::LinalgOp;

/* Names of attributes that are only used in this file.  */
constexpr llvm::StringLiteral isroot = "yo.root";
constexpr llvm::StringLiteral iscore = "yo.core";
constexpr llvm::StringLiteral isspread = "yo.spread";

/* The loops of an operation, as numbers of dimensions.  */
struct Loops {
    SmallVector<int64_t> sizes;
    SmallVector<unsigned> parallel;
    SmallVector<unsigned> reduced;

    explicit Loops(LinalgOp op) : sizes(op.getStaticLoopRanges())
    {
        op.getParallelDims(parallel);
        op.getReductionDims(reduced);
    }
};

/* How to cut the loops for registers.  Dimensions are -1 if there are none.  */
struct Kernel {
    /* The dimension of vectors, and its elements at once.  */
    int wide = -1;
    int64_t width = 0;

    /* The dimension that shares what it reads, its elements at once, and those
       for which the data stays in the cache.  */
    int tall = -1;
    int64_t height = 0;
    int64_t many = 0;

    /* The largest reduction, and the length of its pieces.  */
    int deep = -1;
    int64_t depth = 0;

    /* Whether the pieces of the reduction run one after another, each for all
       vectors.  */
    bool pieces = false;
};

/* Return the number of the only dimension in EXPR, or -1.  */
int dimof(AffineExpr expr)
{
    auto dim = dyn_cast<AffineDimExpr>(expr);

    return dim ? int(dim.getPosition()) : -1;
}

/* Return the dimension that is contiguous in an operand with MAP, or -1.  */
int lastof(AffineMap map)
{
    return map.getNumResults() ? dimof(map.getResults().back()) : -1;
}

/* Return whether neighbors in the dimension DIM are neighbors in an operand of
   OP with MAP, at least while the reductions stand still.  */
bool isdense(LinalgOp op, AffineMap map, int dim)
{
    SmallVector<unsigned> reduced;
    op.getReductionDims(reduced);
    AffineExpr zero = getAffineConstantExpr(0, map.getContext());
    llvm::DenseMap<AffineExpr, AffineExpr> still;
    for (unsigned x : reduced)
        still[getAffineDimExpr(x, map.getContext())] = zero;

    if (!map.getNumResults() || dimof(map.getResults().back().replace(still)) != dim)
        return false;

    return llvm::none_of(map.getResults().drop_back(), [&](AffineExpr x) {
        return x.isFunctionOfDim(unsigned(dim));
    });
}

bool hasdim(AffineMap map, int dim)
{
    return dim >= 0 && map.isFunctionOfDim(unsigned(dim));
}

unsigned bitsof(Value v)
{
    return getElementTypeOrSelf(v.getType()).getIntOrFloatBitWidth();
}

/* Return whether MLIR can make vectors of the body of OP, and whether these
   are good.  */
bool isplain(LinalgOp op)
{
    for (Operation &x : *op.getBlock()) {
        if (isa<tensor::ExtractOp, linalg::IndexOp>(x) ||
            (isa<math::MathDialect>(x.getDialect()) &&
             !isa<math::AbsFOp, math::SqrtOp>(x)))
            return false;
    }

    return llvm::all_of(op->getOperands(), [](Value v) {
        return bitsof(v) >= 8;
    });
}

class Tiler {
public:
    Tiler(func::FuncOp func, const Target &target)
        : func(func), target(target), b(func.getContext())
    {
    }

    LogicalResult run();

private:
    func::FuncOp func;
    const Target &target;
    IRRewriter b;
    Value lo, hi;

    /* The operation with the result, and the one that takes the time.  */
    LinalgOp root, core;

    /* The distributed dimension of a processor, and its elements in a unit.  */
    int spread = -1;
    int64_t grain = 0;

    std::optional<Kernel> findkernel();
    int findtall(int wide);
    bool hasfarrows(const Kernel &k);
    void setdepth(Kernel &k);
    void setmany(Kernel &k);
    bool istransposed(int &row, int &column);

    void setunits(int64_t units);
    void choosespread(ArrayRef<int64_t> sizes);
    int64_t outgap(int dim);
    bool isbyte(int64_t elements);

    LogicalResult tile(LinalgOp op, ArrayRef<int64_t> sizes,
                       ArrayRef<int64_t> order, bool fuse);
    LogicalResult tileall(StringRef mark, ArrayRef<int64_t> sizes,
                          ArrayRef<int64_t> order, bool fuse);
    LogicalResult peelall();
    void cutspread();
    LogicalResult clean();

    bool ispacked(LinalgOp op, OpOperand *x, const Kernel &k);
    void pack(const Kernel &k);
    void marksmall();
    LogicalResult runkernel(Kernel k);
    LogicalResult runsquares(int row, int column);
    LogicalResult runelements();
};

/* Return the dimension that profits most from sharing loads, or -1.  */
int Tiler::findtall(int wide)
{
    Loops loops(core);
    int best = -1;

    for (unsigned dim : loops.parallel) {
        if (int(dim) == wide || loops.sizes[dim] < 2)
            continue;

        bool shares = llvm::any_of(core.getDpsInputOperands(), [&](auto *x) {
            AffineMap map = core.getMatchingIndexingMap(x);
            return hasdim(map, wide) && !hasdim(map, int(dim));
        });
        if (shares && (best < 0 || loops.sizes[dim] > loops.sizes[best]))
            best = int(dim);
    }

    return best;
}

/* Return whether the core walks down the long rows of a matrix, and reads each
   element once.  */
bool Tiler::hasfarrows(const Kernel &k)
{
    /* Closer rows are in the same lines, or found by the processor.  */
    constexpr int64_t farbytes = 256;

    return llvm::any_of(core.getDpsInputOperands(), [&](OpOperand *x) {
        AffineMap map = core.getMatchingIndexingMap(x);
        auto shape = cast<ShapedType>(x->get().getType()).getShape();

        return hasdim(map, k.wide) && hasdim(map, k.deep) &&
               !map.getResults().back().isFunctionOfDim(unsigned(k.deep)) &&
               shape.back() * bitsof(x->get()) / 8 >= farbytes;
    });
}

/* Choose how much of the reduction runs at once, so that the shared data stays
   in the first cache.  */
void Tiler::setdepth(Kernel &k)
{
    Loops loops(core);
    int64_t lanes = target.vectorbits / bitsof(core.getDpsInits()[0]);
    int64_t bytes = 1;

    for (OpOperand *x : core.getDpsInputOperands()) {
        if (hasdim(core.getMatchingIndexingMap(x), k.wide))
            bytes = std::max(bytes, int64_t(bitsof(x->get()) / 8));
    }

    k.deep = int(*llvm::max_element(loops.reduced, [&](unsigned x, unsigned y) {
        return loops.sizes[x] < loops.sizes[y];
    }));

    int64_t size = loops.sizes[size_t(k.deep)];
    k.depth = size;
    if (root != core)
        return;

    /* Without shared data, some rows at once keep the results in registers
       while the memory is read in its order.  */
    if (k.tall < 0) {
        int64_t rows = target.registers / 2;
        if (!hasfarrows(k) || size < 2 * rows)
            return;
        k.depth = rows;
        k.width = std::min(k.width, 2 * lanes);
        k.many = llvm::divideCeil(loops.sizes[size_t(k.wide)], target.cores);
        k.many = llvm::alignTo(std::min(k.many, int64_t(target.cache1) / 2 / bytes),
                               k.width);
        k.pieces = true;
        return;
    }

    int64_t most =
        std::max<int64_t>(int64_t(target.cache1) * 3 / 4 / bytes / k.width, 32);

    /* Pieces of about the same length.  */
    k.depth = size <= most ? size : llvm::divideCeil(size, llvm::divideCeil(size, most));
    k.pieces = k.depth < size;
}

/* Choose how many rows a unit of work has.  Their data fills half of the second
   cache at most, and each core gets the same number of units.  */
void Tiler::setmany(Kernel &k)
{
    if (k.tall < 0)
        return;

    int64_t rows = Loops(core).sizes[size_t(k.tall)], row = 0;

    for (OpOperand *x : core.getDpsInputOperands()) {
        if (hasdim(core.getMatchingIndexingMap(x), k.tall))
            row += k.depth * bitsof(x->get()) / 8;
    }

    int64_t most = int64_t(target.cache2) / 2 / std::max<int64_t>(row, 1);
    most = std::max(most - most % k.height, k.height);
    int64_t units = llvm::alignTo(llvm::divideCeil(rows, most), target.cores);

    k.many = llvm::alignTo(llvm::divideCeil(rows, units), k.height);
}

std::optional<Kernel> Tiler::findkernel()
{
    if (!core || !isplain(core) || core.getNumDpsInits() != 1)
        return std::nullopt;

    Loops loops(core);
    Kernel k;
    k.wide = lastof(core.getMatchingIndexingMap(core.getDpsInitOperand(0)));
    if (k.wide < 0 || loops.reduced.empty())
        return std::nullopt;

    /* All operands are contiguous in the vector, or do not depend on it.  */
    bool some = false;
    for (OpOperand *x : core.getDpsInputOperands()) {
        AffineMap map = core.getMatchingIndexingMap(x);
        if (hasdim(map, k.wide) && !isdense(core, map, k.wide))
            return std::nullopt;
        some |= hasdim(map, k.wide);
    }

    int64_t lanes = target.vectorbits / bitsof(core.getDpsInits()[0]);
    int64_t size = loops.sizes[size_t(k.wide)];
    if (!some || size < lanes)
        return std::nullopt;

    k.tall = findtall(k.wide);

    /* Results, a row of shared data for each vector, and one broadcast.  Without
       shared data, eight sums keep two units busy that take four cycles.  LLVM
       only keeps vectors in registers whose length is a power of two.  */
    int64_t vectors = k.tall < 0 ? 8 : 2;
    vectors = llvm::bit_floor(uint64_t(std::min(vectors, size / lanes)));
    k.width = vectors * lanes;

    if (k.tall >= 0) {
        int64_t rows = loops.sizes[size_t(k.tall)];
        int64_t room = (int64_t(target.registers) - vectors - 1) / vectors;

        k.height = std::min(std::min<int64_t>(room, 8), rows);
    }

    setdepth(k);
    setmany(k);

    return k;
}

/* Return whether the step reads the rows of a tensor for the columns of its
   result.  */
bool Tiler::istransposed(int &row, int &column)
{
    if (core || !isplain(root) || func.getBody().front().getOperations().size() > 6)
        return false;

    column = lastof(root.getMatchingIndexingMap(root.getDpsInitOperand(0)));
    row = -1;

    for (OpOperand *x : root.getDpsInputOperands()) {
        AffineMap map = root.getMatchingIndexingMap(x);
        int last = lastof(map);
        if (last >= 0 && last != column && hasdim(map, column))
            row = last;
    }

    Loops loops(root);

    return row >= 0 && column >= 0 && loops.sizes[size_t(row)] >= 8 &&
           loops.sizes[size_t(column)] >= 8;
}

void Tiler::setunits(int64_t units)
{
    func->setAttr(mark::units, b.getI64IntegerAttr(units));
}

/* Return the distance in elements between results that are neighbors in the
   dimension DIM.  */
int64_t Tiler::outgap(int dim)
{
    Value out = root.getDpsInits()[0];
    AffineMap map = root.getMatchingIndexingMap(root.getDpsInitOperand(0));
    ArrayRef<int64_t> shape = cast<ShapedType>(out.getType()).getShape();
    int64_t gap = 1;

    /* A part of a tensor has the distances of the whole.  */
    if (auto part = out.getDefiningOp<tensor::ExtractSliceOp>()) {
        llvm::SmallBitVector dropped = part.getDroppedDims();
        ArrayRef<int64_t> whole = part.getSourceType().getShape();
        SmallVector<int64_t> gaps;

        for (size_t i = whole.size(); i--;) {
            if (!dropped[unsigned(i)])
                gaps.insert(gaps.begin(), gap);
            gap *= whole[i];
        }
        for (auto [i, expr] : llvm::enumerate(map.getResults())) {
            if (dimof(expr) == dim)
                return gaps[i];
        }
        return 1;
    }

    for (size_t i = shape.size(); i--;) {
        if (dimof(map.getResult(unsigned(i))) == dim)
            return gap;
        gap *= shape[i];
    }

    return 1;
}

/* Return whether units may begin at multiples of so many ELEMENTS of the
   result: two of them must not write bits of the same byte.  */
bool Tiler::isbyte(int64_t elements)
{
    Value out = root.getDpsInits()[0];
    unsigned bits = bitsof(out);

    if (bits >= 8)
        return true;
    if (out.getDefiningOp<tensor::ExtractSliceOp>())
        return false;

    return elements * bits % 8 == 0;
}

/* Choose the distributed loop for tiles of SIZES, and the units of work.  */
void Tiler::choosespread(ArrayRef<int64_t> sizes)
{
    Loops loops(root);
    int64_t work = func->getAttrOfType<IntegerAttr>(mark::work).getInt();
    int64_t most = 0;

    /* The first loop with enough tiles, or else that with the most.  */
    for (unsigned dim : loops.parallel) {
        if (!sizes[dim])
            continue;
        int64_t tiles = llvm::divideCeil(loops.sizes[dim], sizes[dim]);
        if (tiles > most) {
            most = tiles;
            spread = int(dim);
        }
        if (tiles >= 32)
            break;
    }

    if (most < 2) {
        spread = -1;
        return setunits(1);
    }

    /* A unit takes some microseconds, and a hundred units are enough for a good
       balance.  */
    int64_t size = loops.sizes[size_t(spread)];
    int64_t want = std::clamp<int64_t>(work / 2000, 1, 96);
    grain = llvm::divideCeil(most, want) * sizes[size_t(spread)];

    for (int i = 0; i < 3 && !isbyte(grain * outgap(spread)); i++)
        grain *= 2;
    if (!isbyte(grain * outgap(spread)))
        grain = llvm::alignTo(size, sizes[size_t(spread)]);

    setunits(int64_t(llvm::divideCeil(size, grain)));
}

/* Simplify the function.  */
LogicalResult Tiler::clean()
{
    MLIRContext *c = func.getContext();
    RewritePatternSet set(c);

    linalg::populateLinalgTilingCanonicalizationPatterns(set);
    scf::populateSCFForLoopCanonicalizationPatterns(set);
    scf::ForOp::getCanonicalizationPatterns(set, c);
    linalg::GenericOp::getCanonicalizationPatterns(set, c);
    tensor::populateFoldTensorEmptyPatterns(set);
    c->getLoadedDialect<tensor::TensorDialect>()->getCanonicalizationPatterns(
        set);

    return applyPatternsGreedily(func, std::move(set));
}

/* Cut the loops of OP into tiles of SIZES, where 0 keeps a loop.  ORDER lists
   the dimensions from the outermost loop.  With FUSE, the operations that OP
   reads from move into its loops.  */
LogicalResult Tiler::tile(LinalgOp op, ArrayRef<int64_t> sizes,
                          ArrayRef<int64_t> order, bool fuse)
{
    auto tiled = cast<TilingInterface>(op.getOperation());
    scf::SCFTilingOptions options;
    options.setTileSizes(getAsIndexOpFoldResult(b.getContext(), sizes));
    options.setInterchange(order);

    b.setInsertionPoint(op);
    SmallVector<LoopLikeOpInterface> loops;

    if (fuse) {
        scf::SCFTileAndFuseOptions both;
        both.setTilingOptions(options);
        auto done = scf::tileConsumerAndFuseProducersUsingSCF(b, tiled, both);
        if (failed(done))
            return failure();
        for (OpResult v : op->getResults())
            b.replaceAllUsesWith(v, done->replacements.lookup(v));
        loops = done->loops;
    } else {
        auto done = scf::tileUsingSCF(b, tiled, options);
        if (failed(done))
            return failure();
        b.replaceOp(op, done->replacements);
        loops = done->loops;
    }

    /* The loops are in the order of ORDER, without those that stay.  */
    size_t next = 0;
    for (int64_t dim : order) {
        if (!sizes[size_t(dim)] || next == loops.size())
            continue;
        if (dim == spread)
            loops[next]->setAttr(isspread, b.getUnitAttr());
        next++;
    }

    return success();
}

/* Do the same for all operations with the attribute MARK.  */
LogicalResult Tiler::tileall(StringRef mark, ArrayRef<int64_t> sizes,
                             ArrayRef<int64_t> order, bool fuse)
{
    SmallVector<LinalgOp> all;
    func.walk([&](LinalgOp op) {
        if (op->hasAttr(mark))
            all.push_back(op);
    });

    for (LinalgOp op : all) {
        if (failed(tile(op, sizes, order, fuse)))
            return failure();
    }

    return success();
}

/* Give the last iteration of loops a copy of its own if it is smaller, so that
   all tiles have a known size.  */
LogicalResult Tiler::peelall()
{
    SmallVector<scf::ForOp> all;
    func.walk([&](scf::ForOp loop) { all.push_back(loop); });

    for (scf::ForOp loop : all) {
        scf::ForOp rest;
        b.setInsertionPoint(loop);
        (void)scf::peelForLoopAndSimplifyBounds(b, loop, rest);
    }
    cutspread();

    return clean();
}

/* Limit the distributed loops to the units of this call.  */
void Tiler::cutspread()
{
    func.walk([&](scf::ForOp loop) {
        if (!loop->removeAttr(isspread))
            return;

        Location loc = loop.getLoc();
        b.setInsertionPoint(loop);

        /* The index of a single iteration is known, but whether this call runs
           it is not.  */
        int64_t start = *getConstantIntValue(loop.getLowerBound());
        int64_t end = *getConstantIntValue(loop.getUpperBound());
        if (end - start <= *getConstantIntValue(loop.getStep()))
            loop.getInductionVar().replaceAllUsesWith(loop.getLowerBound());

        Value unit = arith::ConstantIndexOp::create(b, loc, grain);
        auto flags = arith::IntegerOverflowFlags::nsw;
        Value first = arith::MulIOp::create(b, loc, lo, unit, flags);
        Value last = arith::MulIOp::create(b, loc, hi, unit, flags);

        loop.setLowerBound(
            arith::MaxSIOp::create(b, loc, loop.getLowerBound(), first));
        loop.setUpperBound(
            arith::MinSIOp::create(b, loc, loop.getUpperBound(), last));
    });
}

/* Return whether a copy of the operand X of the core makes the tiles faster.  It
   does if X is read a few times, and if its rows are far from each other.  */
bool Tiler::ispacked(LinalgOp op, OpOperand *x, const Kernel &k)
{
    AffineMap map = op.getMatchingIndexingMap(x);
    auto part = x->get().getDefiningOp<tensor::ExtractSliceOp>();

    if (!part || !part.getType().hasStaticShape() || !hasdim(map, k.deep) ||
        map.getNumResults() < 2)
        return false;

    int64_t bytes = part.getSourceType().getNumElements() * bitsof(part) / 8;
    if (bytes < int64_t(target.cache1) * 2)
        return false;

    /* The copy is on the stack.  */
    if (part.getType().getNumElements() * bitsof(part) / 8 > moststack)
        return false;

    /* Either all rows of the tile share it, or all vectors do.  */
    bool rows = !hasdim(map, k.tall) && lastof(map) == k.wide;
    bool vectors = hasdim(map, k.tall) && !hasdim(map, k.wide);

    return rows || vectors;
}

/* Copy the shared data of each tile to memory without gaps.  */
void Tiler::pack(const Kernel &k)
{
    if (k.tall < 0 || k.many < 3 * k.height)
        return;

    /* The parts leave the loops that they do not depend on, and their copies
       stay next to them.  */
    func.walk([](LoopLikeOpInterface loop) { moveLoopInvariantCode(loop); });

    func.walk([&](LinalgOp op) {
        if (!op->hasAttr(iscore))
            return;

        for (OpOperand *x : op.getDpsInputOperands()) {
            if (!ispacked(op, x, k))
                continue;

            Value part = x->get();
            b.setInsertionPointAfterValue(part);
            x->set(bufferization::AllocTensorOp::create(
                b, op.getLoc(), cast<RankedTensorType>(part.getType()),
                ValueRange(), part));
        }
    });
}

/* Mark what is small enough for registers.  */
void Tiler::marksmall()
{
    constexpr int64_t most = 256;

    func.walk([&](LinalgOp op) {
        int64_t count = 1;
        for (int64_t n : op.getStaticLoopRanges())
            count = ShapedType::isDynamic(n) || count > most ? most + 1
                                                             : count * n;
        if (count <= most && isplain(op))
            op->setAttr(mark::small, b.getUnitAttr());
    });
}

LogicalResult Tiler::runkernel(Kernel k)
{
    Loops outer(root), inner(core);
    size_t rank = outer.sizes.size();
    SmallVector<int64_t> sizes(rank, 0), order;

    /* The dimensions of the core are those of the root, as the root reads it
       element by element.  */
    for (unsigned dim : outer.parallel) {
        bool special = int(dim) == k.wide || int(dim) == k.tall;
        sizes[dim] = !special && outer.sizes[dim] > 1;
        if (!special)
            order.push_back(dim);
    }
    if (k.tall >= 0) {
        sizes[size_t(k.tall)] = k.many;
        order.push_back(k.tall);
    }
    order.push_back(k.wide);
    for (unsigned dim : outer.reduced)
        order.push_back(dim);

    /* With pieces, the loop over them surrounds that of the vectors.  Then only
       larger parts of the vectors are distributed, or rows.  */
    if (!k.pieces)
        sizes[size_t(k.wide)] = k.width;
    else if (k.tall < 0)
        sizes[size_t(k.wide)] = k.many;

    choosespread(sizes);

    if (failed(tileall(isroot, sizes, order, true)) || failed(peelall()))
        return failure();
    spread = -1;

    if (k.pieces) {
        SmallVector<int64_t> cut(rank, 0), first = {k.deep, k.wide};
        cut[size_t(k.deep)] = k.depth;
        cut[size_t(k.wide)] = k.width;
        for (int64_t dim = 0; dim < int64_t(rank); dim++) {
            if (!llvm::is_contained(first, dim))
                first.push_back(dim);
        }
        if (failed(tileall(iscore, cut, first, false)) || failed(peelall()))
            return failure();
    }

    pack(k);

    if (k.tall >= 0 && k.many > k.height) {
        SmallVector<int64_t> cut(rank, 0);
        cut[size_t(k.tall)] = k.height;
        if (failed(tileall(k.pieces ? iscore : isroot, cut, order, !k.pieces)) ||
            failed(peelall()))
            return failure();
    }

    SmallVector<int64_t> one(inner.sizes.size(), 0), last;
    for (unsigned dim : inner.reduced) {
        one[dim] = 1;
        last.push_back(dim);
    }
    for (unsigned dim : inner.parallel)
        last.push_back(dim);
    if (failed(tileall(iscore, one, last, false)))
        return failure();

    marksmall();

    return success();
}

LogicalResult Tiler::runsquares(int row, int column)
{
    Loops loops(root);
    SmallVector<int64_t> sizes(loops.sizes.size(), 0), order;

    for (unsigned dim : loops.parallel) {
        sizes[dim] = loops.sizes[dim] > 1;
        if (int(dim) != row && int(dim) != column)
            order.push_back(dim);
    }
    order.push_back(row);
    order.push_back(column);
    sizes[size_t(row)] = sizes[size_t(column)] = 8;

    choosespread(sizes);
    if (failed(tileall(isroot, sizes, order, false)) || failed(peelall()))
        return failure();

    marksmall();

    return success();
}

/* Run element by element.  */
LogicalResult Tiler::runelements()
{
    Loops loops(root);
    SmallVector<int64_t> sizes(loops.sizes.size(), 0), order;

    for (unsigned dim : loops.parallel) {
        sizes[dim] = loops.sizes[dim] > 1;
        order.push_back(dim);
    }
    for (unsigned dim : loops.reduced)
        order.push_back(dim);

    choosespread(sizes);
    if (llvm::all_of(sizes, [](int64_t n) { return n == 0; }))
        return success();
    if (failed(tileall(isroot, sizes, order, true)))
        return failure();
    cutspread();

    return success();
}

LogicalResult Tiler::run()
{
    Location loc = func.getLoc();
    unsigned count = func.getNumArguments();
    Type index = b.getIndexType();

    if (failed(func.insertArguments({count, count}, {index, index}, {{}, {}},
                                    {loc, loc})))
        return failure();
    lo = func.getArgument(count);
    hi = func.getArgument(count + 1);

    func.walk([&](LinalgOp op) {
        root = op;
        if (op.getNumReductionLoops())
            core = op;
    });

    /* All updates of a step run one after another.  */
    if (!root)
        return setunits(1), success();

    root->setAttr(isroot, b.getUnitAttr());
    if (core)
        core->setAttr(iscore, b.getUnitAttr());

    int row, column;
    LogicalResult done = success();

    if (auto kernel = findkernel())
        done = runkernel(*kernel);
    else if (istransposed(row, column))
        done = runsquares(row, column);
    else
        done = runelements();

    func.walk([&](LinalgOp op) {
        op->removeAttr(isroot);
        op->removeAttr(iscore);
    });

    return done;
}

struct Tile : PassWrapper<Tile, OperationPass<func::FuncOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Tile)

    Target target;

    explicit Tile(const Target &target) : target(target) {}

    StringRef getArgument() const final { return "yo-tile"; }
    StringRef getDescription() const final { return "Cut loops into tiles"; }

    void getDependentDialects(DialectRegistry &r) const final
    {
        r.insert<affine::AffineDialect, bufferization::BufferizationDialect,
                  scf::SCFDialect>();
    }

    void runOnOperation() final
    {
        if (getOperation()->hasAttr(mark::step) &&
            failed(Tiler(getOperation(), target).run()))
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<Pass> newtile(const Target &target)
{
    return std::make_unique<Tile>(target);
}

} // namespace yo
