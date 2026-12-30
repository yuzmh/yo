/* fuse.cc - Join computations.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A tensor that is only read once does not need memory: its computation
   moves into the loops of its reader.  MLIR does the rewrite, and this file
   decides when it pays.  */

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "pass/pass.h"
#include "pass/shapes.h"
#include "pass/tiling.h"

using namespace mlir;

namespace yo
{

namespace
{

/* Return about how many cycles an element of OP takes to compute.  */
int64_t
get_cost (linalg::LinalgOp op)
{
    int64_t cost = 0;

    for (Operation &x : op.getBlock ()->without_terminator ())
    {
        if (isa<math::MathDialect> (x.getDialect ()) && !isa<math::AbsFOp> (x))
            cost += 20;
        else if (isa<arith::DivFOp, arith::RemFOp, arith::DivSIOp,
                     arith::DivUIOp, arith::RemSIOp, arith::RemUIOp> (x))
            cost += 10;
        else if (isa<tensor::ExtractOp> (x))
            cost += 4;
        else
            cost += 1;
    }

    return cost;
}

/* More operands than this do not fit into the registers.  */
constexpr int64_t most_operands = 12;

/* Return the one operation that reads MAKER, at the same positions wherever it
   does, or null.  */
linalg::GenericOp
get_reader (linalg::GenericOp maker)
{
    if (!maker.hasPureTensorSemantics () || maker.getNumReductionLoops ()
        || maker.getNumResults () != 1 || maker->use_empty ()
        || !maker.getIndexingMapsArray ().back ().isIdentity ()
        || maker.hasIndexSemantics ()
        || !maker.getRegionOutputArgs ()[0].use_empty ())
        return {};

    auto reader = dyn_cast<linalg::GenericOp> (*maker->user_begin ());
    AffineMap map;

    if (!reader || !reader.hasPureTensorSemantics ()
        || reader.getNumReductionLoops ()
        || reader.getNumLoops () != maker.getNumLoops ())
        return {};

    for (OpOperand &use : maker->getUses ())
    {
        if (use.getOwner () != reader || !reader.isDpsInput (&use))
            return {};

        AffineMap next = reader.getMatchingIndexingMap (&use);

        if (!next.isPermutation () || (map && map != next))
            return {};

        map = next;
    }

    return reader;
}

/* Move MAKER into the only operation that reads it, even if this does so more
   than once.  The other patterns would compute it again for each use.  */
void
join_reader (linalg::GenericOp maker, IRRewriter &b)
{
    linalg::GenericOp reader = get_reader (maker);

    if (!reader)
        return;

    SmallVector<Value> in;
    SmallVector<AffineMap> maps;
    SmallVector<unsigned> from; /* The new input for each old one.  */
    AffineMap at;

    auto add = [&] (Value v, AffineMap map)
    {
        unsigned i = 0;

        while (i < in.size () && (in[i] != v || maps[i] != map))
            i++;

        if (i == in.size ())
        {
            in.push_back (v);
            maps.push_back (map);
        }

        from.push_back (i);
    };

    for (OpOperand *x : reader.getDpsInputOperands ())
    {
        AffineMap map = reader.getMatchingIndexingMap (x);

        if (x->get () != maker.getResult (0))
            add (x->get (), map);
        else
            at = map;
    }

    for (OpOperand *x : maker.getDpsInputOperands ())
        add (x->get (), maker.getMatchingIndexingMap (x).compose (at));

    int64_t count = in.size ();

    if (count > most_operands && count > reader.getNumDpsInputs ())
        return;

    for (OpOperand &x : reader.getDpsInitsMutable ())
        maps.push_back (reader.getMatchingIndexingMap (&x));

    b.setInsertionPoint (reader);

    auto fresh = linalg::GenericOp::create (
        b, reader.getLoc (), reader.getResultTypes (), in,
        reader.getDpsInits (), maps, reader.getIteratorTypesArray ());

    Block *body = b.createBlock (&fresh.getRegion ());

    for (Value v : fresh->getOperands ())
        body->addArgument (getElementTypeOrSelf (v.getType ()), v.getLoc ());

    /* First what the maker computes, and then what reads it.  */
    IRMapping now;
    unsigned next = 0;
    SmallVector<BlockArgument> results;

    for (OpOperand *x : reader.getDpsInputOperands ())
        if (x->get () != maker.getResult (0))
            now.map (reader.getMatchingBlockArgument (x),
                     body->getArgument (from[next++]));
        else
            results.push_back (reader.getMatchingBlockArgument (x));

    for (OpOperand *x : maker.getDpsInputOperands ())
        now.map (maker.getMatchingBlockArgument (x),
                 body->getArgument (from[next++]));

    for (OpOperand &x : reader.getDpsInitsMutable ())
        now.map (reader.getMatchingBlockArgument (&x),
                 body->getArgument (count++));

    for (Operation &op : maker.getBlock ()->without_terminator ())
        b.clone (op, now);

    Value made = now.lookupOrDefault (
        maker.getBlock ()->getTerminator ()->getOperand (0));

    for (BlockArgument x : results)
        now.map (x, made);

    for (Operation &op : *reader.getBlock ())
        b.clone (op, now);

    b.replaceOp (reader, fresh);
    b.eraseOp (maker);
}

/* Return whether the producer of OPERAND should move into its reader.  */
bool
should_fuse (OpOperand *operand, bool is_gpu)
{
    auto maker = operand->get ().getDefiningOp<linalg::LinalgOp> ();
    auto reader = cast<linalg::LinalgOp> (operand->getOwner ());

    if (!maker
        || maker.getNumDpsInputs () + reader.getNumDpsInputs () > most_operands)
        return false;

    int64_t again = get_num_iterations (reader) / get_num_iterations (maker);

    if (maker->hasOneUse () && again <= 1)
        return true;

    /* A product that reads each element many times would compute it as often
       in its innermost loop, where only conversions are free.  */
    constexpr int64_t many = 16;

    if (again >= many && reader.getNumReductionLoops ()
        && llvm::any_of (
            maker.getBlock ()->without_terminator (), [] (Operation &x)
            { return !isa<CastOpInterface, arith::ConstantOp> (x); }))
        return false;

    /* What storing and loading the element again takes.  A GPU has many more
       units for each byte of its memory.  But few of them are for long numbers,
       and reading several operands again takes as long.  */
    Type element = getElementTypeOrSelf (maker.getDpsInits ()[0]);

    bool is_slow = is_gpu && maker.getNumDpsInputs () <= 2
                   && element.getIntOrFloatBitWidth () <= 32;

    return get_cost (maker) <= (is_slow ? 64 : 4);
}

/* A producer that moves into a loop leaves its result there, even if
   nobody uses it.  Its tensor becomes an operand, which another rule
   removes unless only it tells the length of a loop.  The passes after this
   one do not end if such a result stays next to a sum.  */
LogicalResult
drop_result (linalg::GenericOp op, PatternRewriter &b)
{
    auto dead = llvm::find_if (
        op.getDpsInitsMutable (),
        [&] (OpOperand &x)
        {
            return op.getTiedOpResult (&x).use_empty ()
                   && op.getMatchingBlockArgument (&x).use_empty ();
        });

    if (op.getNumResults () < 2 || dead == op.getDpsInitsMutable ().end ()
        || !op.hasPureTensorSemantics ())
        return failure ();

    const unsigned inputs = op.getNumDpsInputs ();
    const unsigned old = dead->getOperandNumber (), number = old - inputs;

    SmallVector<Value> in (op.getDpsInputs ()), out (op.getDpsInits ());
    SmallVector<AffineMap> maps = op.getIndexingMapsArray ();

    in.push_back (dead->get ());
    out.erase (out.begin () + number);
    std::rotate (maps.begin () + inputs, maps.begin () + old,
                 maps.begin () + old + 1);

    auto fresh = linalg::GenericOp::create (
        b, op.getLoc (), ValueRange (out).getTypes (), in, out, maps,
        op.getIteratorTypesArray ());

    fresh.getRegion ().takeBody (op.getRegion ());
    Block *body = fresh.getBlock ();

    body->insertArgument (inputs, body->getArgument (old).getType (),
                          op.getLoc ());

    body->eraseArgument (old + 1);
    body->getTerminator ()->eraseOperand (number);

    /* The dead result has no uses, so any value can stand for it.  */
    SmallVector<Value> results (fresh.getResults ());
    results.insert (results.begin () + number, dead->get ());
    b.replaceOp (op, results);

    return success ();
}

/* A part that has all elements is only another shape.  */
LogicalResult
turn_to_shape (tensor::ExtractSliceOp op, PatternRewriter &b)
{
    RankedTensorType from = op.getSourceType (), to = op.getType ();

    if (!from.hasStaticShape () || from == to
        || from.getNumElements () != to.getNumElements ())
        return failure ();

    auto groups
        = getReassociationIndicesForCollapse (from.getShape (), to.getShape ());

    if (!groups)
        return failure ();

    b.replaceOpWithNewOp<tensor::CollapseShapeOp> (op, to, op.getSource (),
                                                   *groups);

    return success ();
}

/* Return whether OP gives a tensor another shape.  */
bool
is_shape (Operation *op)
{
    return isa_and_nonnull<tensor::ExpandShapeOp, tensor::CollapseShapeOp> (op);
}

/* Change the shape once instead of several times, if one step is enough.  */
template <typename op_t>
LogicalResult
join_shapes (op_t op, PatternRewriter &b)
{
    Value from = op.getSrc ();
    RankedTensorType to = op.getType ();

    if (!is_shape (from.getDefiningOp ()))
        return failure ();

    while (is_shape (from.getDefiningOp ()))
        from = from.getDefiningOp ()->getOperand (0);

    auto old = cast<RankedTensorType> (from.getType ());

    if (!old.hasStaticShape () || !to.hasStaticShape ())
        return failure ();

    if (old == to)
    {
        b.replaceOp (op, from);
        return success ();
    }

    const bool is_smaller = to.getRank () < old.getRank ();

    if (to.getRank () == old.getRank ())
        return failure ();

    auto groups = is_smaller
                      ? getReassociationIndicesForCollapse (old.getShape (),
                                                            to.getShape ())
                      : getReassociationIndicesForCollapse (to.getShape (),
                                                            old.getShape ());

    if (!groups)
        return failure ();

    if (is_smaller)
        b.replaceOpWithNewOp<tensor::CollapseShapeOp> (op, to, from, *groups);
    else
        b.replaceOpWithNewOp<tensor::ExpandShapeOp> (op, to, from, *groups);

    return success ();
}

/* Drop lengths of 1 before a part is inserted, and not after this.  Then the
   part goes directly to where the result will be.  */
LogicalResult
insert_later (tensor::CollapseShapeOp op, PatternRewriter &b)
{
    auto insert = op.getSrc ().getDefiningOp<tensor::InsertSliceOp> ();

    if (!insert || !insert->hasOneUse () || !op.getSrcType ().hasStaticShape ()
        || insert.getSourceType ().getRank () != op.getSrcType ().getRank ())
        return failure ();

    SmallVector<OpFoldResult> offsets, sizes, strides;
    SmallVector<ReassociationIndices> groups = op.getReassociationIndices ();

    for (const ReassociationIndices &group : groups)
    {
        int64_t kept = group.back ();

        for (int64_t dim : group)
        {
            if (op.getSrcType ().getDimSize (dim) != 1)
                kept = dim;
        }

        for (int64_t dim : group)
        {
            if (dim != kept && op.getSrcType ().getDimSize (dim) != 1)
                return failure ();
        }

        offsets.push_back (insert.getMixedOffsets ()[kept]);
        sizes.push_back (insert.getMixedSizes ()[kept]);
        strides.push_back (insert.getMixedStrides ()[kept]);
    }

    Value part = tensor::CollapseShapeOp::create (b, op.getLoc (),
                                                  insert.getSource (), groups);
    Value rest = tensor::CollapseShapeOp::create (b, op.getLoc (),
                                                  insert.getDest (), groups);

    b.replaceOpWithNewOp<tensor::InsertSliceOp> (op, part, rest, offsets, sizes,
                                                 strides);

    return success ();
}

}

LogicalResult
fuse_loops (func::FuncOp func, const yo_target_t &target)
{
    MLIRContext *c = func.getContext ();
    SmallVector<linalg::GenericOp> all;
    IRRewriter b (c);

    /* From the last one on, so that all readers of one are joined before it. */
    func.walk ([&] (linalg::GenericOp op) { all.push_back (op); });

    for (linalg::GenericOp op : llvm::reverse (all))
        join_reader (op, b);

    RewritePatternSet join (c);

    auto may_fuse = [is_gpu = target.isgpu] (OpOperand *x)
    {
        return should_fuse (x, is_gpu);
    };

    linalg::populateElementwiseOpsFusionPatterns (join, may_fuse);
    linalg::populateConstantFoldLinalgOperations (join, may_fuse);
    linalg::populateInlineConstantOperandsPatterns (join);
    linalg::GenericOp::getCanonicalizationPatterns (join, c);
    tensor::ExtractSliceOp::getCanonicalizationPatterns (join, c);
    tensor::ExtractOp::getCanonicalizationPatterns (join, c);

    if (failed (applyPatternsGreedily (func, std::move (join))))
        return failure ();

    RewritePatternSet rest (c);
    rest.add (drop_result).add (turn_to_shape).add (insert_later);
    rest.add (join_shapes<tensor::ExpandShapeOp>);
    rest.add (join_shapes<tensor::CollapseShapeOp>);
    tensor::populateFoldTensorEmptyPatterns (rest);
    linalg::populateEraseUnusedOperandsAndResultsPatterns (rest);

    return applyPatternsGreedily (func, std::move (rest));
}

}
