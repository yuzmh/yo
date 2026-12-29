/* shapes.cc - Lengths of tensors in steps.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "pass/shapes.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "pass/pass.h"

using namespace mlir;
using namespace yo;

SmallVector<int64_t>
yo::get_loop_sizes (linalg::LinalgOp op)
{
    return llvm::map_to_vector (op.getStaticLoopRanges (), get_likely_size);
}

loop_dims_t
yo::get_dims (linalg::LinalgOp op)
{
    loop_dims_t dims;

    op.getParallelDims (dims.parallel);
    op.getReductionDims (dims.reduced);

    return dims;
}

int64_t
yo::get_num_iterations (linalg::LinalgOp op)
{
    return computeProduct (get_loop_sizes (op));
}

int64_t
yo::get_likely_elements (ShapedType ty)
{
    return computeProduct (
        llvm::map_to_vector (ty.getShape (), get_likely_size));
}

bool
yo::has_known_loops (linalg::LinalgOp op)
{
    return llvm::none_of (op.getStaticLoopRanges (), ShapedType::isDynamic);
}

void
yo::set_lengths (BlockArgument arg, ArrayRef<OpFoldResult> shape)
{
    auto func = cast<func::FuncOp> (arg.getOwner ()->getParentOp ());
    SmallVector<int64_t> lengths;

    for (OpFoldResult n : shape)
    {
        if (auto v = dyn_cast<Value> (n))
            lengths.push_back (
                ~int64_t (cast<BlockArgument> (v).getArgNumber ()));
        else
            lengths.push_back (*getConstantIntValue (n));
    }

    if (llvm::any_of (lengths, [] (int64_t n) { return n < 0; }))
        func.setArgAttr (arg.getArgNumber (), mark::shape,
                         DenseI64ArrayAttr::get (func.getContext (), lengths));
}

/* Return the lengths that set_lengths noted at ARG.  */
static SmallVector<OpFoldResult>
get_noted (BlockArgument arg)
{
    auto func = dyn_cast<func::FuncOp> (arg.getOwner ()->getParentOp ());

    if (!func)
        return {};

    auto noted = func.getArgAttrOfType<DenseI64ArrayAttr> (arg.getArgNumber (),
                                                           mark::shape);

    if (!noted)
        return {};

    Builder b (arg.getContext ());
    SmallVector<OpFoldResult> lengths;

    for (int64_t n : noted.asArrayRef ())
    {
        if (n < 0)
            lengths.push_back (func.getArgument (~n));
        else
            lengths.push_back (b.getIndexAttr (n));
    }

    return lengths;
}

SmallVector<OpFoldResult>
yo::find_lengths (Value v)
{
    auto ty = cast<ShapedType> (v.getType ());

    if (ty.hasStaticShape ())
        return getAsIndexOpFoldResult (v.getContext (), ty.getShape ());

    if (auto arg = dyn_cast<BlockArgument> (v))
    {
        if (auto loop = dyn_cast<scf::ForOp> (arg.getOwner ()->getParentOp ()))
            return find_lengths (loop.getTiedLoopInit (arg)->get ());

        return get_noted (arg);
    }

    Operation *op = v.getDefiningOp ();
    unsigned i = cast<OpResult> (v).getResultNumber ();

    if (auto change = dyn_cast<DestinationStyleOpInterface> (op))
        return find_lengths (change.getDpsInits ()[i]);

    if (auto loop = dyn_cast<scf::ForOp> (op))
        return find_lengths (loop.getInitArgs ()[i]);

    if (auto branch = dyn_cast<scf::IfOp> (op))
        return find_lengths (branch.thenYield ().getOperand (i));

    if (isa<tensor::CastOp, memref::CastOp, bufferization::ToTensorOp> (op))
        return find_lengths (op->getOperand (0));

    if (auto shape = dyn_cast<tensor::ExpandShapeOp> (op))
        return shape.getMixedOutputShape ();

    if (auto alloc = dyn_cast<bufferization::AllocTensorOp> (op);
        alloc && alloc.getCopy ())
        return find_lengths (alloc.getCopy ());

    if (isa<tensor::EmptyOp, memref::AllocOp, bufferization::AllocTensorOp> (
            op))
        return getMixedValues (ty.getShape (), op->getOperands (),
                               op->getContext ());

    auto part = dyn_cast<OffsetSizeAndStrideOpInterface> (op);

    if (!part)
        return {};

    /* A part may lack dimensions of length 1.  */
    auto missing
        = computeRankReductionMask (part.getStaticSizes (), ty.getShape ());

    SmallVector<OpFoldResult> lengths;

    for (auto [k, size] : llvm::enumerate (part.getMixedSizes ()))
    {
        if (!missing->contains (k))
            lengths.push_back (size);
    }

    return lengths;
}

SmallVector<OpFoldResult>
yo::find_loop_lengths (linalg::LinalgOp op)
{
    SmallVector<OpFoldResult> lengths
        = getAsIndexOpFoldResult (op.getContext (), op.getStaticLoopRanges ());

    for (OpOperand &x : op->getOpOperands ())
    {
        SmallVector<OpFoldResult> shape;

        for (auto [i, expr] :
             llvm::enumerate (op.getMatchingIndexingMap (&x).getResults ()))
        {
            auto dim = dyn_cast<AffineDimExpr> (expr);

            if (!dim
                || getConstantIntValue (lengths[dim.getPosition ()])
                       != ShapedType::kDynamic)
                continue;

            if (shape.empty ())
                shape = find_lengths (x.get ());

            if (!shape.empty ())
                lengths[dim.getPosition ()] = shape[i];
        }
    }

    return lengths;
}

Value
yo::get_part (OpBuilder &b, Location loc, Value v,
              ArrayRef<OpFoldResult> offsets, ArrayRef<OpFoldResult> sizes)
{
    SmallVector<OpFoldResult> ones (sizes.size (), b.getIndexAttr (1));

    return tensor::ExtractSliceOp::create (b, loc, v, offsets, sizes, ones);
}

Value
yo::set_part (OpBuilder &b, Location loc, Value part, Value v,
              ArrayRef<OpFoldResult> offsets, ArrayRef<OpFoldResult> sizes)
{
    SmallVector<OpFoldResult> ones (sizes.size (), b.getIndexAttr (1));

    return tensor::InsertSliceOp::create (b, loc, part, v, offsets, sizes,
                                          ones);
}

int64_t
yo::get_length_of (Value v)
{
    auto arg = dyn_cast<BlockArgument> (v);

    if (!arg || !arg.getType ().isIndex ())
        return 0;

    ArrayRef<int64_t> sizes
        = get_list (arg.getOwner ()->getParentOp (), mark::sizes);

    /* The lengths are the last arguments.  */
    size_t behind = arg.getOwner ()->getNumArguments () - arg.getArgNumber ();

    return sizes.empty () ? 0 : sizes.take_back (behind)[0];
}

Value
yo::add_derived_length (func::FuncOp func, int64_t length, int64_t divisor,
                        int64_t factor, int64_t keep)
{
    SmallVector<int64_t> sizes (get_list (func, mark::sizes));
    SmallVector<int64_t> derived (get_list (func, mark::derived));

    /* The arguments have all lengths of the user, so the next number is
       free.  */
    unsigned next = 0;

    for (int64_t size : sizes)
        next = std::max<int> (next, yo_dynindex (size) + 1);

    sizes.push_back (yo_dynsize (next));
    derived.append ({ length, divisor, factor, keep });

    set_list (func, mark::sizes, sizes);
    set_list (func, mark::derived, derived);

    return add_number (func);
}

BlockArgument
yo::add_number (func::FuncOp func)
{
    unsigned count = func.getNumArguments ();

    /* This only fails for functions without a body.  */
    (void)func.insertArgument (count, IndexType::get (func.getContext ()), {},
                               func.getLoc ());

    return func.getArgument (count);
}

int64_t
yo::count_iterations (ArrayRef<int64_t> sizes, ArrayRef<unsigned> dims)
{
    int64_t count = 1;

    for (unsigned dim : dims)
        count *= sizes[dim];

    return count;
}

bool
yo::has_dynamic_lengths (func::FuncOp func)
{
    return llvm::any_of (llvm::seq (func.getNumArguments ()), [&] (unsigned i)
                         { return bool (func.getArgAttr (i, mark::shape)); });
}

void
yo::resolve_lengths (func::FuncOp func)
{
    IRRewriter b (func.getContext ());
    func.walk (
        [&] (Operation *op)
        {
            if (!isa<tensor::DimOp, memref::DimOp> (op))
                return;

            auto dim = getConstantIntValue (op->getOperand (1));
            auto lengths = find_lengths (op->getOperand (0));

            if (!dim || lengths.empty ())
                return;

            b.setInsertionPoint (op);
            b.replaceOp (op, getValueOrCreateConstantIndexOp (b, op->getLoc (),
                                                              lengths[*dim]));
        });
}

Value
yo::copy_elements (OpBuilder &b, Location loc, Value from, AffineMap map,
                   Value out,
                   llvm::function_ref<Value (OpBuilder &, Value)> change)
{
    SmallVector<utils::IteratorType> loops (map.getNumDims (),
                                            utils::IteratorType::parallel);

    AffineMap maps[] = { map, b.getMultiDimIdentityMap (map.getNumDims ()) };

    return linalg::GenericOp::create (
               b, loc, out.getType (), from, out, maps, loops,
               [&] (OpBuilder &b, Location loc, ValueRange args)
               {
                   Value v = change ? change (b, args[0]) : args[0];

                   linalg::YieldOp::create (b, loc, v);
               })
        .getResult (0);
}

Value
yo::make_filled (OpBuilder &b, Location loc, ArrayRef<OpFoldResult> shape,
                 TypedAttr value)
{
    Value v = arith::ConstantOp::create (b, loc, value);
    Value out = tensor::EmptyOp::create (b, loc, shape, value.getType ());

    return linalg::FillOp::create (b, loc, v, out).getResult (0);
}

std::optional<sum_t>
yo::match_sum (linalg::GenericOp op)
{
    SmallVector<Operation *, 4> all;

    if (op.getNumDpsInits () != 1 || !op.getNumReductionLoops ()
        || !op.hasPureTensorSemantics ())
        return {};

    Value term = matchReduction (op.getRegionOutputArgs (), 0, all);

    if (!term || all.size () != 1)
        return {};

    auto neutral = arith::getNeutralElement (all[0]);

    return neutral ? std::optional<sum_t> ({ all[0], term, *neutral })
                   : std::nullopt;
}
