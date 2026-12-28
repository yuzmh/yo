/* shapes.cc - Lengths of tensors in steps.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "pass/shapes.h"
#include "ir/ir.h"
#include "llvm/ADT/TypeSwitch.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "pass/pass.h"

using namespace mlir;
using namespace yo;

SmallVector<int64_t>
yo::get_loop_sizes (linalg::LinalgOp op)
{
    return llvm::map_to_vector (op.getStaticLoopRanges (), get_likely_size);
}

loop_dims
yo::get_dims (linalg::LinalgOp op)
{
    loop_dims dims;

    op.getParallelDims (dims.parallel);
    op.getReductionDims (dims.reduced);

    return dims;
}

int64_t
yo::get_num_iterations (linalg::LinalgOp op)
{
    int64_t runs = 1;

    for (int64_t n : get_loop_sizes (op))
        runs *= n;

    return runs;
}

int64_t
yo::get_likely_elements (ShapedType ty)
{
    int64_t count = 1;

    for (int64_t n : ty.getShape ())
        count *= get_likely_size (n);

    return count;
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
    bool has_dynamic = false;

    for (OpFoldResult n : shape)
    {
        std::optional<int64_t> number = getConstantIntValue (n);

        has_dynamic |= !number;
        lengths.push_back (
            number
                ? *number
                : ~int64_t (
                      cast<BlockArgument> (cast<Value> (n)).getArgNumber ()));
    }

    if (has_dynamic)
        func.setArgAttr (arg.getArgNumber (), mark::shape,
                         DenseI64ArrayAttr::get (func.getContext (), lengths));
}

/* Return the lengths that setLengths noted at ARG.  */
static SmallVector<OpFoldResult>
get_noted (BlockArgument arg)
{
    auto func = dyn_cast<func::FuncOp> (arg.getOwner ()->getParentOp ());
    auto lengths = func ? func.getArgAttrOfType<DenseI64ArrayAttr> (
                              arg.getArgNumber (), mark::shape)
                        : DenseI64ArrayAttr ();

    if (!lengths)
        return {};

    Builder b (arg.getContext ());

    return llvm::map_to_vector (lengths.asArrayRef (),
                                [&] (int64_t n) -> OpFoldResult
                                {
                                    if (n >= 0)
                                        return b.getIndexAttr (n);

                                    return Value (
                                        func.getArgument (unsigned (~n)));
                                });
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

    unsigned number = cast<OpResult> (v).getResultNumber ();
    using shape = SmallVector<OpFoldResult>;

    return llvm::TypeSwitch<Operation *, shape> (v.getDefiningOp ())
        .Case<tensor::EmptyOp, memref::AllocOp, tensor::ExtractSliceOp,
              memref::SubViewOp> (
            [] (auto op)
            {
                if constexpr (std::is_same_v<decltype (op),
                                             tensor::ExtractSliceOp>
                              || std::is_same_v<decltype (op),
                                                memref::SubViewOp>)
                {
                    shape kept;
                    llvm::SmallBitVector dropped = op.getDroppedDims ();

                    for (auto [i, size] : llvm::enumerate (op.getMixedSizes ()))
                    {
                        if (!dropped[unsigned (i)])
                            kept.push_back (size);
                    }

                    return kept;
                }
                else
                {
                    return shape (op.getMixedSizes ());
                }
            })
        .Case<tensor::InsertSliceOp> ([] (auto op)
                                      { return find_lengths (op.getDest ()); })
        .Case<memref::ReinterpretCastOp> (
            [] (auto op) { return shape (op.getMixedSizes ()); })
        .Case<tensor::ExpandShapeOp> (
            [] (auto op) { return shape (op.getMixedOutputShape ()); })
        .Case<tensor::CastOp, memref::CastOp> (
            [] (auto op) { return find_lengths (op.getSource ()); })
        .Case<bufferization::ToTensorOp> (
            [] (auto op) { return find_lengths (op.getBuffer ()); })
        .Case<bufferization::AllocTensorOp> (
            [] (auto op)
            {
                if (op.getCopy ())
                    return find_lengths (op.getCopy ());

                return getMixedValues (op.getType ().getShape (),
                                       op.getDynamicSizes (), op.getContext ());
            })
        .Case<linalg::LinalgOp> (
            [&] (auto op) { return find_lengths (op.getDpsInits ()[number]); })
        .Case<ScatterOp, WordsOp> ([] (auto op)
                                   { return find_lengths (op.getDest ()); })
        .Case<StepOp> ([&] (auto op)
                       { return find_lengths (op.getOutputs ()[number]); })
        .Case<scf::ForOp> ([&] (auto op)
                           { return find_lengths (op.getInitArgs ()[number]); })
        .Case<scf::IfOp> (
            [&] (auto op)
            { return find_lengths (op.thenYield ().getOperand (number)); })
        .Default ([] (Operation *) { return shape (); });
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
    auto func = arg ? dyn_cast<func::FuncOp> (arg.getOwner ()->getParentOp ())
                    : func::FuncOp ();

    auto sizes = func ? func->getAttrOfType<DenseI64ArrayAttr> (mark::sizes)
                      : DenseI64ArrayAttr ();

    if (!sizes || !arg.getType ().isIndex ())
        return 0;

    size_t first = func.getNumArguments () - size_t (sizes.size ());

    return sizes[arg.getArgNumber () - first];
}

Value
yo::add_derived_length (func::FuncOp func, int64_t length, int64_t divisor,
                        int64_t factor, int64_t keep)
{
    Builder b (func.getContext ());
    SmallVector<int64_t> sizes (
        func->getAttrOfType<DenseI64ArrayAttr> (mark::sizes).asArrayRef ());

    SmallVector<int64_t> derived;

    if (auto old = func->getAttrOfType<DenseI64ArrayAttr> (mark::derived))
        llvm::append_range (derived, old.asArrayRef ());

    /* The arguments have all lengths of the user, so the next number is
       free.  */
    unsigned next = 0;

    for (int64_t size : sizes)
        next = std::max<int> (next, yo_dynindex (size) + 1);

    sizes.push_back (yo_dynsize (next));
    derived.append ({ length, divisor, factor, keep });

    func->setAttr (mark::sizes, b.getDenseI64ArrayAttr (sizes));
    func->setAttr (mark::derived, b.getDenseI64ArrayAttr (derived));
    unsigned count = func.getNumArguments ();

    (void)func.insertArgument (count, b.getIndexType (), {}, func.getLoc ());

    return func.getArgument (count);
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

            SmallVector<OpFoldResult> lengths
                = find_lengths (op->getOperand (0));

            if (!dim || lengths.empty ())
                return;

            b.setInsertionPoint (op);
            b.replaceOp (op, getValueOrCreateConstantIndexOp (
                                 b, op->getLoc (), lengths[size_t (*dim)]));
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
