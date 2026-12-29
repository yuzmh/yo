/* cut.cc - Cut a kernel into steps.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A step is what the device runs at once: loops that write one tensor, with
   everything that belongs into the same loops.  Each step becomes a
   function, and yo.step stays in its place in the kernel.  */

#include "ir/ir.h"
#include "llvm/ADT/MapVector.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/RegionUtils.h"
#include "pass/pass.h"
#include "pass/shapes.h"

using namespace mlir;

namespace yo
{

namespace
{

struct step
{
    /* The operation that writes the result.  */
    Operation *root;

    /* The insertion of the result into a larger tensor, or null.  */
    tensor::InsertSliceOp tail;

    /* The changes of the shape after which the result is what the kernel
       or the tail needs, in their order.  */
    SmallVector<Operation *> views;

    /* The tensor of the kernel that the step writes.  */
    Value output;

    /* All operations, including the root, but not the tail.  */
    llvm::SmallSetVector<Operation *, 8> members;

    /* The tensors that the step reads, and whether it only reads the element
       at the position that it writes.  */
    llvm::MapVector<Value, bool> inputs;

    /* The numbers from outside.  */
    llvm::SmallSetVector<Value, 4> scalars;

    /* How many outer loops all operations share, or 0 if the root has them
       all.  */
    unsigned rows = 0;
};

typedef struct step step_t;

/* Return the last operation that STEP takes the place of.  */
Operation *
get_last (const step_t &step)
{
    if (step.tail)
        return step.tail;

    return step.views.empty () ? step.root : step.views.back ();
}

/* Return whether OP names a part of a tensor, or another shape of it.  OP may
   be null.  */
bool
is_part (Operation *op)
{
    return isa_and_nonnull<tensor::ExtractSliceOp, tensor::ExpandShapeOp,
                           tensor::CollapseShapeOp> (op);
}

/* Return whether OP makes a tensor whose old elements do not matter.  OP may
   be null.  */
bool
is_new (Operation *op)
{
    return isa_and_nonnull<tensor::EmptyOp, linalg::FillOp> (op);
}

/* Return whether OP only names a part of a tensor, or takes no time.  Steps
   have copies of these.  */
bool
is_free (Operation *op)
{
    if (auto constant = dyn_cast_or_null<arith::ConstantOp> (op))
        return !isa<ShapedType> (constant.getType ())
               || isa<SplatElementsAttr> (constant.getValue ());

    return is_part (op) || is_new (op);
}

/* Return a new tensor with the type and the lengths of V.  */
Value
create_like (OpBuilder &b, Value v)
{
    return tensor::EmptyOp::create (
        b, v.getLoc (), find_lengths (v),
        cast<RankedTensorType> (v.getType ()).getElementType ());
}

/* Return whether each iteration of ROOT reads its own element of OPERAND.  */
bool
is_aligned (linalg::LinalgOp root, OpOperand &operand)
{
    return root.getNumParallelLoops () == root.getNumLoops ()
           && root.getMatchingIndexingMap (&operand).isIdentity ();
}

/* Return whether OP reads some of its operands for many results, as a
   matrix product does.  A processor needs loops of their own for these,
   which keep parts of the operands in its caches.  */
bool
is_product (linalg::GenericOp op)
{
    constexpr int64_t least = 256;
    SmallVector<int64_t> sizes = get_loop_sizes (op);
    loop_dims dims = get_dims (op);

    if (count_iterations (sizes, dims.reduced) < least)
        return false;

    for (OpOperand *x : op.getDpsInputOperands ())
    {
        AffineMap map = op.getMatchingIndexingMap (x);

        for (unsigned dim : dims.parallel)
        {
            if (map.getNumResults () && sizes[dim] > 1
                && !map.isFunctionOfDim (dim))
                return true;
        }
    }

    return false;
}

/* Return whether V is the result of a new linalg operation in another shape,
   and only END needs it.  */
bool
is_new_shape (Value v, Operation *end)
{
    bool is_changed = false;

    while (v.hasOneUse ()
           && cast<RankedTensorType> (v.getType ()).hasStaticShape ()
           && isa_and_nonnull<tensor::ExpandShapeOp, tensor::CollapseShapeOp> (
               v.getDefiningOp ()))
    {
        v = v.getDefiningOp ()->getOperand (0);
        is_changed = true;
    }

    auto root = v.getDefiningOp<linalg::LinalgOp> ();

    return is_changed && root && v.hasOneUse ()
           && root->getBlock () == end->getBlock ()
           && is_new (root.getDpsInits ()[0].getDefiningOp ());
}

/* Add copies where the kernel itself uses a part of a tensor, or inserts
   something that is not from a linalg operation.  Then all work belongs to
   steps.  */
void
add_copies (Block &blk)
{
    for (Operation &op : llvm::make_early_inc_range (blk))
    {
        bool is_tail = isa<tensor::InsertSliceOp> (op);

        if (!is_tail && !isa<scf::ForOp, ScatterOp, WordsOp, TestOp> (op)
            && !op.hasTrait<OpTrait::IsTerminator> ())
            continue;

        for (OpOperand &operand : op.getOpOperands ())
        {
            Value v = operand.get ();
            Operation *maker = v.getDefiningOp ();
            bool is_source = is_tail && operand.getOperandNumber () == 0;

            if (is_source ? isa_and_nonnull<linalg::LinalgOp> (maker)
                                && maker->hasOneUse ()
                          : !is_part (maker))
                continue;

            if ((is_source || op.hasTrait<OpTrait::IsTerminator> ())
                && is_new_shape (v, &op))
                continue;

            OpBuilder b (&op);
            unsigned rank = cast<ShapedType> (v.getType ()).getRank ();

            operand.set (copy_elements (b, op.getLoc (), v,
                                        b.getMultiDimIdentityMap (rank),
                                        create_like (b, v)));
        }
    }
}

/* Return whether STEP only reads the elements of the operand USE at the
   position that it writes.  */
bool
is_aligned_use (step_t &step, OpOperand &use)
{
    auto root = dyn_cast<linalg::LinalgOp> (step.root);
    auto part = dyn_cast<tensor::ExtractSliceOp> (use.getOwner ());

    if (!root || !step.views.empty ())
        return false;

    if (!part || !step.tail)
        return use.getOwner () == root && !step.tail && is_aligned (root, use);

    /* A part is aligned if it is the part that is written.  */
    return part.getMixedOffsets () == step.tail.getMixedOffsets ()
           && part.getMixedSizes () == step.tail.getMixedSizes ()
           && llvm::all_of (
               part->getUses (), [&] (OpOperand &x)
               { return x.getOwner () == root && is_aligned (root, x); });
}

/* Add OP and all that is free and that it uses to STEP.  */
void
pull (step_t &step, Operation *op)
{
    auto add = [&] (Value v, bool is_aligned)
    {
        Operation *maker = v.getDefiningOp ();

        if (is_free (maker))
            pull (step, maker);
        else if (step.members.contains (maker))
            return;
        else if (isa<ShapedType> (v.getType ()))
            step.inputs.try_emplace (v, true).first->second &= is_aligned;
        else
            step.scalars.insert (v);
    };

    auto target = dyn_cast<DestinationStyleOpInterface> (op);
    llvm::SetVector<Value> inner;

    /* The old elements of the output are an input only if they are read in
       another way too.  */
    for (OpOperand &x : op->getOpOperands ())
    {
        if (x.get () != step.output || !target || !target.isDpsInit (&x))
            add (x.get (), is_aligned_use (step, x));
    }

    getUsedValuesDefinedAbove (op->getRegions (), inner);

    for (Value v : inner)
        add (v, false);

    step.members.insert (op);
}

/* Return whether the first results of MAP are the first ROWS loops, and no
   other result depends on these.  */
bool
starts_with_rows (AffineMap map, unsigned rows)
{
    for (auto [i, expr] : llvm::enumerate (map.getResults ()))
    {
        for (unsigned dim = 0; dim < rows; dim++)
        {
            if (i < rows ? expr != getAffineDimExpr (i, map.getContext ())
                         : expr.isFunctionOfDim (dim))
                return false;
        }
    }

    return map.getNumResults () >= rows;
}

/* Return whether each of the many rows of TY, which are what is behind the
   first ROWS dimensions, stays in the first cache.  */
bool
has_small_rows (RankedTensorType ty, unsigned rows)
{
    constexpr int64_t most_bytes = 16 << 10, least_rows = 16;
    ArrayRef<int64_t> shape = ty.getShape ();

    auto row
        = RankedTensorType::get (shape.drop_front (rows), ty.getElementType ());

    auto rest
        = RankedTensorType::get (shape.take_front (rows), ty.getElementType ());

    if (!row.hasStaticShape () || get_likely_elements (rest) < least_rows)
        return false;

    int64_t bytes = ty.getElementTypeBitWidth () / 8 * row.getNumElements ();

    return bytes && bytes <= most_bytes;
}

/* Look for operations that compute a row from the same row of other
   tensors, as the parts of a softmax do.  One after another, they would
   read the whole memory each time.  So they share the loop over the rows,
   and what one of them leaves for the next stays in the first cache.
   Add them to STEP.  */
void
pull_rows (step_t &step)
{
    auto root = dyn_cast<linalg::GenericOp> (step.root);

    if (!root || root->getNumResults () != 1 || is_product (root))
        return;

    /* Only the first reduction tells how many loops there are.  */
    unsigned rows
        = root.getNumReductionLoops () ? root.getNumParallelLoops () : 0;

    llvm::SmallSetVector<Operation *, 8> found;

    found.insert (root);

    for (Operation *op = root->getPrevNode (); op; op = op->getPrevNode ())
    {
        auto maker = dyn_cast<linalg::GenericOp> (op);

        if (!maker || maker->getNumResults () != 1 || maker->use_empty ()
            || is_product (maker))
            continue;

        unsigned shared = rows, own = maker.getNumParallelLoops ();
        bool is_sum = maker.getNumReductionLoops ();

        if (!shared && is_sum && own < root.getNumParallelLoops ())
            shared = own;

        /* More results than one need the loops of a matrix product.  */
        if (!shared || !starts_with_rows (get_output_map (maker), shared)
            || !starts_with_rows (get_output_map (root), shared)
            || (is_sum && own != shared)
            || !has_small_rows (
                cast<RankedTensorType> (maker.getResult (0).getType ()),
                shared))
            continue;

        auto is_fine = [&] (OpOperand &use)
        {
            auto user = dyn_cast<linalg::GenericOp> (use.getOwner ());

            return user && found.contains (user) && user.isDpsInput (&use)
                   && starts_with_rows (user.getMatchingIndexingMap (&use),
                                        shared);
        };

        if (llvm::all_of (maker->getUses (), is_fine))
        {
            found.insert (maker);
            rows = shared;
        }
    }

    if (found.size () < 2)
        return;

    for (Operation *op : llvm::reverse (found))
        pull (step, op);

    step.rows = rows;
}

/* Return the step that ends with ROOT.  */
step_t
find_step (Operation *root, bool is_gpu)
{
    step_t step;

    step.root = root;

    /* Shapes only change between steps where add_copies left this.  */
    SmallVector<Operation *> views;
    Operation *last = root;

    while (last->hasOneUse ()
           && isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp> (
               *last->user_begin ()))
    {
        last = *last->user_begin ();
        views.push_back (last);
    }

    Operation *user = last->hasOneUse () ? *last->user_begin () : nullptr;
    auto tail = dyn_cast_or_null<tensor::InsertSliceOp> (user);

    if (tail && tail.getSource ().getDefiningOp () == last)
        step.tail = tail;

    if (step.tail || (user && user->hasTrait<OpTrait::IsTerminator> ()))
        step.views = views;

    if (step.tail)
    {
        step.output = step.tail.getDest ();
    }
    else
    {
        OpBuilder b (root);

        /* An update needs the old elements, whatever they are.  */
        step.output
            = step.views.empty ()
                  ? cast<DestinationStyleOpInterface> (root).getDpsInits ()[0]
                  : last->getResult (0);

        if (!isa<ScatterOp> (root)
            && (!step.views.empty () || is_new (step.output.getDefiningOp ())))
            step.output = create_like (b, step.output);
    }

    if (!is_gpu)
        pull_rows (step);

    /* A reduction moves into the loops that use each of its results once.  */
    if (auto linalg = dyn_cast<linalg::LinalgOp> (root); linalg && !step.rows)
    {
        for (OpOperand *operand : linalg.getDpsInputOperands ())
        {
            auto maker = operand->get ().getDefiningOp<linalg::GenericOp> ();

            if (maker && maker->hasOneUse () && is_aligned (linalg, *operand)
                && maker->getBlock () == root->getBlock ()
                && (is_gpu || !is_product (maker)))
                pull (step, maker);
        }
    }

    pull (step, root);

    if (step.tail)
        step.scalars.insert_range (step.tail->getOperands ().drop_front (2));

    return step;
}

/* Note at FUNC about how many nanoseconds STEP takes on one thread.  If
   this depends on dynamic lengths, there is a list of terms too: each has
   a factor, the number of its lengths, and these.  */
void
set_work (func::FuncOp func, step_t &step)
{
    int64_t work = 0;
    SmallVector<int64_t> terms;

    for (Operation *op : step.members)
    {
        int64_t cost = 1;
        SmallVector<OpFoldResult> sizes;
        SmallVector<int64_t> dynamic;

        if (auto scatter = dyn_cast<ScatterOp> (op))
        {
            sizes = scatter.getMixedSizes ();
            cost = 16;
        }
        else if (auto words = dyn_cast<WordsOp> (op))
        {
            sizes = find_lengths (words.getSource ());
        }
        else if (auto linalg = dyn_cast<linalg::LinalgOp> (op))
        {
            sizes = find_loop_lengths (linalg);

            for (Operation &x : *linalg.getBlock ())
                cost += isa<math::MathDialect> (x.getDialect ()) ? 20 : 1;
        }
        else
        {
            continue;
        }

        for (OpFoldResult size : sizes)
        {
            auto number = getConstantIntValue (size);
            int64_t length = number ? get_likely_size (*number)
                                    : get_length_of (cast<Value> (size));

            if (yo_isdyn (length))
                dynamic.push_back (length);
            else
                cost *= length ? length : likely_size;
        }

        /* Vectors of eight elements, two of them in a cycle.  */
        if (dynamic.empty ())
        {
            work += cost / 32 + 1;
            continue;
        }

        terms.append ({ cost, int64_t (dynamic.size ()) });

        llvm::append_range (terms, dynamic);
    }

    set_number (func, mark::work, work);

    if (!terms.empty ())
        set_list (func, mark::work_terms, terms);
}

/* If STEP replaces a part of the output, note at FUNC the offsets and sizes
   of this.  */
void
set_box (func::FuncOp func, step_t &step)
{
    auto root = dyn_cast<linalg::LinalgOp> (step.root);

    if (!root || !step.tail || !step.tail.hasUnitStride ()
        || !is_new (root.getDpsInits ()[0].getDefiningOp ()))
        return;

    SmallVector<int64_t> box (step.tail.getStaticOffsets ());
    llvm::append_range (box, step.tail.getStaticSizes ());

    if (llvm::none_of (box, ShapedType::isDynamic))
        set_list (func, mark::box, box);
}

/* Return LIST with the values that MAP has for its own.  */
SmallVector<OpFoldResult>
replace (IRMapping &map, ArrayRef<OpFoldResult> list)
{
    SmallVector<OpFoldResult> out (list);

    for (OpFoldResult &n : out)
    {
        if (auto v = dyn_cast<Value> (n))
            n = map.lookupOrDefault (v);
    }

    return out;
}

/* Copy the operations of STEP to B.  OUT is the tensor to write.  Return
   the result.  */
Value
fill (OpBuilder &b, step_t &step, IRMapping &map, Value out)
{
    Value target = out;
    tensor::InsertSliceOp tail = step.tail;
    SmallVector<OpFoldResult> offsets, sizes;

    /* The loops write directly into the part that would be inserted.  */
    if (tail)
    {
        offsets = replace (map, tail.getMixedOffsets ());
        sizes = replace (map, tail.getMixedSizes ());
        target = tensor::ExtractSliceOp::create (
            b, tail.getLoc (), tail.getSourceType (), out, offsets, sizes,
            tail.getMixedStrides ());
    }

    for (Operation *op : llvm::reverse (step.views))
    {
        auto from = cast<RankedTensorType> (op->getOperand (0).getType ());

        if (auto collapse = dyn_cast<tensor::CollapseShapeOp> (op))
            target = tensor::ExpandShapeOp::create (
                b, op->getLoc (), from, target,
                collapse.getReassociationIndices ());
        else
            target = tensor::CollapseShapeOp::create (
                b, op->getLoc (), from, target,
                cast<tensor::ExpandShapeOp> (op).getReassociationIndices ());
    }

    for (Operation *op : step.members)
        b.clone (*op, map);

    /* Start from the memory of the output, and not from a new tensor.  */
    Value result = map.lookup (step.root->getResult (0));
    auto root = result.getDefiningOp<DestinationStyleOpInterface> ();
    OpOperand *init = root.getDpsInitOperand (0);
    auto start = init->get ().getDefiningOp<linalg::FillOp> ();

    if (start && !isa<ScatterOp> (step.root))
    {
        OpBuilder::InsertionGuard guard (b);

        b.setInsertionPoint (root);
        auto own = cast<linalg::FillOp> (b.clone (*start));

        init->set (own.getResult (0));
        init = own.getDpsInitOperand (0);
    }

    init->set (target);

    for (Operation *op : step.views)
    {
        map.map (op->getOperand (0), result);
        result = b.clone (*op, map)->getResult (0);
    }

    if (!tail)
        return result;

    return tensor::InsertSliceOp::create (b, tail.getLoc (), result, out,
                                          offsets, sizes,
                                          tail.getMixedStrides ());
}

/* Move STEP into the function NAME, and call it.  */
void
outline (step_t &step, const std::string &name)
{
    Operation *last = get_last (step);
    Location loc = last->getLoc ();

    OpBuilder b (last);
    SmallVector<Value> args;
    SmallVector<bool> aligned;

    for (auto [v, is_aligned] : step.inputs)
    {
        args.push_back (v);
        aligned.push_back (is_aligned);
    }

    size_t num_inputs = args.size ();

    /* Each tensor comes with its lengths.  */
    args.push_back (step.output);

    for (Value v : args)
    {
        for (OpFoldResult size : find_lengths (v))
        {
            if (auto length = dyn_cast<Value> (size))
                step.scalars.insert (length);
        }
    }

    llvm::append_range (args, step.scalars);

    auto func = func::FuncOp::create (
        loc, name,
        b.getFunctionType (ValueRange (args).getTypes (),
                           step.output.getType ()));

    last->getParentOfType<ModuleOp> ().push_back (func);
    func.setPrivate ();
    func->setAttr (mark::step, b.getUnitAttr ());
    set_work (func, step);
    set_box (func, step);

    if (step.rows)
        set_number (func, mark::rows, step.rows);

    Block *entry = func.addEntryBlock ();
    ArrayRef<BlockArgument> inner = entry->getArguments ();
    ArrayRef<Value> inputs = ArrayRef (args).take_front (num_inputs);
    OpBuilder body = OpBuilder::atBlockBegin (entry);
    IRMapping map;

    /* Reads of the old elements of the output go to the input.  */
    map.map (args, inner);
    map.map (inputs, inner.take_front (num_inputs));

    for (size_t i = 0; i <= num_inputs; i++)
        set_lengths (inner[i], replace (map, find_lengths (args[i])));

    func::ReturnOp::create (body, loc,
                            fill (body, step, map, inner[num_inputs]));

    bool keeps = !step.output.getDefiningOp<tensor::EmptyOp> ();
    auto call = StepOp::create (b, loc, step.output.getType (), name, inputs,
                                step.output, step.scalars.getArrayRef (), keeps,
                                aligned);

    last->replaceAllUsesWith (call);

    if (step.tail)
        step.tail.erase ();

    for (Operation *op : llvm::reverse (step.views))
        op->erase ();

    for (Operation *op : llvm::reverse (step.members))
    {
        if (op->use_empty ())
            op->erase ();
    }
}

/* Cut BLK of the kernel KERN into steps.  COUNT is how many KERN has.  */
void
cut_block (Block &blk, func::FuncOp kern, bool is_gpu, unsigned &count)
{
    add_copies (blk);

    /* From the end, each operation that is left over is the last of a step.  */
    for (Operation *op = &blk.back (); op;)
    {
        if (isa<linalg::LinalgOp, ScatterOp, WordsOp> (op) && !op->use_empty ())
        {
            step_t step = find_step (op, is_gpu);
            Operation *next = get_last (step)->getNextNode ();

            outline (step, (kern.getName () + "_" + Twine (count++)).str ());
            op = next->getPrevNode ();
            continue;
        }

        if (isa<scf::ForOp, scf::IfOp> (op))
        {
            for (Region &rgn : op->getRegions ())
            {
                for (Block &inner : rgn)
                    cut_block (inner, kern, is_gpu, count);
            }
        }

        op = op->getPrevNode ();
    }
}

}

/* Cut all kernels of MOD into steps for TARGET.  This never fails.  */
LogicalResult
cut_steps (ModuleOp mod, const yo_target_t &target)
{
    for (auto kern : llvm::to_vector (mod.getOps<func::FuncOp> ()))
    {
        unsigned count = 0;

        resolve_lengths (kern);
        cut_block (kern.getBody ().front (), kern, target.isgpu, count);
    }

    return success ();
}

}
