/* cut.cc - Cut a kernel into steps.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A step is what the device runs at once: loops that write one tensor, with
   everything that belongs into the same loops.  Each step becomes a
   function, and yo.step stays in its place in the kernel.  */

#include "ir/ir.h"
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

/* Operations that only name a part of a tensor, or take no time.  Steps
   have copies of them.  */
bool
is_view (Operation *op)
{
    if (auto constant = dyn_cast<arith::ConstantOp> (op))
        return !isa<ShapedType> (constant.getType ())
               || isa<SplatElementsAttr> (constant.getValue ());

    return isa<tensor::ExtractSliceOp, tensor::ExpandShapeOp,
               tensor::CollapseShapeOp, tensor::EmptyOp> (op);
}

/* What a step is made of.  */
struct step_group
{
    /* The operation that writes the result.  */
    Operation *root = nullptr;

    /* The insertion of the result into a larger tensor, or null.  */
    tensor::InsertSliceOp tail;

    /* All operations, including the root, but not the tail.  */
    llvm::SmallSetVector<Operation *, 8> members;

    /* The tensors and numbers from outside.  */
    llvm::SmallSetVector<Value, 8> tensors;
    llvm::SmallSetVector<Value, 4> scalars;

    /* How many outer loops all operations share, or 0 if the root has them
       all.  */
    unsigned rows = 0;
};

/* Return whether each iteration of ROOT reads its own element of OPERAND.  */
bool
is_aligned (linalg::LinalgOp root, OpOperand *operand)
{
    return root.getNumParallelLoops () == root.getNumLoops ()
           && root.getMatchingIndexingMap (operand).isIdentity ();
}

/* Return whether OP reads some of its operands for many results, as a
   matrix product does.  A processor needs loops of their own for these,
   which keep parts of the operands in its caches.  */
bool
is_product (linalg::GenericOp op)
{
    constexpr int64_t least = 256;
    SmallVector<int64_t> sizes = get_loop_sizes (op);
    int64_t length = 1;

    auto [parallel, reduced] = get_dims (op);

    for (unsigned dim : reduced)
        length *= sizes[dim];

    return length >= least
           && llvm::any_of (op.getDpsInputOperands (),
                            [&] (auto *x)
                            {
                                AffineMap map = op.getMatchingIndexingMap (x);

                                return map.getNumResults ()
                                       && llvm::any_of (
                                           parallel,
                                           [&] (unsigned dim)
                                           {
                                               return sizes[dim] > 1
                                                      && !map.isFunctionOfDim (
                                                          dim);
                                           });
                            });
}

/* Finds the group of a root, and moves it into a function.  */
class step_cutter
{
  public:
    step_cutter (func::FuncOp kern, bool is_gpu) : kern (kern), is_gpu (is_gpu)
    {
    }

    void run ();

  private:
    func::FuncOp kern;
    bool is_gpu;
    unsigned count = 0;

    void cut_block (Block &blk);
    void add_copies (Block &blk);
    step_group find (Operation *root);
    void pull (step_group &group, Operation *op);
    bool find_rows (step_group &group);
    void add_outside (step_group &group, Value v);

    int64_t get_length (OpFoldResult size);
    void set_work (func::FuncOp func, step_group &group);
    Value get_output (OpBuilder &b, step_group &group);
    void outline (step_group &group);
    SmallVector<int64_t> get_box (step_group &group);
    Value fill (OpBuilder &b, step_group &group, IRMapping &map, Value out);
    std::vector<char> alignments (step_group &group, ArrayRef<Value> inputs);
};

/* Return a linalg operation before OP that copies V.  */
Value
create_copy_before (Operation *op, Value v)
{
    OpBuilder b (op);
    auto ty = cast<RankedTensorType> (v.getType ());
    Value out = tensor::EmptyOp::create (b, op->getLoc (), find_lengths (v),
                                         ty.getElementType ());

    return copy_elements (b, op->getLoc (), v,
                          b.getMultiDimIdentityMap (unsigned (ty.getRank ())),
                          out);
}

/* Add copies where the kernel itself uses a part of a tensor, or inserts
   something that is not from a linalg operation.  Then all work belongs to
   steps.  */
void
step_cutter::add_copies (Block &blk)
{
    for (Operation &op : llvm::make_early_inc_range (blk))
    {
        auto tail = dyn_cast<tensor::InsertSliceOp> (op);

        if (!tail && !isa<scf::ForOp, ScatterOp, WordsOp, TestOp> (op)
            && !op.hasTrait<OpTrait::IsTerminator> ())
            continue;

        for (OpOperand &operand : op.getOpOperands ())
        {
            Operation *maker = operand.get ().getDefiningOp ();

            bool is_part
                = isa_and_nonnull<tensor::ExtractSliceOp, tensor::ExpandShapeOp,
                                  tensor::CollapseShapeOp> (maker);

            if (tail && operand.get () == tail.getSource ()
                && &operand == &tail.getSourceMutable ())
                is_part = !isa_and_nonnull<linalg::LinalgOp> (maker)
                          || !maker->hasOneUse ();

            if (is_part)
                operand.set (create_copy_before (&op, operand.get ()));
        }
    }
}

/* Note that GROUP uses the value V from outside.  */
void
step_cutter::add_outside (step_group &group, Value v)
{
    if (isa<ShapedType> (v.getType ()))
        group.tensors.insert (v);
    else
        group.scalars.insert (v);
}

/* Add OP and all views that it uses to GROUP.  */
void
step_cutter::pull (step_group &group, Operation *op)
{
    llvm::SetVector<Value> used (op->operand_begin (), op->operand_end ());
    getUsedValuesDefinedAbove (op->getRegions (), used);

    for (Value v : used)
    {
        Operation *maker = v.getDefiningOp ();

        if (maker && (is_view (maker) || isa<linalg::FillOp> (maker)))
            pull (group, maker);
        else if (!maker || !group.members.contains (maker))
            add_outside (group, v);
    }

    group.members.insert (op);
}

/* Return whether the first results of MAP are the first ROWS loops, and no
   other result depends on these.  */
bool
starts_with_rows (AffineMap map, unsigned rows)
{
    if (map.getNumResults () < rows)
        return false;

    for (auto [i, expr] : llvm::enumerate (map.getResults ()))
    {
        if (i < rows
                ? expr != getAffineDimExpr (unsigned (i), map.getContext ())
                : llvm::any_of (
                      llvm::seq (rows), [&, expr = expr] (unsigned dim)
                      { return expr.isFunctionOfDim (dim); }))
            return false;
    }

    return true;
}

/* Return whether the length of the rows behind the first ROWS dimensions
   is not known.  They have no place on the stack then.  */
bool
has_dynamic_row (RankedTensorType ty, unsigned rows)
{
    return llvm::any_of (ty.getShape ().drop_front (rows),
                         ShapedType::isDynamic);
}

/* Look for operations that compute a row from the same row of other
   tensors, as the parts of a softmax do.  One after another, they would
   read the whole memory each time.  So they share the loop over the rows,
   and what one of them leaves for the next stays in the first cache.
   Return whether there are any.  */
bool
step_cutter::find_rows (step_group &group)
{
    constexpr int64_t most_bytes = 16 << 10, least_rows = 16;
    auto root = dyn_cast<linalg::GenericOp> (group.root);

    if (!root || root.getNumDpsInits () != 1)
        return false;

    /* Only the root tells how many loops there are, if it is a reduction.  */
    auto is_row = [] (linalg::GenericOp op, unsigned rows)
    {
        unsigned parallel = op.getNumParallelLoops ();

        return rows && rows <= parallel && op.getNumDpsInits () == 1
               && get_output_map (op)
                      == AffineMap::getMultiDimIdentityMap (op.getNumLoops (),
                                                            op.getContext ())
                             .getMajorSubMap (parallel);
    };

    unsigned rows
        = root.getNumReductionLoops () ? root.getNumParallelLoops () : 0;

    if (is_product (root))
        return false;

    llvm::SmallSetVector<Operation *, 8> found;

    found.insert (root);

    for (Operation *op = root->getPrevNode (); op; op = op->getPrevNode ())
    {
        auto maker = dyn_cast<linalg::GenericOp> (op);

        if (!maker || maker->use_empty () || is_product (maker))
            continue;

        unsigned shared = rows;

        if (!shared && maker.getNumReductionLoops ()
            && maker.getNumParallelLoops () < root.getNumParallelLoops ())
            shared = maker.getNumParallelLoops ();

        if (!is_row (maker, shared) || !is_row (root, shared))
            continue;

        /* More results than one need the loops of a matrix product.  */
        if (maker.getNumReductionLoops ()
            && maker.getNumParallelLoops () != shared)
            continue;

        auto ty = cast<RankedTensorType> (maker->getResult (0).getType ());
        int64_t bytes = ty.getElementTypeBitWidth () / 8;

        if (has_dynamic_row (ty, shared))
            continue;

        for (int64_t size : ty.getShape ().drop_front (shared))
            bytes *= size;

        int64_t num_rows = 1;

        for (int64_t size : ty.getShape ().take_front (shared))
            num_rows *= get_likely_size (size);

        if (!bytes || bytes > most_bytes || num_rows < least_rows)
            continue;

        if (llvm::all_of (
                maker->getUses (),
                [&] (OpOperand &use)
                {
                    auto user = dyn_cast<linalg::GenericOp> (use.getOwner ());

                    return user && found.contains (user)
                           && user.isDpsInput (&use)
                           && starts_with_rows (
                               user.getMatchingIndexingMap (&use), shared);
                }))
        {
            found.insert (maker);
            rows = shared;
        }
    }

    if (found.size () < 2)
        return false;

    for (Operation *op : llvm::reverse (found))
        pull (group, op);

    group.rows = rows;

    return true;
}

step_group
step_cutter::find (Operation *root)
{
    step_group group;

    group.root = root;

    if (root->hasOneUse ())
        group.tail = dyn_cast<tensor::InsertSliceOp> (*root->user_begin ());

    if (group.tail && group.tail.getSource ().getDefiningOp () != root)
        group.tail = nullptr;

    /* A reduction moves into the loops that use each of its results once.  */
    auto linalg = dyn_cast<linalg::LinalgOp> (root);

    if (!is_gpu && find_rows (group))
    {
        /* The root is already in the group.  */
    }
    else if (linalg)
    {
        for (OpOperand *operand : linalg.getDpsInputOperands ())
        {
            auto maker = operand->get ().getDefiningOp<linalg::GenericOp> ();

            if (maker && maker->hasOneUse () && is_aligned (linalg, operand)
                && maker->getBlock () == root->getBlock ()
                && (is_gpu || !is_product (maker)))
                pull (group, maker);
        }
    }

    pull (group, root);

    if (group.tail)
    {
        group.tensors.insert (group.tail.getDest ());

        for (Value v : group.tail->getOperands ().drop_front (2))
            group.scalars.insert (v);
    }

    return group;
}

/* Return the length SIZE of the kernel as a number that the launch knows.  */
int64_t
step_cutter::get_length (OpFoldResult size)
{
    if (auto number = getConstantIntValue (size))
        return get_likely_size (*number);

    int64_t length = get_length_of (cast<Value> (size));

    return length ? length : likely_size;
}

/* Note at FUNC about how many nanoseconds GROUP takes on one thread.  If
   this depends on dynamic lengths, there is a list of terms too: each has
   a factor, the number of its lengths, and these.  */
void
step_cutter::set_work (func::FuncOp func, step_group &group)
{
    int64_t work = 0;
    SmallVector<int64_t> terms;

    for (Operation *op : group.members)
    {
        int64_t runs = 1, cost = 1;
        SmallVector<OpFoldResult> sizes;

        if (auto scatter = dyn_cast<ScatterOp> (op))
        {
            sizes = scatter.getMixedSizes ();
            cost = 16;
        }
        else if (auto words = dyn_cast<WordsOp> (op))
        {
            runs = cast<ShapedType> (words.getSource ().getType ())
                       .getNumElements ();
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

        SmallVector<int64_t> dynamic;

        for (OpFoldResult size : sizes)
        {
            int64_t length = get_length (size);

            if (yo_isdyn (length))
                dynamic.push_back (length);
            else
                runs *= length;
        }

        /* Vectors of eight elements, two of them in a cycle.  */
        if (dynamic.empty ())
        {
            work += runs * cost / 32 + 1;
            continue;
        }

        terms.append ({ runs * cost, int64_t (dynamic.size ()) });

        llvm::append_range (terms, dynamic);
    }

    Builder b (func.getContext ());
    func->setAttr (mark::work, b.getI64IntegerAttr (work));

    if (!terms.empty ())
        func->setAttr (mark::work_terms, b.getDenseI64ArrayAttr (terms));
}

/* Return the tensor of the kernel that GROUP writes to.  */
Value
step_cutter::get_output (OpBuilder &b, step_group &group)
{
    if (group.tail)
        return group.tail.getDest ();

    /* An update needs the old elements, whatever they are.  */
    Value init
        = cast<DestinationStyleOpInterface> (group.root).getDpsInits ()[0];

    if (isa<ScatterOp> (group.root)
        || !isa_and_nonnull<tensor::EmptyOp, linalg::FillOp> (
            init.getDefiningOp ()))
        return init;

    return tensor::EmptyOp::create (
        b, init.getLoc (), find_lengths (init),
        cast<RankedTensorType> (init.getType ()).getElementType ());
}

/* Return for each of INPUTS whether GROUP only reads the elements at the
   position that it writes.  */
std::vector<char>
step_cutter::alignments (step_group &group, ArrayRef<Value> inputs)
{
    auto root = dyn_cast<linalg::LinalgOp> (group.root);
    std::vector<char> out;

    auto is_fine = [&] (OpOperand &use)
    {
        Operation *user = use.getOwner ();

        /* A part is aligned if it is the part that is written.  */
        if (auto part = dyn_cast<tensor::ExtractSliceOp> (user))
        {
            return group.tail
                   && part.getMixedOffsets () == group.tail.getMixedOffsets ()
                   && part.getMixedSizes () == group.tail.getMixedSizes ()
                   && llvm::all_of (part->getUses (),
                                    [&] (OpOperand &inner)
                                    {
                                        return inner.getOwner () == group.root
                                               && is_aligned (root, &inner);
                                    });
        }

        return user == group.root && !group.tail && is_aligned (root, &use);
    };

    for (Value v : inputs)
    {
        bool all = bool (root);

        for (OpOperand &use : v.getUses ())
        {
            bool inside = false;

            for (Operation *op : group.members)
                inside |= op->isAncestor (use.getOwner ());

            if (inside && all)
                all = is_fine (use);
        }

        out.push_back (all);
    }

    return out;
}

/* Copy the operations of GROUP to B.  OUT is the tensor to write.  Return
   the result.  */
Value
step_cutter::fill (OpBuilder &b, step_group &group, IRMapping &map, Value out)
{
    Value target = out;
    auto get_inner = [&] (ArrayRef<OpFoldResult> all)
    {
        return llvm::map_to_vector (all,
                                    [&] (OpFoldResult n) -> OpFoldResult
                                    {
                                        auto v = dyn_cast<Value> (n);

                                        return v ? map.lookupOrDefault (v) : n;
                                    });
    };

    /* The loops write directly into the part that would be inserted.  */
    if (auto tail = group.tail)
        target = tensor::ExtractSliceOp::create (
            b, tail.getLoc (), tail.getSourceType (), out,
            get_inner (tail.getMixedOffsets ()),
            get_inner (tail.getMixedSizes ()), tail.getMixedStrides ());

    for (Operation *op : group.members)
        b.clone (*op, map);

    /* Start from the memory of the output, and not from a new tensor.  */
    Operation *root = map.lookup (group.root->getResult (0)).getDefiningOp ();

    OpOperand *init
        = cast<DestinationStyleOpInterface> (root).getDpsInitOperand (0);

    auto start = init->get ().getDefiningOp<linalg::FillOp> ();

    if (start && !isa<ScatterOp> (root))
    {
        b.setInsertionPoint (root);
        auto own = cast<linalg::FillOp> (b.clone (*start));

        init->set (own.getResult (0));
        init = own.getDpsInitOperand (0);
        b.setInsertionPointAfter (root);
    }

    init->set (target);

    Value result = map.lookup (group.root->getResult (0));

    if (auto tail = group.tail)
        result = tensor::InsertSliceOp::create (
            b, tail.getLoc (), result, out, get_inner (tail.getMixedOffsets ()),
            get_inner (tail.getMixedSizes ()), tail.getMixedStrides ());

    return result;
}

/* Return the offsets and sizes of the part that GROUP replaces, or nothing
   if it writes the whole output or needs its old elements.  */
SmallVector<int64_t>
step_cutter::get_box (step_group &group)
{
    auto root = dyn_cast<linalg::LinalgOp> (group.root);

    if (!root || !group.tail || !group.tail.hasUnitStride ())
        return {};

    if (!root.getDpsInits ()[0].getDefiningOp<tensor::EmptyOp> ()
        && !root.getDpsInits ()[0].getDefiningOp<linalg::FillOp> ())
        return {};

    SmallVector<int64_t> box (group.tail.getStaticOffsets ());
    llvm::append_range (box, group.tail.getStaticSizes ());

    return llvm::any_of (box, ShapedType::isDynamic) ? SmallVector<int64_t> ()
                                                     : box;
}

void
step_cutter::outline (step_group &group)
{
    Operation *last = group.tail ? group.tail.getOperation () : group.root;
    Location loc = last->getLoc ();

    OpBuilder b (last);

    Value output = get_output (b, group);
    bool keeps = !output.getDefiningOp<tensor::EmptyOp> ();

    /* The old elements of the output are its own input only if they are read
       in another way too.  */
    SmallVector<Value> inputs;

    for (Value v : group.tensors)
    {
        bool is_read = v != output
                       || llvm::any_of (
                           v.getUses (),
                           [&] (auto &use)
                           {
                               for (Operation *op : group.members)
                               {
                                   if (!op->isAncestor (use.getOwner ()))
                                       continue;

                                   auto user
                                       = dyn_cast<DestinationStyleOpInterface> (
                                           use.getOwner ());

                                   if (!user || !user.isDpsInit (&use))
                                       return true;
                               }

                               return false;
                           });

        if (is_read)
            inputs.push_back (v);
    }

    SmallVector<Value> args (inputs);
    args.push_back (output);

    /* Each tensor comes with its lengths.  */
    for (Value v : args)
    {
        for (OpFoldResult size : find_lengths (v))
        {
            if (auto length = dyn_cast<Value> (size))
                group.scalars.insert (length);
        }
    }

    llvm::append_range (args, group.scalars);

    std::string name = (kern.getName () + "_" + Twine (count++)).str ();
    auto func = func::FuncOp::create (
        loc, name,
        b.getFunctionType (ValueRange (args).getTypes (), output.getType ()));

    func.setPrivate ();
    func->setAttr (mark::step, b.getUnitAttr ());
    set_work (func, group);

    if (group.rows)
        func->setAttr (mark::rows, b.getI64IntegerAttr (group.rows));

    if (auto box = get_box (group); !box.empty ())
        func->setAttr (mark::box, b.getDenseI64ArrayAttr (box));

    kern->getParentOfType<ModuleOp> ().push_back (func);

    Block *entry = func.addEntryBlock ();
    OpBuilder inner = OpBuilder::atBlockBegin (entry);
    IRMapping map;
    Value out = entry->getArgument (unsigned (inputs.size ()));

    /* Reads of the old elements of the output go to the input.  */
    map.map (output, out);

    for (auto [v, arg] : llvm::zip (inputs, entry->getArguments ()))
        map.map (v, arg);

    for (auto [v, arg] :
         llvm::zip (group.scalars,
                    entry->getArguments ().drop_front (inputs.size () + 1)))
        map.map (v, arg);

    for (auto [v, arg] : llvm::zip (args, entry->getArguments ()))
    {
        if (!isa<ShapedType> (v.getType ()))
            break;

        SmallVector<OpFoldResult> lengths = find_lengths (v);

        for (OpFoldResult &size : lengths)
        {
            if (auto length = dyn_cast<Value> (size))
                size = map.lookup (length);
        }

        set_lengths (arg, lengths);
    }

    Value result = fill (inner, group, map, out);

    func::ReturnOp::create (inner, loc, result);

    auto flags = alignments (group, inputs);

    SmallVector<bool> aligned (flags.begin (), flags.end ());

    auto step = StepOp::create (b, loc, output.getType (), name, inputs, output,
                                group.scalars.getArrayRef (), keeps, aligned);

    last->getResult (0).replaceAllUsesWith (step.getResult (0));

    if (group.tail)
        group.tail.erase ();

    for (Operation *op : llvm::reverse (group.members))
    {
        if (op->use_empty ())
            op->erase ();
    }
}

void
step_cutter::cut_block (Block &blk)
{
    add_copies (blk);

    /* From the end, each operation that is left over is the last of a step.  */
    for (Operation *op = blk.empty () ? nullptr : &blk.back (); op;)
    {
        if (isa<linalg::LinalgOp, ScatterOp, WordsOp> (op) && !op->use_empty ())
        {
            step_group group = find (op);

            Operation *last = group.tail ? group.tail.getOperation () : op;
            Operation *next = last->getNextNode ();

            outline (group);
            op = next->getPrevNode ();
            continue;
        }

        if (isa<scf::ForOp, scf::IfOp> (op))
        {
            for (Region &rgn : op->getRegions ())
            {
                if (!rgn.empty ())
                    cut_block (rgn.front ());
            }
        }

        op = op->getPrevNode ();
    }
}

void
step_cutter::run ()
{
    resolve_lengths (kern);
    cut_block (kern.getBody ().front ());
}

}

LogicalResult
cut_steps (ModuleOp mod, const yo_target_t &target)
{
    for (auto kern : llvm::to_vector (mod.getOps<func::FuncOp> ()))
        step_cutter (kern, target.isgpu).run ();

    return success ();
}

}
