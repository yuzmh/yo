/* Cutting a kernel into steps.
   SPDX-License-Identifier: MIT

   A step is what the device runs at once: loops that write one tensor, with
   everything that belongs into the same loops.  Each step becomes a function,
   and yo.step stays in its place in the kernel.  */

#include "gen.h"

#include "ir.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/RegionUtils.h"

using namespace mlir;

namespace yo {

namespace {

/* Operations that only name a part of a tensor, or take no time.  Steps have
   copies of them.  */
bool isview(Operation *op)
{
    if (auto constant = dyn_cast<arith::ConstantOp>(op))
        return !isa<ShapedType>(constant.getType()) ||
               isa<SplatElementsAttr>(constant.getValue());

    return isa<tensor::ExtractSliceOp, tensor::ExpandShapeOp,
               tensor::CollapseShapeOp, tensor::EmptyOp>(op);
}

/* What a step is made of.  */
struct Group {
    /* The operation that writes the result.  */
    Operation *root = nullptr;

    /* The insertion of the result into a larger tensor, or null.  */
    tensor::InsertSliceOp tail;

    /* All operations, including the root, but not the tail.  */
    llvm::SmallSetVector<Operation *, 8> members;

    /* The tensors and numbers from outside.  */
    llvm::SmallSetVector<Value, 8> tensors;
    llvm::SmallSetVector<Value, 4> scalars;

    bool has(Operation *op) const
    {
        return op && (members.contains(op) || op == tail);
    }
};

/* Return whether each iteration of ROOT reads its own element of OPERAND.  */
bool isaligned(linalg::LinalgOp root, OpOperand *operand)
{
    return root.getNumParallelLoops() == root.getNumLoops() &&
           root.getMatchingIndexingMap(operand).isIdentity();
}

/* Return whether OP reads some of its operands for many results, as a matrix
   product does.  A processor needs loops of their own for these, which keep
   parts of the operands in its caches.  */
bool isproduct(linalg::GenericOp op)
{
    constexpr int64_t least = 256;
    SmallVector<int64_t> sizes = op.getStaticLoopRanges();
    SmallVector<unsigned> parallel, reduced;
    int64_t length = 1;

    op.getParallelDims(parallel);
    op.getReductionDims(reduced);
    for (unsigned dim : reduced)
        length *= sizes[dim];

    return length >= least && llvm::any_of(op.getDpsInputOperands(), [&](auto *x) {
        AffineMap map = op.getMatchingIndexingMap(x);
        return map.getNumResults() && llvm::any_of(parallel, [&](unsigned dim) {
            return sizes[dim] > 1 && !map.isFunctionOfDim(dim);
        });
    });
}

/* Finds the group of a root, and moves it into a function.  */
class Cutter {
public:
    Cutter(func::FuncOp kern, bool isgpu) : kern(kern), isgpu(isgpu) {}

    void run();

private:
    func::FuncOp kern;
    bool isgpu;
    unsigned count = 0;

    void cutblock(Block &block);
    void addcopies(Block &block);
    Group find(Operation *root);
    void pull(Group &group, Operation *op);
    void addoutside(Group &group, Value v);

    int64_t workof(Group &group);
    Value outputof(OpBuilder &b, Group &group);
    void outline(Group &group);
    Value fill(OpBuilder &b, Group &group, IRMapping &map, Value out);
    std::vector<char> alignments(Group &group, ArrayRef<Value> inputs);
};

/* Return a linalg operation before OP that copies V.  */
Value copyof(Operation *op, Value v)
{
    OpBuilder b(op);
    auto type = cast<RankedTensorType>(v.getType());
    Value out = tensor::EmptyOp::create(b, op->getLoc(), type.getShape(),
                                        type.getElementType());
    AffineMap map = b.getMultiDimIdentityMap(unsigned(type.getRank()));
    SmallVector<utils::IteratorType> loops(size_t(type.getRank()),
                                           utils::IteratorType::parallel);

    return linalg::GenericOp::create(
               b, op->getLoc(), type, v, out, ArrayRef<AffineMap>{map, map},
               loops,
               [](OpBuilder &b, Location loc, ValueRange args) {
                   linalg::YieldOp::create(b, loc, args[0]);
               })
        .getResult(0);
}

/* Add copies where the kernel itself uses a part of a tensor, or inserts
   something that is not from a linalg operation.  Then all work belongs to
   steps.  */
void Cutter::addcopies(Block &block)
{
    for (Operation &op : llvm::make_early_inc_range(block)) {
        auto tail = dyn_cast<tensor::InsertSliceOp>(op);

        if (!tail && !isa<scf::ForOp, ScatterOp>(op) &&
            !op.hasTrait<OpTrait::IsTerminator>())
            continue;

        for (OpOperand &operand : op.getOpOperands()) {
            Operation *maker = operand.get().getDefiningOp();
            bool ispart = isa_and_nonnull<tensor::ExtractSliceOp,
                                          tensor::ExpandShapeOp,
                                          tensor::CollapseShapeOp>(maker);

            if (tail && operand.get() == tail.getSource() &&
                &operand == &tail.getSourceMutable())
                ispart = !isa_and_nonnull<linalg::LinalgOp>(maker) ||
                         !maker->hasOneUse();
            if (ispart)
                operand.set(copyof(&op, operand.get()));
        }
    }
}

/* Note that GROUP uses the value V from outside.  */
void Cutter::addoutside(Group &group, Value v)
{
    if (isa<ShapedType>(v.getType()))
        group.tensors.insert(v);
    else
        group.scalars.insert(v);
}

/* Add OP and all views that it uses to GROUP.  */
void Cutter::pull(Group &group, Operation *op)
{
    llvm::SetVector<Value> used(op->operand_begin(), op->operand_end());
    getUsedValuesDefinedAbove(op->getRegions(), used);

    for (Value v : used) {
        Operation *maker = v.getDefiningOp();

        if (maker && (isview(maker) || isa<linalg::FillOp>(maker)))
            pull(group, maker);
        else if (!maker || !group.members.contains(maker))
            addoutside(group, v);
    }

    group.members.insert(op);
}

Group Cutter::find(Operation *root)
{
    Group group;
    group.root = root;

    if (root->hasOneUse())
        group.tail = dyn_cast<tensor::InsertSliceOp>(*root->user_begin());
    if (group.tail && group.tail.getSource().getDefiningOp() != root)
        group.tail = nullptr;

    /* A reduction moves into the loops that use each of its results once.  */
    if (auto linalg = dyn_cast<linalg::LinalgOp>(root)) {
        for (OpOperand *operand : linalg.getDpsInputOperands()) {
            auto maker = operand->get().getDefiningOp<linalg::GenericOp>();

            if (maker && maker->hasOneUse() && isaligned(linalg, operand) &&
                maker->getBlock() == root->getBlock() &&
                (isgpu || !isproduct(maker)))
                pull(group, maker);
        }
    }

    pull(group, root);

    if (group.tail)
        group.tensors.insert(group.tail.getDest());

    return group;
}

/* Return about how many nanoseconds GROUP takes on one thread.  */
int64_t Cutter::workof(Group &group)
{
    int64_t work = 0;

    for (Operation *op : group.members) {
        int64_t runs = 1, cost = 1;

        if (auto scatter = dyn_cast<ScatterOp>(op)) {
            for (int64_t n : scatter.getSizes())
                runs *= n;
            cost = 16;
        } else if (auto linalg = dyn_cast<linalg::LinalgOp>(op)) {
            for (int64_t n : linalg.getStaticLoopRanges())
                runs *= n;
            for (Operation &x : *linalg.getBlock())
                cost += isa<math::MathDialect>(x.getDialect()) ? 20 : 1;
        } else {
            continue;
        }

        /* Vectors of eight elements, two of them in a cycle.  */
        work += runs * cost / 32 + 1;
    }

    return work;
}

/* Return the tensor of the kernel that GROUP writes to.  */
Value Cutter::outputof(OpBuilder &b, Group &group)
{
    if (group.tail)
        return group.tail.getDest();
    if (auto scatter = dyn_cast<ScatterOp>(group.root))
        return scatter.getDest();

    Value init = cast<linalg::LinalgOp>(group.root).getDpsInits()[0];
    Operation *maker = init.getDefiningOp();

    if (maker && !isa<tensor::EmptyOp, linalg::FillOp>(maker))
        return init;
    if (!maker)
        return init;

    auto type = cast<RankedTensorType>(init.getType());

    return tensor::EmptyOp::create(b, init.getLoc(), type.getShape(),
                                   type.getElementType());
}

/* Return for each of INPUTS whether GROUP only reads the elements at the
   position that it writes.  */
std::vector<char> Cutter::alignments(Group &group,
                                     ArrayRef<Value> inputs)
{
    auto root = dyn_cast<linalg::LinalgOp>(group.root);
    std::vector<char> out;

    auto isfine = [&](OpOperand &use) {
        Operation *user = use.getOwner();

        /* A part is aligned if it is the part that is written.  */
        if (auto part = dyn_cast<tensor::ExtractSliceOp>(user)) {
            return group.tail &&
                   part.getMixedOffsets() == group.tail.getMixedOffsets() &&
                   part.getMixedSizes() == group.tail.getMixedSizes() &&
                   llvm::all_of(part->getUses(), [&](OpOperand &inner) {
                       return inner.getOwner() == group.root &&
                              isaligned(root, &inner);
                   });
        }

        return user == group.root && !group.tail && isaligned(root, &use);
    };

    for (Value v : inputs) {
        bool all = bool(root);

        for (OpOperand &use : v.getUses()) {
            bool inside = false;
            for (Operation *op : group.members)
                inside |= op->isAncestor(use.getOwner());
            if (inside && all)
                all = isfine(use);
        }

        out.push_back(all);
    }

    return out;
}

/* Copy the operations of GROUP to B.  OUT is the tensor to write.  Return the
   result.  */
Value Cutter::fill(OpBuilder &b, Group &group, IRMapping &map, Value out)
{
    Value target = out;

    /* The loops write directly into the part that would be inserted.  */
    if (auto tail = group.tail)
        target = tensor::ExtractSliceOp::create(
            b, tail.getLoc(), tail.getSourceType(), out, tail.getMixedOffsets(),
            tail.getMixedSizes(), tail.getMixedStrides());

    for (Operation *op : group.members)
        b.clone(*op, map);

    /* Start from the memory of the output, and not from a new tensor.  */
    OpOperand *init = nullptr;
    Operation *root = map.lookup(group.root->getResult(0)).getDefiningOp();

    if (auto scatter = dyn_cast<ScatterOp>(root)) {
        init = &scatter.getDestMutable();
    } else {
        init = &cast<linalg::LinalgOp>(root).getDpsInitsMutable()[0];
        if (auto start = init->get().getDefiningOp<linalg::FillOp>()) {
            b.setInsertionPoint(root);
            auto own = cast<linalg::FillOp>(b.clone(*start));
            init->set(own.getResult(0));
            init = &own.getDpsInitsMutable()[0];
            b.setInsertionPointAfter(root);
        }
    }
    init->set(target);

    Value result = map.lookup(group.root->getResult(0));

    if (auto tail = group.tail)
        result = tensor::InsertSliceOp::create(
            b, tail.getLoc(), result, out, tail.getMixedOffsets(),
            tail.getMixedSizes(), tail.getMixedStrides());

    return result;
}

void Cutter::outline(Group &group)
{
    Operation *last = group.tail ? group.tail.getOperation() : group.root;
    Location loc = last->getLoc();
    OpBuilder b(last);

    Value output = outputof(b, group);
    bool keeps = !output.getDefiningOp<tensor::EmptyOp>();

    /* The old elements of the output are its own input only if they are read
       in another way too.  */
    SmallVector<Value> inputs;
    for (Value v : group.tensors) {
        bool isread = v != output || llvm::any_of(v.getUses(), [&](auto &use) {
            for (Operation *op : group.members) {
                if (!op->isAncestor(use.getOwner()))
                    continue;
                auto root = dyn_cast<linalg::LinalgOp>(use.getOwner());
                if (isa<ScatterOp>(use.getOwner()) ||
                    (root && root.isDpsInit(&use)))
                    continue;
                return true;
            }
            return false;
        });
        if (isread)
            inputs.push_back(v);
    }

    SmallVector<Value> args(inputs);
    args.push_back(output);
    llvm::append_range(args, group.scalars);

    std::string name = (kern.getName() + "_" + Twine(count++)).str();
    auto func = func::FuncOp::create(
        loc, name,
        b.getFunctionType(ValueRange(args).getTypes(), output.getType()));
    func.setPrivate();
    func->setAttr(mark::step, b.getUnitAttr());
    func->setAttr(mark::work, b.getI64IntegerAttr(workof(group)));
    kern->getParentOfType<ModuleOp>().push_back(func);

    Block *entry = func.addEntryBlock();
    OpBuilder inner = OpBuilder::atBlockBegin(entry);
    IRMapping map;
    Value out = entry->getArgument(unsigned(inputs.size()));

    /* Reads of the old elements of the output go to the input.  */
    map.map(output, out);
    for (auto [v, arg] : llvm::zip(inputs, entry->getArguments()))
        map.map(v, arg);
    for (auto [v, arg] : llvm::zip(
             group.scalars,
             entry->getArguments().drop_front(inputs.size() + 1)))
        map.map(v, arg);

    Value result = fill(inner, group, map, out);
    func::ReturnOp::create(inner, loc, result);

    auto flags = alignments(group, inputs);
    SmallVector<bool> aligned(flags.begin(), flags.end());

    auto step = StepOp::create(b, loc, output.getType(), name, inputs, output,
                               group.scalars.getArrayRef(), keeps, aligned);
    last->getResult(0).replaceAllUsesWith(step.getResult(0));

    if (group.tail)
        group.tail.erase();
    for (Operation *op : llvm::reverse(group.members)) {
        if (op->use_empty())
            op->erase();
    }
}

void Cutter::cutblock(Block &block)
{
    addcopies(block);

    /* From the end, each operation that is left over is the last of a step.  */
    for (Operation *op = block.empty() ? nullptr : &block.back(); op;) {
        if (isa<linalg::LinalgOp, ScatterOp>(op) && !op->use_empty()) {
            Group group = find(op);

            Operation *last = group.tail ? group.tail.getOperation() : op;
            Operation *next = last->getNextNode();
            outline(group);
            op = next->getPrevNode();
            continue;
        }

        for (Region &region : op->getRegions()) {
            if (isa<scf::ForOp>(op))
                cutblock(region.front());
        }

        op = op->getPrevNode();
    }
}

void Cutter::run()
{
    cutblock(kern.getBody().front());
}

struct Cut : PassWrapper<Cut, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Cut)

    bool isgpu;

    explicit Cut(bool isgpu) : isgpu(isgpu) {}

    StringRef getArgument() const final { return "yo-cut"; }
    StringRef getDescription() const final { return "Cut kernels into steps"; }

    void getDependentDialects(DialectRegistry &r) const final
    {
        r.insert<YoDialect>();
    }

    void runOnOperation() final
    {
        for (auto kern : llvm::to_vector(getOperation().getOps<func::FuncOp>()))
            Cutter(kern, isgpu).run();
    }
};

} // namespace

std::unique_ptr<Pass> newcut(const Target &target)
{
    return std::make_unique<Cut>(target.isgpu);
}

} // namespace yo
