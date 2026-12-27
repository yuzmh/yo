/* The commands of a kernel, and the places in the arena.
   SPDX-License-Identifier: MIT

   Tensors that are not needed at the same time overlap in the arena.  A loop
   that computes a tensor from its own old elements gets two buffers and
   exchanges them, instead of copying one into the other.  */

#include "gen.h"

#include "err.h"
#include "ir.h"

#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

using namespace mlir;

namespace yo {

namespace {

/* Memory of the arena, and the commands between which it is in use.  */
struct Life {
    uint64_t size;
    size_t first, last;
    uint64_t offset = 0;
};

/* Writes the commands of a kernel.  */
class Planner {
public:
    Planner(func::FuncOp func, Program &p) : func(func), p(p) {}

    int run();

private:
    func::FuncOp func;
    Program &p;

    llvm::DenseMap<Value, uint32_t> slots;
    llvm::DenseMap<Value, uint32_t> depths;
    std::vector<Life> spans;

    /* For each slot in the arena, its block, and -1 for others.  */
    std::vector<int> spanof;

    /* Slots that exchange their memory, as pairs.  */
    std::vector<std::pair<uint32_t, uint32_t>> pairs;

    static uint64_t sizeof_(Value v);
    uint32_t newslot(Origin origin, uint64_t value, int block);
    int newspan(uint64_t size);
    uint32_t newblock(uint64_t size);
    Command &add(Verb verb, uint32_t a = 0, uint32_t b = 0);
    void copy(uint32_t from, uint32_t to, uint64_t size);

    int visit(Block &block, uint32_t depth);
    int visitstep(StepOp op);
    int visitconstant(memref::GetGlobalOp op);
    int visitloop(scf::ForOp op, uint32_t depth);
    bool isfree(Value v, scf::ForOp loop);
    void turn(scf::ForOp op, ArrayRef<uint32_t> now);

    void use(uint32_t slot, size_t at);
    void findlives();
    void assign();
};

uint64_t Planner::sizeof_(Value v)
{
    auto type = cast<MemRefType>(v.getType());
    uint64_t bits = uint64_t(type.getNumElements()) *
                    roomof(type.getElementType());

    return llvm::divideCeil(bits, 8);
}

uint32_t Planner::newslot(Origin origin, uint64_t value, int block)
{
    p.slots.push_back({origin, 0, value});
    spanof.push_back(block);

    return uint32_t(p.slots.size() - 1);
}

/* Return the number of a new span for SIZE bytes.  Memory that is exchanged
   with an argument has to live as long as the argument is in use, so that this
   gets a span without bytes.  */
int Planner::newspan(uint64_t size)
{
    spans.push_back({llvm::alignTo(size, 64), SIZE_MAX, 0});

    return int(spans.size()) - 1;
}

uint32_t Planner::newblock(uint64_t size)
{
    return newslot(Origin::Arena, 0, newspan(size));
}

Command &Planner::add(Verb verb, uint32_t a, uint32_t b)
{
    Command &c = p.commands.emplace_back();

    c.verb = verb;
    c.a = a;
    c.b = b;

    return c;
}

void Planner::copy(uint32_t from, uint32_t to, uint64_t size)
{
    Command &c = add(Verb::Copy, from, to);

    c.size = size;
    if (p.slots[to].origin == Origin::Argument)
        p.slots[to].written = 1;
}

int Planner::visitstep(StepOp op)
{
    auto step = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
        op, op.getCalleeAttr());
    Command &c = add(Verb::Step, uint32_t(p.names.size()));

    p.names.push_back(op.getCallee().str());
    c.extent.work = step->getAttrOfType<IntegerAttr>(mark::work).getInt();
    c.extent.units = step->getAttrOfType<IntegerAttr>(mark::units).getInt();

    uint32_t output = slots.at(op.getOutputs()[0]);
    for (auto [i, v] : llvm::enumerate(op.getInputs())) {
        uint32_t slot = slots.at(v);
        if (slot == output)
            step.setArgAttr(unsigned(i), mark::same,
                            UnitAttr::get(op.getContext()));
        c.slots.push_back(slot);
    }
    for (Value v : op.getOutputs()) {
        uint32_t slot = slots.at(v);
        c.slots.push_back(slot);
        p.slots[slot].written = 1;
    }
    for (Value v : op.getScalars())
        c.loops.push_back(depths.at(v));

    return 0;
}

int Planner::visitconstant(memref::GetGlobalOp op)
{
    auto global = SymbolTable::lookupNearestSymbolFrom<memref::GlobalOp>(
        op, op.getNameAttr());
    auto all = cast<DenseElementsAttr>(*global.getInitialValue());
    unsigned bits = all.getElementType().getIntOrFloatBitWidth();
    unsigned room = roomof(all.getElementType());

    p.constants.resize(llvm::alignTo(p.constants.size(), 64));
    uint64_t start = p.constants.size();
    p.constants.resize(start + sizeof_(op));

    size_t i = 0;
    for (Attribute x : all.getValues<Attribute>()) {
        auto real = dyn_cast<FloatAttr>(x);
        APInt value = real ? real.getValue().bitcastToAPInt()
                           : cast<IntegerAttr>(x).getValue();
        size_t at = i++ * room;

        for (unsigned done = 0; done < bits; done += 8) {
            unsigned count = std::min(bits, 8u);
            uint64_t byte = value.extractBitsAsZExtValue(count, done);
            p.constants[start + (at + done) / 8] |= char(byte << at % 8);
        }
    }

    slots[op] = newslot(Origin::Constant, start, -1);

    return 0;
}

/* Return the memory that V is, without the casts of its type.  */
Value strip(Value v)
{
    while (auto cast = v.getDefiningOp<memref::CastOp>())
        v = cast.getSource();

    return v;
}

/* Add the operations that use the memory V to OUT.  */
void adduses(Value v, SmallVectorImpl<Operation *> &out)
{
    for (Operation *user : v.getUsers()) {
        if (auto cast = dyn_cast<memref::CastOp>(user))
            adduses(cast, out);
        else
            out.push_back(user);
    }
}

/* Return whether nobody needs the elements of V after LOOP has begun with
   them, and the memory may be written.  */
bool Planner::isfree(Value v, scf::ForOp loop)
{
    Block *block = loop->getBlock();
    SmallVector<Operation *> users;

    v = strip(v);
    adduses(v, users);

    /* A loop around this one would need the elements again.  */
    if (v.getParentBlock() != block)
        return false;

    Operation *next = nullptr;
    for (Operation *user : users) {
        Operation *here = block->findAncestorOpInBlock(*user);

        if (user == loop || (here != loop && here->isBeforeInBlock(loop)))
            continue;
        if (user != here)
            return false;
        if (!next || user->isBeforeInBlock(next))
            next = user;
    }

    /* The first use after the loop has to overwrite all elements.  */
    if (next) {
        auto copy = dyn_cast<memref::CopyOp>(next);
        return copy && strip(copy.getTarget()) == v &&
               strip(copy.getSource()) != v;
    }

    /* An argument may only be written if the kernel stores into it.  */
    return !isa<BlockArgument>(v) || block != &func.front();
}

/* At the end of an iteration of OP, let the slots NOW of its values point to
   what the iteration yielded.  */
void Planner::turn(scf::ForOp op, ArrayRef<uint32_t> now)
{
    /* The slot that has the memory which slot I had before.  */
    llvm::DenseMap<uint32_t, uint32_t> where;
    auto placeof = [&](uint32_t slot) {
        auto it = where.find(slot);
        return it == where.end() ? slot : it->second;
    };

    llvm::SmallDenseSet<uint32_t> taken;
    SmallVector<std::pair<unsigned, uint32_t>> copies;

    for (auto [i, v] : llvm::enumerate(op.getYieldedValues())) {
        uint32_t next = slots.at(v);
        Operation *maker = v.getDefiningOp();
        bool inside = maker ? op->isProperAncestor(maker)
                            : llvm::is_contained(now, next);

        if (!inside || !taken.insert(next).second) {
            copies.push_back({unsigned(i), next});
            continue;
        }

        uint32_t from = placeof(next), to = now[i];
        if (from == to)
            continue;

        add(Verb::Swap, from, to);
        pairs.push_back({from, to});

        /* The memory that was in TO is in FROM now.  */
        uint32_t other = to;
        for (auto &entry : where) {
            if (entry.second == to)
                other = entry.first;
        }
        where[next] = to;
        where[other] = from;
    }

    for (auto [i, next] : copies)
        copy(placeof(next), now[i], sizeof_(op.getInitArgs()[i]));
}

int Planner::visitloop(scf::ForOp op, uint32_t depth)
{
    IntegerAttr lower, upper;
    matchPattern(op.getLowerBound(), m_Constant(&lower));
    matchPattern(op.getUpperBound(), m_Constant(&upper));

    SmallVector<uint32_t> now;
    for (auto [init, arg] :
         llvm::zip(op.getInitArgs(), op.getRegionIterArgs())) {
        uint32_t old = slots.at(init);
        uint32_t slot;

        if (!isfree(init, op)) {
            slot = newblock(sizeof_(init));
            copy(old, slot, sizeof_(init));
        } else if (llvm::is_contained(func.getArguments(), strip(init))) {
            /* The slot of the argument itself never changes.  */
            slot = newslot(Origin::Argument, p.slots[old].value,
                           newspan(0));
            p.slots[old].written = p.slots[slot].written = 1;
        } else {
            slot = old;
        }

        now.push_back(slot);
        slots[arg] = slot;
    }

    depths[op.getInductionVar()] = depth;
    add(Verb::Loop).size = uint64_t(upper.getInt() - lower.getInt());

    if (visit(*op.getBody(), depth + 1))
        return -1;

    turn(op, now);
    add(Verb::End);

    for (auto [result, slot] : llvm::zip(op.getResults(), now))
        slots[result] = slot;

    return 0;
}

int Planner::visit(Block &block, uint32_t depth)
{
    for (Operation &op : block.without_terminator()) {
        int bad = 0;

        if (auto step = dyn_cast<StepOp>(op))
            bad = visitstep(step);
        else if (auto loop = dyn_cast<scf::ForOp>(op))
            bad = visitloop(loop, depth);
        else if (auto constant = dyn_cast<memref::GetGlobalOp>(op))
            bad = visitconstant(constant);
        else if (auto memory = dyn_cast<memref::AllocOp>(op))
            slots[memory] = newblock(sizeof_(memory));
        else if (auto move = dyn_cast<memref::CopyOp>(op))
            copy(slots.at(move.getSource()), slots.at(move.getTarget()),
                 sizeof_(move.getSource()));
        else if (auto cast = dyn_cast<memref::CastOp>(op))
            slots[cast] = slots.at(cast.getSource());
        else if (!isa<arith::ConstantOp>(op))
            bad = yo_fail("internal: %s is left in a kernel",
                          op.getName().getStringRef().str().c_str());

        if (bad)
            return -1;
    }

    return 0;
}

/* Note that command AT uses SLOT.  */
void Planner::use(uint32_t slot, size_t at)
{
    if (spanof[slot] < 0)
        return;

    Life &block = spans[size_t(spanof[slot])];
    block.first = std::min(block.first, at);
    block.last = std::max(block.last, at);
}

/* Find out when each block is in use.  */
void Planner::findlives()
{
    std::vector<size_t> begins;
    std::vector<std::pair<size_t, size_t>> loops;

    for (size_t i = 0; i < p.commands.size(); i++) {
        const Command &c = p.commands[i];

        if (c.verb == Verb::Loop)
            begins.push_back(i);
        if (c.verb == Verb::End) {
            loops.push_back({begins.back(), i});
            begins.pop_back();
        }
        if (c.verb == Verb::Copy || c.verb == Verb::Swap) {
            use(c.a, i);
            use(c.b, i);
        }
        for (uint32_t slot : c.slots)
            use(slot, i);
    }

    /* Blocks that are exchanged live as long as each other, and in all
       iterations of the loop.  What enters or leaves a loop also stays for all
       of it.  Repeat this until nothing changes.  */
    for (bool again = true; again;) {
        again = false;

        auto widen = [&](Life &block, size_t first, size_t last) {
            if (block.first <= first && block.last >= last)
                return;
            block.first = std::min(block.first, first);
            block.last = std::max(block.last, last);
            again = true;
        };

        for (auto [begin, end] : loops) {
            for (Life &block : spans) {
                bool before = block.first < begin && block.last >= begin;
                bool after = block.first <= end && block.last > end;
                if ((before || after) && block.first <= end)
                    widen(block, begin, end);
            }

            for (size_t i = begin; i < end; i++) {
                const Command &c = p.commands[i];
                if (c.verb != Verb::Swap)
                    continue;
                for (uint32_t slot : {c.a, c.b}) {
                    if (spanof[slot] >= 0)
                        widen(spans[size_t(spanof[slot])], begin, end);
                }
            }
        }

        for (auto [a, b] : pairs) {
            if (spanof[a] < 0 || spanof[b] < 0)
                continue;
            Life &x = spans[size_t(spanof[a])];
            Life &y = spans[size_t(spanof[b])];
            widen(x, y.first, y.last);
            widen(y, x.first, x.last);
        }
    }
}

/* Give each block an offset.  Large spans come first, and each takes the
   smallest gap that is free as long as it lives.  */
void Planner::assign()
{
    std::vector<Life *> order;
    for (Life &block : spans) {
        if (block.size && block.first != SIZE_MAX)
            order.push_back(&block);
    }
    llvm::stable_sort(order, [](Life *a, Life *b) {
        return a->size > b->size;
    });

    std::vector<Life *> placed;
    for (Life *block : order) {
        uint64_t best = 0, bestgap = UINT64_MAX, end = 0;

        for (Life *other : placed) {
            if (other->last < block->first || other->first > block->last)
                continue;
            uint64_t gap = other->offset > end ? other->offset - end : 0;
            if (gap >= block->size && gap < bestgap) {
                best = end;
                bestgap = gap;
            }
            end = std::max(end, other->offset + other->size);
        }

        block->offset = bestgap == UINT64_MAX ? end : best;
        p.arena = std::max(p.arena, block->offset + block->size);

        auto after = llvm::partition_point(
            placed, [&](Life *x) { return x->offset < block->offset; });
        placed.insert(after, block);
    }

    for (size_t i = 0; i < p.slots.size(); i++) {
        if (p.slots[i].origin == Origin::Arena)
            p.slots[i].value = spans[size_t(spanof[i])].offset;
    }
}

int Planner::run()
{
    for (auto [i, arg] : llvm::enumerate(func.getArguments()))
        slots[arg] = newslot(Origin::Argument, i, -1);

    if (visit(func.getBody().front(), 0))
        return -1;

    findlives();
    assign();

    return 0;
}

} // namespace

int writeplan(func::FuncOp func, Program &p)
{
    return Planner(func, p).run();
}

} // namespace yo
