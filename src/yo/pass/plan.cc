/* plan.cc - Commands and the arena.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   Tensors that are not needed at the same time overlap in the arena.  A loop
   that computes a tensor from its own old elements gets two buffers and
   exchanges them, instead of copying one into the other.  */

#include "ir/ir.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "pass/pass.h"
#include "pass/shapes.h"

using namespace mlir;

namespace yo
{

namespace
{

/* The bytes of memory, or the bits without its dynamic lengths, and these.  */
struct memory_size
{
    uint64_t size;
    SmallVector<int64_t, 2> lengths;
};

/* Writes the commands of a kernel.  */
class planner
{
  public:
    planner (func::FuncOp func, const yo_target_t &target, draft &d)
        : func (func), target (target), d (d)
    {
    }

    LogicalResult run ();

  private:
    func::FuncOp func;
    const yo_target_t &target;
    draft &d;

    llvm::DenseMap<Value, uint32_t> slots;
    llvm::DenseMap<Value, uint32_t> depths;
    llvm::DenseMap<Value, uint32_t> flags;

    /* The live range of each slot, or -1 for memory that is not in the
       arena.  */
    SmallVector<int32_t> range_of;

    /* Slots that exchange their memory, as pairs.  */
    SmallVector<std::pair<uint32_t, uint32_t>> pairs;

    memory_size get_size (Value v);
    uint32_t create_slot (yo_origin origin, uint64_t val, int32_t range = -1);
    int32_t create_range (memory_size size);

    uint32_t
    create_block (memory_size size)
    {
        return create_slot (yo_fromarena, 0, create_range (std::move (size)));
    }

    yo_cmd_t &add (yo_cmdkind kind, uint32_t a = 0, uint32_t b = 0);
    void set_size (yo_cmd_t &c, const memory_size &size);

    void
    copy (uint32_t from, uint32_t to, const memory_size &size)
    {
        set_size (add (yo_cmdcopy, from, to), size);
    }

    LogicalResult visit (Block &blk, uint32_t depth);
    void visit_copy (memref::CopyOp op);
    void visit_select (arith::SelectOp op);
    void visit_step (StepOp op);
    void visit_constant (memref::GetGlobalOp op);
    LogicalResult visit_loop (scf::ForOp op, uint32_t depth);
    LogicalResult visit_if (scf::IfOp op, uint32_t depth);

    uint32_t
    get_flag (Value v)
    {
        return v ? flags.at (v) : yo_noflag;
    }

    bool is_free (Value v, scf::ForOp loop);
    void turn (scf::ForOp op, ArrayRef<uint32_t> now);

    yo_range_t *get_range (uint32_t slot);
    void use (uint32_t slot, uint32_t at);
    void find_live_ranges ();
    void assign ();
};

memory_size
planner::get_size (Value v)
{
    auto ty = cast<MemRefType> (v.getType ());
    memory_size out = { get_storage_width (ty.getElementType ()), {} };

    for (OpFoldResult n : find_lengths (v))
    {
        if (auto number = getConstantIntValue (n))
            out.size *= uint64_t (*number);
        else
            out.lengths.push_back (get_length_of (cast<Value> (n)));
    }

    if (out.lengths.empty ())
        out.size = llvm::divideCeil (out.size, 8);

    return out;
}

uint32_t
planner::create_slot (yo_origin origin, uint64_t val, int32_t range)
{
    d.slots.push_back ({ uint64_t (origin), val });

    range_of.push_back (range);

    return uint32_t (d.slots.size () - 1);
}

/* Return the number of a new range for SIZE bytes.  Memory that is
   exchanged with an argument has to live as long as the argument is in
   use, so that this gets a range without bytes.  */
int32_t
planner::create_range (memory_size size)
{
    if (size.lengths.empty ())
        size.size = llvm::alignTo (size.size, yo_align);

    d.ranges.push_back ({ size.size, 0, UINT32_MAX, 0,
                          uint32_t (d.words.size ()),
                          uint32_t (size.lengths.size ()) });

    llvm::append_range (d.words, size.lengths);

    return int32_t (d.ranges.size () - 1);
}

yo_cmd_t &
planner::add (yo_cmdkind kind, uint32_t a, uint32_t b)
{
    yo_cmd_t &c = d.cmds.emplace_back ();

    c = {};
    c.kind = kind;
    c.a = a;
    c.b = b;
    c.words = uint32_t (d.words.size ());

    return c;
}

/* Set the size of the copy C, which was just added.  */
void
planner::set_size (yo_cmd_t &c, const memory_size &size)
{
    c.size = int64_t (size.size);
    c.words = uint32_t (d.words.size ());
    c.nlens = uint32_t (size.lengths.size ());
    llvm::append_range (d.words, size.lengths);
}

void
planner::visit_step (StepOp op)
{
    auto step = SymbolTable::lookupNearestSymbolFrom<func::FuncOp> (
        op, op.getCalleeAttr ());

    yo_cmd_t &c = add (yo_cmdstep, uint32_t (d.steps.size ()));

    d.steps.push_back (op.getCallee ());
    c.work = step->getAttrOfType<IntegerAttr> (mark::work).getInt ();
    c.size = step->getAttrOfType<IntegerAttr> (mark::units).getInt ();
    c.nslots = op.getInputs ().size () + op.getOutputs ().size ();
    c.nnums = op.getScalars ().size ();
    c.most = 96;

    uint32_t output = slots.at (op.getOutputs ()[0]);

    for (auto [i, v] : llvm::enumerate (op.getInputs ()))
    {
        if (slots.at (v) == output)
            step.setArgAttr (unsigned (i), mark::same,
                             UnitAttr::get (op.getContext ()));

        d.words.push_back (slots.at (v));
    }

    for (Value v : op.getOutputs ())
        d.words.push_back (slots.at (v));

    for (Value v : op.getScalars ())
    {
        auto depth = depths.find (v);
        bool is_loop = depth != depths.end ();

        d.words.push_back (is_loop ? yo_numloop : yo_numlen);
        d.words.push_back (is_loop ? depth->second : get_length_of (v));
    }

    auto units = step->getAttrOfType<DenseI64ArrayAttr> (mark::unit_terms);

    if (units)
    {
        ++c.nnums;
        d.words.append ({ yo_numunits, 0 });
    }

    if (auto terms = step->getAttrOfType<DenseI64ArrayAttr> (mark::work_terms))
    {
        c.nwork = uint32_t (terms.size ());
        llvm::append_range (d.words, terms.asArrayRef ());
    }

    if (auto most = step->getAttrOfType<IntegerAttr> (mark::most_units))
        c.most = most.getInt ();

    for (int64_t i = 0; units && i < units.size (); i += 2)
    {
        ++c.nunits;
        d.words.push_back (
            get_length_of (op->getOperand (unsigned (units[i]))));

        d.words.push_back (units[i + 1]);
    }
}

void
planner::visit_constant (memref::GetGlobalOp op)
{
    auto global = SymbolTable::lookupNearestSymbolFrom<memref::GlobalOp> (
        op, op.getNameAttr ());

    auto all = cast<DenseElementsAttr> (*global.getInitialValue ());
    unsigned bits = all.getElementType ().getIntOrFloatBitWidth ();
    unsigned room = get_storage_width (all.getElementType ());

    size_t start = llvm::alignTo (d.data.size (), yo_align);

    d.data.resize (start + get_size (op).size);

    size_t i = 0;

    for (Attribute x : all.getValues<Attribute> ())
    {
        auto real = dyn_cast<FloatAttr> (x);
        APInt val = real ? real.getValue ().bitcastToAPInt ()
                         : cast<IntegerAttr> (x).getValue ();

        size_t at = i++ * room;

        for (unsigned done = 0; done < bits; done += 8)
        {
            unsigned count = std::min (bits, 8u);
            uint64_t byte = val.extractBitsAsZExtValue (count, done);

            d.data[start + (at + done) / 8] |= char (byte << at % 8);
        }
    }

    slots[op] = create_slot (yo_fromdata, start);
}

/* Return the memory that V is, without the casts of its type.  */
Value
strip (Value v)
{
    while (auto cast = v.getDefiningOp<memref::CastOp> ())
        v = cast.getSource ();

    return v;
}

/* Add the operations that use the memory V to OUT.  */
void
add_uses (Value v, SmallVectorImpl<Operation *> &out)
{
    for (Operation *user : v.getUsers ())
    {
        if (auto cast = dyn_cast<memref::CastOp> (user))
            add_uses (cast, out);
        else
            out.push_back (user);
    }
}

/* Return whether nobody needs the elements of V after LOOP has begun with
   them, and the memory may be written.  */
bool
planner::is_free (Value v, scf::ForOp loop)
{
    Block *blk = loop->getBlock ();
    SmallVector<Operation *> users;

    v = strip (v);
    add_uses (v, users);

    /* A loop around this one would need the elements again.  */
    if (v.getParentBlock () != blk)
        return false;

    Operation *next = nullptr;

    for (Operation *user : users)
    {
        Operation *here = blk->findAncestorOpInBlock (*user);

        if (user == loop || (here != loop && here->isBeforeInBlock (loop)))
            continue;

        if (user != here)
            return false;

        if (!next || user->isBeforeInBlock (next))
            next = user;
    }

    /* The first use after the loop has to overwrite all elements.  */
    if (next)
    {
        auto copy = dyn_cast<memref::CopyOp> (next);

        return copy && strip (copy.getTarget ()) == v
               && strip (copy.getSource ()) != v;
    }

    /* An argument may only be written if the kernel stores into it.  */
    return !isa<BlockArgument> (v) || blk != &func.front ();
}

/* At the end of an iteration of OP, let the slots NOW of its values point
   to what the iteration yielded.  */
void
planner::turn (scf::ForOp op, ArrayRef<uint32_t> now)
{
    /* The slot that has the memory which slot I had before.  */
    llvm::DenseMap<uint32_t, uint32_t> where;
    auto place_of = [&] (uint32_t slot)
    {
        auto it = where.find (slot);

        return it == where.end () ? slot : it->second;
    };

    llvm::SmallDenseSet<uint32_t> taken;
    SmallVector<std::pair<unsigned, uint32_t>> copies;

    for (auto [i, v] : llvm::enumerate (op.getYieldedValues ()))
    {
        uint32_t next = slots.at (v);
        Operation *maker = v.getDefiningOp ();
        bool inside = maker ? op->isProperAncestor (maker)
                            : llvm::is_contained (now, next);

        if (!inside || !taken.insert (next).second)
        {
            copies.push_back ({ unsigned (i), next });

            continue;
        }

        uint32_t from = place_of (next), to = now[i];

        if (from == to)
            continue;

        add (yo_cmdswap, from, to);
        pairs.push_back ({ from, to });

        /* The memory that was in To is in From now.  */
        uint32_t other = to;

        for (auto &entry : where)
        {
            if (entry.second == to)
                other = entry.first;
        }

        where[next] = to;
        where[other] = from;
    }

    for (auto [i, next] : copies)
        copy (place_of (next), now[i], get_size (op.getInitArgs ()[i]));
}

LogicalResult
planner::visit_loop (scf::ForOp op, uint32_t depth)
{
    IntegerAttr lower, upper;

    matchPattern (op.getLowerBound (), m_Constant (&lower));
    matchPattern (op.getUpperBound (), m_Constant (&upper));

    SmallVector<uint32_t> now;

    for (auto [init, arg] :
         llvm::zip (op.getInitArgs (), op.getRegionIterArgs ()))
    {
        uint32_t old = slots.at (init);
        uint32_t slot;

        if (!is_free (init, op))
        {
            slot = create_block (get_size (init));
            copy (old, slot, get_size (init));
        }
        else if (llvm::is_contained (func.getArguments (), strip (init)))
        {
            /* The slot of the argument itself never changes.  */
            slot = create_slot (yo_fromarg, d.slots[old].value,
                                create_range ({ 0, {} }));
        }
        else
        {
            slot = old;
        }

        now.push_back (slot);
        slots[arg] = slot;
    }

    depths[op.getInductionVar ()] = depth;
    WhileOp repeat;

    for (auto x : op.getBody ()->getOps<WhileOp> ())
        repeat = x;

    add (yo_cmdloop, repeat ? get_flag (repeat.getFirst ()) : yo_noflag).size
        = upper.getInt () - lower.getInt ();

    size_t begin = d.cmds.size ();

    if (failed (visit (*op.getBody (), depth + 1)))
        return failure ();

    turn (op, now);
    d.cmds[begin - 1].b = uint32_t (d.cmds.size () - begin);
    add (yo_cmdend, repeat ? get_flag (repeat.getNext ()) : yo_noflag);

    for (auto [result, slot] : llvm::zip (op.getResults (), now))
        slots[result] = slot;

    return success ();
}

/* Run one of two blocks.  Its values either have the same memory in both,
   or go to a new block of memory: by an exchange if the block of commands
   made them, and else by a copy.  */
LogicalResult
planner::visit_if (scf::IfOp op, uint32_t depth)
{
    size_t begin = d.cmds.size ();

    add (yo_cmdif, get_flag (op.getCondition ()));

    if (failed (visit (*op.thenBlock (), depth)))
        return failure ();

    size_t middle = d.cmds.size ();
    bool has_else = !op.getElseRegion ().empty ();

    if (has_else && failed (visit (*op.elseBlock (), depth)))
        return failure ();

    /* The commands that make the results, for each of the blocks.  */
    SmallVector<yo_cmd_t> moves[2];
    llvm::SmallDenseSet<uint32_t> taken;
    auto settle = [&] (unsigned block, Value v, uint32_t to)
    {
        uint32_t from = slots.at (v);
        Operation *maker = strip (v).getDefiningOp ();
        bool swaps = maker && op->isProperAncestor (maker)
                     && d.slots[from].origin != yo_fromdata
                     && taken.insert (from).second;

        yo_cmd_t c = {};

        c.kind = swaps ? yo_cmdswap : yo_cmdcopy;
        c.a = from;
        c.b = to;

        if (swaps)
            pairs.push_back ({ from, to });
        else
            set_size (c, get_size (v));

        /* Copies come first, while all values are still in their own slots.  */
        moves[block].insert (
            swaps ? moves[block].end () : moves[block].begin (), c);
    };

    for (OpResult result : op.getResults ())
    {
        Value then = op.thenYield ().getOperand (result.getResultNumber ());
        Value other = op.elseYield ().getOperand (result.getResultNumber ());

        if (slots.at (then) == slots.at (other))
        {
            slots[result] = slots.at (then);
            continue;
        }

        uint32_t to = create_block (get_size (result));

        settle (0, then, to);
        settle (1, other, to);
        slots[result] = to;
    }

    /* The number of commands to pass over does not count from the start, so
       that those of the second block may still move.  */
    llvm::append_range (d.cmds, moves[1]);
    size_t rest = d.cmds.size () - middle;

    if (rest)
    {
        yo_cmd_t other = {};

        other.kind = yo_cmdelse;
        other.size = int64_t (rest);
        moves[0].push_back (other);
    }

    d.cmds.insert (d.cmds.begin () + ptrdiff_t (middle), moves[0].begin (),
                   moves[0].end ());

    d.cmds[begin].size = int64_t (middle + moves[0].size () - begin - 1);

    return success ();
}

/* Return the parts of memory of type TY outside of BOX, which has offsets
   and then sizes.  Return nothing if there are too many.  */
SmallVector<int64_t>
get_pieces_outside (MemRefType ty, ArrayRef<int64_t> box)
{
    constexpr size_t most = 4096;
    unsigned bits = get_storage_width (ty.getElementType ());
    ArrayRef<int64_t> shape = ty.getShape ();

    if (bits < 8 || !ty.hasStaticShape () || box.size () != 2 * shape.size ())
        return {};

    /* Of the elements that are inside in all dimensions before Dim, take
       those that are outside in this one, with everything behind.  */
    SmallVector<int64_t> pieces;
    SmallVector<uint64_t> starts = { 0 };
    uint64_t bytes = uint64_t (ty.getNumElements ()) * bits / 8;

    for (auto [dim, size] : llvm::enumerate (shape))
    {
        uint64_t first = uint64_t (box[dim]),
                 inside = uint64_t (box[dim + shape.size ()]);

        uint64_t row = bytes, gap = bytes / uint64_t (size);
        uint64_t after = (uint64_t (size) - first - inside) * gap;

        bytes = gap;

        /* Rows at the same distance are one piece.  */
        SmallVector<uint64_t> heads;
        uint64_t count = 1;

        if (dim)
        {
            count = uint64_t (box[dim - 1 + shape.size ()]);

            for (size_t i = 0; i < starts.size (); i += count)
                heads.push_back (starts[i]);
        }
        else
        {
            heads = starts;
        }

        for (uint64_t head : heads)
        {
            if (first)
                pieces.append ({ int64_t (head), int64_t (first * gap),
                                 int64_t (row), int64_t (count) });

            if (after)
                pieces.append ({ int64_t (head + (first + inside) * gap),
                                 int64_t (after), int64_t (row),
                                 int64_t (count) });
        }

        SmallVector<uint64_t> next;

        if (dim + 1 < shape.size ())
        {
            if (starts.size () * inside > (1 << 16)
                || pieces.size () > 4 * most)
                return {};

            for (uint64_t start : starts)
            {
                for (uint64_t i = 0; i < inside; ++i)
                    next.push_back (start + (first + i) * gap);
            }
        }

        starts = std::move (next);
    }

    return pieces;
}

void
planner::visit_copy (memref::CopyOp op)
{
    uint32_t from = slots.at (op.getSource ()), to = slots.at (op.getTarget ());

    if (from == to)
        return;

    copy (from, to, get_size (op.getSource ()));

    /* What the next step replaces does not have to be copied.  A GPU copies
       all of it faster than many parts.  */
    auto step = dyn_cast_or_null<StepOp> (op->getNextNode ());

    if (target.isgpu || !step || step.getOutputs ()[0] != op.getTarget ()
        || llvm::is_contained (step.getInputs (), op.getTarget ()))
        return;

    auto func = SymbolTable::lookupNearestSymbolFrom<func::FuncOp> (
        step, step.getCalleeAttr ());

    auto box = func->getAttrOfType<DenseI64ArrayAttr> (mark::box);

    if (!box)
        return;

    SmallVector<int64_t> pieces = get_pieces_outside (
        cast<MemRefType> (op.getTarget ().getType ()), box.asArrayRef ());

    d.cmds.back ().npieces = uint32_t (pieces.size () / 4);
    llvm::append_range (d.words, pieces);
}

/* MLIR makes this of conditions with empty blocks.  */
void
planner::visit_select (arith::SelectOp op)
{
    memory_size size = get_size (op);
    uint32_t to = create_block (size);

    add (yo_cmdif, get_flag (op.getCondition ())).size = 2;
    copy (slots.at (op.getTrueValue ()), to, size);
    add (yo_cmdelse).size = 1;
    copy (slots.at (op.getFalseValue ()), to, size);
    slots[op] = to;
}

LogicalResult
planner::visit (Block &blk, uint32_t depth)
{
    for (Operation &op : blk.without_terminator ())
    {
        LogicalResult result = success ();

        if (auto step = dyn_cast<StepOp> (op))
            visit_step (step);
        else if (auto loop = dyn_cast<scf::ForOp> (op))
            result = visit_loop (loop, depth);
        else if (auto branch = dyn_cast<scf::IfOp> (op))
            result = visit_if (branch, depth);
        else if (auto test = dyn_cast<TestOp> (op))
            add (yo_cmdtest, slots.at (test.getSource ()),
                 flags[test] = d.nflags++);
        else if (auto constant = dyn_cast<memref::GetGlobalOp> (op))
            visit_constant (constant);
        else if (auto memory = dyn_cast<memref::AllocOp> (op))
            slots[memory] = create_block (get_size (memory));
        else if (auto move = dyn_cast<memref::CopyOp> (op))
            visit_copy (move);
        else if (auto cast = dyn_cast<memref::CastOp> (op))
            slots[cast] = slots.at (cast.getSource ());
        else if (auto pick = dyn_cast<arith::SelectOp> (op))
            visit_select (pick);
        else if (!isa<arith::ConstantOp, WhileOp> (op))
            result = op.emitError ("is left in a kernel");

        if (failed (result))
            return failure ();
    }

    return success ();
}

/* Return the live range of SLOT, or null if it is not in the arena.  */
yo_range_t *
planner::get_range (uint32_t slot)
{
    return range_of[slot] < 0 ? nullptr : &d.ranges[size_t (range_of[slot])];
}

/* Note that command AT uses SLOT.  */
void
planner::use (uint32_t slot, uint32_t at)
{
    if (yo_range_t *r = get_range (slot))
    {
        r->first = std::min (r->first, at);
        r->last = std::max (r->last, at);
    }
}

/* Find out when each block is in use.  */
void
planner::find_live_ranges ()
{
    SmallVector<std::pair<uint32_t, uint32_t>> loops;

    for (auto [at, c] : llvm::enumerate (d.cmds))
    {
        uint32_t i = uint32_t (at);

        if (c.kind == yo_cmdloop)
            loops.push_back ({ i, i + c.b + 1 });

        if (c.kind == yo_cmdcopy || c.kind == yo_cmdswap
            || c.kind == yo_cmdtest)
            use (c.a, i);

        if (c.kind == yo_cmdcopy || c.kind == yo_cmdswap)
            use (c.b, i);

        for (uint32_t j = 0; j < c.nslots; ++j)
            use (uint32_t (d.words[c.words + j]), i);
    }

    /* Blocks that are exchanged live as long as each other, and in all
       iterations of the loop.  What enters or leaves a loop also stays for
       all of it.  Repeat this until nothing changes.  */
    for (bool again = true; again;)
    {
        again = false;
        auto widen = [&] (yo_range_t *r, uint32_t first, uint32_t last)
        {
            if (!r || (r->first <= first && r->last >= last))
                return;

            r->first = std::min (r->first, first);
            r->last = std::max (r->last, last);
            again = true;
        };

        for (auto [begin, end] : loops)
        {
            for (yo_range_t &r : d.ranges)
            {
                bool enters = r.first < begin && r.last >= begin;
                bool leaves = r.first <= end && r.last > end;

                if (enters || leaves)
                    widen (&r, begin, end);
            }

            for (uint32_t i = begin; i < end; ++i)
            {
                if (d.cmds[i].kind == yo_cmdswap)
                {
                    widen (get_range (d.cmds[i].a), begin, end);
                    widen (get_range (d.cmds[i].b), begin, end);
                }
            }
        }

        for (auto [a, b] : pairs)
        {
            yo_range_t *x = get_range (a), *y = get_range (b);

            if (x && y)
            {
                widen (x, y->first, y->last);
                widen (y, x->first, x->last);
            }
        }
    }
}

/* Place the blocks, or leave that to the launch if it has to find lengths.  */
void
planner::assign ()
{
    d.isopen = func->hasAttr (mark::sizes);

    if (auto derived = func->getAttrOfType<DenseI64ArrayAttr> (mark::derived))
    {
        for (ArrayRef<int64_t> x = derived; !x.empty (); x = x.drop_front (4))
            d.derived.push_back ({ x[0], x[1], x[2], x[3] });
    }

    if (!d.isopen)
        d.tmp = yo_place (d.ranges.data (), uint32_t (d.ranges.size ()));

    for (auto [slot, range] : llvm::zip (d.slots, range_of))
    {
        if (slot.origin == yo_fromarena)
            slot.value
                = d.isopen ? uint64_t (range) : d.ranges[size_t (range)].at;
    }

    if (!d.isopen)
        d.ranges.clear ();
}

LogicalResult
planner::run ()
{
    resolve_lengths (func);

    for (auto [i, arg] : llvm::enumerate (func.getArguments ()))
    {
        if (isa<MemRefType> (arg.getType ()))
            slots[arg] = create_slot (yo_fromarg, i);
    }

    if (failed (visit (func.getBody ().front (), 0)))
        return failure ();

    find_live_ranges ();
    assign ();

    return success ();
}

}

LogicalResult
write_commands (func::FuncOp func, const yo_target_t &target, draft &d)
{
    return planner (func, target, d).run ();
}

}
