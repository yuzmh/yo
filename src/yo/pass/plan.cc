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

/* What is known while the commands of a kernel are written.  Slot I has its
   live range in range I of the draft, which has no bytes if the memory is not
   in the arena.  */
struct writer
{
    draft_t &d;
    const yo_target_t &target;

    /* The slot of each memory, and the flag of each condition.  */
    llvm::DenseMap<Value, uint32_t> numbers{};
};

typedef struct writer writer_t;

LogicalResult visit (writer_t &w, Block &blk);

/* Return the function that OP runs.  */
func::FuncOp
get_callee (StepOp op)
{
    return SymbolTable::lookupNearestSymbolFrom<func::FuncOp> (
        op, op.getCalleeAttr ());
}

/* Add the dynamic lengths of the memory V to the words, and set COUNT to
   their number.  Return the bytes of V, or its bits without these.  */
int64_t
write_size (draft_t &d, Value v, uint32_t &count)
{
    auto ty = cast<MemRefType> (v.getType ());
    int64_t size = get_storage_width (ty.getElementType ());

    count = 0;

    for (OpFoldResult n : find_lengths (v))
    {
        if (auto number = getConstantIntValue (n))
        {
            size *= *number;
            continue;
        }

        d.words.push_back (get_length_of (cast<Value> (n)));
        count++;
    }

    return count ? size : (size + 7) / 8;
}

/* Return the number of a new slot, for memory VALUE bytes behind ORIGIN, or
   for argument VALUE.  */
uint32_t
create_slot (draft_t &d, yo_origin origin, uint64_t value)
{
    d.slots.push_back ({ origin, value });

    d.ranges.push_back ({ 0, 0, UINT32_MAX, 0, uint32_t (d.words.size ()), 0 });

    return d.slots.size () - 1;
}

/* Return a slot in the arena for memory like V.  */
uint32_t
create_block (draft_t &d, Value v)
{
    uint32_t slot = create_slot (d, yo_fromarena, d.slots.size ());
    yo_range_t &range = d.ranges.back ();

    range.size = write_size (d, v, range.nlens);

    if (!range.nlens)
        range.size = llvm::alignTo (range.size, yo_align);

    return slot;
}

/* Add a command of kind KIND with the numbers A and B, and return it.  It is
   valid until the next one.  */
yo_cmd_t &
add (draft_t &d, yo_cmdkind kind, uint32_t a = 0, uint32_t b = 0)
{
    yo_cmd_t c = {};

    c.kind = kind;
    c.a = a;
    c.b = b;
    c.words = d.words.size ();
    d.cmds.push_back (c);

    return d.cmds.back ();
}

/* Copy between two slots, which have the size of V.  */
void
copy (draft_t &d, uint32_t from, uint32_t to, Value v)
{
    yo_cmd_t &c = add (d, yo_cmdcopy, from, to);

    c.size = write_size (d, v, c.nlens);
}

/* Return the flag of the condition V, which may be null.  */
uint32_t
get_flag (writer_t &w, Value v)
{
    return v ? w.numbers.at (v) : yo_noflag;
}

/* Add where the number V for a step comes from.  */
void
write_number (draft_t &d, Value v)
{
    scf::ForOp loop = scf::getForInductionVarOwner (v);

    if (!loop)
    {
        d.words.append ({ yo_numlen, get_length_of (v) });

        return;
    }

    int64_t depth = 0;

    while ((loop = loop->getParentOfType<scf::ForOp> ()))
        depth++;

    d.words.append ({ yo_numloop, depth });
}

/* Write the command that runs OP, and mark the inputs that are the output.  */
void
visit_step (writer_t &w, StepOp op)
{
    draft_t &d = w.d;
    func::FuncOp step = get_callee (op);
    ArrayRef<int64_t> work = get_list (step, mark::work_terms);
    ArrayRef<int64_t> units = get_list (step, mark::unit_terms);

    yo_cmd_t &c = add (d, yo_cmdstep, d.steps.size ());

    d.steps.push_back ({ { op.getCallee (), {} } });
    c.work = get_number (step, mark::work);
    c.size = get_number (step, mark::units);
    c.most = get_number (step, mark::most_units, 96);
    c.nslots = op.getInputs ().size () + op.getOutputs ().size ();
    c.nnums = op.getScalars ().size ();
    c.nwork = work.size ();
    c.nunits = units.size () / 2;

    uint32_t output = w.numbers.at (op.getOutputs ()[0]);

    for (auto [i, v] : llvm::enumerate (op.getInputs ()))
    {
        uint32_t slot = w.numbers.at (v);

        if (slot == output)
            step.setArgAttr (i, mark::same, UnitAttr::get (op.getContext ()));

        d.words.push_back (slot);
    }

    for (Value v : op.getOutputs ())
        d.words.push_back (w.numbers.at (v));

    for (Value v : op.getScalars ())
        write_number (d, v);

    if (step->hasAttr (mark::unit_terms))
    {
        c.nnums++;
        d.words.append ({ yo_numunits, 0 });
    }

    llvm::append_range (d.words, work);

    for (; !units.empty (); units = units.drop_front (2))
        d.words.append (
            { get_length_of (op->getOperand (units[0])), units[1] });
}

/* Copy the elements of the constant OP to the data of the image.  */
void
visit_constant (writer_t &w, memref::GetGlobalOp op)
{
    SmallVectorImpl<char> &data = w.d.data;
    auto global = SymbolTable::lookupNearestSymbolFrom<memref::GlobalOp> (
        op, op.getNameAttr ());

    auto all = cast<DenseElementsAttr> (*global.getInitialValue ());
    unsigned bits = all.getElementType ().getIntOrFloatBitWidth ();
    unsigned room = get_storage_width (all.getElementType ());
    size_t start = llvm::alignTo (data.size (), yo_align), at = start * 8;

    data.resize (start + llvm::divideCeil (all.getNumElements () * room, 8));

    all = all.bitcast (IntegerType::get (op.getContext (), bits));

    for (const APInt &x : all.getValues<APInt> ())
    {
        for (unsigned done = 0; done < bits; done += 8)
        {
            uint64_t byte
                = x.extractBitsAsZExtValue (std::min (bits, 8u), done);

            data[(at + done) / 8] |= char (byte << at % 8);
        }

        at += room;
    }

    w.numbers[op] = create_slot (w.d, yo_fromdata, start);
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
add_users (Value v, SmallVectorImpl<Operation *> &out)
{
    for (Operation *user : v.getUsers ())
    {
        if (auto cast = dyn_cast<memref::CastOp> (user))
            add_users (cast, out);
        else
            out.push_back (user);
    }
}

/* Return whether nobody needs the elements of V after LOOP has begun with
   them, and the memory may be written.  */
bool
is_free (Value v, scf::ForOp loop)
{
    SmallVector<Operation *> users;

    v = strip (v);
    add_users (v, users);

    /* The loop, and then the conditions that it is in.  Their other blocks do
       not run if the loop does.  */
    for (Operation *op = loop;; op = op->getParentOp ())
    {
        Block *blk = op->getBlock ();

        for (Operation *user : users)
        {
            if (op == loop && user != loop && loop->isProperAncestor (user))
                return false;
        }

        /* The first use after this has to overwrite all elements.  */
        for (Operation *next = op->getNextNode (); next;
             next = next->getNextNode ())
        {
            if (llvm::none_of (users, [&] (Operation *user)
                               { return next->isAncestor (user); }))
                continue;

            auto copy = dyn_cast<memref::CopyOp> (next);

            return copy && strip (copy.getTarget ()) == v
                   && strip (copy.getSource ()) != v;
        }

        if (v.getParentBlock () == blk)
            break;

        /* A loop around this one would need the elements again.  */
        if (!isa<scf::IfOp> (blk->getParentOp ()))
            return false;
    }

    /* An argument may only be written if the kernel stores into it.  */
    return !isa<BlockArgument> (v)
           || !isa<func::FuncOp> (v.getParentBlock ()->getParentOp ());
}

/* Bring VALUES, which a block of OP yields for its results, to the slots TO:
   by exchanges if the block made them, and else by copies.  */
void
settle (writer_t &w, Operation *op, ValueRange values, ArrayRef<uint32_t> to)
{
    /* The slots that have the values after the exchanges so far.  */
    SmallVector<uint32_t> places;
    llvm::SmallDenseSet<uint32_t> taken;
    SmallVector<size_t> copies;

    for (Value v : values)
        places.push_back (w.numbers.at (v));

    for (auto [i, v] : llvm::enumerate (values))
    {
        uint32_t slot = w.numbers.at (v), from = places[i];
        Operation *maker = strip (v).getDefiningOp ();
        bool is_inside = maker ? op->isProperAncestor (maker)
                               : llvm::is_contained (to, slot);

        if (!is_inside || w.d.slots[slot].origin == yo_fromdata
            || !taken.insert (slot).second)
        {
            copies.push_back (i);
            continue;
        }

        if (from == to[i])
            continue;

        add (w.d, yo_cmdswap, from, to[i]);

        for (uint32_t &place : places)
        {
            if (place == from)
                place = to[i];
            else if (place == to[i])
                place = from;
        }
    }

    for (size_t i : copies)
    {
        if (places[i] != to[i])
            copy (w.d, places[i], to[i], op->getResult (i));
    }
}

/* Write the commands for the loop OP and its body.  */
LogicalResult
visit_loop (writer_t &w, scf::ForOp op)
{
    draft_t &d = w.d;
    auto args = op->getParentOfType<func::FuncOp> ().getArguments ();
    SmallVector<uint32_t> now;
    WhileOp repeat;

    for (auto [init, arg] :
         llvm::zip (op.getInitArgs (), op.getRegionIterArgs ()))
    {
        uint32_t slot = w.numbers.at (init);

        if (!is_free (init, op))
        {
            uint32_t old = slot;

            slot = create_block (d, init);
            copy (d, old, slot, init);
        }
        else if (llvm::is_contained (args, strip (init)))
        {
            /* The slot of the argument itself never changes.  */
            slot = create_slot (d, yo_fromarg, d.slots[slot].value);
        }

        now.push_back (slot);
        w.numbers[arg] = slot;
    }

    for (auto x : op.getBody ()->getOps<WhileOp> ())
        repeat = x;

    size_t begin = d.cmds.size ();

    add (d, yo_cmdloop, repeat ? get_flag (w, repeat.getFirst ()) : yo_noflag)
        .size = *getConstantIntValue (op.getUpperBound ())
                - *getConstantIntValue (op.getLowerBound ());

    if (failed (visit (w, *op.getBody ())))
        return failure ();

    settle (w, op, op.getYieldedValues (), now);
    d.cmds[begin].b = d.cmds.size () - begin - 1;
    add (d, yo_cmdend, repeat ? get_flag (w, repeat.getNext ()) : yo_noflag);

    for (auto [result, slot] : llvm::zip (op.getResults (), now))
        w.numbers[result] = slot;

    return success ();
}

/* Run one of two blocks.  Its values either have the same memory in both,
   or go to a new block of memory.  */
LogicalResult
visit_if (writer_t &w, scf::IfOp op)
{
    auto &cmds = w.d.cmds;
    Block *other = op.elseBlock ();
    size_t begin = cmds.size ();

    add (w.d, yo_cmdif, get_flag (w, op.getCondition ()));

    if (failed (visit (w, *op.thenBlock ())))
        return failure ();

    size_t middle = cmds.size ();

    if (other && failed (visit (w, *other)))
        return failure ();

    /* The first block can only end when the slots of the second are known.  */
    SmallVector<yo_cmd_t> rest (llvm::drop_begin (cmds, middle));

    cmds.truncate (middle);

    SmallVector<uint32_t> to;

    for (auto [i, result] : llvm::enumerate (op.getResults ()))
    {
        uint32_t slot = w.numbers.at (op.thenYield ().getOperand (i));

        if (slot != w.numbers.at (op.elseYield ().getOperand (i)))
            slot = create_block (w.d, result);

        w.numbers[result] = slot;
        to.push_back (slot);
    }

    settle (w, op, op.thenYield ().getOperands (), to);

    if (other)
    {
        middle = cmds.size ();
        add (w.d, yo_cmdelse);
        llvm::append_range (cmds, rest);
        settle (w, op, op.elseYield ().getOperands (), to);
        cmds[middle].size = cmds.size () - middle - 1;
        cmds[begin].size = middle - begin;
    }
    else
    {
        cmds[begin].size = cmds.size () - begin - 1;
    }

    return success ();
}

/* MLIR makes this of conditions with empty blocks.  */
void
visit_select (writer_t &w, arith::SelectOp op)
{
    uint32_t to = create_block (w.d, op);

    add (w.d, yo_cmdif, get_flag (w, op.getCondition ())).size = 2;
    copy (w.d, w.numbers.at (op.getTrueValue ()), to, op);
    add (w.d, yo_cmdelse).size = 1;
    copy (w.d, w.numbers.at (op.getFalseValue ()), to, op);
    w.numbers[op] = to;
}

/* Return the pieces of memory of type TY outside of BOX, which has offsets
   and then sizes.  Return nothing if there are too many.  */
SmallVector<int64_t>
get_pieces_outside (MemRefType ty, ArrayRef<int64_t> box)
{
    constexpr size_t most = 4096;
    ArrayRef<int64_t> shape = ty.getShape ();
    size_t rank = shape.size ();
    int64_t bits = get_storage_width (ty.getElementType ());

    if (bits < 8 || box.empty () || !ty.hasStaticShape ())
        return {};

    SmallVector<int64_t> pieces, starts = { 0 };
    int64_t row = ty.getNumElements () * bits / 8, count = 1;

    /* Of the elements that are inside in all dimensions before DIM, take
       those that are outside in this one, with everything behind.  Those of
       the COUNT rows behind each of STARTS are one piece.  */
    for (size_t dim = 0; dim < rank; dim++)
    {
        int64_t gap = row / shape[dim];
        int64_t before = box[dim] * gap, inside = box[dim + rank] * gap;
        int64_t after = row - before - inside;

        for (int64_t start : starts)
        {
            if (before)
                pieces.append ({ start, before, row, count });

            if (after)
                pieces.append ({ start + before + inside, after, row, count });
        }

        if (dim + 1 == rank)
            break;

        if (starts.size () * size_t (count) > most)
            return {};

        SmallVector<int64_t> next;

        for (int64_t start : starts)
        {
            for (int64_t i = 0; i < count; i++)
                next.push_back (start + i * row + before);
        }

        starts = std::move (next);
        row = gap;
        count = box[dim + rank];
    }

    return pieces;
}

/* Write the command for the copy OP.  */
void
visit_copy (writer_t &w, memref::CopyOp op)
{
    Value target = op.getTarget ();
    uint32_t from = w.numbers.at (op.getSource ()), to = w.numbers.at (target);

    if (from == to)
        return;

    copy (w.d, from, to, op.getSource ());

    /* What the next step replaces does not have to be copied.  A GPU copies
       all of it faster than many parts.  */
    auto step = dyn_cast_or_null<StepOp> (op->getNextNode ());

    if (w.target.isgpu || !step || step.getOutputs ()[0] != target
        || llvm::is_contained (step.getInputs (), target))
        return;

    SmallVector<int64_t> pieces
        = get_pieces_outside (cast<MemRefType> (target.getType ()),
                              get_list (get_callee (step), mark::box));

    w.d.cmds.back ().npieces = pieces.size () / 4;
    llvm::append_range (w.d.words, pieces);
}

/* A step that may share a launch with others.  */
struct row_step
{
    func::FuncOp func;
    ArrayRef<int64_t> slots;

    /* The arguments that a unit only uses in its own row.  The last argument is
       the output.  */
    ArrayRef<int64_t> own;

    /* The rows, and the units of each.  */
    int64_t rows = 0, units = 0;
};

typedef struct row_step row_step_t;

/* Return what is known about the command C.  It has no rows if it cannot share
   a launch.  */
row_step_t
get_row_step (writer_t &w, func::FuncOp kern, const yo_cmd_t &c)
{
    row_step_t step;

    if (c.kind != yo_cmdstep || c.nnums)
        return step;

    step.func = SymbolTable::lookupNearestSymbolFrom<func::FuncOp> (
        kern, StringAttr::get (kern.getContext (), w.d.steps[c.a][0].name));

    step.slots = ArrayRef (w.d.words).slice (c.words, c.nslots);
    step.own = get_list (step.func, mark::own_rows);
    step.units = get_number (step.func, mark::row_units);

    if (step.units && step.func->hasAttr (mark::own_rows))
        step.rows = c.size / step.units;

    return step;
}

/* Return whether the steps A and B can run for one row after another: what one
   of them writes, both only use in their own row.  */
bool
can_join (const row_step_t &a, const row_step_t &b)
{
    if (a.rows != b.rows)
        return false;

    for (auto [i, x] : llvm::enumerate (a.slots))
    {
        for (auto [j, y] : llvm::enumerate (b.slots))
        {
            bool is_written
                = i + 1 == a.slots.size () || j + 1 == b.slots.size ();

            if (x == y && is_written
                && (!llvm::is_contained (a.own, i)
                    || !llvm::is_contained (b.own, j)))
                return false;
        }
    }

    return true;
}

/* Return whether STEPS are faster if each group runs all of them for one row.
   Then what several of them read stays in the cache.  */
bool
should_join (ArrayRef<row_step_t> steps, const yo_target_t &target)
{
    llvm::SmallDenseMap<int64_t, int64_t> sizes;
    int64_t rows = steps[0].rows, all = 0, again = 0, serial = 0;

    for (row_step_t step : steps)
    {
        for (auto [slot, arg] :
             llvm::zip (step.slots, step.func.getArguments ()))
        {
            auto ty = cast<RankedTensorType> (arg.getType ());
            int64_t bytes = ty.getNumElements ()
                            * get_storage_width (ty.getElementType ()) / 8;

            (sizes.try_emplace (slot, bytes).second ? all : again) += bytes;
        }

        /* What the busiest item of a group does, in elements.  The work is in
           vectors of 32.  */
        serial += get_number (step.func, mark::work) * 32 / (rows * step.units)
                  * llvm::divideCeil (step.units, yo_groupsize);
    }

    /* The memory has to be slower than an item, which has others to wait for,
       and the cache smaller than all, but not than the rows that all groups
       work on.  */
    constexpr int64_t bytes_per_element = 4;
    int64_t cache = std::max (target.l2, target.l3);

    return again >= bytes_per_element * serial * rows && 2 * all > 3 * cache
           && all / rows * target.cores <= cache && rows >= 4 * target.cores;
}

/* Let steps that follow each other from the command FIRST on share a launch,
   where this is faster.  KERN is the kernel.  */
void
join_steps (writer_t &w, func::FuncOp kern, size_t first)
{
    draft_t &d = w.d;

    for (size_t i = first; i < d.cmds.size (); i++)
    {
        SmallVector<row_step_t> steps;

        for (size_t j = i; j < d.cmds.size (); j++)
        {
            row_step_t step = get_row_step (w, kern, d.cmds[j]);

            if (!step.rows
                || !llvm::all_of (steps, [&] (const row_step_t &other)
                                  { return can_join (other, step); }))
                break;

            steps.push_back (step);
        }

        if (steps.size () < 2 || !should_join (steps, w.target))
            continue;

        phases_t phases;
        llvm::SmallSetVector<int64_t, 8> slots;
        yo_cmd_t &c = d.cmds[i];

        for (row_step_t step : steps)
        {
            phase_t &phase
                = phases.emplace_back (phase_t{ step.func.getSymName (), {} });

            for (int64_t slot : step.slots)
            {
                slots.insert (slot);
                phase.args.push_back (llvm::find (slots, slot)
                                      - slots.begin ());
            }
        }

        for (size_t j = 1; j < steps.size (); j++)
            c.work += d.cmds[i + j].work;

        d.steps[c.a] = phases;
        c.size = steps[0].rows * yo_groupsize;
        c.words = d.words.size ();
        c.nslots = slots.size ();
        llvm::append_range (d.words, slots);
        d.cmds.erase (d.cmds.begin () + i + 1,
                      d.cmds.begin () + i + steps.size ());
    }
}

/* Write the commands for the operations of BLK.  This fails after an error for
   an operation that is no command.  */
LogicalResult
visit (writer_t &w, Block &blk)
{
    size_t first = w.d.cmds.size ();

    for (Operation &op : blk.without_terminator ())
    {
        LogicalResult result = success ();

        if (auto step = dyn_cast<StepOp> (op))
            visit_step (w, step);
        else if (auto loop = dyn_cast<scf::ForOp> (op))
            result = visit_loop (w, loop);
        else if (auto branch = dyn_cast<scf::IfOp> (op))
            result = visit_if (w, branch);
        else if (auto test = dyn_cast<TestOp> (op))
            add (w.d, yo_cmdtest, w.numbers.at (test.getSource ()),
                 w.numbers[test] = w.d.nflags++);
        else if (auto constant = dyn_cast<memref::GetGlobalOp> (op))
            visit_constant (w, constant);
        else if (auto memory = dyn_cast<memref::AllocOp> (op))
            w.numbers[memory] = create_block (w.d, memory);
        else if (auto move = dyn_cast<memref::CopyOp> (op))
            visit_copy (w, move);
        else if (auto cast = dyn_cast<memref::CastOp> (op))
            w.numbers[cast] = w.numbers.at (cast.getSource ());
        else if (auto pick = dyn_cast<arith::SelectOp> (op))
            visit_select (w, pick);
        else if (!isa<arith::ConstantOp, WhileOp> (op))
            result = op.emitError ("is left in a kernel");

        if (failed (result))
            return failure ();
    }

    if (w.target.isgpu)
        join_steps (w, blk.getParent ()->getParentOfType<func::FuncOp> (),
                    first);

    return success ();
}

/* Extend RANGE to the commands from FIRST to LAST.  Return whether it
   changed.  */
bool
widen (yo_range_t &range, uint32_t first, uint32_t last)
{
    if (range.first <= first && range.last >= last)
        return false;

    range.first = std::min (range.first, first);
    range.last = std::max (range.last, last);

    return true;
}

/* Find out when each block is in use.  */
void
find_live_ranges (draft_t &d)
{
    /* The outermost loop.  Memory that it exchanges is in use in all of its
       iterations.  */
    uint32_t begin = 0, end = 0;

    for (uint32_t i = 0; i < d.cmds.size (); i++)
    {
        const yo_cmd_t &c = d.cmds[i];
        bool is_swap = c.kind == yo_cmdswap;
        uint32_t first = is_swap && i < end ? begin : i;
        uint32_t last = is_swap && i < end ? end : i;

        if (c.kind == yo_cmdloop && i >= end)
        {
            begin = i;
            end = i + c.b + 1;
        }

        if (is_swap || c.kind == yo_cmdcopy || c.kind == yo_cmdtest)
            widen (d.ranges[c.a], first, last);

        if (is_swap || c.kind == yo_cmdcopy)
            widen (d.ranges[c.b], first, last);

        for (uint32_t j = 0; j < c.nslots; j++)
            widen (d.ranges[d.words[c.words + j]], i, i);
    }

    /* Blocks that are exchanged live as long as each other.  What enters or
       leaves a loop stays for all of it.  Repeat this until nothing
       changes.  */
    for (bool again = true; again;)
    {
        again = false;

        for (uint32_t i = 0; i < d.cmds.size (); i++)
        {
            const yo_cmd_t &c = d.cmds[i];

            if (c.kind == yo_cmdswap)
            {
                yo_range_t &a = d.ranges[c.a], &b = d.ranges[c.b];

                again |= widen (a, b.first, b.last);
                again |= widen (b, a.first, a.last);
            }

            if (c.kind != yo_cmdloop)
                continue;

            end = i + c.b + 1;

            for (yo_range_t &r : d.ranges)
            {
                if ((r.first < i && r.last >= i)
                    || (r.first <= end && r.last > end))
                    again |= widen (r, i, end);
            }
        }
    }
}

/* Return whether the steps A and B do the same with their arguments.  */
bool
is_same_step (func::FuncOp a, func::FuncOp b)
{
    auto name
        = StringAttr::get (a.getContext (), SymbolTable::getSymbolAttrName ());

    auto get_attrs = [&] (func::FuncOp f)
    {
        NamedAttrList all (f->getAttrDictionary ());

        all.erase (name);

        return all.getDictionary (f.getContext ());
    };

    return get_attrs (a) == get_attrs (b)
           && OperationEquivalence::isRegionEquivalentTo (
               &a.getBody (), &b.getBody (),
               OperationEquivalence::IgnoreLocations);
}

/* Let equal steps of D be one, which is compiled once.  FUNC is the kernel that
   runs them.  */
void
share_steps (func::FuncOp func, draft_t &d)
{
    SymbolTable all (func->getParentOp ());
    SmallVector<func::FuncOp> kept;
    SmallVector<phases_t, 0> steps;

    for (yo_cmd_t &c : d.cmds)
    {
        if (c.kind != yo_cmdstep)
            continue;

        phases_t &step = d.steps[c.a];

        for (phase_t &phase : step)
        {
            auto own = all.lookup<func::FuncOp> (phase.name);
            auto *same = llvm::find_if (kept, [&] (func::FuncOp other)
                                        { return is_same_step (own, other); });

            if (same == kept.end ())
            {
                kept.push_back (own);
                continue;
            }

            phase.name = same->getSymName ();
            own.erase ();
        }

        c.a = llvm::find (steps, step) - steps.begin ();

        if (c.a == steps.size ())
            steps.push_back (step);
    }

    d.steps = std::move (steps);
}

}

/* Write the commands of the kernel FUNC for TARGET to D, and place its memory.
   This fails after an error if something in FUNC is no command.  */
LogicalResult
write_commands (func::FuncOp func, const yo_target_t &target, draft_t &d)
{
    writer_t w = { d, target };

    resolve_lengths (func);

    for (auto [i, arg] : llvm::enumerate (func.getArguments ()))
    {
        if (isa<MemRefType> (arg.getType ()))
            w.numbers[arg] = create_slot (d, yo_fromarg, i);
    }

    if (failed (visit (w, func.getBody ().front ())))
        return failure ();

    share_steps (func, d);
    find_live_ranges (d);

    ArrayRef<int64_t> x = get_list (func, mark::derived);

    for (; !x.empty (); x = x.drop_front (4))
        d.derived.push_back ({ x[0], x[1], x[2], x[3] });

    /* If the launch has to find lengths, it also places the blocks.  */
    d.isopen = func->hasAttr (mark::sizes);

    if (d.isopen)
        return success ();

    d.tmp = yo_place (d.ranges.data (), d.ranges.size ());

    for (yo_slot_t &slot : d.slots)
    {
        if (slot.origin == yo_fromarena)
            slot.value = d.ranges[slot.value].at;
    }

    d.ranges.clear ();

    return success ();
}

}
