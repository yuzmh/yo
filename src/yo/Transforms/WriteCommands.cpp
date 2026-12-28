//===- WriteCommands.cpp - Commands and the arena -------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Tensors that are not needed at the same time overlap in the arena. A loop
// that computes a tensor from its own old elements gets two buffers and
// exchanges them, instead of copying one into the other.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "yo/IR/YoDialect.h"
#include "yo/Pipeline.h"
#include "yo/Support/Error.h"
#include "yo/Transforms/Shapes.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

namespace yo {

namespace {

/// The bytes of memory, or the bits without its dynamic lengths, and these.
struct memory_size {
  uint64_t size;
  std::vector<int64_t> lengths;
};

/// Writes the commands of a kernel.
class planner {
public:
  planner(func::FuncOp func, const TargetInfo &target, CompiledKernel &p)
      : func(func), target(target), p(p) {}

  LogicalResult run();

private:
  func::FuncOp func;
  const TargetInfo &target;
  CompiledKernel &p;

  llvm::DenseMap<Value, uint32_t> slots;
  llvm::DenseMap<Value, uint32_t> depths;
  llvm::DenseMap<Value, uint32_t> flags;
  std::vector<LiveRange> spans;

  /// For each slot in the arena, its block, and -1 for others.
  std::vector<int> range_of;

  /// Slots that exchange their memory, as pairs.
  std::vector<std::pair<uint32_t, uint32_t>> pairs;

  memory_size get_size(Value v);
  uint32_t create_slot(SlotOrigin origin, uint64_t val, int blk);
  int create_live_range(memory_size size);
  uint32_t create_block(memory_size size);
  Command &add(CommandKind kind, uint32_t a = 0, uint32_t b = 0);
  void copy(uint32_t from, uint32_t to, memory_size size);

  LogicalResult visit(Block &blk, uint32_t depth);
  void visit_copy(memref::CopyOp op);
  void visit_select(arith::SelectOp op);
  LogicalResult visit_step(StepOp op);
  LogicalResult visit_constant(memref::GetGlobalOp op);
  LogicalResult visit_loop(scf::ForOp op, uint32_t depth);
  LogicalResult visit_if(scf::IfOp op, uint32_t depth);
  uint32_t get_flag(Value v) { return v ? flags.at(v) : NoFlag; }
  bool is_free(Value v, scf::ForOp loop);
  void turn(scf::ForOp op, ArrayRef<uint32_t> now);

  void use(uint32_t slot, size_t at);
  void find_live_ranges();
  void assign();
};

memory_size planner::get_size(Value v) {
  auto ty = cast<MemRefType>(v.getType());
  memory_size out = {get_storage_width(ty.getElementType()), {}};
  for (OpFoldResult n : find_lengths(v)) {
    if (auto number = getConstantIntValue(n))
      out.size *= uint64_t(*number);
    else
      out.lengths.push_back(get_length_of(cast<Value>(n)));
  }
  if (out.lengths.empty())
    out.size = llvm::divideCeil(out.size, 8);
  return out;
}

uint32_t planner::create_slot(SlotOrigin origin, uint64_t val, int blk) {
  p.Slots.push_back({origin, 0, val});
  range_of.push_back(blk);

  return uint32_t(p.Slots.size() - 1);
}

/// Return the number of a new span for \p Size bytes. Memory that is exchanged
/// with an argument has to live as long as the argument is in use, so that this
/// gets a span without bytes.
int planner::create_live_range(memory_size size) {
  if (size.lengths.empty())
    size.size = llvm::alignTo(size.size, 64);
  spans.push_back({size.size, SIZE_MAX, 0, 0, std::move(size.lengths)});

  return int(spans.size()) - 1;
}

uint32_t planner::create_block(memory_size size) {
  return create_slot(SlotOrigin::Arena, 0, create_live_range(std::move(size)));
}

Command &planner::add(CommandKind kind, uint32_t a, uint32_t b) {
  Command &c = p.Commands.emplace_back();

  c.Kind = kind;
  c.A = a;
  c.B = b;

  return c;
}

void planner::copy(uint32_t from, uint32_t to, memory_size size) {
  Command &c = add(CommandKind::Copy, from, to);

  c.Size = size.size;
  c.Lengths = std::move(size.lengths);
  if (p.Slots[to].Origin == SlotOrigin::Argument)
    p.Slots[to].Written = 1;
}

LogicalResult planner::visit_step(StepOp op) {
  auto step = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
      op, op.getCalleeAttr());
  Command &c = add(CommandKind::Step, uint32_t(p.Names.size()));

  p.Names.push_back(op.getCallee().str());
  c.Extent.Work = step->getAttrOfType<IntegerAttr>(mark::work).getInt();
  c.Extent.Units = step->getAttrOfType<IntegerAttr>(mark::units).getInt();

  uint32_t output = slots.at(op.getOutputs()[0]);
  for (auto [i, v] : llvm::enumerate(op.getInputs())) {
    uint32_t slot = slots.at(v);
    if (slot == output)
      step.setArgAttr(unsigned(i), mark::same, UnitAttr::get(op.getContext()));
    c.Slots.push_back(slot);
  }
  for (Value v : op.getOutputs()) {
    uint32_t slot = slots.at(v);
    c.Slots.push_back(slot);
    p.Slots[slot].Written = 1;
  }
  for (Value v : op.getScalars()) {
    auto depth = depths.find(v);
    if (depth != depths.end())
      c.Numbers.push_back({StepNumber::Iteration, depth->second});
    else
      c.Numbers.push_back({StepNumber::Length, get_length_of(v)});
  }
  if (auto terms = step->getAttrOfType<DenseI64ArrayAttr>(mark::work_terms))
    c.WorkTerms = terms.asArrayRef().vec();
  if (auto most = step->getAttrOfType<IntegerAttr>(mark::most_units))
    c.MostUnits = most.getInt();
  if (auto terms = step->getAttrOfType<DenseI64ArrayAttr>(mark::unit_terms)) {
    c.UnitTerms = terms.asArrayRef().vec();
    for (size_t i = 0; i < c.UnitTerms.size(); i += 2)
      c.UnitTerms[i] = get_length_of(op->getOperand(unsigned(c.UnitTerms[i])));
    c.Numbers.push_back({StepNumber::Units, 0});
  }

  return success();
}

LogicalResult planner::visit_constant(memref::GetGlobalOp op) {
  auto global = SymbolTable::lookupNearestSymbolFrom<memref::GlobalOp>(
      op, op.getNameAttr());
  auto all = cast<DenseElementsAttr>(*global.getInitialValue());
  unsigned bits = all.getElementType().getIntOrFloatBitWidth();
  unsigned room = get_storage_width(all.getElementType());

  p.Constants.resize(llvm::alignTo(p.Constants.size(), 64));
  uint64_t start = p.Constants.size();
  p.Constants.resize(start + get_size(op).size);

  size_t i = 0;
  for (Attribute x : all.getValues<Attribute>()) {
    auto real = dyn_cast<FloatAttr>(x);
    APInt val = real ? real.getValue().bitcastToAPInt()
                     : cast<IntegerAttr>(x).getValue();
    size_t at = i++ * room;

    for (unsigned done = 0; done < bits; done += 8) {
      unsigned count = std::min(bits, 8u);
      uint64_t byte = val.extractBitsAsZExtValue(count, done);
      p.Constants[start + (at + done) / 8] |= char(byte << at % 8);
    }
  }

  slots[op] = create_slot(SlotOrigin::Constant, start, -1);

  return success();
}

/// Return the memory that \p V is, without the casts of its type.
Value strip(Value v) {
  while (auto cast = v.getDefiningOp<memref::CastOp>())
    v = cast.getSource();

  return v;
}

/// Add the operations that use the memory \p V to \p Out.
void add_uses(Value v, SmallVectorImpl<Operation *> &out) {
  for (Operation *user : v.getUsers()) {
    if (auto cast = dyn_cast<memref::CastOp>(user))
      add_uses(cast, out);
    else
      out.push_back(user);
  }
}

/// Return whether nobody needs the elements of \p V after \p Loop has begun
/// with them, and the memory may be written.
bool planner::is_free(Value v, scf::ForOp loop) {
  Block *blk = loop->getBlock();
  SmallVector<Operation *> users;

  v = strip(v);
  add_uses(v, users);

  // A loop around this one would need the elements again.
  if (v.getParentBlock() != blk)
    return false;

  Operation *next = nullptr;
  for (Operation *user : users) {
    Operation *here = blk->findAncestorOpInBlock(*user);

    if (user == loop || (here != loop && here->isBeforeInBlock(loop)))
      continue;
    if (user != here)
      return false;
    if (!next || user->isBeforeInBlock(next))
      next = user;
  }

  // The first use after the loop has to overwrite all elements.
  if (next) {
    auto copy = dyn_cast<memref::CopyOp>(next);
    return copy && strip(copy.getTarget()) == v && strip(copy.getSource()) != v;
  }

  // An argument may only be written if the kernel stores into it.
  return !isa<BlockArgument>(v) || blk != &func.front();
}

/// At the end of an iteration of \p Op, let the slots \p Now of its values
/// point to what the iteration yielded.
void planner::turn(scf::ForOp op, ArrayRef<uint32_t> now) {
  // The slot that has the memory which slot I had before.
  llvm::DenseMap<uint32_t, uint32_t> where;
  auto place_of = [&](uint32_t slot) {
    auto it = where.find(slot);
    return it == where.end() ? slot : it->second;
  };

  llvm::SmallDenseSet<uint32_t> taken;
  SmallVector<std::pair<unsigned, uint32_t>> copies;

  for (auto [i, v] : llvm::enumerate(op.getYieldedValues())) {
    uint32_t next = slots.at(v);
    Operation *maker = v.getDefiningOp();
    bool inside =
        maker ? op->isProperAncestor(maker) : llvm::is_contained(now, next);

    if (!inside || !taken.insert(next).second) {
      copies.push_back({unsigned(i), next});
      continue;
    }

    uint32_t from = place_of(next), to = now[i];
    if (from == to)
      continue;

    add(CommandKind::Swap, from, to);
    pairs.push_back({from, to});

    // The memory that was in To is in From now.
    uint32_t other = to;
    for (auto &entry : where) {
      if (entry.second == to)
        other = entry.first;
    }
    where[next] = to;
    where[other] = from;
  }

  for (auto [i, next] : copies)
    copy(place_of(next), now[i], get_size(op.getInitArgs()[i]));
}

LogicalResult planner::visit_loop(scf::ForOp op, uint32_t depth) {
  IntegerAttr lower, upper;
  matchPattern(op.getLowerBound(), m_Constant(&lower));
  matchPattern(op.getUpperBound(), m_Constant(&upper));

  SmallVector<uint32_t> now;
  for (auto [init, arg] : llvm::zip(op.getInitArgs(), op.getRegionIterArgs())) {
    uint32_t old = slots.at(init);
    uint32_t slot;

    if (!is_free(init, op)) {
      slot = create_block(get_size(init));
      copy(old, slot, get_size(init));
    } else if (llvm::is_contained(func.getArguments(), strip(init))) {
      // The slot of the argument itself never changes.
      slot = create_slot(SlotOrigin::Argument, p.Slots[old].Value,
                        create_live_range({0, {}}));
      p.Slots[old].Written = p.Slots[slot].Written = 1;
    } else {
      slot = old;
    }

    now.push_back(slot);
    slots[arg] = slot;
  }

  depths[op.getInductionVar()] = depth;
  WhileOp repeat;
  for (auto x : op.getBody()->getOps<WhileOp>())
    repeat = x;
  add(CommandKind::Loop, repeat ? get_flag(repeat.getFirst()) : NoFlag).Size =
      uint64_t(upper.getInt() - lower.getInt());

  if (failed(visit(*op.getBody(), depth + 1)))
    return failure();

  turn(op, now);
  add(CommandKind::End, repeat ? get_flag(repeat.getNext()) : NoFlag);

  for (auto [result, slot] : llvm::zip(op.getResults(), now))
    slots[result] = slot;

  return success();
}

/// Run one of two blocks. Its values either have the same memory in both, or go
/// to a new block of memory: by an exchange if the block of commands made them,
/// and else by a copy.
LogicalResult planner::visit_if(scf::IfOp op, uint32_t depth) {
  size_t begin = p.Commands.size();
  add(CommandKind::If, get_flag(op.getCondition()));
  if (failed(visit(*op.thenBlock(), depth)))
    return failure();
  size_t middle = p.Commands.size();
  bool has_else = !op.getElseRegion().empty();
  if (has_else && failed(visit(*op.elseBlock(), depth)))
    return failure();

  // The commands that make the results, for each of the blocks.
  std::vector<Command> moves[2];
  llvm::SmallDenseSet<uint32_t> taken;
  auto settle = [&](unsigned block, Value v, uint32_t to) {
    uint32_t from = slots.at(v);
    Operation *maker = strip(v).getDefiningOp();
    bool swaps = maker && op->isProperAncestor(maker) &&
                 p.Slots[from].Origin != SlotOrigin::Constant &&
                 taken.insert(from).second;
    Command c;
    c.Kind = swaps ? CommandKind::Swap : CommandKind::Copy;
    c.A = from;
    c.B = to;
    if (!swaps) {
      memory_size size = get_size(v);
      c.Size = size.size;
      c.Lengths = std::move(size.lengths);
    }
    if (swaps)
      pairs.push_back({from, to});
    // Copies come first, while all values are still in their own slots.
    moves[block].insert(swaps ? moves[block].end() : moves[block].begin(),
                        std::move(c));
  };

  for (OpResult result : op.getResults()) {
    Value then = op.thenYield().getOperand(result.getResultNumber());
    Value other = op.elseYield().getOperand(result.getResultNumber());
    if (slots.at(then) == slots.at(other)) {
      slots[result] = slots.at(then);
      continue;
    }
    uint32_t to = create_block(get_size(result));
    settle(0, then, to);
    settle(1, other, to);
    slots[result] = to;
  }

  // The number of commands to pass over does not count from the start, so that
  // those of the second block may still move.
  llvm::append_range(p.Commands, moves[1]);
  size_t rest = p.Commands.size() - middle;
  if (rest) {
    Command other;
    other.Kind = CommandKind::Else;
    other.Size = rest;
    moves[0].push_back(std::move(other));
  }
  p.Commands.insert(p.Commands.begin() + ptrdiff_t(middle), moves[0].begin(),
                    moves[0].end());
  p.Commands[begin].Size = middle + moves[0].size() - begin - 1;
  return success();
}

/// Return the parts of memory of type \p Ty outside of \p Box, which has
/// offsets and then sizes. Return nothing if there are too many.
std::vector<CopyPiece> get_pieces_outside(MemRefType ty, ArrayRef<int64_t> box) {
  constexpr size_t most = 4096;
  unsigned bits = get_storage_width(ty.getElementType());
  ArrayRef<int64_t> shape = ty.getShape();
  if (bits < 8 || !ty.hasStaticShape() || box.size() != 2 * shape.size())
    return {};

  // Of the elements that are inside in all dimensions before Dim, take those
  // that are outside in this one, with everything behind.
  std::vector<CopyPiece> pieces;
  SmallVector<uint64_t> starts = {0};
  uint64_t bytes = uint64_t(ty.getNumElements()) * bits / 8;
  for (auto [dim, size] : llvm::enumerate(shape)) {
    uint64_t first = uint64_t(box[dim]),
             inside = uint64_t(box[dim + shape.size()]);
    uint64_t row = bytes, gap = bytes / uint64_t(size);
    uint64_t after = (uint64_t(size) - first - inside) * gap;
    bytes = gap;

    // Rows at the same distance are one piece.
    SmallVector<uint64_t> heads;
    uint64_t count = 1;
    if (dim) {
      count = uint64_t(box[dim - 1 + shape.size()]);
      for (size_t i = 0; i < starts.size(); i += count)
        heads.push_back(starts[i]);
    } else {
      heads = starts;
    }
    for (uint64_t head : heads) {
      if (first)
        pieces.push_back({head, first * gap, row, count});
      if (after)
        pieces.push_back({head + (first + inside) * gap, after, row, count});
    }

    SmallVector<uint64_t> next;
    if (dim + 1 < shape.size()) {
      if (starts.size() * inside > (1 << 16) || pieces.size() > most)
        return {};
      for (uint64_t start : starts) {
        for (uint64_t i = 0; i < inside; ++i)
          next.push_back(start + (first + i) * gap);
      }
    }
    starts = std::move(next);
  }
  return pieces;
}

void planner::visit_copy(memref::CopyOp op) {
  uint32_t from = slots.at(op.getSource()), to = slots.at(op.getTarget());
  if (from == to)
    return;
  copy(from, to, get_size(op.getSource()));

  // What the next step replaces does not have to be copied. A GPU copies all of
  // it faster than many parts.
  auto step = dyn_cast_or_null<StepOp>(op->getNextNode());
  if (target.IsGPU || !step || step.getOutputs()[0] != op.getTarget() ||
      llvm::is_contained(step.getInputs(), op.getTarget()))
    return;
  auto func = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
      step, step.getCalleeAttr());
  if (auto box = func->getAttrOfType<DenseI64ArrayAttr>(mark::box))
    p.Commands.back().Pieces = get_pieces_outside(
        cast<MemRefType>(op.getTarget().getType()), box.asArrayRef());
}

/// MLIR makes this of conditions with empty blocks.
void planner::visit_select(arith::SelectOp op) {
  memory_size size = get_size(op);
  uint32_t to = create_block(size);
  add(CommandKind::If, get_flag(op.getCondition())).Size = 2;
  copy(slots.at(op.getTrueValue()), to, size);
  add(CommandKind::Else).Size = 1;
  copy(slots.at(op.getFalseValue()), to, size);
  slots[op] = to;
}

LogicalResult planner::visit(Block &blk, uint32_t depth) {
  for (Operation &op : blk.without_terminator()) {
    LogicalResult result = success();

    if (auto step = dyn_cast<StepOp>(op))
      result = visit_step(step);
    else if (auto loop = dyn_cast<scf::ForOp>(op))
      result = visit_loop(loop, depth);
    else if (auto branch = dyn_cast<scf::IfOp>(op))
      result = visit_if(branch, depth);
    else if (auto test = dyn_cast<TestOp>(op))
      add(CommandKind::Test, slots.at(test.getSource()),
          flags[test] = p.NumFlags++);
    else if (auto constant = dyn_cast<memref::GetGlobalOp>(op))
      result = visit_constant(constant);
    else if (auto memory = dyn_cast<memref::AllocOp>(op))
      slots[memory] = create_block(get_size(memory));
    else if (auto move = dyn_cast<memref::CopyOp>(op))
      visit_copy(move);
    else if (auto cast = dyn_cast<memref::CastOp>(op))
      slots[cast] = slots.at(cast.getSource());
    else if (auto pick = dyn_cast<arith::SelectOp>(op))
      visit_select(pick);
    else if (!isa<arith::ConstantOp, WhileOp>(op))
      result = reportError("internal: %s is left in a kernel",
                           op.getName().getStringRef().str().c_str());

    if (failed(result))
      return failure();
  }

  return success();
}

/// Note that command \p At uses \p Slot.
void planner::use(uint32_t slot, size_t at) {
  if (range_of[slot] < 0)
    return;

  LiveRange &blk = spans[size_t(range_of[slot])];
  blk.First = std::min(blk.First, at);
  blk.Last = std::max(blk.Last, at);
}

/// Find out when each block is in use.
void planner::find_live_ranges() {
  std::vector<size_t> begins;
  std::vector<std::pair<size_t, size_t>> loops;

  for (size_t i = 0; i < p.Commands.size(); i++) {
    const Command &c = p.Commands[i];

    if (c.Kind == CommandKind::Loop)
      begins.push_back(i);
    if (c.Kind == CommandKind::End) {
      loops.push_back({begins.back(), i});
      begins.pop_back();
    }
    if (c.Kind == CommandKind::Copy || c.Kind == CommandKind::Swap) {
      use(c.A, i);
      use(c.B, i);
    }
    if (c.Kind == CommandKind::Test)
      use(c.A, i);
    for (uint32_t slot : c.Slots)
      use(slot, i);
  }

  // Blocks that are exchanged live as long as each other, and in all iterations
  // of the loop. What enters or leaves a loop also stays for all of it. Repeat
  // this until nothing changes.
  for (bool again = true; again;) {
    again = false;

    auto widen = [&](LiveRange &blk, size_t first, size_t last) {
      if (blk.First <= first && blk.Last >= last)
        return;
      blk.First = std::min(blk.First, first);
      blk.Last = std::max(blk.Last, last);
      again = true;
    };

    for (auto [begin, end] : loops) {
      for (LiveRange &blk : spans) {
        bool before = blk.First < begin && blk.Last >= begin;
        bool after = blk.First <= end && blk.Last > end;
        if ((before || after) && blk.First <= end)
          widen(blk, begin, end);
      }

      for (size_t i = begin; i < end; i++) {
        const Command &c = p.Commands[i];
        if (c.Kind != CommandKind::Swap)
          continue;
        for (uint32_t slot : {c.A, c.B}) {
          if (range_of[slot] >= 0)
            widen(spans[size_t(range_of[slot])], begin, end);
        }
      }
    }

    for (auto [a, b] : pairs) {
      if (range_of[a] < 0 || range_of[b] < 0)
        continue;
      LiveRange &x = spans[size_t(range_of[a])];
      LiveRange &y = spans[size_t(range_of[b])];
      widen(x, y.First, y.Last);
      widen(y, x.First, x.Last);
    }
  }
}

/// Place the blocks, or leave that to the launch if it has to find lengths.
void planner::assign() {
  p.HasDynamic = func->hasAttr(mark::sizes);
  if (auto derived = func->getAttrOfType<DenseI64ArrayAttr>(mark::derived)) {
    for (ArrayRef<int64_t> x = derived; !x.empty(); x = x.drop_front(4))
      p.Derived.push_back({x[0], x[1], x[2], x[3]});
  }
  if (!p.HasDynamic)
    p.ArenaSize = placeRanges(spans);

  for (size_t i = 0; i < p.Slots.size(); i++) {
    if (p.Slots[i].Origin == SlotOrigin::Arena)
      p.Slots[i].Value = p.HasDynamic ? uint64_t(range_of[i])
                                      : spans[size_t(range_of[i])].Offset;
  }
  if (p.HasDynamic)
    p.Ranges = std::move(spans);
}

LogicalResult planner::run() {
  resolve_lengths(func);
  for (auto [i, arg] : llvm::enumerate(func.getArguments())) {
    if (isa<MemRefType>(arg.getType()))
      slots[arg] = create_slot(SlotOrigin::Argument, i, -1);
  }

  if (failed(visit(func.getBody().front(), 0)))
    return failure();

  find_live_ranges();
  assign();

  return success();
}

} // namespace

LogicalResult write_commands(func::FuncOp func, const TargetInfo &target,
                            CompiledKernel &p) {
  return planner(func, target, p).run();
}

} // namespace yo
