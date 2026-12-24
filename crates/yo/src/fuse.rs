//! Kernels for expressions of tensors.
//!
//! [`compute`] turns the expression of a tensor into one kernel, together with the
//! expressions that it reads:
//!
//! 1. [`prepare`] computes those that need a kernel of their own: combinations along an
//!    axis, and whatever others still hold.
//! 2. A [`Graph`] lists the rest as [`Item`]s. Each tensor in memory is a [`Leaf`] with a
//!    stride for each axis of the result, which is 0 where it broadcasts.
//! 3. [`Plan`] cuts the axes into tiles, and launches the kernel.
//!
//! The code of a kernel depends on a [`Key`], which has no extents or addresses. So most
//! expressions find theirs in the [`Cache`].
//!
//! Three kinds of kernels, the variants of [`Job`], share this path. Each group has a
//! tile of the result. For a combination it loops over the elements that belong to it. If
//! there are few results but many elements, several groups share the elements of one
//! result, and a second kernel combines what they found.

use std::sync::Arc;

use rustc_hash::FxHashMap;
use yo_device::{Error, Result};

use crate::{
    Array, DType, Device, Fun, Kernel, Num, Tensor,
    code::{Item, Job, Key},
    dot,
    plan::{Plan, Split, WORD},
    tensor::{Expr, Node, Place, count, dense},
};

/// Kernels by what their code depends on.
#[derive(Default)]
pub(crate) struct Cache {
    pub(crate) kernels: FxHashMap<Key, Arc<Kernel>>,
    pub(crate) dots: FxHashMap<dot::Key, Arc<Kernel>>,
}

impl Cache {
    /// Forgets all kernels.
    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }
}

/// A tensor in memory, or the positions that a [`Expr::Line`] gives.
#[derive(Clone)]
pub(crate) struct Leaf {
    /// Nothing for positions.
    pub(crate) array: Option<Array>,

    /// The position of the first element.
    pub(crate) offset: i64,

    /// The distance of neighbors along each axis.
    pub(crate) strides: Vec<i64>,

    /// Whether the memory can take the result, since nobody needs it later.
    pub(crate) free: bool,
}

/// An expression as a list.
#[derive(Clone)]
pub(crate) struct Graph {
    pub(crate) shape: Vec<usize>,
    pub(crate) items: Vec<Item>,
    pub(crate) leaves: Vec<Leaf>,
    pub(crate) nums: Vec<u64>,

    /// The numbers of tensors that have an item.
    pub(crate) known: Vec<(*const Node, u16)>,
}

/// A pending or ready tensor that an expression reads.
struct Seen {
    node: *const Node,

    /// How often the expression reads it. Others hold it if there are more handles.
    uses: usize,

    /// Whether elements at other positions are read.
    apart: bool,
}

/// Returns whether an expression needs a kernel of its own.
fn is_root(expr: &Expr) -> bool {
    matches!(expr, Expr::Fold(..) | Expr::Scan(..) | Expr::Dot(..))
}

/// Lists the tensors that the kernel of an expression reads.
fn survey(expr: &Expr, seen: &mut Vec<Seen>) {
    for (k, t) in expr.args().iter().enumerate() {
        let node = Arc::as_ptr(&t.0);
        let apart = matches!(expr, Expr::Take(_)) && k == 0;

        if let Some(old) = seen.iter_mut().find(|s| s.node == node) {
            old.uses += 1;
            old.apart |= apart;
            continue;
        }

        seen.push(Seen {
            node,
            uses: 1,
            apart,
        });

        if let Some(expr) = t.expr().filter(|e| !is_root(e)) {
            survey(&expr, seen);
        }
    }
}

/// Computes the tensors below an expression that cannot be a part of its kernel.
fn settle(cache: &mut Cache, expr: &Expr, seen: &[Seen]) -> Result<()> {
    for t in expr.args() {
        let Some(inner) = t.expr() else { continue };
        if !is_root(&inner) {
            settle(cache, &inner, seen)?;
        }

        let node = Arc::as_ptr(&t.0);
        let known = seen.iter().find(|s| s.node == node);
        let held = known.is_none_or(|s| Arc::strong_count(&t.0) > s.uses);

        // Numbers and positions take less time than memory.
        let cheap = matches!(*inner, Expr::Num(_) | Expr::Const(_) | Expr::Line(..));
        let source = known.is_some_and(|s| s.apart);

        if is_root(&inner) || source || held && !cheap {
            drop(inner);
            t.ready(cache)?;
        }
    }

    Ok(())
}

/// Computes what cannot be a part of the kernel, and lists the rest.
fn prepare(cache: &mut Cache, expr: &Expr) -> Result<Vec<Seen>> {
    let mut seen = Vec::new();
    survey(expr, &mut seen);
    settle(cache, expr, &seen)?;

    seen.clear();
    survey(expr, &mut seen);

    Ok(seen)
}

impl Graph {
    fn new(shape: &[usize]) -> Self {
        Self {
            shape: shape.to_vec(),
            items: Vec::new(),
            leaves: Vec::new(),
            nums: Vec::new(),
            known: Vec::new(),
        }
    }

    /// Returns the graph of a tensor that is computed over a shape.
    fn of(cache: &mut Cache, t: &Tensor, shape: &[usize]) -> Result<Self> {
        let mut out = Self::new(shape);

        let seen = match t.expr() {
            Some(expr) if is_root(&expr) => {
                t.ready(cache)?;
                Vec::new()
            }
            Some(expr) => prepare(cache, &expr)?,
            None => Vec::new(),
        };
        out.add(cache, t, &seen)?;

        Ok(out)
    }

    /// Returns the graph that reads elements in memory.
    fn load(place: &Place, shape: &[usize], dtype: DType) -> Self {
        let mut out = Self::new(shape);
        out.leaf(place, shape, false);
        out.push(Item::Load(dtype, 0));

        out
    }

    fn push(&mut self, item: Item) -> u16 {
        self.items.push(item);

        self.items.len() as u16 - 1
    }

    fn num(&mut self, dtype: DType, bits: u64) -> u16 {
        self.nums.push(bits);

        self.push(Item::Num(dtype))
    }

    /// Returns the strides along the axes of the graph for a tensor of a smaller shape.
    fn spread(&self, shape: &[usize], strides: impl Iterator<Item = i64>) -> Vec<i64> {
        let mut out = vec![0; self.shape.len() - shape.len()];
        out.extend(
            shape
                .iter()
                .zip(strides)
                .map(|(&d, s)| if d == 1 { 0 } else { s }),
        );

        out
    }

    fn leaf(&mut self, place: &Place, shape: &[usize], free: bool) -> u16 {
        let strides = self.spread(shape, place.strides.iter().map(|&s| s as i64));

        self.leaves.push(Leaf {
            array: Some(place.array.clone()),
            offset: place.offset as i64,
            strides,
            free,
        });

        self.leaves.len() as u16 - 1
    }

    /// Adds a tensor and all that it follows from. Returns its number.
    fn add(&mut self, cache: &mut Cache, t: &Tensor, seen: &[Seen]) -> Result<u16> {
        let node = Arc::as_ptr(&t.0);
        if let Some(&(_, id)) = self.known.iter().find(|(n, _)| *n == node) {
            return Ok(id);
        }

        let dtype = t.dtype();
        let id = match t.expr() {
            Some(expr) => self.follow(cache, t, &expr, seen)?,

            None => {
                let last =
                    |s: &&Seen| s.node == node && !s.apart && Arc::strong_count(&t.0) == s.uses;
                let free = seen.iter().any(|s| last(&s)) && !t.is_shared();
                let leaf = self.leaf(&t.ready(cache)?, t.shape(), free);

                self.push(Item::Load(dtype, leaf))
            }
        };
        self.known.push((node, id));

        Ok(id)
    }

    /// Adds an expression after its operands.
    fn follow(&mut self, cache: &mut Cache, t: &Tensor, expr: &Expr, seen: &[Seen]) -> Result<u16> {
        let dtype = t.dtype();

        let item = match expr {
            Expr::Num(bits) => return Ok(self.num(dtype, *bits)),
            Expr::Const(bits) => Item::Const(dtype, *bits),

            Expr::Line(first, steps) => {
                let strides = self.spread(t.shape(), steps.iter().copied());
                self.leaves.push(Leaf {
                    array: None,
                    offset: *first,
                    strides,
                    free: false,
                });

                Item::Line(dtype, self.leaves.len() as u16 - 1)
            }

            Expr::Fun(fun, inner, args) => {
                let mut ids = [0; 3];
                for (id, arg) in ids.iter_mut().zip(args) {
                    *id = self.add(cache, arg, seen)?;
                }

                Item::Fun(*fun, *inner, ids)
            }

            Expr::Cast(x) => Item::Cast(x.dtype(), dtype, self.add(cache, x, seen)?),

            Expr::Noise(word, seed, at) => {
                let id = self.add(cache, at, seen)?;
                let low = self.num(DType::U32, seed & 0xFFFF_FFFF);
                let high = self.num(DType::U32, seed >> 32);

                Item::Noise(*word, at.dtype(), [id, low, high])
            }

            Expr::Take([from, at]) => {
                let id = self.add(cache, at, seen)?;
                let array = flat(cache, from)?;
                self.leaves.push(Leaf {
                    array: Some(array),
                    offset: 0,
                    strides: vec![0; self.shape.len()],
                    free: false,
                });

                Item::Take(dtype, self.leaves.len() as u16 - 1, at.dtype(), id)
            }

            Expr::Fold(..) | Expr::Scan(..) | Expr::Dot(..) => {
                unreachable!("these have memory by now")
            }
        };

        Ok(self.push(item))
    }
}

/// Returns the elements of a tensor as an array without gaps.
pub(crate) fn flat(cache: &mut Cache, t: &Tensor) -> Result<Array> {
    let place = t.ready(cache)?;
    if let Some(array) = place.array(t.shape()) {
        return Ok(array);
    }

    let graph = Graph::load(&place, t.shape(), t.dtype());

    Ok(map(cache, t.device(), graph, t.dtype(), None)?.array)
}

/// Computes the elements of a pending tensor.
pub(crate) fn compute(cache: &mut Cache, t: &Tensor, expr: &Expr) -> Result<Place> {
    let device = t.device();

    let array = match expr {
        Expr::Fold(fun, axes, mean, x) => {
            let graph = Graph::of_arg(cache, expr, x)?;
            let mean = mean.then(|| x.len() / t.len());

            fold(cache, device, graph, axes, (*fun, t.dtype()), mean, None)?
        }

        Expr::Scan(fun, axis, x) => {
            let graph = Graph::of_arg(cache, expr, x)?;

            scan(cache, device, graph, *axis, (*fun, t.dtype()))?
        }

        Expr::Dot([a, b]) => dot::compute(cache, a, b)?,

        _ => {
            let seen = prepare(cache, expr)?;
            let mut graph = Graph::new(t.shape());
            graph.follow(cache, t, expr, &seen)?;

            return map(cache, device, graph, t.dtype(), None);
        }
    };

    Ok(Place::new(array, t.shape()))
}

impl Graph {
    /// Returns the graph for the operand of an expression with a kernel of its own.
    fn of_arg(cache: &mut Cache, expr: &Expr, x: &Tensor) -> Result<Self> {
        let seen = prepare(cache, expr)?;
        let mut out = Self::new(x.shape());
        out.add(cache, x, &seen)?;

        Ok(out)
    }
}

/// Writes the elements of `value` to memory. If it is `ours`, nobody reads it later.
pub(crate) fn assign(
    cache: &mut Cache,
    to: &Place,
    shape: &[usize],
    value: &Tensor,
    ours: bool,
) -> Result<()> {
    let mut graph = Graph::of(cache, value, shape)?;

    // The new elements may depend on the old ones. That is no problem if each depends
    // only on its own.
    let (low, high) = to.span(shape);
    let strides: Vec<i64> = to.strides.iter().map(|&s| s as i64).collect();
    let own = |leaf: &Leaf| {
        let steps = leaf.strides.iter().zip(&strides).zip(shape);
        leaf.offset == to.offset as i64 && steps.into_iter().all(|((a, b), &d)| d == 1 || a == b)
    };
    let reads = |leaf: &Leaf| {
        let array = leaf.array.as_ref();
        array.is_some_and(|array| array.is_with(&to.array)) && high >= low
    };
    let mut inside = graph.leaves.iter().filter(|leaf| reads(leaf));

    let is_safe = if ours || !value.is_pending() {
        inside.all(own)
    } else {
        inside.next().is_none()
    };

    if !is_safe {
        let old = value.ready(cache)?;
        let mut place = old.clone();
        if old.array.is_with(&to.array) {
            let copy = Graph::load(&old, value.shape(), value.dtype());
            place = map(cache, value.device(), copy, value.dtype(), None)?;
        }

        graph = Graph::new(shape);
        graph.leaf(&place, value.shape(), false);
        graph.push(Item::Load(value.dtype(), 0));
    }

    // All others that read the memory need the old elements.
    for node in to.array.readers() {
        let inside = is_safe && ours && graph.known.iter().any(|(n, _)| *n == Arc::as_ptr(&node));

        if !inside {
            Tensor(node).ready(cache)?;
        }
    }

    map(cache, value.device(), graph, value.dtype(), Some(to)).map(drop)
}

/// Computes each element of a graph, in new memory or in that of `to`.
fn map(
    cache: &mut Cache,
    device: &Device,
    mut graph: Graph,
    dtype: DType,
    to: Option<&Place>,
) -> Result<Place> {
    let shape = graph.shape.clone();
    let steps = dense(&shape);

    let place = match to {
        Some(to) => to.clone(),

        None => {
            let len = count(&shape)?;
            let fits = |leaf: &Leaf| {
                let array = leaf.array.as_ref();
                let same = array.is_some_and(|a| a.elem() == dtype.elem && a.len() == len);
                let pairs = leaf.strides.iter().zip(&steps).zip(&shape);

                leaf.free
                    && same
                    && pairs
                        .into_iter()
                        .all(|((&a, &b), &d)| d == 1 || a == b as i64)
            };
            let old = graph.leaves.iter().find(|leaf| fits(leaf));

            let array = match old.and_then(|leaf| leaf.array.clone()) {
                Some(array) => array,
                None => device.array(dtype.elem, len)?,
            };

            Place::new(array, &shape)
        }
    };

    let out = Leaf {
        array: Some(place.array.clone()),
        offset: place.offset as i64,
        strides: place.strides.iter().map(|&s| s as i64).collect(),
        free: false,
    };
    let plan = Plan::new(device, &graph, out, 0, Job::Map, None);

    // Groups must not share a word that they write.
    let bits = dtype.bits() as usize;
    if bits < 8 && !plan.is_packed(place.offset * bits) {
        let id = graph.items.len() as u16 - 1;
        let byte = byte(device);
        graph.push(Item::Cast(dtype, byte, id));
        let bytes = map(cache, device, graph, byte, None)?;

        if !place.is_dense(&shape) || !(place.offset * bits).is_multiple_of(WORD) {
            poke(&place, &shape, bits, &bytes.array)?;
            return Ok(place);
        }

        let len = [count(&shape)?];
        let mut graph = Graph::load(&Place::new(bytes.array, &len), &len, byte);
        graph.push(Item::Cast(byte, dtype, 0));
        let to = Place {
            array: place.array.clone(),
            offset: place.offset,
            strides: vec![1],
        };
        map(cache, device, graph, dtype, Some(&to))?;

        return Ok(place);
    }

    plan.launch(cache, device, &graph)?;

    Ok(place)
}

/// Returns the smallest type with an address of its own that a device has.
pub(crate) fn byte(device: &Device) -> DType {
    if device.caps().small_ints {
        DType::U8
    } else {
        DType::U32
    }
}

/// Writes elements of less than a byte that share words with others. The host does it,
/// one after another.
fn poke(to: &Place, shape: &[usize], bits: usize, from: &Array) -> Result<()> {
    let mut bytes = vec![0; from.bytes()];
    from.read(&mut bytes)?;
    let size = from.elem().bits() as usize / 8;

    let (low, high) = to.span(shape);
    let each = WORD / bits;
    let first = low / each * each;
    let len = (high + 1).next_multiple_of(each).min(to.array.len()) - first;
    let part = to.array.slice(first, len)?;
    let mut words = vec![0; part.bytes()];
    part.read(&mut words)?;

    let mut index = vec![0; shape.len()];
    for &v in bytes.iter().step_by(size) {
        let steps = index.iter().zip(&to.strides);
        let at = steps.map(|(&i, &s)| i as isize * s).sum::<isize>();
        let bit = ((to.offset as isize + at) as usize - first) * bits;
        let mask = (1 << bits) - 1;

        let byte = &mut words[bit / 8];
        *byte = *byte & !(mask << (bit % 8)) | (v & mask) << (bit % 8);

        for (i, &d) in index.iter_mut().zip(shape).rev() {
            *i += 1;
            if *i < d {
                break;
            }
            *i = 0;
        }
    }

    part.write(&words)
}

/// Combines the elements of a graph along the axes of a set. Returns the results in
/// row-major order, after an axis for the parts if `split` has several.
fn fold(
    cache: &mut Cache,
    device: &Device,
    mut graph: Graph,
    axes: &[bool],
    (fun, dtype): (Fun, DType),
    mean: Option<usize>,
    split: Option<Split>,
) -> Result<Array> {
    let kept: Vec<usize> = (graph.shape.iter().zip(axes))
        .map(|(&d, &folded)| if folded { 1 } else { d })
        .collect();
    let strides = (dense(&kept).iter().zip(axes))
        .map(|(&s, &folded)| if folded { 0 } else { s as i64 })
        .collect();

    let total = count(&kept)?;
    let set = (axes.iter().enumerate()).fold(0, |set, (k, &on)| set | u32::from(on) << k);
    let out = Leaf {
        array: None,
        offset: 0,
        strides,
        free: false,
    };

    let job = Job::Fold(fun, dtype, false);
    let mut plan = Plan::new(device, &graph, out, set, job, split);
    let parts = plan.split.parts;
    let last = parts == 1;

    if last && let Some(n) = mean {
        plan.key.job = Job::Fold(fun, dtype, true);
        let bits = dtype.encode(Num::Int(n as i128)).map_err(Error)?;
        graph.nums.push(bits);
    }

    let array = device.array(dtype.elem, total * parts)?;
    plan.out.array = Some(array.clone());
    plan.total = total;
    plan.launch(cache, device, &graph)?;

    if last || split.is_some() {
        return Ok(array);
    }

    let shape = [parts, total];
    let graph = Graph::load(&Place::new(array, &shape), &shape, dtype);

    fold(
        cache,
        device,
        graph,
        &[true, false],
        (fun, dtype),
        mean,
        None,
    )
}

/// Combines each element of a graph with all before it along an axis.
///
/// If groups share an axis, they first combine their parts, then those results are
/// combined in the same way, and tell each group what is before its part.
fn scan(
    cache: &mut Cache,
    device: &Device,
    graph: Graph,
    axis: usize,
    (fun, dtype): (Fun, DType),
) -> Result<Array> {
    let shape = graph.shape.clone();
    let array = device.array(dtype.elem, count(&shape)?)?;
    let out = Leaf {
        array: Some(array.clone()),
        offset: 0,
        strides: dense(&shape).iter().map(|&s| s as i64).collect(),
        free: false,
    };

    let job = Job::Scan(fun, dtype);
    let mut plan = Plan::new(device, &graph, out, 1 << axis, job, None);
    let tile = plan.key.tiles[0];
    if plan.key.is_folded(tile.axis as usize) {
        plan.split.tile = tile.len;
    }

    if plan.split.parts > 1 {
        let axes: Vec<bool> = (0..shape.len()).map(|k| k == axis).collect();
        let split = Some(plan.split);
        let sums = fold(
            cache,
            device,
            graph.clone(),
            &axes,
            (fun, dtype),
            None,
            split,
        )?;

        let total = count(&shape)? / shape[axis];
        let whole = [plan.split.parts, total];
        let sums = Graph::load(&Place::new(sums, &whole), &whole, dtype);
        plan.carry = Some(scan(cache, device, sums, 0, (fun, dtype))?);
        plan.total = total;
    }

    plan.launch(cache, device, &graph)?;

    Ok(array)
}
