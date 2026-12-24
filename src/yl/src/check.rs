//! Checks of the rules that every kernel obeys.

use std::fmt;

use crate::{Blk, Class, Func, Op, Scalar, Space, Ty, Val};

/// A broken rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Invalid {
    /// The instruction that breaks it.
    pub at: Val,

    /// The rule.
    pub rule: String,
}

impl fmt::Display for Invalid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%{}: {}", self.at.0, self.rule)
    }
}

impl std::error::Error for Invalid {}

/// Checks types, visibility and structure.
pub fn verify(func: &Func) -> Result<(), Invalid> {
    let mut v = Verifier {
        func,
        seen: vec![false; func.len()],
    };

    v.block(Blk::ENTRY, None)
}

/// Returns from the function with an error at an instruction if a condition is
/// false.
macro_rules! rule {
    ($at:expr, $cond:expr, $($text:tt)*) => {
        if !$cond {
            return Err(Invalid { at: $at, rule: format!($($text)*) });
        }
    };
}

struct Verifier<'f> {
    func: &'f Func,

    /// Whether a value is visible at the current place.
    seen: Vec<bool>,
}

impl Verifier<'_> {
    /// Checks a block whose `yield` must give values of the types in `out`.
    fn block(&mut self, b: Blk, out: Option<&[Ty]>) -> Result<(), Invalid> {
        let f = self.func;
        let block = f.block(b);

        let mut shown: Vec<Val> = block.params().collect();

        for p in &shown {
            self.seen[p.idx()] = true;
        }

        for (k, &v) in block.insts.iter().enumerate() {
            let op = f.inst(v).op;
            let args = f.args(v);

            rule!(v, !self.seen[v.idx()], "stands in two places");
            rule!(v, !op.has(Class::FREE), "belongs to no block");

            for &a in args {
                rule!(v, a.idx() < f.len(), "%{} does not exist", a.0);

                let free = matches!(f.inst(a).op, Op::Const | Op::Param);
                rule!(v, free || self.seen[a.idx()], "%{} is not visible", a.0);
            }

            self.types(v)?;

            if op == Op::Yield {
                rule!(v, k + 1 == block.insts.len(), "yield ends a block");
                rule!(v, out.is_some(), "the kernel gives no values");

                let given = self.all(args);
                rule!(v, Some(&given[..]) == out, "gives {given:?} for {out:?}");
            }

            self.flow(v)?;

            self.seen[v.idx()] = true;
            shown.push(v);

            for r in f.results(v) {
                self.seen[r.idx()] = true;
                shown.push(r);
            }
        }

        if out.is_some() && f.terminator(b).is_none() {
            let at = block.insts.last().copied().unwrap_or(Val::NONE);
            rule!(at, false, "block {} does not end with yield", b.0);
        }

        // Values are visible in their block and the blocks inside it only.
        for v in shown {
            self.seen[v.idx()] = false;
        }

        Ok(())
    }

    /// Returns the types of values.
    fn all(&self, vals: &[Val]) -> Vec<Ty> {
        vals.iter().map(|&v| self.func.ty(v)).collect()
    }

    /// Checks a loop or condition and the blocks that it owns. Others pass.
    fn flow(&mut self, v: Val) -> Result<(), Invalid> {
        let f = self.func;
        let inst = f.inst(v);

        if !inst.op.has(Class::FLOW) {
            return Ok(());
        }

        let args = f.args(v);
        let results: Vec<Ty> = f.results(v).map(|r| f.ty(r)).collect();

        match inst.op {
            Op::Loop => {
                rule!(v, args.len() >= 3, "a loop has bounds and a step");

                let ty = f.ty(args[0]);
                rule!(v, ty.is_scalar() && ty.elem().is_int(), "counts {ty:?}");
                rule!(v, args[..3].iter().all(|&a| f.ty(a) == ty), "mixed bounds");
                rule!(v, self.all(&args[3..]) == results, "carries other types");

                // The body takes the counter, then the carried values.
                let params = [&[ty], &results[..]].concat();
                let got: Vec<Ty> = f.block(inst.body()).params().map(|p| f.ty(p)).collect();
                rule!(v, got == params, "the body takes {got:?}, not {params:?}");

                self.block(inst.body(), Some(&results))?;
            }

            Op::Repeat => {
                rule!(v, self.all(args) == results, "carries other types");

                // The body gives the condition, then the carried values.
                let out = [&[Ty::BOOL], &results[..]].concat();
                self.block(inst.body(), Some(&out))?;
            }

            Op::If => {
                rule!(v, f.ty(args[0]) == Ty::BOOL, "needs one Boolean");

                for arm in inst.arms() {
                    rule!(v, f.block(arm).params().len() == 0, "arms take nothing");
                    self.block(arm, Some(&results))?;
                }
            }

            _ => {}
        }

        Ok(())
    }

    /// Checks the types of an instruction and its operands.
    fn types(&self, v: Val) -> Result<(), Invalid> {
        let f = self.func;
        let inst = f.inst(v);
        let (op, ty) = (inst.op, inst.ty);

        let args = f.args(v);
        let at = |k: usize| f.ty(args[k]);

        if !matches!(op, Op::Loop | Op::Repeat | Op::Yield) {
            rule!(v, args.len() == op.arity(), "takes {} operands", op.arity());
        }

        if op.has(Class::ELEM) {
            for &a in args {
                rule!(v, f.ty(a).fits(ty), "{:?} does not fit {ty:?}", f.ty(a));
            }
        }

        // Operations on elements.
        if op.has(Class::CAST) {
            let (from, to) = (at(0).elem(), ty.elem());

            let ok = match op {
                Op::Zext | Op::Sext => from.is_int() && to.is_int() && from.bits() < to.bits(),
                Op::Trunc => from.is_int() && to.is_int() && from.bits() > to.bits(),
                Op::SToF | Op::UToF => from.is_int() && to.is_float(),
                Op::FToS | Op::FToU => from.is_float() && to.is_int(),
                Op::FCast => from.is_float() && to.is_float() && from != to,
                _ => from.bits() == to.bits() && from.space().is_none() && to.space().is_none(),
            };

            rule!(v, ok, "converts {from} to {to}");
        } else if op == Op::Select {
            rule!(v, at(0).elem() == Scalar::BOOL, "needs Booleans");
            rule!(v, at(1) == ty && at(2) == ty, "chooses other types");
        } else if op.has(Class::ELEM) {
            let from = at(0);

            let ok = if op.has(Class::INT) {
                from.elem().is_int()
            } else {
                from.elem().is_float()
            };

            rule!(v, ok, "works on {from:?}");
            rule!(v, args.iter().all(|&a| f.ty(a) == from), "mixed operands");

            let bytes = matches!(op, Op::UDot4 | Op::SDot4 | Op::USDot4);
            rule!(v, !bytes || from.elem() == Scalar::I32, "needs 32 bits");

            let out = if op.has(Class::CMP) {
                from.with(Scalar::BOOL)
            } else {
                from
            };

            rule!(v, ty == out, "gives {out:?}, not {ty:?}");
        }

        // Operations that arrange or combine elements.
        match op {
            Op::Splat => rule!(v, at(0) == Ty::scalar(ty.elem()), "needs one element"),
            Op::Extract | Op::Insert => rule!(v, inst.imm() < at(0).lanes(), "no such lane"),
            Op::Iota => rule!(v, ty.elem().is_int(), "indices are integers"),

            Op::Lookup => {
                let (from, index) = (at(0), at(1));

                rule!(v, !from.is_tile() && !from.is_scalable(), "needs a vector");
                rule!(v, index.elem().is_int(), "indices are integers");
                rule!(v, ty == index.with(from.elem()), "gives other elements");
            }

            Op::Compress => {
                rule!(v, !ty.is_tile() && !ty.is_scalable(), "needs a vector");
                rule!(v, at(0) == ty, "gives another type");
                rule!(v, at(1) == ty.with(Scalar::BOOL), "the mask is {:?}", at(1));
            }

            Op::Reshape => rule!(v, f.count(at(0)) == f.count(ty), "changes the count"),
            Op::Assume => rule!(v, at(0) == Ty::BOOL, "needs one Boolean"),

            Op::Broadcast => {
                let to = f.shape(ty);
                let common = f.shape(at(0)).broadcast(to);

                rule!(v, common.as_ref() == Some(to), "shapes do not fit");
            }

            Op::Permute => {
                let (from, to) = (f.shape(at(0)).dims(), f.shape(ty).dims());
                let source = |k: usize| (inst.imm() >> (4 * k) & 15) as usize;

                let ok = from.len() == to.len()
                    && (0..to.len()).all(|k| from.get(source(k)) == Some(&to[k]));

                rule!(v, ok, "shapes do not fit");
            }

            Op::Reduce | Op::Scan | Op::SubReduce | Op::SubScan | Op::Atomic => {
                let elem = at(args.len() - 1).elem();
                let monoid = inst.monoid();

                let combines = monoid.is_monoid() && monoid.has(Class::INT) == elem.is_int();
                let swaps = op == Op::Atomic && monoid == Op::Select;

                rule!(v, combines || swaps, "{monoid:?} cannot combine {elem}");
                rule!(v, ty.elem() == elem, "gives {elem}, not {ty:?}");
            }

            _ => {}
        }

        // Accesses to memory.
        let data = match op {
            Op::Load | Op::LoadMask => ty,
            Op::Store | Op::StoreMask | Op::Atomic | Op::Cas => at(2),
            _ => return Ok(()),
        };

        let (ptr, index) = (at(0), at(1));
        rule!(v, ptr.elem().space().is_some(), "needs a pointer");
        rule!(v, ptr.is_scalar(), "needs one pointer");

        let wide = matches!(index.elem(), Scalar::I32 | Scalar::I64);
        rule!(v, wide, "indices have 32 or 64 bits");

        // A scalar index with a vector addresses neighbors.
        let near = index.is_scalar() && data.is_vector();
        rule!(v, index.fits(data) || near, "{index:?} addresses {data:?}");

        if matches!(op, Op::LoadMask | Op::StoreMask) {
            let mask = at(args.len() - 1);
            rule!(v, mask == data.with(Scalar::BOOL), "the mask is {mask:?}");
        }

        let base = f.inst(args[0]);

        if base.op == Op::Alloc {
            // Local memory is typed, since not every target can reinterpret it.
            let elem = Scalar::from_code(base.sub);
            rule!(v, elem == data.elem(), "{elem} memory holds {data:?}");
        } else {
            let global = ptr.elem().space() == Some(Space::Global);
            rule!(v, global, "local memory comes from alloc");
        }

        Ok(())
    }
}
