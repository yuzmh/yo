//! Yolang for the rewrite engine: names of operations, and matching.

use yo_ana::{Fact, Real};
use yo_rule::{Expr, Host, Lit, Src};
pub use yo_yl::Op;
use yo_yl::{Class, Flags, Func, Scalar, Ty, Val, eval};

/// The most steps of a guard or of the result of a rule.
pub const STEPS: usize = 8;

/// Lowercase names of the operations that rules use.
// Rules write `add(x, y)`, and `Op::Add` has the documentation.
#[allow(missing_docs, non_upper_case_globals)]
pub mod op {
    use super::Op;

    macro_rules! names {
        ($($name:ident $op:ident)*) => { $(pub const $name: Op = Op::$op;)* };
    }

    names! {
        add Add sub Sub mul Mul udiv UDiv sdiv SDiv urem URem srem SRem
        mulhi_u MulHiU mulhi_s MulHiS and And or Or xor Xor shl Shl lshr LShr ashr AShr
        umin UMin umax UMax smin SMin smax SMax
        uadd_sat UAddSat usub_sat USubSat sadd_sat SAddSat ssub_sat SSubSat
        popcnt Popcnt clz Clz ctz Ctz bitrev BitRev fshl Fshl
        eq Eq ne Ne ult Ult ule Ule slt Slt sle Sle
        fadd FAdd fsub FSub fmul FMul fdiv FDiv fmin FMin fmax FMax fma Fma
        fneg FNeg fabs FAbs copysign CopySign sqrt Sqrt
        floor Floor ceil Ceil round Round ftrunc FTrunc
        exp Exp exp2 Exp2 log Log log2 Log2 sin Sin cos Cos tanh Tanh pow Pow
        feq FEq fne FNe flt FLt fle FLe select Select
        zext Zext sext Sext trunc Trunc stof SToF utof UToF ftos FToS ftou FToU
        fcast FCast bitcast Bitcast
        splat Splat reshape Reshape broadcast Broadcast
    }
}

/// Lowercase names of the flags that rules use.
// Rules write `add.nuw(x, y)`, and `Flags::NUW` has the documentation.
#[allow(missing_docs, non_upper_case_globals)]
pub mod flag {
    use super::Flags;

    macro_rules! names {
        ($($name:ident $flag:ident)*) => { $(pub const $name: u8 = Flags::$flag.0;)* };
    }

    names! {
        nsw NSW nuw NUW exact EXACT disjoint DISJOINT
        nnan NNAN ninf NINF nsz NSZ arcp ARCP contract CONTRACT reassoc REASSOC afn AFN
    }
}

/// A kernel with facts about its values, for matching.
pub(crate) struct View<'a> {
    pub(crate) func: &'a Func,
    pub(crate) facts: &'a [Fact],
}

impl Host for View<'_> {
    type Op = Op;
    type Val = Val;

    const OPS: usize = Op::ALL.len();

    fn index(op: Op) -> usize {
        op as usize
    }

    fn commutes(op: Op) -> bool {
        op.has(Class::COMM)
    }

    fn op(&self, v: Val) -> Op {
        self.func.inst(v).op
    }

    fn flags(&self, v: Val) -> u8 {
        self.func.inst(v).flags.0
    }

    fn args(&self, v: Val) -> &[Val] {
        self.func.args(v)
    }

    fn is_const(&self, v: Val) -> bool {
        self.func.inst(v).op == Op::Const
    }

    fn is_lit(&self, v: Val, lit: Lit) -> bool {
        let bits = self.func.bits(v);

        bits.is_some() && bits == literal(lit, self.func.ty(v).elem())
    }

    fn bits(&self, v: Val) -> u32 {
        self.func.ty(v).elem().bits()
    }

    fn prove(&self, expr: &Expr<Op>, vars: &[Val]) -> bool {
        self.evaluate(expr, vars)
            .is_some_and(|fact| fact.known() == Some(1))
    }
}

impl View<'_> {
    /// Returns what is known about the result of a guard, or `None` if its types or
    /// literals do not fit.
    fn evaluate(&self, expr: &Expr<Op>, vars: &[Val]) -> Option<Fact> {
        // Comparisons say how wide their operands are, so the type of the root is
        // only needed for literals without a neighbor.
        let types = infer(expr, None, |k| self.func.ty(vars[k as usize]))?;
        let mut facts = [Fact::any(Scalar::BOOL); STEPS];

        for (k, step) in expr.steps.iter().enumerate() {
            let (ty, arg) = (types[k].0.elem(), types[k].1.elem());
            let mut args = [Fact::any(Scalar::BOOL); 3];

            for (slot, &src) in args.iter_mut().zip(step.args()) {
                *slot = match src {
                    Src::Var(v) => self.facts[vars[v as usize].idx()],
                    Src::Step(s) => facts[s as usize],
                    Src::Lit(lit) => Fact::exact(arg, literal(lit, arg)?),
                    Src::Bits(v) => Fact::exact(arg, u64::from(self.bits(vars[v as usize]))),
                };
            }

            // The same number twice says more than two equal facts.
            let same = step.op == Op::FEq && step.args()[0] == step.args()[1];

            facts[k] = if same {
                Fact::truth((!args[0].real.may(Real::NAN)).then_some(true))
            } else {
                Fact::transfer(step.op, Flags::NONE, ty, &args[..step.args().len()])
            };
        }

        match expr.root {
            Src::Step(k) => Some(facts[k as usize]),
            _ => None,
        }
    }
}

/// Returns the bits of a literal, if the type can hold it.
pub(crate) fn literal(lit: Lit, elem: Scalar) -> Option<u64> {
    match lit {
        Lit::Int(v) if elem.is_int() => Some(v as u64 & elem.mask()),
        Lit::Real(v) if elem.is_float() => eval(Op::FCast, Scalar::F64, elem, &[v.to_bits()]),
        _ => None,
    }
}

/// Returns for each step the type of its result, and that of its operands, which is
/// also the type of literals among them. Entries after the last step say nothing.
///
/// Conversions name the type of their result, or have that of the root. Returns
/// `None` if a type stays unknown.
///
/// # Panics
///
/// If the expression has more than [`STEPS`] steps.
pub fn infer(
    expr: &Expr<Op>,
    root: Option<Ty>,
    var: impl Fn(u8) -> Ty,
) -> Option<[(Ty, Ty); STEPS]> {
    let count = expr.steps.len();
    let mut args = [None; STEPS];

    // The type of the result of a step, from that of its operands.
    let result = |k: usize, arg: Option<Ty>| {
        let step = &expr.steps[k];

        if step.op.has(Class::CMP) {
            return arg.map(|ty| ty.with(Scalar::BOOL));
        }

        if !step.op.has(Class::CAST) {
            return arg;
        }

        match step.ty {
            Some(v) => arg.map(|ty| ty.with(var(v).elem())),
            None => root.filter(|_| k + 1 == count),
        }
    };

    // First, types go up from the variables.
    for (k, step) in expr.steps.iter().enumerate() {
        let known = |src: &Src| match *src {
            Src::Var(v) => Some(var(v)),
            Src::Step(s) => result(s as usize, args[s as usize]),
            Src::Lit(_) | Src::Bits(_) => None,
        };

        // A width says its type if nothing else does.
        let width = |src: &Src| match *src {
            Src::Bits(v) => Some(var(v)),
            _ => None,
        };

        // The condition of a choice has another type than the choices.
        let skip = usize::from(step.op == Op::Select);
        let below = step.args()[skip..].iter().find_map(known);

        // Only the last step gives the root, and not all have its type.
        let like_root = !step.op.has(Class::CMP) && !step.op.has(Class::CAST);
        let above = root.filter(|_| like_root && k + 1 == count);

        args[k] = below
            .or_else(|| step.args().iter().find_map(width))
            .or(above);
    }

    // Then they go down, as an operation on literals alone learns its type from its
    // user.
    for (k, step) in expr.steps.iter().enumerate().rev() {
        let ty = args[k]?;

        for src in step.args() {
            if let Src::Step(s) = *src {
                args[s as usize].get_or_insert(ty);
            }
        }
    }

    let mut out = [(Ty::VOID, Ty::VOID); STEPS];

    for (k, slot) in out.iter_mut().enumerate().take(count) {
        *slot = (result(k, args[k])?, args[k]?);
    }

    Some(out)
}
