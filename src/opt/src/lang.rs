//! Yolang for the rewrite engine: names of operations, and matching.

use yo_ana::Fact;
use yo_rule::{Expr, Host, Lit, Src};
use yo_yl::{Class, Flags, Func, Scalar, Ty, Val};

pub use yo_yl::Op;

/// Lowercase names of the operations that rules use.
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
    pub func: &'a Func,
    pub facts: &'a [Fact],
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
        // Comparisons say how wide their operands are, so the type of the root is
        // only needed for literals without a neighbor.
        let Some(types) = infer(expr, None, |k| self.func.ty(vars[k as usize])) else {
            return false;
        };
        let mut facts = [Fact::any(Scalar::BOOL); 16];
        for (k, step) in expr.steps.iter().enumerate() {
            let mut args = [Fact::any(Scalar::BOOL); 3];
            for (slot, &src) in args.iter_mut().zip(step.args()) {
                *slot = match src {
                    Src::Var(v) => self.facts[vars[v as usize].idx()],
                    Src::Step(s) => facts[s as usize],
                    Src::Lit(lit) => {
                        let elem = types[k].1.elem();
                        match literal(lit, elem) {
                            Some(bits) => Fact::exact(elem, bits),
                            None => return false,
                        }
                    }
                    Src::Bits(v) => {
                        let bits = self.func.ty(vars[v as usize]).elem().bits();
                        Fact::exact(types[k].1.elem(), u64::from(bits))
                    }
                };
            }
            let args = &args[..step.args().len()];
            // The same number twice says more than two equal facts.
            let same = step.op == Op::FEq && step.args()[0] == step.args()[1];
            facts[k] = if same {
                Fact::truth((!args[0].real.may(yo_ana::Real::NAN)).then_some(true))
            } else {
                Fact::transfer(step.op, Flags::NONE, types[k].0.elem(), args)
            };
        }

        matches!(expr.root, Src::Step(k) if facts[k as usize].known() == Some(1))
    }
}

/// Returns the bits of a literal, if the type can hold it.
pub(crate) fn literal(lit: Lit, elem: Scalar) -> Option<u64> {
    match lit {
        Lit::Int(v) if elem.is_int() => Some(v as u64 & elem.mask()),
        Lit::Real(v) if elem.is_float() => {
            yo_yl::eval(Op::FCast, Scalar::F64, elem, &[v.to_bits()]).or(Some(v.to_bits()))
        }
        _ => None,
    }
}

/// Returns for each step the type of its result, and that of its operands, which
/// is also the type of literals among them.
///
/// Conversions name the type of their result, or have that of the root.
pub fn infer(expr: &Expr<Op>, root: Option<Ty>, var: impl Fn(u8) -> Ty) -> Option<Vec<(Ty, Ty)>> {
    // The types of operands, from what is below each step. An operation on literals
    // alone learns its type from its user.
    let mut args: Vec<Option<Ty>> = Vec::with_capacity(expr.steps.len());
    let result = |k: usize, arg: Option<Ty>| {
        let step = &expr.steps[k];
        if step.op.has(Class::CMP) {
            arg.map(|ty| ty.with(Scalar::BOOL))
        } else if step.op.has(Class::CAST) {
            let last = k + 1 == expr.steps.len();
            match step.ty {
                Some(v) => arg.map(|ty| ty.with(var(v).elem())),
                None => root.filter(|_| last),
            }
        } else {
            arg
        }
    };
    for (k, step) in expr.steps.iter().enumerate() {
        let known = |src: &Src| match *src {
            Src::Var(v) => Some(var(v)),
            Src::Step(s) => result(s as usize, args[s as usize]),
            Src::Lit(_) | Src::Bits(_) => None,
        };
        let skip = usize::from(step.op == Op::Select);
        // A width says its type if nothing else does.
        let width = step.args().iter().find_map(|a| match *a {
            Src::Bits(v) => Some(var(v)),
            _ => None,
        });
        let arg = step.args()[skip..].iter().find_map(known).or(width);
        let last = k + 1 == expr.steps.len();
        let own = root.filter(|_| last && !step.op.has(Class::CMP) && !step.op.has(Class::CAST));
        args.push(arg.or(own));
    }
    for k in (0..expr.steps.len()).rev() {
        let ty = args[k]?;
        for src in expr.steps[k].args() {
            if let Src::Step(s) = *src {
                let slot = &mut args[s as usize];
                *slot = slot.or(Some(ty));
            }
        }
    }

    (args.iter().enumerate())
        .map(|(k, &arg)| Some((result(k, arg)?, arg?)))
        .collect()
}
