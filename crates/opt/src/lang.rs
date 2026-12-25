//! Yolang for the rewrite engine: names of operations, and matching.

use yo_ana::Fact;
use yo_rule::{Call, Host, Lit, Plan, Sort, Src, Type};
pub use yo_yl::Op;
use yo_yl::{Class, Flags, Func, Scalar, Val, eval};

use crate::cost;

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
        pdep Pdep pext Pext clmul ClMul clmul_hi ClMulHi
        udot4 UDot4 sdot4 SDot4 usdot4 USDot4 sdot2 SDot2
        eq Eq ne Ne ult Ult ule Ule slt Slt sle Sle
        fadd FAdd fsub FSub fmul FMul fdiv FDiv fmin FMin fmax FMax fma Fma
        fneg FNeg fabs FAbs copysign CopySign sqrt Sqrt
        floor Floor ceil Ceil round Round ftrunc FTrunc
        exp Exp exp2 Exp2 log Log log2 Log2 sin Sin cos Cos tanh Tanh pow Pow
        feq FEq fne FNe flt FLt fle FLe select Select lazy If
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

    pub const same: u8 = u8::MAX;

    /// Stands for `nsw` and `nuw` together among the flags that a result keeps.
    pub const both: u8 = 128;
}

/// Names of the types that rules use.
#[allow(missing_docs, non_upper_case_globals)]
pub mod ty {
    use yo_yl::Scalar;

    macro_rules! names {
        ($($name:ident $ty:ident)*) => { $(pub const $name: u8 = Scalar::$ty.code();)* };
    }

    names! { i8 I8 i16 I16 i32 I32 i64 I64 f16 F16 bf16 BF16 f32 F32 f64 F64 }
}

/// A kernel with facts about its values, for matching.
pub struct View<'a> {
    /// The kernel.
    pub func: &'a Func,

    /// What is known about each value.
    pub facts: &'a [Fact],

    /// How many users each value has.
    pub uses: &'a [u32],
}

impl Host for View<'_> {
    type Op = Op;
    type Val = Val;

    const OPS: usize = Op::ALL.len();
    const CONST: Op = Op::Const;

    fn index(op: Op) -> usize {
        op as usize
    }

    fn commutes(op: Op) -> bool {
        op.has(Class::COMM)
    }

    fn sort(op: Op) -> Sort {
        if matches!(op, Op::Select | Op::If) {
            Sort::Choice
        } else if op.has(Class::CMP) {
            Sort::Truth
        } else if op.has(Class::CAST) {
            Sort::Cast
        } else {
            Sort::Same
        }
    }

    fn cost(op: Op) -> u32 {
        cost(op)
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

    fn is_lit(&self, v: Val, lit: Lit) -> bool {
        let bits = self.func.bits(v);

        bits.is_some() && bits == literal(lit, self.func.ty(v).elem())
    }

    fn ty(&self, v: Val) -> u8 {
        self.func.ty(v).elem().code()
    }

    fn bits(&self, v: Val) -> u32 {
        self.func.ty(v).elem().bits()
    }

    fn is_shared(&self, v: Val) -> bool {
        self.uses[v.idx()] > 1
    }

    fn prove(&self, plan: &Plan<Op>, vars: &[Val]) -> bool {
        let truth = if plan.is_const {
            self.number(plan, plan.root, Type::Truth, vars)
        } else {
            let fact = self.fact(plan, plan.root, Type::Truth, vars);
            fact.and_then(|f| f.known())
        };

        truth == Some(1)
    }
}

impl View<'_> {
    /// Returns the value of an operand whose variables are constants, or `None` if
    /// it has none.
    fn number(&self, plan: &Plan<Op>, src: Src, ty: Type, vars: &[Val]) -> Option<u64> {
        let call = match src {
            Src::Var(v) => return self.func.bits(vars[v as usize]),
            Src::Lit(lit) => return literal(lit, elem(self.func, ty, vars)),
            Src::Bits(v) => return Some(self.width(v, vars) & elem(self.func, ty, vars).mask()),
            Src::Step(k) => &plan.calls[k as usize],
        };

        let mut args = [0; 3];

        for (slot, &a) in args.iter_mut().zip(call.args()) {
            *slot = self.number(plan, a, call.arg, vars)?;
        }

        let [from, to] = [call.arg, call.ty].map(|ty| elem(self.func, ty, vars));

        eval(call.op, from, to, &args[..call.args().len()])
    }

    /// Returns what is known about an operand, or `None` if a literal does not fit
    /// its type.
    fn fact(&self, plan: &Plan<Op>, src: Src, ty: Type, vars: &[Val]) -> Option<Fact> {
        let of = elem(self.func, ty, vars);

        let call = match src {
            Src::Var(v) => return Some(self.facts[vars[v as usize].idx()]),
            Src::Lit(lit) => return Some(Fact::exact(of, literal(lit, of)?)),
            Src::Bits(v) => return Some(Fact::exact(of, self.width(v, vars))),
            Src::Step(k) => &plan.calls[k as usize],
        };

        let mut args = [Fact::any(Scalar::BOOL); 3];

        for (slot, &a) in args.iter_mut().zip(call.args()) {
            *slot = self.fact(plan, a, call.arg, vars)?;
        }

        let to = elem(self.func, call.ty, vars);
        let args = &args[..call.args().len()];

        Some(Fact::transfer(call.op, Flags::NONE, to, args))
    }

    fn width(&self, v: u8, vars: &[Val]) -> u64 {
        u64::from(self.bits(vars[v as usize]))
    }
}

/// Returns the flags of an integer operation in the result of a rule, given those that
/// all operations of the pattern have.
pub fn granted(call: &Call<Op>, all: Flags) -> Flags {
    let both = Flags::NSW | Flags::NUW;
    let pair = call.keep & flag::both != 0 && all.has(both);

    Flags(call.flags | call.keep & all.0 & both.0 | if pair { both.0 } else { 0 })
}

/// Returns what a type of a plan stands for, given the values of the variables.
pub(crate) fn elem(f: &Func, ty: Type, vars: &[Val]) -> Scalar {
    match ty {
        Type::Of(v) => f.ty(vars[v as usize]).elem(),
        Type::Truth => Scalar::BOOL,
        Type::Is(code) => Scalar::from_code(code),
    }
}

/// Returns the bits of a literal, if the type can hold it.
pub fn literal(lit: Lit, elem: Scalar) -> Option<u64> {
    match lit {
        Lit::Int(v) if elem.is_int() => Some(v as u64 & elem.mask()),
        Lit::Real(v) if elem.is_float() => eval(Op::FCast, Scalar::F64, elem, &[v.to_bits()]),
        _ => None,
    }
}
