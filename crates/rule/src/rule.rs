//! Rules as data.

use crate::Type;

/// A constant in a rule.
#[derive(Clone, Copy, Debug)]
pub enum Lit {
    /// An integer, reduced to the width of its type.
    Int(i64),

    /// A floating-point number.
    Real(f64),
}

impl PartialEq for Lit {
    /// Tells the zeros apart, and finds a NaN equal to itself.
    fn eq(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Real(a), Self::Real(b)) => a.to_bits() == b.to_bits(),
            _ => false,
        }
    }
}

/// An operand.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Src {
    /// The variable with this number.
    Var(u8),

    /// A constant.
    Lit(Lit),

    /// The width of the variable with this number.
    Bits(u8),

    /// The result of an earlier step.
    Step(u8),
}

/// One operation of an expression.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Step<O: 'static> {
    /// The operation.
    pub op: O,

    /// The flags that it needs in a pattern, and gets in a result.
    pub flags: u8,

    /// The flags that it gets in a result if all operations of the pattern that can
    /// have them do. The host tells what they mean.
    pub keep: u8,

    /// The type that a conversion gives, if it names one.
    pub ty: Option<Type>,

    /// The operands, of which there are up to three.
    pub args: &'static [Src],
}

/// Operations, with operands before their users. Equal ones are the same step.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Expr<O: 'static> {
    /// The operations.
    pub steps: &'static [Step<O>],

    /// The value of the expression.
    pub root: Src,
}

/// What a variable can be.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Any value.
    Any,

    /// Any constant.
    Const,

    /// The result of this step of the pattern.
    Step(u8),
}

/// A variable of a rule.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Var {
    /// The name.
    pub name: &'static str,

    /// What it can be.
    pub kind: Kind,
}

/// A relation of widths.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rel {
    /// Equal.
    Eq,

    /// Less than.
    Lt,

    /// Less than or equal.
    Le,
}

impl Rel {
    /// Returns whether two widths are so related.
    pub fn holds(self, a: u32, b: u32) -> bool {
        match self {
            Self::Eq => a == b,
            Self::Lt => a < b,
            Self::Le => a <= b,
        }
    }
}

/// A condition of a rule.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Guard<O: 'static> {
    /// The expression is true.
    Holds(Expr<O>),

    /// Two widths or numbers are so related.
    Width(Src, Rel, Src),

    /// The variable with this number has the type that the host knows by this one.
    Is(u8, u8),
}

/// A rewrite rule.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Rule<O: 'static> {
    /// The rule as it is written, which is its name.
    pub name: &'static str,

    /// The variables. The first is `root`, the matched value.
    pub vars: &'static [Var],

    /// What the rule replaces.
    pub from: Expr<O>,

    /// When it applies.
    pub guards: &'static [Guard<O>],

    /// What comes in its place.
    pub to: Expr<O>,
}
