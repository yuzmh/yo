//! Rules as data.

/// A constant in a pattern.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Lit {
    /// An integer, reduced to the width of its type.
    Int(i64),

    /// A floating-point number.
    Real(f64),
}

/// A tree of operations.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Pat<O: 'static> {
    /// Any value.
    Var(&'static str),

    /// Any constant.
    Const(&'static str),

    /// One constant.
    Lit(Lit),

    /// The width of a variable, as a number of its type.
    Bits(&'static str),

    /// An operation.
    Node {
        /// The operation.
        op: O,

        /// The flags that it needs, or gets.
        flags: u8,

        /// The variable whose type it has. Only results use this.
        ty: Option<&'static str>,

        /// The operands.
        args: &'static [Pat<O>],
    },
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
    Holds(Pat<O>),

    /// The widths of two variables are related.
    Width(&'static str, Rel, &'static str),

    /// The width of a variable is related to a number.
    Fixed(&'static str, Rel, u32),
}

/// A rewrite rule.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Rule<O: 'static> {
    /// The name, unique in its catalog.
    pub name: &'static str,

    /// What the rule replaces.
    pub from: Pat<O>,

    /// When it applies.
    pub guards: &'static [Guard<O>],

    /// What comes in its place.
    pub to: Pat<O>,
}

/// Turns a literal of the macro into a [`Lit`].
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct Number<T>(pub T);

impl Number<i64> {
    /// Returns an integer.
    pub const fn lit(self) -> Lit {
        Lit::Int(self.0)
    }
}

impl Number<f64> {
    /// Returns a floating-point number.
    pub const fn lit(self) -> Lit {
        Lit::Real(self.0)
    }
}
