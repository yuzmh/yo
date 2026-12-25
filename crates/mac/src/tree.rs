//! What the parser gives: rules, before they become the data of `yo-rule`, or an error.

use proc_macro::{Ident, Span, TokenStream};

/// A message, and the place that it is about.
pub struct Error {
    pub span: Span,
    pub text: String,
}

/// A catalog.
pub struct Catalog {
    /// Documentation, visibility and `static`.
    pub head: TokenStream,

    pub name: Ident,
    pub rules: Vec<Rule>,
}

/// A rule. Variables are numbers, and the first one is the matched value.
pub struct Rule {
    /// The rule as it is written.
    pub text: String,

    pub vars: Vec<(String, Kind)>,
    pub from: Expr,
    pub guards: Vec<Guard>,
    pub to: Expr,
}

/// What a variable can be.
#[derive(Clone, Copy)]
pub enum Kind {
    Any,
    Const,

    /// The result of a step of the pattern.
    Step(usize),
}

/// A condition of a rule.
pub enum Guard {
    /// The expression is true.
    Holds(Expr),

    /// Two widths or numbers are so related.
    Width(Src, &'static str, Src),

    /// The variable has this type.
    Is(usize, Ident),
}

/// Operations with operands before their users.
#[derive(Default)]
pub struct Expr {
    pub steps: Vec<Step>,
    pub root: Src,
}

/// What stands after an operator.
#[derive(Default)]
pub struct Words {
    /// The type that a conversion names, as code.
    pub ty: Option<String>,

    /// Flags that a pattern needs, or a result gets.
    pub flags: Vec<Ident>,

    /// Flags that a result gets if the whole pattern has them.
    pub keep: Vec<Ident>,
}

impl PartialEq for Words {
    fn eq(&self, other: &Self) -> bool {
        let text = |l: &[Ident]| l.iter().map(Ident::to_string).collect::<Vec<_>>();

        text(&self.flags) == text(&other.flags)
            && text(&self.keep) == text(&other.keep)
            && self.ty == other.ty
    }
}

/// An operation.
pub struct Step {
    pub op: Ident,
    pub words: Words,
    pub args: Vec<Src>,
}

/// An operand.
#[derive(Clone, Copy, PartialEq, Default)]
pub enum Src {
    #[default]
    None,

    Var(usize),
    Bits(usize),
    Int(i64),

    /// The bits of a number of double precision.
    Real(u64),

    Step(usize),
}
