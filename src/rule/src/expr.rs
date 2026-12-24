//! Expressions in the order in which a host evaluates them.

use crate::{Lit, Pat};

/// An operand of a [`Step`].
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
pub struct Step<O> {
    /// The operation.
    pub op: O,

    /// Its flags.
    pub flags: u8,

    /// The variable whose type it has, if that is not implied.
    pub ty: Option<u8>,

    args: [Src; 3],
    len: u8,
}

impl<O> Step<O> {
    /// Returns the operands.
    pub fn args(&self) -> &[Src] {
        &self.args[..self.len as usize]
    }
}

/// A result or a guard, with operands before their users.
#[derive(Clone, PartialEq, Debug)]
pub struct Expr<O> {
    /// The operations.
    pub steps: Vec<Step<O>>,

    /// The value of the expression.
    pub root: Src,
}

impl<O: Copy> Expr<O> {
    /// Compiles a pattern whose variables have the given names.
    ///
    /// # Panics
    ///
    /// If the pattern names an unknown variable, or an operation has more than
    /// three operands.
    pub fn new(pat: &Pat<O>, vars: &[&str]) -> Self {
        let mut steps = Vec::new();
        let root = Self::add(pat, vars, &mut steps);

        Self { steps, root }
    }

    /// Appends the steps of a pattern, and returns its value.
    fn add(pat: &Pat<O>, vars: &[&str], steps: &mut Vec<Step<O>>) -> Src {
        let var = |name: &str| {
            let at = vars.iter().position(|v| *v == name);

            at.unwrap_or_else(|| panic!("`{name}` is not in the pattern")) as u8
        };

        match *pat {
            Pat::Var(name) | Pat::Const(name) => Src::Var(var(name)),
            Pat::Lit(lit) => Src::Lit(lit),
            Pat::Bits(name) => Src::Bits(var(name)),

            Pat::Node {
                op,
                flags,
                ty,
                args,
            } => {
                assert!(args.len() <= 3, "operations have up to three operands");

                let mut out = [Src::Var(0); 3];

                for (slot, a) in out.iter_mut().zip(args) {
                    *slot = Self::add(a, vars, steps);
                }

                steps.push(Step {
                    op,
                    flags,
                    ty: ty.map(var),
                    args: out,
                    len: args.len() as u8,
                });

                Src::Step(steps.len() as u8 - 1)
            }
        }
    }
}
