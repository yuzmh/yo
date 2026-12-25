//! Expressions with types.

use crate::{Expr, Host, Src};

/// How the type of a result follows from the operands.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Sort {
    /// The result has the type of the operands.
    Same,

    /// The result is a truth value.
    Truth,

    /// The first operand is a truth value. The others have the type of the result.
    Choice,

    /// The result has a type of its own.
    Cast,
}

/// A type, named after a value that has it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Type {
    /// That of the variable with this number.
    Of(u8),

    /// That of truth values.
    Truth,

    /// The one that the host knows by this number.
    Is(u8),
}

/// One operation of a [`Plan`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Call<O> {
    /// The operation.
    pub op: O,

    /// The flags that it gets.
    pub flags: u8,

    /// The flags that it gets if the whole pattern has them.
    pub keep: u8,

    /// The type of the result.
    pub ty: Type,

    /// The type of the operands, and so of literals and widths among them. For a
    /// choice it is that of the second and third.
    pub arg: Type,

    args: [Src; 3],
    len: u8,
}

impl<O> Call<O> {
    /// Returns the operands.
    pub fn args(&self) -> &[Src] {
        &self.args[..self.len as usize]
    }
}

/// An expression that is ready to be evaluated.
#[derive(Clone, PartialEq, Debug)]
pub struct Plan<O> {
    /// The operations, with operands before their users.
    pub calls: Vec<Call<O>>,

    /// The value of the expression.
    pub root: Src,

    /// Whether the variables in it can only be constants.
    pub is_const: bool,
}

impl<O: Copy> Plan<O> {
    /// Finds the types of an expression. `like_root` tells whether its value has the
    /// type of variable 0, as that of a result does. Returns `None` if a type stays
    /// unknown.
    pub fn new<H: Host<Op = O>>(expr: &Expr<O>, like_root: bool) -> Option<Self> {
        let steps = expr.steps;
        let sort = |k: usize| H::sort(steps[k].op);

        // The type of the result and of the operands of each step.
        let mut out = vec![None; steps.len()];
        let mut args = vec![None; steps.len()];

        if let Src::Step(k) = expr.root
            && like_root
        {
            out[k as usize] = Some(Type::Of(0));
        }

        // The first operand of a choice says nothing about the others.
        let typed = |k: usize| &steps[k].args[usize::from(sort(k) == Sort::Choice)..];

        loop {
            // Types go up from the variables, and then down to what is still unknown.
            for k in 0..steps.len() {
                let known = typed(k).iter().find_map(|a| match *a {
                    Src::Var(v) => Some(Type::Of(v)),
                    Src::Step(s) => out[s as usize],
                    _ => None,
                });
                args[k] = args[k].or(known);

                out[k] = match sort(k) {
                    Sort::Truth => Some(Type::Truth),
                    Sort::Cast => steps[k].ty.or(out[k]),
                    Sort::Same | Sort::Choice => args[k].or(out[k]),
                };
            }

            for k in (0..steps.len()).rev() {
                if matches!(sort(k), Sort::Same | Sort::Choice) {
                    args[k] = args[k].or(out[k]);
                }

                for a in typed(k) {
                    if let Src::Step(s) = *a {
                        out[s as usize] = out[s as usize].or(args[k]);
                    }
                }
            }

            // A width has the type of its variable if nothing else says more.
            let hint = (0..steps.len())
                .filter(|&k| args[k].is_none())
                .find_map(|k| {
                    typed(k).iter().find_map(|a| match *a {
                        Src::Bits(v) => Some((k, Type::Of(v))),
                        _ => None,
                    })
                });

            match hint {
                Some((k, ty)) => args[k] = Some(ty),
                None => break,
            }
        }

        let calls = steps.iter().zip(out.into_iter().zip(args));

        let calls = calls.map(|(s, (ty, arg))| {
            let mut args = [Src::Var(0); 3];
            args[..s.args.len()].copy_from_slice(s.args);

            Some(Call {
                op: s.op,
                flags: s.flags,
                keep: s.keep,
                ty: ty?,
                arg: arg?,
                args,
                len: s.args.len() as u8,
            })
        });

        Some(Self {
            calls: calls.collect::<Option<_>>()?,
            root: expr.root,
            is_const: false,
        })
    }

    /// Returns what the operations cost that have to run. Those of constants alone fold, and
    /// `is_const` tells which variables are constants.
    pub(crate) fn cost<H: Host<Op = O>>(&self, is_const: impl Fn(u8) -> bool) -> u32 {
        let paid = (0..self.calls.len()).filter(|&k| !self.folds(k, &is_const));

        paid.map(|k| H::cost(self.calls[k].op)).sum()
    }

    /// Returns whether the operands of an operation are all constant.
    fn folds(&self, k: usize, is_const: &impl Fn(u8) -> bool) -> bool {
        self.calls[k].args().iter().all(|a| match *a {
            Src::Lit(_) | Src::Bits(_) => true,
            Src::Step(s) => self.folds(s as usize, is_const),
            Src::Var(v) => is_const(v),
        })
    }

    /// Gives other numbers to the variables, and an order to operands that may be
    /// exchanged, so that equal conditions look equal.
    pub(crate) fn rename<H: Host<Op = O>>(&mut self, to: impl Fn(u8) -> u8) {
        let rename = |s: &mut Src| {
            if let Src::Var(v) | Src::Bits(v) = s {
                *v = to(*v);
            }
        };
        let retype = |t: &mut Type| {
            if let Type::Of(v) = t {
                *v = to(*v);
            }
        };

        for c in &mut self.calls {
            c.args[..c.len as usize].iter_mut().for_each(rename);
            retype(&mut c.ty);
            retype(&mut c.arg);

            if H::commutes(c.op) && rank(c.args[1]) < rank(c.args[0]) {
                c.args.swap(0, 1);
            }
        }

        rename(&mut self.root);
    }
}

/// Returns a number that orders operands.
fn rank(s: Src) -> (u8, u8) {
    match s {
        Src::Var(v) => (0, v),
        Src::Step(k) => (1, k),
        Src::Bits(v) => (2, v),
        Src::Lit(_) => (3, 0),
    }
}
