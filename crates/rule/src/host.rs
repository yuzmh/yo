//! What the engine asks about a language and its programs.

use crate::{Lit, Plan, Sort};

/// A program that rules can match, and its language.
pub trait Host {
    /// Operations.
    type Op: Copy + Eq + 'static;
    /// Names of values.
    type Val: Copy + Eq;

    /// The number of operations.
    const OPS: usize;

    /// The operation of constants.
    const CONST: Self::Op;

    /// Returns the number of an operation, below [`OPS`](Self::OPS).
    fn index(op: Self::Op) -> usize;

    /// Returns whether the first two operands may be exchanged.
    fn commutes(op: Self::Op) -> bool;

    /// Returns how an operation is typed.
    fn sort(op: Self::Op) -> Sort;

    /// Returns what an operation costs.
    fn cost(op: Self::Op) -> u32;

    /// Returns the operation that gives a value.
    fn op(&self, v: Self::Val) -> Self::Op;

    /// Returns the flags of the operation.
    fn flags(&self, v: Self::Val) -> u8;

    /// Returns the operands.
    fn args(&self, v: Self::Val) -> &[Self::Val];

    /// Returns whether a value is the given constant.
    fn is_lit(&self, v: Self::Val, lit: Lit) -> bool;

    /// Returns the number that stands for the type of a value.
    fn ty(&self, v: Self::Val) -> u8;

    /// Returns the width of a value.
    fn bits(&self, v: Self::Val) -> u32;

    /// Returns whether a value has several users, so that it stays when one of them
    /// is replaced.
    fn is_shared(&self, v: Self::Val) -> bool;

    /// Returns whether the condition is certainly true for these variables.
    fn prove(&self, plan: &Plan<Self::Op>, vars: &[Self::Val]) -> bool;
}
