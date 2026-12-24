# Writing rules

A rule is written inside a `rules!` macro, in `yo-rule`. The macro turns the rules into a static
slice of data, which the matcher of the optimizer finds in one walk over a kernel. The syntax is in
the documentation of `yo-rule`. A rule has the form `pattern => result;`, or
`pattern if conditions => result;`:

```text
rules! {
    use crate::lang;
    /// Sums and products.
    pub static INT;

    let pow2(c) = popcnt(c) == 1;

    x + 0 => x;
    x * C if pow2(C), 0 <s C => x <<us ctz(C);
}
```

- `x` matches any value. `C`, with an uppercase letter, matches only a constant. A name that comes
  again must be the same value.
- Operands of commutative operations match in both orders.
- `if` conditions about constants are evaluated; for others, the host may use what it knows about the
  values. If it cannot tell, the rule does not apply.
- A result is taken only if it costs no more than the pattern it replaces.

Every rule is written once and tested with the same data. The tests of `yo-opt` check each catalog on
small types exhaustively, and where possible the rules are proved with an SMT solver. So a new rule
needs a test that covers the operations it matches, and it belongs to the catalog of its kind in
`crates/opt`. Run `cargo test --workspace` after you add it.

The rules of the repository are the best examples; read a catalog in `crates/opt/src` before you add a
rule to it. See also [Rewrite rules](../how/rules.md).
