# Rewrite rules

The optimizer improves a kernel with rules. A rule says that one expression can be replaced by an
equal, cheaper one. The rules are data: each one is written once, and the same data serves the
optimizer, the exhaustive tests on small types, and proofs with an SMT solver where possible.

A rule looks like this (from the documentation of `yo-rule`):

```text
x + 0 => x;
x * C if pow2(C), 0 <s C => x <<us ctz(C);
```

The first rule removes adding zero. The second rewrites a multiplication by a power of two into a
shift. `C` with an uppercase letter matches only constants, `x` matches any value, and the condition
`pow2(C)` is checked when the rule is tried.

The macro `rules!` turns a list of rules into a static slice. The matcher of `yo-rule` compiles
the rules that a pass needs, and finds all of them in one walk over the kernel. A result replaces
an expression only if it costs no more than what it replaces.

The catalogs of `yo-opt` group the rules, and `yo_opt::CATALOGS` lists them.
The passes choose which catalogs to run; see [the pipeline](pipeline.md).

Conditions about values use the facts of `yo-ana`: a condition such as `x < y` holds when the
ranges of both values say so. If the analysis cannot tell, the rule does not apply.

To add a rule, see [Writing rules](../rust/rules.md).
