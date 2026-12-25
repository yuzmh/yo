# yo-opt

The optimizer. It takes a `Func` and a device's `Caps`, and returns a lowered `Func`.

- `optimize(f, caps, level)` runs the passes in order and returns the `Func` and a `Report`. The order
  is in [the pipeline](../../how/pipeline.md).
- `Report` has `stats` (the simplifier's counts), `versioned` and `packed`.
- `simp` simplifies a `Func` with the rules, and counts what it did in `Stats`. `compact` only removes what is
  unused.
- `distribute` cuts tiles into the work of groups and threads. `lower` replaces what a backend lacks.
- `rules()` gives the matcher of all rules, and `CATALOGS` and `Catalog` name the catalogs.
- `cost` gives the cost of an expression, which decides whether a rule is applied.
- The module `lang` tells the matcher of `yo-rule` what the operations of Yolang are.
- `Level` is re-exported from `yo-device`.
