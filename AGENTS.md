# Yo conventions

Yo compiles kernels for CPUs. Yolang (`yo-yl`) is its
intermediate representation. [LLVR](https://github.com/yuzmh/llvr) provides LLVM.
It is a project of its own, in its own repository: nothing here changes it, and it knows
nothing of Yo.

## Architecture

- `yl` knows nothing of the rest. `rule` knows no representation. `ana` and `opt`
  build on both, `llvm`, `cpu` and `rocm` on those, `yo` and `py` on everything.
- `lang` is the typed language of kernels, and builds on `yl` alone. `py` only converts
  objects and errors: what a kernel in Rust can use as well belongs in `lang` or `yo`.
- A layout or algorithm that matters for speed is chosen by a benchmark in the
  `benches/` of its crate. The reason stands next to the code.
- Rules are data. Each is tested exhaustively on small types, and proved with an SMT
  solver where possible.

## Files

- Trees are flat: `crates/<crate>/src/<name>.rs`, without folders below.
- Names are as short as they can be understood, singular and of one word: `mem.rs`, not
  `memory.rs`, `simp.rs`, not `simplify.rs`, `split.rs`, not `tile_partitioning.rs`.
- One file is one thing, as a whole. Do not split a thing only because it is long: the
  limit is 1,000 lines, and a file of 900 lines about one thing is fine. Fragments that
  only make sense together belong in one file.
- `lib.rs` has only documentation, declarations and re-exports.

## Imports

- At the top of the file, one `use` for each crate.
- Three groups with a blank line between them: `std`, other crates, `crate`.

## Bodies

Code has to breathe. A reader sees the steps of a function from its shape.

- A blank line separates the steps of a body: guards, reading inputs, each
  computation, emitting, the result.
- A blank line goes before and after each `if`, `for`, `while`, `match` or `loop` of
  several lines, unless it is the first or last thing of its block. A `let` that only
  feeds the block may stay attached to it.
- A blank line goes before the final expression or `return`, unless the body has only
  one or two lines.
- Match arms of several lines are separated by blank lines. One-line arms stay
  together.
- No more than about five statements follow each other without a blank line. Lines
  that belong together stay together: do not put a blank line after every line.
- Fields with documentation are separated by blank lines.
- A long chain or nested call becomes named steps.
- A function that does several things becomes several functions, if each has a good
  name and makes sense alone. A long function with clear steps is better than pieces
  that are called once and have to be read together.
- Early returns and `let else` instead of nesting.

Not like this:

    let args = f.args(v);
    let ptr = self.get(args[0]);
    let mut out = self.b.bits(ty, 0);
    for k in 0..lanes {
        let at = self.lane(args[1], k);
        let x = self.b.load(one, ptr, at);
        out = self.insert(out, x, k);
    }
    self.set(v, out);
    out

But like this:

    let args = f.args(v);
    let ptr = self.get(args[0]);

    let mut out = self.b.bits(ty, 0);

    for k in 0..lanes {
        let at = self.lane(args[1], k);
        let x = self.b.load(one, ptr, at);

        out = self.insert(out, x, k);
    }

    self.set(v, out);

    out

## Documentation

- Every item that is not obvious has a doc comment: what it does, then what a caller
  has to know. The start of a file says what it is for and how it works.
- Comments inside of bodies say why, or name a step of a longer algorithm. They never
  repeat the code.
- Short, simple English. No history, no plans, no decoration.

## Code

- No abstraction without two real users: no trait, generic, wrapper or option for
  later. No dead code, no `allow` without a reason next to it.
- Private by default, `pub(crate)` only where another file needs it.
- Short natural names, no `get_`. No abbreviation that a reader has to look up.
- Hot paths do not allocate for each instruction, do not clone what they can borrow,
  and do not look up twice. Claims about speed need a measurement.
- Each `unsafe` block has a `SAFETY` comment.
- Tests live in `tests/`, never in `src/`, and benchmarks in `benches/`. They follow the same
  rules. Nothing is public only for a test.
- Nothing is stable yet: rename and rewrite freely, and change the callers. No alias, no
  wrapper that only forwards, no layer for compatibility.

Before committing:

    cargo +nightly fmt -- --config imports_granularity=Crate,group_imports=StdExternalCrate
    cargo clippy --workspace --all-targets
    cargo test --workspace
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

## Builds

- `release` is for Rust: fat LTO, and a panic ends the process. `python` is the same, but
  a panic unwinds. Maturin takes it for wheels, and `yo-py` refuses to abort.
- Wheels come from `ci/`: `llvm.py` builds a static LLVM, `wheel.py` the module, and
  `linux.sh` runs both in a container, as `wheels.yml` does.
- `Cargo.lock` names the commit of LLVR. `cargo update -p llvr` takes a newer one. To try
  a local copy, add `--config 'patch."https://github.com/yuzmh/llvr".llvr.path="<path>"'`.
- No `target-cpu=native`: it gained nothing, and wheels have to run on other machines.

## Measurements

- One benchmark at a time: `flock /tmp/yo-bench.lock cargo bench ..`. Build first,
  without the lock.
- The machine also serves a desktop. Compare versions by turns, several
  times, and take the best of each. A single run proves nothing.
- `Level::Full` is never slower than `Level::None`. If it is, that is a bug.
