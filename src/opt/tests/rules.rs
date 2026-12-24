//! Every rule of the catalog, against the semantics of Yolang.

mod check;

use check::{Typed, Types, is_real};
use yo_opt::CATALOGS;
use yo_rule::{Pat, Rule};
use yo_yl::{Class, Flags, Op, Scalar, eval, f64_to_f16};

/// Returns every rule with the name of its catalog.
fn all() -> impl Iterator<Item = (&'static str, &'static Rule<Op>)> {
    (CATALOGS.iter()).flat_map(|(name, rules)| rules.iter().map(move |r| (*name, r)))
}

/// Runs a rule for all integers of the given widths. Returns how often it applied.
fn exhaust(rule: &Rule<Op>, types: &Types, widths: &[u32]) -> Result<u64, String> {
    let mut hits = 0;

    for choice in types.choices(rule, widths) {
        let t = Typed::new(rule, types, &choice);
        let n = t.inputs();
        let bits: u32 = t.types[..n].iter().map(|t| t.bits()).sum();

        if bits > 18 {
            continue;
        }

        for mut code in 0..1u64 << bits {
            let mut vals = Vec::with_capacity(n + 1);

            for ty in &t.types[..n] {
                vals.push(code & ty.mask());
                code >>= ty.bits();
            }

            let Some(from) = t.from(&rule.from, &vals) else {
                continue;
            };

            vals.push(from);

            if !t.guards.iter().all(|g| t.expr(g, &vals, None) == Some(1)) {
                continue;
            }

            hits += 1;

            let to = t.expr(&t.to, &vals, Some(t.root));

            if to != Some(from) {
                return Err(format!(
                    "{:?} {:?} = {vals:?}: {from} becomes {to:?}",
                    t.names, t.types
                ));
            }
        }
    }

    Ok(hits)
}

#[test]
fn integer_rules_hold_for_all_small_numbers() {
    let mut bad = Vec::new();
    let mut count = 0;

    for (catalog, rule) in all() {
        let types = Types::new(rule);
        if is_real(&types) {
            continue;
        }

        count += 1;

        match exhaust(rule, &types, &[1, 2, 3, 4, 5]) {
            Ok(0) => bad.push(format!("{catalog}.{}: never applies", rule.name)),
            Ok(_) => {}
            Err(e) => bad.push(format!("{catalog}.{}: {e}", rule.name)),
        }
    }

    println!("{count} integer rules");

    assert!(
        bad.is_empty(),
        "{} of {count}\n{}",
        bad.len(),
        bad.join("\n")
    );
}

#[test]
fn names_are_unique() {
    let mut names: Vec<_> = all().map(|(_, r)| r.name).collect();
    names.sort_unstable();

    let count = names.len();
    names.dedup();

    assert_eq!(names.len(), count);

    println!("{count} rules");
}

/// Returns the union of the flags that a pattern asks for.
fn flags(pat: &Pat<Op>) -> u8 {
    match pat {
        Pat::Node {
            op, flags: f, args, ..
        } => {
            let own = if op.has(Class::INT) { 0 } else { *f };
            args.iter().fold(own, |all, a| all | flags(a))
        }
        _ => 0,
    }
}

/// Numbers where floating-point identities break.
fn specials() -> Vec<u64> {
    let mut out: Vec<u64> = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.0,
        0.5,
        -0.5,
        3.0,
        -2.5,
        0.1,
        1e-3,
        -7.25,
        1000.0,
        65504.0,
        6e-8,
        -6e-8,
        6.1e-5,
        1.5,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ]
    .iter()
    .map(|&v| u64::from(f64_to_f16(v)))
    .collect();

    // A few numbers without any pattern.
    let mut x = 0x1234u64;
    for _ in 0..14 {
        x = x.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
        out.push(x >> 40 & 0xFFFF);
    }

    out
}

/// Returns the value of the bits of an `F16`.
fn real(bits: u64) -> f64 {
    f64::from_bits(eval(Op::FCast, Scalar::F16, Scalar::F64, &[bits]).unwrap())
}

#[test]
fn real_rules_hold_for_special_numbers() {
    let specials = specials();
    let mut bad = Vec::new();
    let (mut exact, mut count) = (0, 0);

    for (catalog, rule) in all() {
        let types = Types::new(rule);
        if !is_real(&types) {
            continue;
        }

        count += 1;

        let need = Flags(flags(&rule.from));
        let loose = need.0 & (Flags::CONTRACT.0 | Flags::REASSOC.0 | Flags::ARCP.0 | Flags::AFN.0);
        exact += u32::from(loose == 0);

        let mut hits = 0u64;
        let mut worst = String::new();

        for choice in types.choices(rule, &[5]) {
            let t = Typed::new(rule, &types, &choice);
            let n = t.inputs();

            let lists: Vec<Vec<u64>> = (t.types[..n].iter())
                .map(|ty| match ty.is_float() {
                    true => specials.clone(),
                    false => (0..=ty.mask()).collect(),
                })
                .collect();

            let total: usize = lists.iter().map(Vec::len).product();

            for mut code in 0..total {
                let mut vals: Vec<u64> = Vec::new();

                for l in &lists {
                    vals.push(l[code % l.len()]);
                    code /= l.len();
                }

                let Some(from) = t.from(&rule.from, &vals) else {
                    continue;
                };

                vals.push(from);

                if !t.guards.iter().all(|g| t.expr(g, &vals, None) == Some(1)) {
                    continue;
                }

                let to = t
                    .expr(&t.to, &vals, Some(t.root))
                    .expect("floats have no poison");

                if !t.root.is_float() {
                    // Operands that the flags exclude do not count.
                    let nan = (0..n).any(|k| t.types[k].is_float() && real(vals[k]).is_nan());
                    if nan && need.has(Flags::NNAN) {
                        continue;
                    }

                    hits += 1;

                    if from != to {
                        worst = format!("{vals:x?}: {from} becomes {to}");
                    }

                    continue;
                }

                let (a, b) = (real(from), real(to));
                let inputs: Vec<f64> = (0..n)
                    .filter(|&k| t.types[k].is_float())
                    .map(|k| real(vals[k]))
                    .collect();

                let any = |f: fn(f64) -> bool| inputs.iter().any(|&v| f(v)) || f(a);

                if need.has(Flags::NNAN) && any(f64::is_nan)
                    || need.has(Flags::NINF) && any(f64::is_infinite)
                {
                    continue;
                }

                let same = a.is_nan() && b.is_nan()
                    || from == to
                    || need.has(Flags::NSZ) && a == 0.0 && b == 0.0;

                if loose == 0 {
                    hits += 1;
                    if !same {
                        worst = format!("{vals:x?}: {a:?} becomes {b:?}");
                    }

                    continue;
                }

                // Relaxed rules may round otherwise. Compare where that is all they
                // can do: far from the limits, with results that did not cancel.
                let calm = |v: f64| v == 0.0 || (0.05..=8.0).contains(&v.abs());

                if !inputs.iter().all(|&v| calm(v)) || a.abs() > 1e4 || a.abs() < 1e-3 {
                    continue;
                }

                hits += 1;

                let scale = inputs.iter().fold(a.abs(), |m, v| m.max(v.abs()));
                let error = (a - b).abs() / scale.max(a.abs());

                if error > 0.04 {
                    worst = format!("{vals:x?} {inputs:?}: {a:?} becomes {b:?}");
                }
            }
        }

        if hits == 0 {
            bad.push(format!("{catalog}.{}: never applies", rule.name));
        } else if !worst.is_empty() {
            bad.push(format!("{catalog}.{}: {worst}", rule.name));
        }
    }

    println!("{count} floating-point rules, {exact} exact");

    assert!(
        bad.is_empty(),
        "{} of {count}\n{}",
        bad.len(),
        bad.join("\n")
    );
}
