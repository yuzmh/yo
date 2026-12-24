//! Every rule of the catalog, against the semantics of Yolang.

mod check;

use check::{Typed, Types, is_real};
use yo_opt::{CATALOGS, DIVISIONS};
use yo_rule::{Kind, Rule, Src};
use yo_yl::{Class, Flags, Op, Scalar, eval, f64_to_f16};

/// Returns every rule with the name of its catalog.
fn all() -> impl Iterator<Item = (&'static str, &'static Rule<Op>)> {
    (CATALOGS.iter()).flat_map(|(name, rules)| rules.iter().map(move |r| (*name, r)))
}

/// Runs a rule for all integers of the given widths. Returns how often it applied.
fn exhaust(rule: &'static Rule<Op>, types: &Types, widths: &[u32]) -> Result<u64, String> {
    let mut hits = 0;

    for choice in types.choices(rule, widths) {
        let mut t = Typed::new(rule, types, &choice);

        for given in t.givens() {
            t.given = given;
            hits += run(&t)?;
        }
    }

    Ok(hits)
}

/// Runs a rule with types for all integers.
fn run(t: &Typed) -> Result<u64, String> {
    let mut hits = 0;

    let inputs = t.inputs();
    let bits: u32 = inputs.iter().map(|&v| t.types[v].bits()).sum();

    if bits > 18 {
        return Ok(0);
    }

    let mut vals = vec![0; t.types.len()];

    for mut code in 0..1u64 << bits {
        for &v in &inputs {
            vals[v] = code & t.types[v].mask();
            code >>= t.types[v].bits();
        }

        let Some(from) = t.from(&mut vals).filter(|_| t.applies(&vals)) else {
            continue;
        };

        hits += 1;

        let to = t.eval(&t.to, &vals);

        if to != Some(from) {
            let (types, given) = (&t.types, t.given);
            return Err(format!(
                "{types:?} = {vals:?} becomes {to:?} with flags {given}"
            ));
        }
    }

    Ok(hits)
}

#[test]
fn integer_rules_hold_for_all_small_numbers() {
    let (name, rules) = DIVISIONS;
    let lowering = rules.iter().map(|r| (name, r));

    let mut bad = Vec::new();
    let mut count = 0;

    for (catalog, rule) in all().chain(lowering) {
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

/// Returns whether an operand of a result only depends on constants.
fn folds(rule: &Rule<Op>, src: Src) -> bool {
    match src {
        Src::Var(v) => rule.vars[v as usize].kind == Kind::Const,
        Src::Lit(_) | Src::Bits(_) => true,
        Src::Step(k) => rule.to.steps[k as usize]
            .args
            .iter()
            .all(|&a| folds(rule, a)),
    }
}

/// Returns whether an operation of a result may keep a flag that it does not ask for.
fn could_keep(rule: &'static Rule<Op>, types: &Types, step: usize, flag: u8) -> bool {
    types.choices(rule, &[1, 2, 3, 4]).iter().all(|choice| {
        let mut t = Typed::new(rule, types, choice);
        t.to.calls[step].keep |= flag;

        [flag, 3].into_iter().all(|given| {
            t.given = given;
            run(&t).is_ok()
        })
    })
}

#[test]
fn no_rule_drops_a_flag_that_it_could_keep() {
    let mut bad = Vec::new();

    for (catalog, rule) in all() {
        let types = Types::new(rule);

        if is_real(&types) || !rule.from.steps.iter().any(|s| check::may_wrap(s.op)) {
            continue;
        }

        for (k, step) in rule.to.steps.iter().enumerate() {
            // What only has constants vanishes.
            if step.args.iter().all(|&a| folds(rule, a)) {
                continue;
            }

            for (flag, name) in [(Flags::NUW.0, "nuw"), (Flags::NSW.0, "nsw")] {
                let has = (step.flags | step.keep) & flag != 0;

                if check::may_wrap(step.op) && !has && could_keep(rule, &types, k, flag) {
                    let (rule, op) = (rule.name, step.op);
                    bad.push(format!("{catalog}: {rule}    {op:?} {k} could keep {name}"));
                }
            }
        }
    }

    assert!(bad.is_empty(), "{}\n{}", bad.len(), bad.join("\n"));
}

#[test]
fn names_are_unique() {
    let mut names: Vec<_> = all().map(|(c, r)| (c, r.name)).collect();
    names.sort_unstable();

    let twice: Vec<_> = names
        .windows(2)
        .filter(|w| w[0] == w[1])
        .map(|w| w[0])
        .collect();
    assert!(twice.is_empty(), "twice: {twice:#?}");

    println!("{} rules", names.len());
}

#[test]
fn no_rule_stands_in_the_way_of_another() {
    let over = yo_opt::rules().shadowed();
    let list: Vec<_> = over
        .iter()
        .map(|(a, b)| format!("{}  after  {}", a.name, b.name))
        .collect();

    assert!(list.is_empty(), "never apply:\n{}", list.join("\n"));
}

/// Returns the union of the relaxations that a pattern asks for.
fn flags(rule: &Rule<Op>) -> Flags {
    let real = rule.from.steps.iter().filter(|s| !s.op.has(Class::INT));

    Flags(real.fold(0, |all, s| all | s.flags))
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

        let need = flags(rule);
        let loose = need.0 & (Flags::CONTRACT.0 | Flags::REASSOC.0 | Flags::ARCP.0 | Flags::AFN.0);
        exact += u32::from(loose == 0);

        let mut hits = 0u64;
        let mut worst = String::new();

        for choice in types.choices(rule, &[5]) {
            let t = Typed::new(rule, &types, &choice);
            let inputs = t.inputs();

            let lists: Vec<Vec<u64>> = (inputs.iter())
                .map(|&v| match t.types[v].is_float() {
                    true => specials.clone(),
                    false => (0..=t.types[v].mask()).collect(),
                })
                .collect();

            let total: usize = lists.iter().map(Vec::len).product();
            let mut vals = vec![0; t.types.len()];

            for mut code in 0..total {
                for (&v, l) in inputs.iter().zip(&lists) {
                    vals[v] = l[code % l.len()];
                    code /= l.len();
                }

                let Some(from) = t.from(&mut vals).filter(|_| t.applies(&vals)) else {
                    continue;
                };
                let to = t.eval(&t.to, &vals).expect("floats have no poison");

                let reals: Vec<f64> = (inputs.iter())
                    .filter(|&&v| t.types[v].is_float())
                    .map(|&v| real(vals[v]))
                    .collect();

                if !t.types[0].is_float() {
                    // Operands that the flags exclude do not count.
                    if need.has(Flags::NNAN) && reals.iter().any(|v| v.is_nan()) {
                        continue;
                    }

                    hits += 1;

                    if from != to {
                        worst = format!("{vals:x?}: {from} becomes {to}");
                    }

                    continue;
                }

                let (a, b) = (real(from), real(to));
                let any = |f: fn(f64) -> bool| reals.iter().any(|&v| f(v)) || f(a);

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

                if !reals.iter().all(|&v| calm(v)) || a.abs() > 1e4 || a.abs() < 1e-3 {
                    continue;
                }

                hits += 1;

                let scale = reals.iter().fold(a.abs(), |m, v| m.max(v.abs()));
                let error = (a - b).abs() / scale.max(a.abs());

                if error > 0.04 {
                    worst = format!("{vals:x?} {reals:?}: {a:?} becomes {b:?}");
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
