//! Every rule of the catalog, against the semantics of Yolang.

mod check;

use check::{Typed, Types, is_real};
use yo_opt::{
    CATALOGS,
    lang::{flag, literal},
    simp,
};
use yo_rule::{Guard, Kind, Rule, Src};
use yo_yl::{Access, Builder, Class, Flags, Func, Inst, Op, Param, Scalar, Ty, Val};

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

        let given = if flag == flag::both { 3 } else { flag };

        [given, 3].into_iter().all(|given| {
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

            let has = step.flags | step.keep;
            let one = [(Flags::NUW.0, "nuw"), (Flags::NSW.0, "nsw")];

            // What it keeps alone, it also keeps together with the other.
            for (flag, name) in one.into_iter().chain([(flag::both, "both")]) {
                let has = has & flag != 0 || flag == flag::both && has & 3 == 3;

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

/// Returns a parameter. With `near` it is the given number or the next one, so that what
/// holds for this number is mostly known.
fn param(ty: Scalar, bits: u64, near: bool) -> Param {
    let v = ty.signed(bits);

    if !near || ty.is_float() || v as u64 == ty.mask() >> 1 {
        return Param::scalar("x", ty);
    }

    Param::ranged("x", ty, v, v + 1)
}

/// Returns a kernel that stores the pattern of a rule, and all parts of it too if they
/// are `shared`. Constants have the given values, and so has the variable with the number
/// `fixed`, if it is not 0. The other ones are `near` theirs, or any number.
fn pattern(t: &Typed, vals: &[u64], fixed: usize, shared: bool, near: bool) -> Func {
    let mut b = Builder::new("pattern");
    let mut vars = vec![Val::NONE; vals.len()];

    let is_free = |v: usize| t.rule.vars[v].kind == Kind::Any && v != fixed;
    let inputs = t.inputs();

    // Parameters come before everything else. The buffer is there for the result.
    let p = b.param(Param::ptr("p", t.types[0], Access::Write));

    for &v in inputs.iter().filter(|v| is_free(**v)) {
        vars[v] = b.param(param(t.types[v], vals[v], near));
    }

    for &v in inputs.iter().filter(|v| !is_free(**v)) {
        vars[v] = b.bits(Ty::scalar(t.types[v]), vals[v]);
    }

    let mut steps: Vec<Val> = Vec::new();

    for (s, &(from, to)) in t.rule.from.steps.iter().zip(&t.steps) {
        let args = s.args.iter().enumerate();
        let args: Vec<Val> = args
            .map(|(k, &a)| match a {
                Src::Var(v) => vars[v as usize],
                Src::Step(k) => steps[k as usize],
                Src::Bits(_) => panic!("a width is no pattern"),

                Src::Lit(lit) => {
                    let ty = Typed::arg(s.op, k, from);
                    b.bits(Ty::scalar(ty), literal(lit, ty).expect("it fits"))
                }
            })
            .collect();

        let flags = Flags(t.needs(s.op, s.flags));
        steps.push(b.push(Inst::new(s.op, Ty::scalar(to), &args).with_flags(flags)));
    }

    let root = *steps.last().expect("a pattern has operations");
    let parts = if shared { &steps[..] } else { &[root] };

    for (k, &v) in parts.iter().enumerate() {
        let at = b.int(Ty::I32, k as i64);
        b.store(p, at, v);
    }

    b.finish()
}

/// Returns whether the simplifier uses a rule for its own pattern, with some choice of
/// types and constants.
fn fires(id: usize, rule: &'static Rule<Op>, types: &Types) -> bool {
    let mut state = 1u64;
    let mut next = || {
        state = state.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(99);

        state >> 33
    };

    for choice in types.choices(rule, &[8, 16, 1, 32]) {
        let t = Typed::new(rule, types, &choice);

        // Small ones, those around powers of two, and any others.
        for _ in 0..500 {
            let number = |ty: &Scalar| {
                let one = 1u64 << (next() % 32);

                if ty.is_float() {
                    return Scalar::F16.round((next() % 9) as f64 - 4.0);
                }

                let v = [one, one.wrapping_neg(), one - 1, next() % 5, next()];

                v[(next() % 5) as usize] & ty.mask()
            };
            let vals: Vec<u64> = t.types.iter().map(number).collect();

            if !t.applies(&vals) {
                continue;
            }

            // Some results only pay if a variable happens to be a constant, and other rules
            // may come first unless the parts have other users.
            let free = (1..vals.len()).filter(|&v| rule.vars[v].kind == Kind::Any);

            if [0].into_iter().chain(free).any(|fixed| {
                [(false, false), (true, false), (false, true), (true, true)]
                    .into_iter()
                    .any(|(shared, near)| {
                        let (_, stats) = simp(&pattern(&t, &vals, fixed, shared, near));
                        stats.rules[id] > 0
                    })
            }) {
                return true;
            }
        }
    }

    false
}

#[test]
fn no_rule_is_out_of_reach() {
    let mut bad = Vec::new();

    for (id, (catalog, rule)) in all().enumerate() {
        let types = Types::new(rule);

        // No parameter tells anything about a float.
        if is_real(&types) && asks_about_values(rule) {
            continue;
        }

        if !fires(id, rule, &types) {
            bad.push(format!("{catalog}.{}", rule.name));
        }
    }

    assert!(
        bad.is_empty(),
        "Others come first, or the result costs too much:\n{}",
        bad.join("\n")
    );
}

/// Returns whether a rule has a condition about values that are no constants.
fn asks_about_values(rule: &Rule<Op>) -> bool {
    let is_value = |a: &Src| matches!(*a, Src::Var(v) if rule.vars[v as usize].kind != Kind::Const);

    rule.guards.iter().any(|g| match g {
        Guard::Holds(e) => e.steps.iter().flat_map(|s| s.args).any(is_value),
        Guard::Width(..) | Guard::Is(..) => false,
    })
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
    .map(|&v| Scalar::F16.round(v))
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
    Scalar::F16.real(bits)
}

/// Returns whether a rule that needs the given flags may turn `a` into `b`. Returns
/// `None` where the flags exclude an operand or the result.
fn agrees(need: Flags, reals: &[f64], a: f64, b: f64) -> Option<bool> {
    let any = |f: fn(f64) -> bool| reals.iter().any(|&v| f(v)) || f(a);

    if need.has(Flags::NNAN) && any(f64::is_nan) || need.has(Flags::NINF) && any(f64::is_infinite) {
        return None;
    }

    let zeros = need.has(Flags::NSZ) && a == 0.0 && b == 0.0;
    let same = a.is_nan() && b.is_nan() || a.to_bits() == b.to_bits() || zeros;

    if !is_loose(need) {
        return Some(same);
    }

    // Relaxed rules may round otherwise. Compare where that is all they can do: far from
    // the limits, with results that did not cancel.
    let calm = |v: f64| v == 0.0 || (0.05..=8.0).contains(&v.abs());

    if !reals.iter().all(|&v| calm(v)) || a.abs() > 1e4 || a.abs() < 1e-3 {
        return None;
    }

    let scale = reals.iter().fold(a.abs(), |m, v| m.max(v.abs()));

    let error = (a - b).abs() / scale;

    // Regrouping may turn infinity into a NaN, and back.
    Some(same || error.is_nan() || error <= 0.04)
}

/// Returns whether a rule may round otherwise.
fn is_loose(need: Flags) -> bool {
    let loose = Flags::CONTRACT | Flags::REASSOC | Flags::ARCP | Flags::AFN;

    need.0 & loose.0 != 0
}

/// Runs a rule for all choices of special numbers. Returns how often it applied.
fn try_specials(rule: &'static Rule<Op>, types: &Types, specials: &[u64]) -> Result<u64, String> {
    let need = flags(rule);
    let mut hits = 0;

    for choice in types.choices(rule, &[5]) {
        let t = Typed::new(rule, types, &choice);
        let inputs = t.inputs();

        let lists: Vec<Vec<u64>> = (inputs.iter())
            .map(|&v| {
                if t.types[v].is_float() {
                    specials.to_vec()
                } else {
                    (0..=t.types[v].mask()).collect()
                }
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

            let same = if t.types[0].is_float() {
                agrees(need, &reals, real(from), real(to))
            } else {
                let excluded = need.has(Flags::NNAN) && reals.iter().any(|v| v.is_nan());
                (!excluded).then_some(from == to)
            };

            match same {
                Some(true) => hits += 1,
                Some(false) => return Err(format!("{vals:x?} {reals:?}: {from:x} becomes {to:x}")),
                None => {}
            }
        }
    }

    Ok(hits)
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
        exact += u32::from(!is_loose(flags(rule)));

        match try_specials(rule, &types, &specials) {
            Ok(0) => bad.push(format!("{catalog}.{}: never applies", rule.name)),
            Ok(_) => {}
            Err(e) => bad.push(format!("{catalog}.{}: {e}", rule.name)),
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
