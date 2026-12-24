//! From rules to the tokens of their data.

use proc_macro::{Group, Ident, Literal, TokenStream, TokenTree};

use crate::parse::{Catalog, Error, Expr, Guard, Kind, Rule, Src};

/// Returns tokens that make the compiler show an error.
pub fn error(error: &Error) -> TokenStream {
    let text = TokenTree::from(Literal::string(&error.text)).into();
    let out = fill("::core::compile_error! { $ }", &mut [text].into_iter());

    let spanned = out.into_iter().map(|mut t| {
        t.set_span(error.span);
        t
    });

    spanned.collect()
}

/// Returns the static of a catalog.
pub fn catalog(lang: &TokenStream, c: &Catalog) -> TokenStream {
    let rules = c.rules.iter().map(rule).collect();

    let mut parts = [
        c.head.clone(),
        TokenTree::from(c.name.clone()).into(),
        lang.clone(),
        lang.clone(),
        rules,
    ]
    .into_iter();

    fill(
        "$ $: &[::yo_rule::Rule<$::Op>] = {
            #[allow(unused_imports)]
            use $::{flag, op, ty};
            use ::yo_rule::{Expr, Guard, Kind, Lit, Rel, Rule, Src, Step, Type, Var};

            &[$]
        };",
        &mut parts,
    )
}

/// Parses code where each `$` stands for the next part.
fn fill(code: &str, parts: &mut impl Iterator<Item = TokenStream>) -> TokenStream {
    let tokens: TokenStream = code.parse().expect("the templates are correct");

    fill_tokens(tokens, parts)
}

fn fill_tokens(tokens: TokenStream, parts: &mut impl Iterator<Item = TokenStream>) -> TokenStream {
    let mut out = TokenStream::new();

    for t in tokens {
        match t {
            TokenTree::Punct(p) if p.as_char() == '$' => {
                out.extend(parts.next().expect("a part for each hole"));
            }

            TokenTree::Group(g) => {
                let inner = fill_tokens(g.stream(), parts);
                out.extend([TokenTree::from(Group::new(g.delimiter(), inner))]);
            }

            _ => out.extend([t]),
        }
    }

    out
}

/// Parses code without parts.
fn plain(code: &str) -> TokenStream {
    code.parse().expect("the code is correct")
}

fn rule(r: &Rule) -> TokenStream {
    let vars = r.vars.iter().map(|(name, kind)| {
        let kind = match kind {
            Kind::Any => "Any".into(),
            Kind::Const => "Const".into(),
            Kind::Step(k) => format!("Step({k})"),
        };

        plain(&format!("Var {{ name: {name:?}, kind: Kind::{kind} }},"))
    });

    let guards = r.guards.iter().map(|g| match g {
        Guard::Holds(e) => fill("Guard::Holds($),", &mut [expr(e)].into_iter()),
        Guard::Width(a, rel, b) => {
            let (a, b) = (source(*a), source(*b));
            plain(&format!("Guard::Width({a}, Rel::{rel}, {b}),"))
        }
        Guard::Is(v, name) => {
            let name = TokenTree::from(name.clone()).into();
            fill(&format!("Guard::Is({v}, ty::$),"), &mut [name].into_iter())
        }
    });

    let mut parts = [
        TokenTree::from(Literal::string(&r.text)).into(),
        vars.collect(),
        expr(&r.from),
        guards.collect(),
        expr(&r.to),
    ]
    .into_iter();

    fill(
        "Rule { name: $, vars: &[$], from: $, guards: &[$], to: $ },",
        &mut parts,
    )
}

fn expr(e: &Expr) -> TokenStream {
    let steps = e.steps.iter().map(|s| {
        let args: Vec<String> = s.args.iter().map(|&a| source(a)).collect();

        // The names keep their place, so the compiler points at unknown ones.
        let flags = |words: &[Ident]| {
            let each = words.iter().map(|f| {
                let name = TokenTree::from(f.clone()).into();
                fill("| flag::$", &mut [name].into_iter())
            });

            each.collect()
        };

        let ty = match &s.words.ty {
            Some(ty) => format!("Some({ty})"),
            None => "None".into(),
        };

        let mut parts = [
            TokenTree::from(s.op.clone()).into(),
            flags(&s.words.flags),
            flags(&s.words.keep),
            plain(&ty),
            plain(&args.join(", ")),
        ]
        .into_iter();

        fill(
            "Step { op: op::$, flags: 0 $, keep: 0 $, ty: $, args: &[$] },",
            &mut parts,
        )
    });

    let mut parts = [steps.collect(), plain(&source(e.root))].into_iter();

    fill("Expr { steps: &[$], root: $ }", &mut parts)
}

fn source(s: Src) -> String {
    match s {
        Src::None => unreachable!("every expression has a value"),
        Src::Var(k) => format!("Src::Var({k})"),
        Src::Bits(k) => format!("Src::Bits({k})"),
        Src::Int(v) => format!("Src::Lit(Lit::Int({v}))"),
        Src::Real(v) => format!("Src::Lit(Lit::Real(f64::from_bits({v})))"),
        Src::Step(k) => format!("Src::Step({k})"),
    }
}
