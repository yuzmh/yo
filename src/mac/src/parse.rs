//! From tokens to rules.
//!
//! A parser reads one expression at a time, and appends its operations to a list
//! where equal ones are the same. So a name of a part, a definition and a repeated
//! expression all cost nothing.
//!
//! Families replace tokens before anything is parsed, which lets a name stand for an
//! operator, a modifier or a whole expression.

use std::{collections::HashMap, iter::Peekable};

use proc_macro::{Delimiter, Group, Ident, Spacing, Span, TokenStream, TokenTree};

use crate::word::{FLAGS, FUNCTIONS, INFIX, MODES, Mode, NAMED, PLAIN, SAME, TYPES, WRAP, pick};

/// A message, and the place that it is about.
pub struct Error {
    pub span: Span,
    pub text: String,
}

type Result<T> = std::result::Result<T, Error>;

/// Returns an error at a place.
fn fail<T>(span: Span, text: impl Into<String>) -> Result<T> {
    let text = text.into();

    Err(Error { span, text })
}

/// A catalog.
pub struct Catalog {
    /// Documentation, visibility and `static`.
    pub head: TokenStream,

    pub name: Ident,
    pub rules: Vec<Rule>,
}

/// A rule. Variables are numbers, and the first one is the matched value.
pub struct Rule {
    /// The rule as it is written.
    pub text: String,

    pub vars: Vec<(String, Kind)>,
    pub from: Expr,
    pub guards: Vec<Guard>,
    pub to: Expr,
}

/// What a variable can be.
#[derive(Clone, Copy)]
pub enum Kind {
    Any,
    Const,

    /// The result of a step of the pattern.
    Step(usize),
}

/// A condition of a rule.
pub enum Guard {
    /// The expression is true.
    Holds(Expr),

    /// Two widths or numbers are so related.
    Width(Src, &'static str, Src),

    /// The variable has this type.
    Is(usize, Ident),
}

/// Operations with operands before their users.
#[derive(Default)]
pub struct Expr {
    pub steps: Vec<Step>,
    pub root: Src,
}

/// What stands after an operator.
#[derive(Default)]
pub struct Words {
    /// The type that a conversion names, as code.
    pub ty: Option<String>,

    /// Flags that a pattern needs, or a result gets.
    pub flags: Vec<Ident>,

    /// Flags that a result gets if the whole pattern has them.
    pub keep: Vec<Ident>,
}

impl PartialEq for Words {
    fn eq(&self, other: &Self) -> bool {
        let text = |l: &[Ident]| l.iter().map(Ident::to_string).collect::<Vec<_>>();

        text(&self.flags) == text(&other.flags)
            && text(&self.keep) == text(&other.keep)
            && self.ty == other.ty
    }
}

/// An operation.
pub struct Step {
    pub op: Ident,
    pub words: Words,
    pub args: Vec<Src>,
}

/// An operand.
#[derive(Clone, Copy, PartialEq, Default)]
pub enum Src {
    #[default]
    None,

    Var(usize),
    Bits(usize),
    Int(i64),

    /// The bits of a number of double precision.
    Real(u64),

    Step(usize),
}

/// An abbreviation: its parameters and what it stands for.
struct Def {
    params: Vec<String>,
    body: Vec<TokenTree>,
}

/// Reads the module with the names of operations and flags, and the catalogs.
pub fn catalogs(input: TokenStream) -> Result<(TokenStream, Vec<Catalog>)> {
    let mut tokens = input.into_iter().peekable();

    if tokens.next().is_none_or(|t| t.to_string() != "use") {
        return fail(Span::call_site(), "expected `use <language>;`");
    }

    let lang = until(&mut tokens, ';').into_iter().collect();

    let mut items = Items {
        mode: 'u',
        defs: HashMap::new(),
        under: Vec::new(),
        catalogs: Vec::new(),
    };
    items.read(tokens.collect())?;

    Ok((lang, items.catalogs))
}

/// Takes the tokens before a separator, and the separator.
fn until(tokens: &mut Peekable<IntoIterTokens>, end: char) -> Vec<TokenTree> {
    let is_end = |t: &TokenTree| matches!(t, TokenTree::Punct(p) if p.as_char() == end);
    let mut out = Vec::new();

    for t in tokens.by_ref() {
        if is_end(&t) {
            break;
        }

        out.push(t);
    }

    out
}

type IntoIterTokens = proc_macro::token_stream::IntoIter;

/// Splits tokens at a separator.
fn split(tokens: Vec<TokenTree>, at: char) -> Vec<Vec<TokenTree>> {
    let mut rest = TokenStream::from_iter(tokens).into_iter().peekable();
    let mut out = Vec::new();

    while rest.peek().is_some() {
        out.push(until(&mut rest, at));
    }

    out
}

/// Replaces names by tokens, in groups too.
fn replace(tokens: TokenStream, with: &HashMap<String, Vec<TokenTree>>) -> TokenStream {
    let each = tokens.into_iter().flat_map(|t| match t {
        TokenTree::Ident(ref name) => match with.get(&name.to_string()) {
            Some(new) => new.clone(),
            None => vec![t],
        },

        TokenTree::Group(g) => {
            let mut new = Group::new(g.delimiter(), replace(g.stream(), with));
            new.set_span(g.span());

            vec![new.into()]
        }

        _ => vec![t],
    });

    each.collect()
}

/// The items of a catalog.
struct Items {
    mode: Mode,
    defs: HashMap<String, Def>,

    /// The flags of the open `under` sections.
    under: Vec<Ident>,

    catalogs: Vec<Catalog>,
}

impl Items {
    /// Reads items until there are no more.
    fn read(&mut self, tokens: TokenStream) -> Result<()> {
        let mut tokens = tokens.into_iter().peekable();

        while let Some(first) = tokens.peek() {
            let span = first.span();

            match first.to_string().as_str() {
                "for" => {
                    tokens.next();
                    self.family(&mut tokens, span)?;
                }

                "under" => {
                    tokens.next();

                    let words = tokens.next().into_iter().collect::<Vec<_>>();
                    let words = more_words(words, &mut tokens);
                    let body = block(&mut tokens, Delimiter::Brace, span)?;
                    let count = self.under.len();

                    self.under.extend(words);
                    self.read(body)?;
                    self.under.truncate(count);
                }

                "let" => {
                    tokens.next();
                    self.define(until(&mut tokens, ';'), span)?;
                }

                // Documentation, or the static itself.
                "#" | "pub" | "static" => self.catalog(until(&mut tokens, ';'), span)?,

                _ => {
                    let rule = until(&mut tokens, ';');
                    let rule = self.rule(rule, span)?;

                    let Some(catalog) = self.catalogs.last_mut() else {
                        return fail(span, "expected `pub static <NAME>;`");
                    };
                    catalog.rules.push(rule);
                }
            }
        }

        Ok(())
    }

    /// Starts the catalog `pub static NAME` or `pub static NAME: f`, where the last one
    /// makes floating-point operators the default.
    fn catalog(&mut self, mut head: Vec<TokenTree>, span: Span) -> Result<()> {
        let is_real = matches!(&head[..], [.., colon, word]
            if colon.to_string() == ":" && word.to_string() == "f");
        self.mode = if is_real { 'f' } else { 'u' };

        if is_real {
            head.truncate(head.len() - 2);
        }

        let Some(TokenTree::Ident(name)) = head.pop() else {
            return fail(span, "expected `pub static <NAME>;`");
        };

        self.catalogs.push(Catalog {
            head: head.into_iter().collect(),
            name,
            rules: Vec::new(),
        });

        Ok(())
    }

    /// Reads `(a, b) in [(1, 2), (3, 4)] { .. }`, and the items for each choice.
    fn family(&mut self, tokens: &mut Peekable<IntoIterTokens>, span: Span) -> Result<()> {
        let names: Vec<String> = match tokens.next() {
            Some(TokenTree::Group(g)) => split(g.stream().into_iter().collect(), ',')
                .into_iter()
                .map(|n| TokenStream::from_iter(n).to_string())
                .collect(),
            Some(t) => vec![t.to_string()],
            None => return fail(span, "expected a name"),
        };

        if tokens.next().is_none_or(|t| t.to_string() != "in") {
            return fail(span, "expected `for <names> in [..] { .. }`");
        }

        let list = block(tokens, Delimiter::Bracket, span)?;
        let body = block(tokens, Delimiter::Brace, span)?;

        for choice in split(list.into_iter().collect(), ',') {
            let parts = match &choice[..] {
                [TokenTree::Group(g)] if names.len() > 1 => {
                    split(g.stream().into_iter().collect(), ',')
                }
                _ => vec![choice.clone()],
            };

            if parts.len() != names.len() {
                let count = names.len();
                return fail(choice[0].span(), format!("expected {count} parts"));
            }

            let with = names.iter().cloned().zip(parts).collect();
            self.read(replace(body.clone(), &with))?;
        }

        Ok(())
    }

    /// Reads `name(params) = body`.
    fn define(&mut self, tokens: Vec<TokenTree>, span: Span) -> Result<()> {
        let (name, params, body) = match &tokens[..] {
            [
                TokenTree::Ident(name),
                TokenTree::Group(params),
                TokenTree::Punct(_),
                body @ ..,
            ] => (name, params.stream(), body),
            [TokenTree::Ident(name), TokenTree::Punct(_), body @ ..] => {
                (name, TokenStream::new(), body)
            }
            _ => return fail(span, "expected `let name(params) = expression;`"),
        };

        let params = split(params.into_iter().collect(), ',');
        let params = params
            .into_iter()
            .map(|p| TokenStream::from_iter(p).to_string());

        let def = Def {
            params: params.collect(),
            body: body.to_vec(),
        };
        self.defs.insert(name.to_string(), def);

        Ok(())
    }

    /// Reads `pattern if guards => result`.
    fn rule(&self, tokens: Vec<TokenTree>, span: Span) -> Result<Rule> {
        let text = spell(&tokens);
        let mut p = Parser::new(self, tokens, span);

        // The pattern gives names to values, and the rest uses them.
        p.vars.push(("root".into(), Kind::Any));
        p.in_pattern = true;
        let root = p.expr(0)?;
        p.in_pattern = false;

        let Src::Step(at) = root else {
            return fail(span, "a pattern is an operation");
        };

        p.vars[0].1 = Kind::Step(at);
        let from = p.take(root)?;
        let mut guards = Vec::new();

        if p.word("if") {
            while guards.is_empty() || p.punct(",") {
                guards.push(p.guard()?);
            }
        }

        if !p.punct("=>") {
            return fail(p.span(), "expected an operator, `if` or `=>`");
        }

        let root = p.body()?;
        let to = p.take(root)?;

        if p.at < p.tokens.len() {
            return fail(p.span(), "expected `;`");
        }

        let vars = p.vars;

        Ok(Rule {
            text,
            vars,
            from,
            guards,
            to,
        })
    }
}

/// Writes tokens with spaces where people put them.
fn spell(tokens: &[TokenTree]) -> String {
    let mut out = String::new();

    // Whether the next token follows without a space, and is an operand.
    let (mut tight, mut operand) = (true, true);

    // Whether a width is open, and whether an operator goes on.
    let (mut width, mut joint) = (false, false);

    for (k, t) in tokens.iter().enumerate() {
        // The dot after an operator only serves families.
        if operand && matches!(t, TokenTree::Punct(p) if p.as_char() == '.') {
            tight = true;
            continue;
        }

        let text = match t {
            TokenTree::Group(g) => {
                let inner: Vec<_> = g.stream().into_iter().collect();
                format!("({})", spell(&inner))
            }
            _ => t.to_string(),
        };

        let word = is_word(&text);
        let after = |c: &str| out.ends_with(c);

        let joined = match t {
            TokenTree::Punct(p) => matches!(p.as_char(), ',' | '.' | '@') || width && text == "|",
            TokenTree::Group(_) => !operand,
            _ => word && !after(" "),
        };

        if !tight && !joined {
            out.push(' ');
        }

        out.push_str(&text);

        let TokenTree::Punct(p) = t else {
            // The words `if` and `let` stand before an operand like operators do.
            let stop = text == "if" || text == "let";
            (tight, joint) = (false, false);
            operand = stop || word && operand;

            continue;
        };

        let is_width = p.as_char() == '|' && (width || operand);
        width = is_width && !width;

        // Signs, the parts of an operator, and what has a word after it.
        let next = tokens
            .get(k + 1)
            .map(ToString::to_string)
            .unwrap_or_default();
        let words = is_word(&next);
        let sign = operand && !joint && text != "," && !is_width;

        joint = p.spacing() == Spacing::Joint
            && matches!(tokens.get(k + 1),
            Some(TokenTree::Punct(n)) if INFIX.iter().any(|(i, ..)| **i == format!("{text}{next}"))
                || text == "=" && n.as_char() == '>');

        tight = sign || width || words || joint || text == ".";
        operand = text != "." && (!is_width || width);
    }

    out
}

/// Returns whether a name belongs to the operator before it.
fn is_word(text: &str) -> bool {
    text == SAME || MODES.contains(&text) || FLAGS.contains(&text)
}

/// Returns an error for a name that would change the operator before it.
fn reserved(name: &Ident) -> Result<()> {
    let text = name.to_string();

    if is_word(&text) {
        return fail(name.span(), format!("`{text}` belongs to an operator"));
    }

    Ok(())
}

/// Reads `.word.word` after a first word.
fn more_words(first: Vec<TokenTree>, tokens: &mut Peekable<IntoIterTokens>) -> Vec<Ident> {
    let mut out = first;

    while tokens.peek().is_some_and(|t| t.to_string() == ".") {
        tokens.next();
        out.extend(tokens.next());
    }

    let idents = out.into_iter().filter_map(|t| match t {
        TokenTree::Ident(i) => Some(i),
        _ => None,
    });

    idents.collect()
}

/// Takes a group with the given brackets.
fn block(
    tokens: &mut Peekable<IntoIterTokens>,
    delimiter: Delimiter,
    span: Span,
) -> Result<TokenStream> {
    match tokens.next() {
        Some(TokenTree::Group(g)) if g.delimiter() == delimiter => Ok(g.stream()),
        Some(t) => fail(t.span(), format!("expected a group in {delimiter:?}s")),
        None => fail(span, format!("expected a group in {delimiter:?}s")),
    }
}

/// Reads the expressions of one rule.
struct Parser<'a> {
    items: &'a Items,
    tokens: Vec<TokenTree>,
    at: usize,

    /// The place for errors at the end of the tokens.
    end: Span,

    /// Whether unknown names are new variables.
    in_pattern: bool,

    vars: Vec<(String, Kind)>,

    /// Names for parts of the result, and the parameters of definitions.
    locals: Vec<(String, Src)>,

    /// The steps of the current expression.
    steps: Vec<Step>,
}

impl<'a> Parser<'a> {
    fn new(items: &'a Items, tokens: Vec<TokenTree>, span: Span) -> Self {
        Self {
            items,
            end: tokens.last().map_or(span, TokenTree::span),
            tokens,
            at: 0,
            in_pattern: false,
            vars: Vec::new(),
            locals: Vec::new(),
            steps: Vec::new(),
        }
    }

    /// Returns the place of the next token.
    fn span(&self) -> Span {
        self.tokens.get(self.at).map_or(self.end, TokenTree::span)
    }

    /// Returns whether the operator is next.
    fn sees(&self, text: &str) -> bool {
        let next = text.chars().zip(&self.tokens[self.at..]);

        // The characters of one operator stand together.
        let same = next.enumerate().filter(|(k, (c, t))| {
            matches!(t, TokenTree::Punct(p) if p.as_char() == *c
                && (k + 1 == text.len() || p.spacing() == Spacing::Joint))
        });

        same.count() == text.len()
    }

    /// Takes the operator if it is next.
    fn punct(&mut self, text: &str) -> bool {
        let found = self.sees(text);

        if found {
            self.at += text.len();
        }

        found
    }

    /// Returns the next token, if it is a name.
    fn name(&self, ahead: usize) -> Option<&Ident> {
        match self.tokens.get(self.at + ahead) {
            Some(TokenTree::Ident(i)) => Some(i),
            _ => None,
        }
    }

    /// Takes the word if it is next.
    fn word(&mut self, text: &str) -> bool {
        let found = self.name(0).is_some_and(|n| n.to_string() == text);
        self.at += usize::from(found);

        found
    }

    /// Takes a name.
    fn ident(&mut self) -> Result<Ident> {
        let Some(name) = self.name(0).cloned() else {
            return fail(self.span(), "expected a name");
        };
        self.at += 1;

        Ok(name)
    }

    /// Ends an expression, and returns its steps.
    fn take(&mut self, root: Src) -> Result<Expr> {
        let steps = std::mem::take(&mut self.steps);

        for k in 0..steps.len() {
            let used = |s: &Step| s.args.contains(&Src::Step(k));

            if root != Src::Step(k) && !steps.iter().any(used) {
                return fail(steps[k].op.span(), "the result does not use this");
            }
        }

        Ok(Expr { steps, root })
    }

    /// Reads a condition.
    fn guard(&mut self) -> Result<Guard> {
        let start = self.at;

        if let Some(TokenTree::Punct(p)) = self.tokens.get(start + 1)
            && p.as_char() == ':'
        {
            let name = self.ident()?;
            let var = self.vars.iter().position(|(n, _)| name.to_string() == *n);
            self.at += 1;

            return match var {
                Some(k) => Ok(Guard::Is(k, self.ident()?)),
                None => fail(name.span(), "only a variable has a known type"),
            };
        }

        let root = self.expr(0)?;

        // Widths alone need no evaluation.
        if let [step] = &self.steps[..]
            && let [a, b] = step.args[..]
            && let (Src::Bits(_), Src::Bits(_) | Src::Int(_)) | (Src::Int(_), Src::Bits(_)) = (a, b)
        {
            let rel = match step.op.to_string().as_str() {
                "eq" | "feq" => "Eq",
                "ult" | "flt" => "Lt",
                "ule" | "fle" => "Le",
                _ => return fail(step.op.span(), "widths have no such relation"),
            };
            self.steps.clear();

            return Ok(Guard::Width(a, rel, b));
        }

        if !matches!(root, Src::Step(_)) {
            return fail(self.tokens[start].span(), "expected a condition");
        }

        self.take(root).map(Guard::Holds)
    }

    /// Reads `let name = part,` any number of times, and the expression that uses them.
    fn body(&mut self) -> Result<Src> {
        let mut goes_on = false;

        while self.word("let") || goes_on {
            let name = self.ident()?;
            reserved(&name)?;

            if !self.punct("=") {
                return fail(self.span(), "expected `=`");
            }

            let value = self.expr(0)?;
            self.locals.push((name.to_string(), value));

            if !self.punct(",") {
                return fail(self.span(), "expected `,` and the result");
            }

            // More names may follow. Other operators do not have a single `=`.
            goes_on = matches!(self.tokens.get(self.at + 1),
                Some(TokenTree::Punct(p)) if p.as_char() == '=' && p.spacing() == Spacing::Alone);
        }

        self.expr(0)
    }

    /// Reads an expression of operators that bind at least as tight as `least`.
    fn expr(&mut self, least: u8) -> Result<Src> {
        let mut left = self.unary()?;

        loop {
            let next = INFIX.iter().find(|(text, ..)| self.sees(text));

            let Some(&(text, level, names)) = next.filter(|(_, level, _)| *level >= least) else {
                return Ok(left);
            };
            let span = self.span();
            self.at += text.len();

            // The dot tells the words of an operator of a family from its own.
            self.punct(".");
            let (mode, words) = self.modifiers(text);
            let op = Ident::new(pick(names, mode), span);

            if text == "?" {
                let then = self.expr(level)?;

                if !self.punct(":") {
                    return fail(self.span(), "expected `:`");
                }

                let other = self.expr(level)?;
                left = self.push(op, words, vec![left, then, other]);
                continue;
            }

            let right = self.expr(level + 1)?;

            let args = if text.starts_with('>') && text != ">>" {
                vec![right, left]
            } else {
                vec![left, right]
            };

            left = self.push(op, words, args);
        }
    }

    /// Reads the words after the operator `op`, or after the dot of a function.
    fn modifiers(&mut self, op: &str) -> (Mode, Words) {
        let mut mode = self.items.mode;
        let mut words = Words::default();

        while let Some(name) = self.name(0).cloned() {
            let text = name.to_string();

            if let Some(m) = MODES.iter().find(|m| **m == text) {
                mode = m.chars().next().expect("a letter");

                // These do not depend on the sign, and tell which flags they keep.
                for (sign, flag) in [('u', "nuw"), ('s', "nsw")] {
                    if WRAP.contains(&op) && text.contains(sign) {
                        words.keep.push(Ident::new(flag, name.span()));
                    }
                }
            } else if FLAGS.contains(&text.as_str()) {
                words.flags.push(name);
            } else if text == SAME {
                words.keep.push(name);
            } else if op.is_empty() && TYPES.contains(&text.as_str()) {
                words.ty = Some(format!("Type::Is(ty::{text})"));
            } else if op.is_empty()
                && let Some(k) = self.vars.iter().position(|(n, _)| *n == text)
            {
                words.ty = Some(format!("Type::Of({k})"));
            } else {
                break;
            }

            self.at += 1;

            if !self.punct(".") {
                break;
            }
        }

        (mode, words)
    }

    /// Reads an operand with its signs.
    fn unary(&mut self) -> Result<Src> {
        let span = self.span();
        let op = |name: &str| Ident::new(name, span);

        if self.punct("-") {
            let (mode, words) = self.modifiers("-");
            let x = self.unary()?;

            // A negative number is a number.
            return Ok(match (x, mode) {
                (Src::Int(v), _) => Src::Int(-v),
                (Src::Real(v), _) => Src::Real((-f64::from_bits(v)).to_bits()),
                (_, 'f') => self.push(op("fneg"), words, vec![x]),
                _ => self.push(op("sub"), words, vec![Src::Int(0), x]),
            });
        }

        for (text, with) in [("~", -1), ("!", 1)] {
            if self.punct(text) {
                let x = self.unary()?;

                return Ok(self.push(op("xor"), Words::default(), vec![x, Src::Int(with)]));
            }
        }

        if self.punct("|") {
            let name = self.ident()?;
            let x = self.lookup(&name)?;

            if !self.punct("|") {
                return fail(self.span(), "expected `|`");
            }

            return match x {
                Src::Var(k) => Ok(Src::Bits(k)),
                _ => fail(name.span(), "only a variable has a known width"),
            };
        }

        self.primary()
    }

    /// Reads a number, a name, a call or a group.
    fn primary(&mut self) -> Result<Src> {
        match self.tokens.get(self.at) {
            Some(TokenTree::Literal(_)) => return self.number(),

            Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Parenthesis => {
                let list = split(g.stream().into_iter().collect(), ',');
                let span = g.span();
                self.at += 1;

                let [inner] = &list[..] else {
                    return fail(span, "expected one expression");
                };

                return self.nested(inner.clone(), span);
            }

            _ => {}
        }

        let name = self.ident()?;

        match name.to_string().as_str() {
            "inf" => return Ok(Src::Real(f64::INFINITY.to_bits())),
            "nan" => return Ok(Src::Real(f64::NAN.to_bits())),
            _ => {}
        }

        if self.punct("@") {
            let value = self.primary()?;

            let Src::Step(k) = value else {
                return fail(name.span(), "only an operation gets a name");
            };
            self.vars.push((name.to_string(), Kind::Step(k)));

            return Ok(value);
        }

        let has_words = self.punct(".");
        let (mode, words) = if has_words {
            self.modifiers("")
        } else {
            (self.items.mode, Words::default())
        };

        if let Some(TokenTree::Group(g)) = self.tokens.get(self.at)
            && g.delimiter() == Delimiter::Parenthesis
        {
            let g = g.clone();
            self.at += 1;

            return self.call(name, mode, words, &g);
        }

        if has_words {
            return fail(self.span(), "expected operands");
        }

        self.lookup(&name)
    }

    /// Reads tokens of their own as one expression.
    fn nested(&mut self, tokens: Vec<TokenTree>, span: Span) -> Result<Src> {
        let outer = std::mem::replace(&mut self.tokens, tokens);
        let at = std::mem::replace(&mut self.at, 0);
        let end = std::mem::replace(&mut self.end, span);

        let count = self.locals.len();

        let out = self.body()?;

        if self.at < self.tokens.len() {
            return fail(self.span(), "expected an operator");
        }

        self.locals.truncate(count);
        (self.tokens, self.at, self.end) = (outer, at, end);

        Ok(out)
    }

    /// Reads the operands of a function or definition.
    fn call(&mut self, name: Ident, mode: Mode, words: Words, g: &Group) -> Result<Src> {
        let mut args = Vec::new();

        for a in split(g.stream().into_iter().collect(), ',') {
            args.push(self.nested(a, g.span())?);
        }

        let text = name.to_string();

        // The powers of the first operand with the others as factors, highest first.
        if text == "poly" && args.len() > 1 {
            let next = |out, c| {
                let fma = Ident::new("fma", name.span());
                self.push(fma, Words::default(), vec![out, args[0], c])
            };

            return Ok(args[2..].iter().copied().fold(args[1], next));
        }

        if let Some(def) = self.items.defs.get(&text) {
            if def.params.len() != args.len() {
                let count = def.params.len();
                return fail(name.span(), format!("`{text}` takes {count} operands"));
            }

            // Only the parameters are known inside.
            let inner = def.params.iter().cloned().zip(args).collect();
            let outer = std::mem::replace(&mut self.locals, inner);
            let out = self.nested(def.body.clone(), name.span())?;
            self.locals = outer;

            return Ok(out);
        }

        let op = match NAMED.iter().find(|(n, _)| *n == text) {
            Some((_, names)) => Ident::new(pick(*names, mode), name.span()),
            None => name,
        };

        Ok(self.push(op, words, args))
    }

    /// Returns what a name stands for. In a pattern an unknown one is a variable,
    /// and a constant if it starts with a capital letter.
    fn lookup(&mut self, name: &Ident) -> Result<Src> {
        let text = name.to_string();
        reserved(name)?;

        if let Some((_, src)) = self.locals.iter().rev().find(|(n, _)| *n == text) {
            return Ok(*src);
        }

        if let Some(k) = self.vars.iter().position(|(n, _)| *n == text) {
            return Ok(Src::Var(k));
        }

        if self.items.defs.contains_key(&text) {
            let none = Group::new(Delimiter::Parenthesis, TokenStream::new());

            return self.call(name.clone(), self.items.mode, Words::default(), &none);
        }

        if !self.in_pattern {
            return fail(name.span(), format!("`{text}` is not in the pattern"));
        }

        let kind = if text.starts_with(|c: char| c.is_uppercase()) {
            Kind::Const
        } else {
            Kind::Any
        };
        self.vars.push((text, kind));

        Ok(Src::Var(self.vars.len() - 1))
    }

    /// Reads a number without a sign.
    fn number(&mut self) -> Result<Src> {
        let span = self.span();
        let text = self.tokens[self.at].to_string().replace('_', "");
        self.at += 1;

        let hex = text.strip_prefix("0x");
        let int = hex.map_or_else(|| text.parse().ok(), |h| i64::from_str_radix(h, 16).ok());

        match int {
            Some(v) => Ok(Src::Int(v)),
            None => match text.parse::<f64>() {
                Ok(v) => Ok(Src::Real(v.to_bits())),
                Err(_) => fail(span, "expected a number"),
            },
        }
    }

    /// Appends an operation, unless an equal one exists, and returns its result.
    fn push(&mut self, op: Ident, mut words: Words, args: Vec<Src>) -> Src {
        let name = op.to_string();

        if self.in_pattern && !PLAIN.contains(&name.as_str()) {
            let is_function = FUNCTIONS.contains(&name.as_str());

            let fits = |flag: &&Ident| match flag.to_string().as_str() {
                "arcp" => name == "fdiv",
                "afn" => is_function,
                _ => true,
            };

            words
                .flags
                .extend(self.items.under.iter().filter(fits).cloned());
        }

        let same = |s: &Step| s.args == args && s.op.to_string() == name && s.words == words;

        if let Some(k) = self.steps.iter().position(same) {
            return Src::Step(k);
        }

        self.steps.push(Step { op, words, args });

        Src::Step(self.steps.len() - 1)
    }
}
