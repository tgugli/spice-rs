//! Arithmetic expressions: the right-hand side of a behavioral source
//! (`B1 a 0 V = 2*v(in)^2`), `E`/`G` `VALUE={...}` and `TABLE {...}`.
//!
//! [`Expr::parse`] reads text into a syntax tree. The tree can have names
//! replaced ([`Expr::expand`]) and its nodes and elements renamed
//! ([`Expr::rename`]); then it is either evaluated to a constant
//! ([`Expr::eval`]) or compiled, with its remaining quantities as variables,
//! to a [`Program`] that gives its value and exact partial derivatives.
//!
//! # Syntax
//!
//! From the loosest binding to the tightest: `c ? a : b`; `||`; `&&`;
//! `== !=` (or `<>`); `< <= > >=`; `+ -`; `* /`; unary `- + !`; `^` (or `**`).
//! In a parameter expression ([`Expr::parse_parameter`]) all the comparisons
//! bind equally, as in ngspice. Parentheses, braces and a pair of single
//! quotes all group. Operands are numbers with SPICE
//! suffixes ([`crate::parse_value`]: `4.7k`, `1meg`), names, function calls
//! ([`FUNCTIONS`]), `v(node)`, `v(node, node)` and `i(element)`. Everything
//! is case-insensitive.
//!
//! A condition is true when it is not zero, and comparisons and logical
//! operators give 1 or 0. Only the chosen side of `?:` affects the result, so
//! `x > 0 ? ln(x) : 0` is defined everywhere.

use crate::{parse_value, GROUND};

/// A parsed expression. Names are lowercase.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Num(f64),
    /// A bare name: a parameter, a constant ([`CONSTANTS`]) or `time`.
    Name(String),
    /// `v(node)`, relative to ground when the second node is `None`.
    Voltage(String, Option<String>),
    /// `i(element)`: that element's branch current.
    Current(String),
    Neg(Box<Expr>),
    Not(Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    /// `condition ? then : otherwise`.
    Cond(Box<Expr>, Box<Expr>, Box<Expr>),
    /// A function by name, built in or defined by the netlist.
    Call(String, Vec<Expr>),
    /// The straight lines through `(x, y)` points, in increasing `x`, and
    /// constant beyond the first and last.
    Table(Box<Expr>, Vec<(f64, f64)>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    And,
    Or,
}

/// Names with a fixed value, unless the netlist gives them another.
pub const CONSTANTS: &[(&str, f64)] = &[("pi", std::f64::consts::PI), ("e", std::f64::consts::E)];

/// A function the netlist defines: its argument names and its body.
#[derive(Debug, Clone, PartialEq)]
pub struct Function {
    pub args: Vec<String>,
    pub body: Expr,
}

/// How deeply expressions may nest, and netlist functions may call each
/// other, before they are refused (rather than exhausting the stack).
const MAX_DEPTH: usize = 100;

// ----------------------------------------------------------------- parsing

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Name(String),
    Op(&'static str),
}

/// Operators and punctuation, longest first.
const OPS: &[&str] = &[
    "**", "||", "&&", "==", "!=", "<>", "<=", ">=", "+", "-", "*", "/", "^", "<", ">", "!", "?",
    ":", "(", ")", "{", "}", ",", "=",
];

struct Parser<'a> {
    src: &'a str,
    /// Whether this is a parameter expression: see [`Expr::parse_parameter`].
    parameter: bool,
    /// Where `tok` starts, and where the text after it does.
    start: usize,
    pos: usize,
    tok: Option<Tok>,
    /// Whether an opening single quote is waiting for its partner.
    quoted: bool,
    depth: usize,
    /// Whether `tok` is the first of the expression, a group or an argument.
    first: bool,
    /// Whether ngspice's parameter expressions apply the sign just read
    /// before a power that follows it, and here it comes after.
    sign_first: bool,
    /// See [`Expr::parse_parameter`].
    ambiguity: Option<String>,
}

fn is_name_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '#' | '$')
}

impl<'a> Parser<'a> {
    /// A parser at the first token of `src`.
    fn new(src: &'a str, parameter: bool) -> Result<Parser<'a>, String> {
        let mut p = Parser {
            src,
            parameter,
            start: 0,
            pos: 0,
            tok: None,
            quoted: false,
            depth: 0,
            first: true,
            sign_first: false,
            ambiguity: None,
        };
        p.advance()?;
        Ok(p)
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    /// Read the next token into `self.tok`.
    fn advance(&mut self) -> Result<(), String> {
        self.pos += self.rest().len() - self.rest().trim_start().len();
        self.start = self.pos;
        self.first = matches!(self.tok, None | Some(Tok::Op("(" | "{" | ",")));
        let rest = self.rest();
        let Some(c) = rest.chars().next() else {
            self.tok = None;
            return Ok(());
        };
        let word = |s: &str| s.find(|c| !is_name_char(c)).unwrap_or(s.len());
        let (tok, len) = if c == '\'' {
            self.quoted = !self.quoted;
            (Tok::Op(if self.quoted { "(" } else { ")" }), 1)
        } else if c.is_ascii_digit() || c == '.' {
            // A number is a word, except that its exponent may be signed.
            let mantissa = rest
                .find(|c: char| !c.is_ascii_digit() && c != '.')
                .unwrap_or(rest.len());
            let b = rest.as_bytes();
            let signed = matches!(b.get(mantissa), Some(b'e' | b'E'))
                && matches!(b.get(mantissa + 1), Some(b'+' | b'-'))
                && b.get(mantissa + 2).is_some_and(u8::is_ascii_digit);
            let from = if signed { mantissa + 2 } else { 0 };
            let len = from + word(&rest[from..]);
            let v = parse_value(&rest[..len]).map_err(|e| e.message)?;
            if rest[mantissa..len].to_ascii_lowercase().starts_with("mil") {
                self.ambiguity.get_or_insert_with(|| {
                    format!(
                        "{} is ambiguous: ngspice reads mil as m (1e-3) in parameter \
                         expressions. Write the value in another unit",
                        &rest[..len]
                    )
                });
            }
            (Tok::Num(v), len)
        } else if c.is_ascii_alphabetic() || c == '_' {
            let len = word(rest);
            (Tok::Name(rest[..len].to_ascii_lowercase()), len)
        } else if let Some(op) = OPS.iter().find(|op| rest.starts_with(**op)) {
            (Tok::Op(op), op.len())
        } else {
            return Err(format!("unexpected {c:?} in the expression"));
        };
        self.pos += len;
        self.tok = Some(tok);
        Ok(())
    }

    fn at(&self, op: &str) -> bool {
        matches!(self.tok, Some(Tok::Op(o)) if o == op)
    }

    /// Take operator `op` if it is next.
    fn take(&mut self, op: &str) -> Result<bool, String> {
        let found = self.at(op);
        if found {
            self.advance()?;
        }
        Ok(found)
    }

    fn found(&self) -> String {
        match &self.tok {
            None => "the end of the expression".into(),
            Some(Tok::Num(v)) => format!("the number {v}"),
            Some(Tok::Name(n)) => format!("{n:?}"),
            Some(Tok::Op(o)) => format!("{o:?}"),
        }
    }

    fn expect(&mut self, op: &str) -> Result<(), String> {
        if self.take(op)? {
            Ok(())
        } else {
            Err(format!("expected {op:?}, found {}", self.found()))
        }
    }

    fn nested<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, String>) -> Result<T, String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(format!("the expression nests more than {MAX_DEPTH} deep"));
        }
        let r = f(self)?;
        self.depth -= 1;
        Ok(r)
    }

    fn ternary(&mut self) -> Result<Expr, String> {
        self.nested(|p| {
            let c = p.binary(0)?;
            if !p.take("?")? {
                return Ok(c);
            }
            let a = p.ternary()?;
            p.expect(":")?;
            let b = p.ternary()?;
            Ok(Expr::Cond(Box::new(c), Box::new(a), Box::new(b)))
        })
    }

    /// Left-associative binary operators, from precedence `level` up.
    fn binary(&mut self, level: usize) -> Result<Expr, String> {
        type Level = &'static [(&'static str, BinOp)];
        const OR: Level = &[("||", BinOp::Or)];
        const AND: Level = &[("&&", BinOp::And)];
        const EQUALITY: Level = &[("==", BinOp::Eq), ("!=", BinOp::Ne), ("<>", BinOp::Ne)];
        const ORDER: Level = &[
            ("<=", BinOp::Le),
            (">=", BinOp::Ge),
            ("<", BinOp::Lt),
            (">", BinOp::Gt),
        ];
        const COMPARISON: Level = &[
            ("==", BinOp::Eq),
            ("!=", BinOp::Ne),
            ("<>", BinOp::Ne),
            ("<=", BinOp::Le),
            (">=", BinOp::Ge),
            ("<", BinOp::Lt),
            (">", BinOp::Gt),
        ];
        const SUM: Level = &[("+", BinOp::Add), ("-", BinOp::Sub)];
        const PRODUCT: Level = &[("*", BinOp::Mul), ("/", BinOp::Div)];
        let levels: &[Level] = if self.parameter {
            &[OR, AND, COMPARISON, SUM, PRODUCT]
        } else {
            &[OR, AND, EQUALITY, ORDER, SUM, PRODUCT]
        };
        let Some(ops) = levels.get(level) else {
            return self.unary();
        };
        let mut a = self.binary(level + 1)?;
        while let Some(&(op, kind)) = ops.iter().find(|(op, _)| self.at(op)) {
            self.expect(op)?;
            let b = self.binary(level + 1)?;
            a = Expr::Binary(kind, Box::new(a), Box::new(b));
        }
        Ok(a)
    }

    fn unary(&mut self) -> Result<Expr, String> {
        self.nested(|p| {
            if p.at("-") {
                let first = p.first;
                p.sign_first |= !first;
                p.advance()?;
                if !first {
                    p.check_after_sign();
                }
                Ok(Expr::Neg(Box::new(p.unary()?)))
            } else if p.take("+")? {
                p.unary()
            } else if p.take("!")? {
                p.sign_first = true;
                Ok(Expr::Not(Box::new(p.unary()?)))
            } else {
                p.power()
            }
        })
    }

    /// After an operator and a minus sign: in its parameter expressions
    /// ngspice takes that sign only before a number. Before anything else it
    /// is an error or, depending on what comes later, dropped.
    fn check_after_sign(&mut self) {
        if !matches!(self.tok, Some(Tok::Num(_))) {
            self.ambiguity.get_or_insert_with(|| {
                "a minus sign after an operator is ambiguous, except before a number: ngspice \
                 can drop it in parameter expressions. Put the negative part in parentheses"
                    .into()
            });
        }
    }

    /// `a ^ b`, left-associative; but a signed exponent takes in every power
    /// after it, as in ngspice: `2^3^2` is `(2^3)^2`, and `2^-1^2` is
    /// `2^(-(1^2))`.
    fn power(&mut self) -> Result<Expr, String> {
        let sign_first = std::mem::take(&mut self.sign_first);
        let mut a = self.primary()?;
        while self.take("^")? || self.take("**")? {
            if sign_first {
                self.ambiguity.get_or_insert_with(|| {
                    "a sign or ! before a power is ambiguous here: ngspice applies it before \
                     the power in parameter expressions. Put the power in parentheses"
                        .into()
                });
            }
            let mut signed = false;
            let mut negative = false;
            while self.at("-") || self.at("+") {
                signed = true;
                let minus = self.at("-");
                negative ^= minus;
                self.advance()?;
                if minus {
                    self.check_after_sign();
                }
            }
            self.sign_first = negative;
            let mut b = if signed {
                self.nested(Self::power)?
            } else {
                self.primary()?
            };
            if negative {
                b = Expr::Neg(Box::new(b));
            }
            a = Expr::Binary(BinOp::Pow, Box::new(a), Box::new(b));
        }
        Ok(a)
    }

    fn primary(&mut self) -> Result<Expr, String> {
        for (open, close) in [("(", ")"), ("{", "}")] {
            if self.take(open)? {
                let e = self.ternary()?;
                self.expect(close)?;
                return Ok(e);
            }
        }
        match self.tok.clone() {
            Some(Tok::Num(v)) => {
                self.advance()?;
                Ok(Expr::Num(v))
            }
            Some(Tok::Name(name)) => {
                if self.rest().trim_start().starts_with('(') {
                    self.call(name)
                } else {
                    self.advance()?;
                    Ok(Expr::Name(name))
                }
            }
            _ => Err(format!("expected a value, found {}", self.found())),
        }
    }

    /// A name followed by `(`, with the name current and `(` not yet read.
    fn call(&mut self, name: String) -> Result<Expr, String> {
        if name == "v" || name == "i" {
            // What's inside is a node or element name, which may hold
            // characters that mean something else in an expression.
            let rest = self.rest();
            let open = rest.find('(').expect("the caller saw it") + 1;
            let close = rest
                .find(')')
                .ok_or_else(|| format!("{name}( is missing its \")\""))?;
            let words: Vec<String> = rest[open..close]
                .split(',')
                .map(|w| w.trim().to_ascii_lowercase())
                .collect();
            let bad = |w: &String| {
                w.is_empty() || w.contains(|c: char| c.is_whitespace() || "(){}'=".contains(c))
            };
            let max = if name == "v" { 2 } else { 1 };
            if words.len() > max || words.iter().any(bad) {
                return Err(format!(
                    "{name}({}) is not {}",
                    &rest[open..close],
                    if name == "v" {
                        "v(node) or v(node, node)"
                    } else {
                        "i(element)"
                    }
                ));
            }
            self.pos += close + 1;
            self.advance()?;
            let mut words = words.into_iter();
            let first = words.next().expect("split gives at least one");
            if name == "i" {
                return Ok(Expr::Current(first));
            }
            let node = |n: String| if n == "gnd" { GROUND.to_owned() } else { n };
            return Ok(Expr::Voltage(node(first), words.next().map(node)));
        }
        self.advance()?;
        self.expect("(")?;
        let mut args = Vec::new();
        if !self.at(")") {
            args.push(self.ternary()?);
            while self.take(",")? {
                args.push(self.ternary()?);
            }
        }
        self.expect(")")?;
        Ok(Expr::Call(name, args))
    }
}

/// What [`Expr::expand`] and [`Expr::eval`] look names up in.
pub type Names<'a, T> = &'a dyn Fn(&str) -> Option<T>;

impl Expr {
    /// Read a behavioral source's expression, all of `src`.
    pub fn parse(src: &str) -> Result<Expr, String> {
        Expr::parse_all(src, false).map(|(e, _)| e)
    }

    /// [`Expr::parse`] for a parameter expression: one that ngspice works
    /// out itself (`.param`, or `{}` on an ordinary element), not one that
    /// is a behavioral source's. ngspice reads the two by different rules.
    /// Comparisons are read by the first here: `2 == 1 < 2` is
    /// `(2 == 1) < 2`, and `2 == (1 < 2)` in a source. Anything else that
    /// has another value by the first is refused.
    pub fn parse_parameter(src: &str) -> Result<Expr, String> {
        match Expr::parse_all(src, true)? {
            (_, Some(ambiguity)) => Err(ambiguity),
            (e, None) => Ok(e),
        }
    }

    /// All of `src`, and why it is refused if it is a parameter expression.
    fn parse_all(src: &str, parameter: bool) -> Result<(Expr, Option<String>), String> {
        let mut p = Parser::new(src, parameter)?;
        let e = p.ternary()?;
        match src[p.start..].trim() {
            "" => Ok((e, p.ambiguity)),
            rest => Err(format!("unexpected {rest:?} after the expression")),
        }
    }

    /// Read the source's expression `src` starts with, and return the text after it.
    pub fn parse_prefix(src: &str) -> Result<(Expr, &str), String> {
        let mut p = Parser::new(src, false)?;
        let e = p.ternary()?;
        Ok((e, src[p.start..].trim()))
    }

    /// Apply `f` to every direct subexpression.
    fn map(&self, f: &mut dyn FnMut(&Expr) -> Result<Expr, String>) -> Result<Expr, String> {
        let mut sub = |e: &Expr| f(e).map(Box::new);
        Ok(match self {
            Expr::Num(_) | Expr::Name(_) | Expr::Voltage(..) | Expr::Current(_) => self.clone(),
            Expr::Neg(a) => Expr::Neg(sub(a)?),
            Expr::Not(a) => Expr::Not(sub(a)?),
            Expr::Binary(op, a, b) => Expr::Binary(*op, sub(a)?, sub(b)?),
            Expr::Cond(c, a, b) => Expr::Cond(sub(c)?, sub(a)?, sub(b)?),
            Expr::Call(name, args) => Expr::Call(
                name.clone(),
                args.iter().map(f).collect::<Result<Vec<_>, _>>()?,
            ),
            Expr::Table(a, points) => Expr::Table(sub(a)?, points.clone()),
        })
    }

    /// Replace the bare names `names` knows and the calls to the functions
    /// `functions` knows; the rest stay as they are. A function's body sees
    /// its own arguments first, then `names` (never its caller's arguments).
    /// Replacements are not expanded again.
    pub fn expand(&self, names: Names<Expr>, functions: Names<Function>) -> Result<Expr, String> {
        self.expand_in(names, names, functions, 0)
    }

    /// `local` is what names mean here, and `global` what they mean in a
    /// function's body apart from its arguments.
    fn expand_in(
        &self,
        local: Names<Expr>,
        global: Names<Expr>,
        functions: Names<Function>,
        depth: usize,
    ) -> Result<Expr, String> {
        match self {
            Expr::Name(n) => Ok(local(n).unwrap_or_else(|| self.clone())),
            Expr::Call(name, args) => {
                let args = args
                    .iter()
                    .map(|a| a.expand_in(local, global, functions, depth))
                    .collect::<Result<Vec<_>, _>>()?;
                let Some(f) = functions(name) else {
                    return Ok(Expr::Call(name.clone(), args));
                };
                if args.len() != f.args.len() {
                    return Err(format!(
                        "{name}() takes {} arguments, found {}",
                        f.args.len(),
                        args.len()
                    ));
                }
                if depth == MAX_DEPTH {
                    return Err(format!("{name}() calls itself, or nests too deep"));
                }
                let inner = |n: &str| match f.args.iter().position(|a| a == n) {
                    Some(i) => Some(args[i].clone()),
                    None => global(n),
                };
                f.body.expand_in(&inner, global, functions, depth + 1)
            }
            _ => self.map(&mut |e| e.expand_in(local, global, functions, depth)),
        }
    }

    /// Rename every node of a `v(...)` with `node` (ground excepted) and
    /// every element of an `i(...)` with `element`.
    pub fn rename(&mut self, node: &dyn Fn(&str) -> String, element: &dyn Fn(&str) -> String) {
        self.visit_mut(&mut |e| match e {
            Expr::Voltage(a, b) => {
                for n in std::iter::once(a).chain(b) {
                    if n != GROUND {
                        *n = node(n);
                    }
                }
            }
            Expr::Current(n) => *n = element(n),
            _ => {}
        });
    }

    /// The nodes of its `v(...)`s, ground included.
    pub fn nodes(&self) -> Vec<&str> {
        let mut out = Vec::new();
        let mut todo = vec![self];
        while let Some(e) = todo.pop() {
            match e {
                Expr::Num(_) | Expr::Name(_) | Expr::Current(_) => {}
                Expr::Voltage(a, b) => out.extend(std::iter::once(a).chain(b).map(String::as_str)),
                Expr::Neg(a) | Expr::Not(a) | Expr::Table(a, _) => todo.push(a),
                Expr::Binary(_, a, b) => todo.extend([&**a, &**b]),
                Expr::Cond(c, a, b) => todo.extend([&**c, &**a, &**b]),
                Expr::Call(_, args) => todo.extend(args),
            }
        }
        out
    }

    fn visit_mut(&mut self, f: &mut dyn FnMut(&mut Expr)) {
        f(self);
        match self {
            Expr::Num(_) | Expr::Name(_) | Expr::Voltage(..) | Expr::Current(_) => {}
            Expr::Neg(a) | Expr::Not(a) | Expr::Table(a, _) => a.visit_mut(f),
            Expr::Binary(_, a, b) => {
                a.visit_mut(f);
                b.visit_mut(f);
            }
            Expr::Cond(c, a, b) => {
                c.visit_mut(f);
                a.visit_mut(f);
                b.visit_mut(f);
            }
            Expr::Call(_, args) => args.iter_mut().for_each(|a| a.visit_mut(f)),
        }
    }

    /// The value of a constant expression, with `names` giving the
    /// parameters. A name it doesn't know, a `v()`, `i()` or `time`, and a
    /// result that isn't finite are errors.
    pub fn eval(&self, names: Names<f64>) -> Result<f64, String> {
        let program = Program::compile(self, &mut |q| match q {
            Quantity::Name(n) => names(n).map(Binding::Const).ok_or_else(|| {
                if n == "time" {
                    "time can't be used in a constant expression".into()
                } else {
                    format!("{n:?} is not defined")
                }
            }),
            Quantity::Voltage(..) | Quantity::Current(_) => {
                Err("v() and i() can't be used in a constant expression".into())
            }
        })?;
        let v = program.value(&[]);
        if v.is_finite() {
            Ok(v)
        } else {
            Err(format!("the expression's value is {v}"))
        }
    }
}

// -------------------------------------------------------------- evaluation

/// A quantity an expression refers to, for [`Program::compile`] to bind.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Quantity<'a> {
    /// A bare name that is no built-in constant, or one the caller may
    /// override.
    Name(&'a str),
    /// The voltage of a node, never ground.
    Voltage(&'a str),
    Current(&'a str),
}

/// What a [`Quantity`] is in a [`Program`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Binding {
    Const(f64),
    /// The variable with this index.
    Var(usize),
}

/// A function of one argument, returning its value and derivative.
type Fn1 = fn(f64) -> (f64, f64);
/// A function of two arguments, returning its value and partial derivatives.
type Fn2 = fn(f64, f64) -> (f64, f64, f64);

#[derive(Debug, Clone, Copy)]
enum Def {
    One(Fn1),
    /// A function that jumps, or takes steps: its value says where it is.
    Step(Fn1),
    Two(Fn2),
}

/// The built-in functions, by name. Angles are in radians.
pub const FUNCTIONS: &[&str] = &[
    "abs", "acos", "acosh", "asin", "asinh", "atan", "atanh", "ceil", "cos", "cosh", "exp",
    "floor", "int", "ln", "log", "log10", "max", "min", "nint", "pow", "pwr", "sgn", "sin", "sinh",
    "sqrt", "tan", "tanh", "u", "u2", "uramp",
];

fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        x * 0.0 // keeps NaN
    }
}

fn pow(x: f64, y: f64) -> (f64, f64, f64) {
    if x.is_nan() || y.is_nan() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let v = x.powf(y);
    let dx = if y == 0.0 { 0.0 } else { y * x.powf(y - 1.0) };
    let dy = if v == 0.0 { 0.0 } else { v * x.ln() };
    (v, dx, dy)
}

/// `x` if `first`, or else `y`; no value if either has none.
fn choose(x: f64, y: f64, first: bool) -> (f64, f64, f64) {
    if x.is_nan() || y.is_nan() {
        (f64::NAN, f64::NAN, f64::NAN)
    } else if first {
        (x, 1.0, 0.0)
    } else {
        (y, 0.0, 1.0)
    }
}

fn definition(name: &str) -> Option<Def> {
    use Def::{One, Step, Two};
    Some(match name {
        "abs" => One(|x| (x.abs(), sign(x))),
        "acos" => One(|x| (x.acos(), -1.0 / (1.0 - x * x).sqrt())),
        "acosh" => One(|x| (x.acosh(), 1.0 / (x * x - 1.0).sqrt())),
        "asin" => One(|x| (x.asin(), 1.0 / (1.0 - x * x).sqrt())),
        "asinh" => One(|x| (x.asinh(), 1.0 / (x * x + 1.0).sqrt())),
        "atan" => One(|x| (x.atan(), 1.0 / (x * x + 1.0))),
        "atanh" => One(|x| (x.atanh(), 1.0 / (1.0 - x * x))),
        "cos" => One(|x| (x.cos(), -x.sin())),
        "cosh" => One(|x| (x.cosh(), x.sinh())),
        "exp" => One(|x| (x.exp(), x.exp())),
        "ln" | "log" => One(|x| (x.ln(), if x < 0.0 { f64::NAN } else { 1.0 / x })),
        "log10" => One(|x| {
            let d = 1.0 / (x * std::f64::consts::LN_10);
            (x.log10(), if x < 0.0 { f64::NAN } else { d })
        }),
        "sin" => One(|x| (x.sin(), x.cos())),
        "sinh" => One(|x| (x.sinh(), x.cosh())),
        "sqrt" => One(|x| (x.sqrt(), 0.5 / x.sqrt())),
        "tan" => One(|x| (x.tan(), 1.0 + x.tan() * x.tan())),
        "tanh" => One(|x| (x.tanh(), 1.0 / (x.cosh() * x.cosh()))),
        // 0 below 0, 1 above 1, and x between.
        "u2" => One(|x| {
            let inside = x > 0.0 && x < 1.0;
            (x.clamp(0.0, 1.0), if inside { 1.0 } else { 0.0 })
        }),
        "uramp" => One(|x| if x <= 0.0 { (0.0, 0.0) } else { (x, 1.0) }),
        "ceil" => Step(|x| (x.ceil(), 0.0)),
        "floor" => Step(|x| (x.floor(), 0.0)),
        "int" => Step(|x| (x.trunc(), 0.0)),
        "nint" => Step(|x| (x.round_ties_even(), 0.0)),
        "sgn" => Step(|x| (sign(x), 0.0)),
        // The unit step.
        "u" => Step(|x| (0.5 * (sign(x) + 1.0), 0.0)),
        "max" => Two(|x, y| choose(x, y, x >= y)),
        "min" => Two(|x, y| choose(x, y, x <= y)),
        "pow" => Two(pow),
        // The magnitude's power, with the base's sign.
        "pwr" => Two(|x, y| {
            let (v, dx, dy) = pow(x.abs(), y);
            (sign(x) * v, dx, sign(x) * dy)
        }),
        _ => return None,
    })
}

/// One step of a [`Program`]. Operands are earlier steps.
#[derive(Debug, Clone)]
enum Op {
    Const(f64),
    Var(usize),
    One(Fn1, usize),
    Two(Fn2, usize, usize),
    /// If the first is not zero, the second, or else the third.
    Cond(usize, usize, usize),
    Table(usize, Vec<(f64, f64)>),
}

/// An expression compiled for evaluation: its value, and its partial
/// derivative with respect to each variable.
#[derive(Debug, Clone)]
pub struct Program {
    ops: Vec<Op>,
    /// The steps whose value jumps: comparisons, logic and step functions.
    discrete: Vec<usize>,
}

fn truth(b: bool) -> (f64, f64, f64) {
    (f64::from(u8::from(b)), 0.0, 0.0)
}

/// The comparison `b` of `x` and `y`: no value if either has none.
fn compare(x: f64, y: f64, b: bool) -> (f64, f64, f64) {
    if x.is_nan() || y.is_nan() {
        (f64::NAN, 0.0, 0.0)
    } else {
        truth(b)
    }
}

/// `x && y` if `decisive` is false, `x || y` if it is true: a side with that
/// truth decides the answer even if the other has no value.
fn logic(x: f64, y: f64, decisive: bool) -> (f64, f64, f64) {
    let decides = |v: f64| !v.is_nan() && (v != 0.0) == decisive;
    if decides(x) || decides(y) {
        truth(decisive)
    } else {
        compare(x, y, !decisive)
    }
}

fn binary(op: BinOp) -> (Fn2, bool) {
    match op {
        BinOp::Add => (|a, b| (a + b, 1.0, 1.0), false),
        BinOp::Sub => (|a, b| (a - b, 1.0, -1.0), false),
        BinOp::Mul => (|a, b| (a * b, b, a), false),
        BinOp::Div => (|a, b| (a / b, 1.0 / b, -a / b / b), false),
        BinOp::Pow => (pow, false),
        BinOp::Lt => (|a, b| compare(a, b, a < b), true),
        BinOp::Le => (|a, b| compare(a, b, a <= b), true),
        BinOp::Gt => (|a, b| compare(a, b, a > b), true),
        BinOp::Ge => (|a, b| compare(a, b, a >= b), true),
        BinOp::Eq => (|a, b| compare(a, b, a == b), true),
        BinOp::Ne => (|a, b| compare(a, b, a != b), true),
        BinOp::And => (|a, b| logic(a, b, false), true),
        BinOp::Or => (|a, b| logic(a, b, true), true),
    }
}

/// The value and slope at `x` of the straight lines through `points`,
/// constant beyond the ends. At a corner the slope is that of the segment
/// to its right.
fn table(points: &[(f64, f64)], x: f64) -> (f64, f64) {
    let after = points.partition_point(|p| p.0 <= x);
    match (after.checked_sub(1).map(|i| points[i]), points.get(after)) {
        (Some((x0, y0)), Some(&(x1, y1))) => {
            let slope = (y1 - y0) / (x1 - x0);
            (y0 + slope * (x - x0), slope)
        }
        (Some((_, y)), None) | (None, Some(&(_, y))) => (if x.is_nan() { x } else { y }, 0.0),
        (None, None) => (f64::NAN, f64::NAN),
    }
}

/// How [`Program::compile`] learns what a quantity is.
type Bind<'a> = &'a mut dyn FnMut(Quantity) -> Result<Binding, String>;

impl Program {
    /// Compile `e`, asking `bind` what each quantity in it is. A name `bind`
    /// refuses is a built-in constant if [`CONSTANTS`] has it, and otherwise
    /// `bind`'s error.
    pub fn compile(e: &Expr, bind: Bind) -> Result<Program, String> {
        let mut p = Program {
            ops: Vec::new(),
            discrete: Vec::new(),
        };
        p.add(e, bind)?;
        Ok(p)
    }

    fn push(&mut self, op: Op) -> usize {
        self.ops.push(op);
        self.ops.len() - 1
    }

    fn push_binding(&mut self, b: Binding) -> usize {
        self.push(match b {
            Binding::Const(v) => Op::Const(v),
            Binding::Var(i) => Op::Var(i),
        })
    }

    /// Add `e`'s steps, and return the last: its value.
    fn add(&mut self, e: &Expr, bind: Bind) -> Result<usize, String> {
        Ok(match e {
            Expr::Num(v) => self.push(Op::Const(*v)),
            Expr::Name(n) => {
                let b = bind(Quantity::Name(n)).or_else(|err| {
                    let known = CONSTANTS.iter().find(|(c, _)| c == n);
                    known.map(|&(_, v)| Binding::Const(v)).ok_or(err)
                })?;
                self.push_binding(b)
            }
            Expr::Voltage(a, b) => {
                let mut node = |p: &mut Program, n: &str| {
                    let b = if n == GROUND {
                        Binding::Const(0.0)
                    } else {
                        bind(Quantity::Voltage(n))?
                    };
                    Ok::<_, String>(p.push_binding(b))
                };
                let a = node(self, a)?;
                match b {
                    None => a,
                    Some(b) => {
                        let b = node(self, b)?;
                        self.push(Op::Two(binary(BinOp::Sub).0, a, b))
                    }
                }
            }
            Expr::Current(n) => {
                let b = bind(Quantity::Current(n))?;
                self.push_binding(b)
            }
            Expr::Neg(a) => {
                let a = self.add(a, bind)?;
                self.push(Op::One(|x| (-x, -1.0), a))
            }
            Expr::Not(a) => {
                let a = self.add(a, bind)?;
                let k = self.push(Op::One(|x| (compare(x, 0.0, x == 0.0).0, 0.0), a));
                self.discrete.push(k);
                k
            }
            Expr::Binary(op, a, b) => {
                let a = self.add(a, bind)?;
                let b = self.add(b, bind)?;
                let (f, jumps) = binary(*op);
                let k = self.push(Op::Two(f, a, b));
                if jumps {
                    self.discrete.push(k);
                }
                k
            }
            Expr::Cond(c, a, b) => {
                let c = self.add(c, bind)?;
                let a = self.add(a, bind)?;
                let b = self.add(b, bind)?;
                self.push(Op::Cond(c, a, b))
            }
            Expr::Call(name, args) => {
                let def = definition(name)
                    .ok_or_else(|| format!("function {name}() is not supported"))?;
                let want = if matches!(def, Def::Two(_)) { 2 } else { 1 };
                if args.len() != want {
                    return Err(format!(
                        "{name}() takes {want} argument{}, found {}",
                        if want == 1 { "" } else { "s" },
                        args.len()
                    ));
                }
                let a = self.add(&args[0], bind)?;
                match def {
                    Def::One(f) => self.push(Op::One(f, a)),
                    Def::Step(f) => {
                        let k = self.push(Op::One(f, a));
                        self.discrete.push(k);
                        k
                    }
                    Def::Two(f) => {
                        let b = self.add(&args[1], bind)?;
                        self.push(Op::Two(f, a, b))
                    }
                }
            }
            Expr::Table(a, points) => {
                let a = self.add(a, bind)?;
                self.push(Op::Table(a, points.clone()))
            }
        })
    }

    /// Every step's value.
    fn run(&self, vars: &[f64]) -> Vec<f64> {
        let mut v: Vec<f64> = Vec::with_capacity(self.ops.len());
        for op in &self.ops {
            v.push(match op {
                Op::Const(c) => *c,
                Op::Var(i) => vars[*i],
                Op::One(f, a) => f(v[*a]).0,
                Op::Two(f, a, b) => f(v[*a], v[*b]).0,
                // (A condition that is not a number makes the result one.)
                Op::Cond(c, ..) if v[*c].is_nan() => f64::NAN,
                Op::Cond(c, a, b) => v[if v[*c] != 0.0 { *a } else { *b }],
                Op::Table(a, points) => table(points, v[*a]).0,
            });
        }
        v
    }

    /// The expression's value at `vars`.
    pub fn value(&self, vars: &[f64]) -> f64 {
        *self.run(vars).last().expect("a program has a step")
    }

    /// The expression's value at `vars`, and its partial derivative with
    /// respect to each of them, into `grad`.
    ///
    /// The derivatives are accumulated from the result backwards, through
    /// only the steps the result depends on, so an unchosen side of `?:`
    /// can't affect them.
    pub fn gradient(&self, vars: &[f64], grad: &mut [f64]) -> f64 {
        let v = self.run(vars);
        grad.fill(0.0);
        let mut adj = vec![0.0; v.len()];
        *adj.last_mut().expect("a program has a step") = 1.0;
        for (k, op) in self.ops.iter().enumerate().rev() {
            let d = adj[k];
            if d == 0.0 {
                continue;
            }
            match op {
                Op::Const(_) => {}
                Op::Var(i) => grad[*i] += d,
                Op::One(f, a) => adj[*a] += d * f(v[*a]).1,
                Op::Two(f, a, b) => {
                    let (_, da, db) = f(v[*a], v[*b]);
                    adj[*a] += d * da;
                    adj[*b] += d * db;
                }
                Op::Cond(c, a, b) => adj[if v[*c] != 0.0 { *a } else { *b }] += d,
                Op::Table(a, points) => adj[*a] += d * table(points, v[*a]).1,
            }
        }
        *v.last().expect("a program has a step")
    }

    /// How many steps of the expression jump ([`Program::branches`]).
    pub fn branch_count(&self) -> usize {
        self.discrete.len()
    }

    /// The value of every step that jumps, at `vars`: while these stay the
    /// same, the expression is continuous. A step the result doesn't depend
    /// on (in an unchosen side of `?:`) shows as 0, and one with no value as
    /// negative infinity, so equal states compare equal.
    pub fn branches(&self, vars: &[f64]) -> Vec<f64> {
        if self.discrete.is_empty() {
            return Vec::new();
        }
        let v = self.run(vars);
        let mut used = vec![false; v.len()];
        *used.last_mut().expect("a program has a step") = true;
        for (k, op) in self.ops.iter().enumerate().rev() {
            if !used[k] {
                continue;
            }
            match *op {
                Op::Const(_) | Op::Var(_) => {}
                Op::One(_, a) | Op::Table(a, _) => used[a] = true,
                Op::Two(_, a, b) => {
                    used[a] = true;
                    used[b] = true;
                }
                Op::Cond(c, a, b) => {
                    used[c] = true;
                    used[if v[c] != 0.0 { a } else { b }] = true;
                }
            }
        }
        let state = |&k: &usize| match v[k] {
            _ if !used[k] => 0.0,
            x if x.is_nan() => f64::NEG_INFINITY,
            x => x,
        };
        self.discrete.iter().map(state).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval(src: &str) -> Result<f64, String> {
        Expr::parse(src)?.eval(&|n| (n == "a").then_some(3.0))
    }

    /// `src` with v(x), v(y) and i(v1) as variables 0, 1 and 2.
    fn program(src: &str) -> Program {
        let e = Expr::parse(src).unwrap();
        Program::compile(&e, &mut |q| match q {
            Quantity::Voltage("x") => Ok(Binding::Var(0)),
            Quantity::Voltage("y") => Ok(Binding::Var(1)),
            Quantity::Current("v1") => Ok(Binding::Var(2)),
            q => Err(format!("{q:?}")),
        })
        .unwrap()
    }

    #[test]
    fn constants_evaluate() {
        for (src, want) in [
            ("4.7k", 4700.0),
            ("2a*1e18", 2.0),
            ("1e-12*2", 2e-12),
            ("2e+3", 2000.0),
            ("1 + 2*3", 7.0),
            ("10-4-3", 3.0),
            ("24/4/2", 3.0),
            ("2^-1", 0.5),
            ("2**3", 8.0),
            ("2*a", 6.0),
            ("{a}*'a+1'", 12.0),
            ("a > 2 ? 10 : 20", 10.0),
            ("a < 2 ? 10 : a == 3 ? 30 : 20", 30.0),
            ("a > 2 && a <= 2.5 || !(a != 3)", 1.0),
            ("SQRT(16) + min(1, -2) + max(1, -2)", 3.0),
            ("sgn(-3) + u(2) + u(-2) + int(-1.5)", -1.0),
            ("a < 0 ? ln(-a) : 5", 5.0),
            ("sin(pi/2)", 1.0),
            // As ngspice-47: == and != bind looser than the other comparisons.
            ("0.5 != 0 > 5", 1.0),
            ("5 <> 0 > 1", 1.0),
            ("2 == 1 < 2", 0.0),
            ("3 > 2 == 2 > 1", 1.0),
            ("2 == 1 < 2 == 0", 1.0),
            ("3 > 2 > 1", 0.0),
            ("0 && 1 == 0", 0.0),
            // As ngspice-47: a signed exponent takes in the powers after it.
            ("2^3^2", 64.0),
            ("2^-1^2", 0.5),
            ("2^-2^3", 2f64.powi(-8)),
            ("2^+1^3", 2.0),
            ("2^-2^1^2", 0.0625),
            ("2^-2*3", 0.75),
            // A side that decides the answer is enough.
            ("a < 0 && ln(-a) > 0", 0.0),
            ("a > 0 || ln(-a) > 0", 1.0),
        ] {
            assert_eq!(eval(src), Ok(want), "{src}");
        }
    }

    #[test]
    fn bad_expressions_are_refused() {
        for src in [
            "2^-",
            "",
            "1 +",
            "(1",
            "1)",
            "2 3",
            "1k5",
            "foo(1)",
            "sin()",
            "min(1)",
            "b",
            "1/0",
            "ln(-1)",
            "time",
            "v(x)",
            "i(v1)",
            "v(x",
            "v()",
            "v(a,b,c)",
            "i(a,b)",
            "1 = 2",
            "a ? 1",
            "max(ln(-1), 1)",
            "min(1, ln(-1))",
            "ln(-1) > 0",
            "uramp(ln(-1))",
            "u2(ln(-1))",
            "sgn(ln(-1))",
            "u(ln(-1))",
            "!ln(-1)",
            "ln(-1)^0",
            "1 && ln(-1)",
            "0 || ln(-1)",
            "'1",
            "@",
        ] {
            assert!(eval(src).is_err(), "{src}: {:?}", eval(src));
        }
        assert!(Expr::parse(&"(".repeat(100_000)).is_err());
        assert!(Expr::parse(&"-".repeat(100_000)).is_err());
        assert!(Expr::parse(&"2^-".repeat(100_000)).is_err());
    }

    #[test]
    fn functions_and_names_expand() {
        let f = |args: &[&str], body: &str| Function {
            args: args.iter().map(|a| (*a).to_owned()).collect(),
            body: Expr::parse(body).unwrap(),
        };
        let names = |n: &str| (n == "g").then_some(Expr::Num(5.0));
        let functions = |n: &str| match n {
            "sq" => Some(f(&["x"], "x*x")),
            // Its argument hides the parameter g; h's own g doesn't leak in.
            "h" => Some(f(&["g"], "sq(g+1) + k(0)")),
            "k" => Some(f(&["z"], "g")),
            "loop" => Some(f(&["x"], "loop(x)")),
            _ => None,
        };
        let expand = |src: &str| Expr::parse(src).unwrap().expand(&names, &functions);
        assert_eq!(expand("h(1)").unwrap().eval(&|_| None), Ok(9.0));
        assert_eq!(
            expand("sq(v(in))*g").unwrap(),
            Expr::parse("v(in)*v(in)*5").unwrap()
        );
        assert!(expand("loop(1)").is_err());
        assert!(expand("sq(1, 2)").is_err());
    }

    #[test]
    fn nodes_and_elements_rename() {
        let mut e = Expr::parse("v(A, 0) + v(gnd) + i(V1)*b").unwrap();
        e.rename(&|n| format!("x1.{n}"), &|n| format!("v.x1.{n}"));
        assert_eq!(e, Expr::parse("v(x1.a, 0) + v(0) + i(v.x1.v1)*b").unwrap());
    }

    #[test]
    fn a_prefix_ends_where_the_expression_does() {
        let (e, rest) = Expr::parse_prefix("{v(in)} = (-2, -1) (1, 1)").unwrap();
        assert_eq!(e, Expr::parse("v(in)").unwrap());
        assert_eq!(rest, "= (-2, -1) (1, 1)");
    }

    #[test]
    fn gradients_match_finite_differences() {
        for src in [
            "v(x)*v(y) - 3/v(y) + i(v1)^2",
            "v(x)^v(y) + pow(v(x), 3) + pwr(-v(x), 1.5) + pwr(v(x), v(y))",
            "exp(-v(x)) * ln(v(y)) + log10(v(x)) + sqrt(v(x)+v(y))",
            "sin(v(x)) + cos(v(y)) + tan(v(x)/2) + atan(v(x)) + asin(v(x)/3) + acos(v(x)/4)",
            "sinh(v(x)) + cosh(v(y)) + tanh(v(x)) + asinh(v(y)) + acosh(2+v(x)) + atanh(v(x)/3)",
            "abs(-v(x,y)) + max(v(x), v(y)) + min(v(x), 2*v(y)) + u2(v(x)/2) + uramp(v(y))",
            "v(x) > 1 ? v(x)*v(y) : ln(-v(x))",
        ] {
            let p = program(src);
            let x = [1.3, 2.1, -0.4];
            let mut grad = [0.0; 3];
            assert_eq!(p.gradient(&x, &mut grad), p.value(&x), "{src}");
            for i in 0..3 {
                let at = |d: f64| {
                    let mut y = x;
                    y[i] += d;
                    p.value(&y)
                };
                let fd = (at(1e-5) - at(-1e-5)) / 2e-5;
                assert!(
                    (grad[i] - fd).abs() < 1e-7 * (1.0 + fd.abs()),
                    "{src}: d/d{i} = {}, by difference {fd}",
                    grad[i]
                );
            }
        }
    }

    #[test]
    fn tables_are_straight_lines_between_points() {
        let points = [(-2.0, -1.0), (0.0, 1.0), (1.0, 1.5)];
        for (x, want) in [
            (-9.0, (-1.0, 0.0)),
            (-1.0, (0.0, 1.0)),
            (0.0, (1.0, 0.5)),
            (0.5, (1.25, 0.5)),
            (1.0, (1.5, 0.0)),
            (9.0, (1.5, 0.0)),
        ] {
            assert_eq!(table(&points, x), want, "{x}");
        }
    }

    #[test]
    fn branches_show_jumps_only() {
        let p = program("v(x) > 1 ? abs(v(y)) : floor(v(y))");
        assert_eq!(p.branches(&[2.0, 3.5, 0.0]), [1.0, 0.0]);
        assert_eq!(p.branches(&[0.0, 4.5, 0.0]), [0.0, 4.0]);
        assert_eq!(program("abs(v(x))").branch_count(), 0);
        // Not the jumps of an unchosen side, with a value there or not.
        let p = program("v(x) > 1 ? v(x) : floor(ln(v(y)))");
        assert_eq!(p.branches(&[2.0, 9.0, 0.0]), [1.0, 0.0]);
        assert_eq!(p.branches(&[2.0, -1.0, 0.0]), [1.0, 0.0]);
        let p = program("v(x) > 1 || ln(v(y)) > 0");
        assert_eq!(p.branches(&[2.0, -1.0, 0.0]), p.branches(&[3.0, -2.0, 0.0]));
    }
}
