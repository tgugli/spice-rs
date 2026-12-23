//! Element lines whose output is an expression: `B` sources, and the
//! `VALUE`, `TABLE` and `POLY` forms of the controlled sources.
//!
//! - `Bxxx n+ n- V = expr` or `I = expr`;
//! - `Exxx n+ n- VALUE = {expr}` (and `G`; the `=` is optional);
//! - `Exxx n+ n- TABLE {expr} = (x, y) (x, y) ...` (and `G`; the `=` is
//!   optional): at least two points, in increasing `x`;
//! - `Exxx n+ n- POLY(n) nc+ nc- ... p0 p1 ...` (and `G`), and
//!   `Fxxx n+ n- POLY(n) vname ... p0 p1 ...` (and `H`): a polynomial of
//!   `n` controls.
//!
//! All become a [`Behavior`] on the element's card. In the netlist's text
//! `v(...)` and `i(...)` are written with the punctuation the tokenizer
//! splits on, so expressions are read from the line's text.

use crate::expr::{BinOp, Expr};
use crate::scope::Scope;
use crate::{err, Card, Cursor, ParseError};

/// What an element with an expression holds at the expression's value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Output {
    /// The voltage from the first node to the second.
    Voltage,
    /// The current from the first node, through the element, to the second.
    Current,
}

/// An element whose output is an expression of the circuit's voltages and
/// currents and of time.
#[derive(Debug, Clone, PartialEq)]
pub struct Behavior {
    pub output: Output,
    pub expr: Expr,
}

/// If `text`, an element line starting with `letter`, is one this module
/// reads, the part of it that is made of tokens: all of a `POLY`, and
/// otherwise only the name and nodes, as the rest holds expressions.
pub(crate) fn tokenized_part(letter: char, text: &str) -> Option<&str> {
    match form(letter, text) {
        Some((key, _)) if key == "poly" => Some(text),
        None if letter != 'b' => None,
        _ => {
            let mut rest = text;
            for _ in 0..3 {
                (_, rest) = word(rest);
            }
            Some(&text[..text.len() - rest.len()])
        }
    }
}

/// The next word of `s` and what follows it. Words end at whitespace and
/// at the punctuation of an element line.
fn word(s: &str) -> (&str, &str) {
    let s = s.trim_start_matches(|c: char| c.is_whitespace() || matches!(c, ',' | '(' | ')'));
    let end = s
        .find(|c: char| c.is_whitespace() || ",()={}'".contains(c))
        .unwrap_or(s.len());
    s.split_at(end)
}

/// The keyword that starts a controlled source's expression form, in
/// lowercase, and the text after it.
fn form(letter: char, text: &str) -> Option<(String, &str)> {
    let forms: &[&str] = match letter {
        'e' | 'g' => &["value", "table", "poly"],
        'f' | 'h' => &["poly"],
        _ => return None,
    };
    let mut rest = text;
    for _ in 0..3 {
        (_, rest) = word(rest); // the name and the two nodes
    }
    let (key, rest) = word(rest);
    let key = key.to_ascii_lowercase();
    forms.contains(&key.as_str()).then_some((key, rest))
}

/// Read the line `text`, in `scope`. `c` is a cursor over its
/// [`tokenized_part`], after the element's name.
pub(crate) fn parse(
    letter: char,
    text: &str,
    c: &mut Cursor,
    scope: &Scope,
) -> Result<Card, ParseError> {
    let line = c.line;
    skip_parens(c);
    let nodes = vec![c.node("node")?, c.node("node")?];
    let (output, expr) = if letter == 'b' {
        let mut rest = text;
        for _ in 0..3 {
            (_, rest) = word(rest);
        }
        let (key, rest) = word(rest);
        let output = match key.to_ascii_lowercase().as_str() {
            "v" => Output::Voltage,
            "i" => Output::Current,
            _ => return err(line, "expected V = expression or I = expression"),
        };
        let Some(text) = rest.trim_start().strip_prefix('=') else {
            return err(line, format!("expected \"=\" after {key}"));
        };
        (output, whole(text, line)?)
    } else {
        let output = match letter {
            'e' | 'h' => Output::Voltage,
            _ => Output::Current,
        };
        let (key, rest) = form(letter, text).expect("the caller checked");
        let rest = after_equals(rest);
        let expr = match key.as_str() {
            "value" => whole(rest, line)?,
            "table" => table(rest, line, scope)?,
            _ => poly(letter, c)?,
        };
        (output, expr)
    };
    let expr = scope
        .reduce(&expr)
        .or_else(|m| err(line, format!("{}: {m}", word(text).0.to_ascii_lowercase())))?;
    Ok(Card {
        nodes,
        behavior: Some(Behavior { output, expr }),
        ..Card::default()
    })
}

fn after_equals(s: &str) -> &str {
    let s = s.trim_start();
    s.strip_prefix('=').unwrap_or(s).trim_start()
}

/// The expression that is all of `text`.
fn whole(text: &str, line: usize) -> Result<Expr, ParseError> {
    match Expr::parse_prefix(text) {
        Err(m) => err(line, m),
        Ok((e, "")) => Ok(e),
        Ok((_, rest)) => err(
            line,
            format!("unexpected {rest:?} after the expression (not supported)"),
        ),
    }
}

/// `{expr} [=] (x, y) (x, y) ...`
fn table(text: &str, line: usize, scope: &Scope) -> Result<Expr, ParseError> {
    if !text.starts_with(['{', '\'']) {
        return err(line, "TABLE needs its expression in braces");
    }
    let (e, rest) = Expr::parse_prefix(text).or_else(|m| err(line, m))?;
    let toks = crate::tokenize(after_equals(rest), line)?;
    let toks = scope.resolve(&toks, false, line)?;
    let mut c = crate::cursor(&toks, line);
    let numbers = numbers(&mut c, "TABLE value")?;
    if numbers.len() % 2 != 0 || numbers.len() < 4 {
        return err(line, "TABLE needs at least two (x, y) points");
    }
    let points: Vec<(f64, f64)> = numbers.chunks(2).map(|p| (p[0], p[1])).collect();
    if let Some(w) = points.windows(2).find(|w| w[0].0 >= w[1].0) {
        return err(
            line,
            format!(
                "TABLE points must be in increasing x: {:e} is followed by {:e}",
                w[0].0, w[1].0
            ),
        );
    }
    Ok(Expr::Table(Box::new(e), points))
}

/// The rest of the line's numbers. Parentheses only group.
fn numbers(c: &mut Cursor, what: &str) -> Result<Vec<f64>, ParseError> {
    let mut out = Vec::new();
    skip_parens(c);
    while !c.at_end() {
        out.push(c.value(what)?);
        skip_parens(c);
    }
    Ok(out)
}

fn skip_parens(c: &mut Cursor) {
    while matches!(c.peek(), Some(crate::Tok::Open | crate::Tok::Close)) {
        c.pos += 1;
    }
}

/// The most controls a `POLY` may have.
const MAX_POLY_CONTROLS: usize = 100;

/// `POLY(n)`, its `n` controls and its coefficients, as an expression.
///
/// The coefficients are those of the constant, then of each control, then
/// of each product of two (`x1 x1`, `x1 x2`, ..., `x2 x2`, ...), then of
/// three, and so on, each in lexical order; missing ones are zero. A single
/// coefficient is refused, as in ngspice: SPICE2 took it as `p1` for one
/// control, against the rule for every other count.
fn poly(letter: char, c: &mut Cursor) -> Result<Expr, ParseError> {
    let line = c.line;
    c.word("POLY")?;
    skip_parens(c);
    let n = c.value("the number of POLY controls")?;
    if !(n >= 1.0 && n.fract() == 0.0 && n <= MAX_POLY_CONTROLS as f64) {
        return err(
            line,
            format!("POLY takes 1 to {MAX_POLY_CONTROLS} controls, not {n}"),
        );
    }
    let mut controls = Vec::new();
    for _ in 0..n as usize {
        skip_parens(c);
        controls.push(if matches!(letter, 'e' | 'g') {
            let a = c.node("controlling node")?;
            Expr::Voltage(a, Some(c.node("controlling node")?))
        } else {
            Expr::Current(c.word("controlling source")?.to_owned())
        });
    }
    let coefficients = numbers(c, "POLY coefficient")?;
    if coefficients.len() < 2 {
        return err(
            line,
            "POLY needs at least two coefficients: the constant p0, then p1 (write 0 for a \
             zero constant)",
        );
    }
    Ok(polynomial(&controls, &coefficients))
}

fn polynomial(x: &[Expr], coefficients: &[f64]) -> Expr {
    let op = |op, a, b| Expr::Binary(op, Box::new(a), Box::new(b));
    // The controls whose product each coefficient multiplies.
    let mut product: Vec<usize> = Vec::new();
    let mut sum: Option<Expr> = None;
    for &p in coefficients {
        if p != 0.0 {
            let term = product
                .iter()
                .fold(Expr::Num(p), |t, &i| op(BinOp::Mul, t, x[i].clone()));
            sum = Some(match sum {
                None => term,
                Some(s) => op(BinOp::Add, s, term),
            });
        }
        // The next product in order: advance the last control that can
        // advance, or start the next degree.
        match product.iter().rposition(|&i| i + 1 < x.len()) {
            Some(k) => {
                let next = product[k] + 1;
                product[k..].fill(next);
            }
            None => product = vec![0; product.len() + 1],
        }
    }
    sum.unwrap_or(Expr::Num(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse as parse_netlist;

    fn behavior(line: &str) -> Result<Behavior, String> {
        let src = format!("t\nVa a 0 1\nVb b 0 1\nVc c 0 1\nR1 o 0 1\n{line}\n.end\n");
        let n = parse_netlist(&src).map_err(|e| {
            assert_eq!(e.line, 6, "{e}");
            e.message
        })?;
        let e = n.elements.last().unwrap();
        assert_eq!(e.card.nodes, ["o", "0"]);
        Ok(e.card.behavior.clone().expect("a behavioral element"))
    }

    fn expr(src: &str) -> Expr {
        Expr::parse(src).unwrap()
    }

    #[test]
    fn every_form_is_read() {
        use Output::{Current, Voltage};
        let table = Expr::Table(Box::new(expr("v(a)")), vec![(-2.0, -1e-3), (1.0, 2.0)]);
        for (line, output, want) in [
            ("B1 o 0 V = 2*v(A, b)^2", Voltage, expr("2*v(a,b)^2")),
            ("B1 o 0 V={v(a)}", Voltage, expr("v(a)")),
            ("b1 (o,gnd) i='i(Va)*1k'", Current, expr("i(va)*1000")),
            ("B1 o 0 I = v(a) == 1 ? 2 : 3", Current, expr("v(a)==1?2:3")),
            ("E1 o 0 VALUE={v(a)}", Voltage, expr("v(a)")),
            ("G1 o 0 value = 'v(a)'", Current, expr("v(a)")),
            ("G1 o 0 VALUE {v(a)}", Current, expr("v(a)")),
            (
                "E1 o 0 TABLE {v(a)} = (-2, -1m) (1, 2)",
                Voltage,
                table.clone(),
            ),
            ("G1 o 0 table={v(a)} (-2,-1m) (1,2)", Current, table.clone()),
            ("E1 o 0 TABLE {v(a)} = -2,-1m 1,2", Voltage, table),
            (
                "E1 o 0 POLY(2) a 0 b 0 1 2 3 4 5 6 7 8",
                Voltage,
                expr(
                    "1 + 2*v(a,0) + 3*v(b,0) + 4*v(a,0)*v(a,0) + 5*v(a,0)*v(b,0) \
                     + 6*v(b,0)*v(b,0) + 7*v(a,0)*v(a,0)*v(a,0) + 8*v(a,0)*v(a,0)*v(b,0)",
                ),
            ),
            ("G1 o 0 poly( 1 ) (a,b) 0 1m", Current, expr("1m*v(a,b)")),
            ("F1 o 0 POLY(1) va 0 2", Current, expr("2*i(va)")),
            (
                "H1 o 0 POLY(2) va vb 0 0 0 0 9",
                Voltage,
                expr("9*i(va)*i(vb)"),
            ),
            ("H1 o 0 POLY(1) va 0 0", Voltage, expr("0")),
        ] {
            assert_eq!(
                behavior(line),
                Ok(Behavior { output, expr: want }),
                "{line}"
            );
        }
    }

    #[test]
    fn three_controls_follow_ngspice_order() {
        // ngspice-47 with controls 2, 3 and 5 and one coefficient set at a
        // time, from the first quadratic one on.
        let x = ["v(a)", "v(b)", "v(c)"].map(expr);
        for (k, want) in [4.0, 6.0, 10.0, 9.0, 15.0, 25.0, 8.0, 12.0, 20.0, 18.0]
            .into_iter()
            .enumerate()
        {
            let mut p = vec![0.0; 5 + k];
            p[4 + k] = 1.0;
            let e = polynomial(&x, &p);
            let v = crate::expr::Program::compile(&e, &mut |q| match q {
                crate::expr::Quantity::Voltage("a") => Ok(crate::expr::Binding::Const(2.0)),
                crate::expr::Quantity::Voltage("b") => Ok(crate::expr::Binding::Const(3.0)),
                _ => Ok(crate::expr::Binding::Const(5.0)),
            });
            assert_eq!(v.unwrap().value(&[]), want, "coefficient {}", 4 + k);
        }
    }

    #[test]
    fn malformed_lines_are_refused() {
        for (line, why) in [
            ("B1 o 0 v(a)", "expected \"=\""),
            ("B1 o 0 R = 5", "expected V ="),
            ("B1 o 0 V = v(a) m=2", "unexpected \"m=2\""),
            ("B1 o 0 V = v(a", "missing its"),
            (
                "B1 o 0 V = v(nowhere)",
                "no element connects to node nowhere",
            ),
            ("E1 o 0 VALUE={v(a)} m=2", "unexpected \"m=2\""),
            ("E1 o 0 TABLE v(a) = (0,0) (1,1)", "in braces"),
            ("E1 o 0 TABLE {v(a)} = (0,0)", "at least two"),
            ("E1 o 0 TABLE {v(a)} = (0,0) (1)", "at least two"),
            ("E1 o 0 TABLE {v(a)} = (0,0) (0,1)", "increasing"),
            ("E1 o 0 TABLE {v(a)} = (0,0) (1,x)", "invalid number"),
            ("E1 o 0 POLY(1) a 0 5", "at least two coefficients"),
            ("E1 o 0 POLY(0) 1 2", "POLY takes"),
            ("E1 o 0 POLY(1.5) a 0 1 2", "POLY takes"),
            ("E1 o 0 POLY(1) a 0 1 2 m=2", "invalid number"),
            ("F1 o 0 VALUE={i(va)}", ""),
        ] {
            let e = behavior(line).expect_err(line);
            assert!(e.contains(why), "{line}: {e}");
        }
    }
}
