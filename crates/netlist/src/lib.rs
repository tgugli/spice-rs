//! Netlist parser: SPICE netlist text to a circuit description, values in SI units.
//!
//! The first line of a netlist is its title. Lines starting with `*` are
//! comments, and a line starting with `+` continues the previous line.
//! Element and node names are case-insensitive and are stored in lowercase.
//! Node `0` (alias `gnd`) is ground, and is stored as [`GROUND`].
//!
//! Supported input, as exercised by `tests/netlists/`:
//! - `R`, `C`, `L` elements; `V` and `I` sources with `DC`, `AC`, `PULSE(...)`
//!   and `SIN(...)` specifications; `D` diodes with `.model <name> D(IS= N= RS=)`
//! - `.op`, `.tran tstep tstop [tstart [tmax]]`, `.ac dec n fstart fstop`, `.end`
//!
//! Every number is converted to SI by [`parse_value`] at parse time, so code
//! downstream never sees a suffix.
//!
//! Anything outside that subset is a [`ParseError`], never skipped: an
//! ignored parameter or card would give a plausible circuit that isn't the
//! one the netlist describes. The first line is always the title, whatever
//! it says, as in SPICE.

use std::collections::{BTreeMap, HashSet};
use std::fmt;

/// The name ground is stored under (`0` and `gnd` in the input).
pub const GROUND: &str = "0";

/// A parsed circuit and its analysis cards.
#[derive(Debug, Clone, PartialEq)]
pub struct Netlist {
    pub title: String,
    /// Elements in netlist order. Names are unique.
    pub elements: Vec<Element>,
    /// Diode models by lowercase name. Every diode's model is present here.
    pub models: BTreeMap<String, DiodeModel>,
    /// Analysis cards in netlist order.
    pub analyses: Vec<Analysis>,
}

/// One circuit element.
#[derive(Debug, Clone, PartialEq)]
pub struct Element {
    /// Lowercase name, including its type letter (`r1`, `v1`).
    pub name: String,
    /// The 1-based line the element starts on.
    pub line: usize,
    pub kind: ElementKind,
}

/// Node names are lowercase; ground is [`GROUND`].
#[derive(Debug, Clone, PartialEq)]
pub enum ElementKind {
    Resistor {
        a: String,
        b: String,
        /// Non-zero and finite.
        ohms: f64,
    },
    Capacitor {
        a: String,
        b: String,
        farads: f64,
    },
    Inductor {
        a: String,
        b: String,
        henries: f64,
    },
    /// Holds `v(pos) - v(neg)` at the source's value.
    VoltageSource {
        pos: String,
        neg: String,
        spec: SourceSpec,
    },
    /// Drives its value from `pos`, through the source, to `neg` (the SPICE
    /// convention: `I1 0 a 1m` pushes 1 mA into node `a`).
    CurrentSource {
        pos: String,
        neg: String,
        spec: SourceSpec,
    },
    Diode {
        anode: String,
        cathode: String,
        /// Lowercase model name, a key of [`Netlist::models`].
        model: String,
    },
}

/// The value specification of an independent source. Each part is `None`
/// when the netlist doesn't give it; what a missing part means is up to the
/// analysis.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SourceSpec {
    pub dc: Option<f64>,
    pub ac: Option<AcSpec>,
    pub tran: Option<TranFunction>,
}

/// `AC mag [phase]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcSpec {
    pub magnitude: f64,
    /// In degrees, as written in the netlist (0 when omitted).
    pub phase_degrees: f64,
}

/// A time-dependent source function. Optional parameters are `None` when
/// omitted; their SPICE defaults depend on the `.tran` card.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TranFunction {
    /// `PULSE(v1 v2 [td [tr [tf [pw [per]]]]])`.
    Pulse {
        v1: f64,
        v2: f64,
        td: Option<f64>,
        tr: Option<f64>,
        tf: Option<f64>,
        pw: Option<f64>,
        per: Option<f64>,
    },
    /// `SIN(vo va [freq [td [theta [phase]]]])`, with `phase` in degrees.
    Sin {
        vo: f64,
        va: f64,
        freq: Option<f64>,
        td: Option<f64>,
        theta: Option<f64>,
        phase_degrees: Option<f64>,
    },
}

/// `.model <name> D(IS= N= RS=)`, with SPICE defaults for omitted values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiodeModel {
    /// Saturation current, A. Default 1e-14. Positive.
    pub is: f64,
    /// Emission coefficient. Default 1. Positive.
    pub n: f64,
    /// Series resistance, ohms. Default 0. Non-negative.
    pub rs: f64,
}

impl Default for DiodeModel {
    fn default() -> Self {
        DiodeModel {
            is: 1e-14,
            n: 1.0,
            rs: 0.0,
        }
    }
}

/// An analysis card.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Analysis {
    /// `.op`
    Op,
    /// `.tran tstep tstop [tstart [tmax]]`; `0 <= tstart < tstop`.
    Tran {
        tstep: f64,
        tstop: f64,
        tstart: f64,
        tmax: Option<f64>,
    },
    /// `.ac dec points fstart fstop`; `0 < fstart <= fstop`.
    AcDec {
        points_per_decade: u32,
        fstart: f64,
        fstop: f64,
    },
}

/// A parse failure, with the 1-based line it occurred on (0 when the error
/// isn't tied to a line).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub line: usize,
    pub message: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

impl std::error::Error for ParseError {}

fn err<T>(line: usize, message: impl Into<String>) -> Result<T, ParseError> {
    Err(ParseError {
        line,
        message: message.into(),
    })
}

// ------------------------------------------------------------------ values

/// Parse one SPICE number, applying its scale suffix, and return it in SI
/// units.
///
/// Suffixes are case-insensitive: `T`=1e12, `G`=1e9, `MEG`=1e6, `K`=1e3,
/// `M`=1e-3 (milli, as in SPICE), `MIL`=25.4e-6, `U`=1e-6, `N`=1e-9,
/// `P`=1e-12, `F`=1e-15. Letters after the number or suffix are ignored, so
/// `10uF`, `1kohm` and `3.3V` parse as 10e-6, 1e3 and 3.3.
///
/// Anything else after the number (a digit, `.`, `%`, a dangling exponent
/// such as `1e`), and results that overflow or underflow, are errors.
pub fn parse_value(s: &str) -> Result<f64, ParseError> {
    parse_value_at(s, 0)
}

fn parse_value_at(s: &str, line: usize) -> Result<f64, ParseError> {
    let bad = |why: &str| err(line, format!("invalid number {s:?}: {why}"));
    let b = s.as_bytes();
    let mut i = 0;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    let int_start = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    let mut digits = i - int_start;
    if i < b.len() && b[i] == b'.' {
        i += 1;
        let frac_start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        digits += i - frac_start;
    }
    if digits == 0 {
        return bad("no digits");
    }
    let mantissa = &s[..i];
    let mut exponent: i64 = 0;
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        let mut j = i + 1;
        if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
            j += 1;
        }
        let exp_digits_start = j;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        if j == exp_digits_start {
            return bad("exponent has no digits");
        }
        exponent = match s[i + 1..j].parse::<i64>() {
            Ok(e) if e.abs() <= 10_000 => e,
            _ => return bad("exponent out of range"),
        };
        i = j;
    }
    let rest = s[i..].to_ascii_lowercase();
    // Scale as (power of ten, extra factor, suffix length).
    let (scale_exp, factor, len): (i64, f64, usize) = if rest.starts_with("meg") {
        (6, 1.0, 3)
    } else if rest.starts_with("mil") {
        (-7, 254.0, 3)
    } else {
        match rest.as_bytes().first() {
            Some(b't') => (12, 1.0, 1),
            Some(b'g') => (9, 1.0, 1),
            Some(b'k') => (3, 1.0, 1),
            Some(b'm') => (-3, 1.0, 1),
            Some(b'u') => (-6, 1.0, 1),
            Some(b'n') => (-9, 1.0, 1),
            Some(b'p') => (-12, 1.0, 1),
            Some(b'f') => (-15, 1.0, 1),
            _ => (0, 1.0, 0),
        }
    };
    if !rest[len..].bytes().all(|c| c.is_ascii_alphabetic()) {
        return bad("unexpected characters after the number");
    }
    // Let the standard library round the decimal once, with the suffix
    // folded into the exponent, so "4.7k" is the f64 nearest 4700.
    let text = format!("{mantissa}e{}", exponent + scale_exp);
    let v = text.parse::<f64>().map_err(|_| ParseError {
        line,
        message: format!("invalid number {s:?}"),
    })? * factor;
    if !v.is_finite() {
        return bad("out of range");
    }
    let mantissa_is_zero = mantissa.bytes().all(|c| !matches!(c, b'1'..=b'9'));
    if !mantissa_is_zero && (v == 0.0 || !v.is_normal()) {
        return bad("too small to represent");
    }
    Ok(v)
}

// ------------------------------------------------------------------ tokens

/// A token of an element or card: a word, or the punctuation of
/// `PULSE(...)` and `D(IS=...)`. Commas are separators, like whitespace.
#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Word(String),
    Open,
    Close,
    Eq,
}

fn tokenize(text: &str) -> Vec<Tok> {
    let mut out = Vec::new();
    let mut word = String::new();
    let flush = |word: &mut String, out: &mut Vec<Tok>| {
        if !word.is_empty() {
            out.push(Tok::Word(std::mem::take(word)));
        }
    };
    for c in text.chars() {
        match c {
            '(' | ')' | '=' => {
                flush(&mut word, &mut out);
                out.push(match c {
                    '(' => Tok::Open,
                    ')' => Tok::Close,
                    _ => Tok::Eq,
                });
            }
            c if c.is_whitespace() || c == ',' => flush(&mut word, &mut out),
            c => word.push(c.to_ascii_lowercase()),
        }
    }
    flush(&mut word, &mut out);
    out
}

fn describe(t: Option<&Tok>) -> String {
    match t {
        None => "end of line".into(),
        Some(Tok::Word(w)) => format!("{w:?}"),
        Some(Tok::Open) => "\"(\"".into(),
        Some(Tok::Close) => "\")\"".into(),
        Some(Tok::Eq) => "\"=\"".into(),
    }
}

/// A cursor over one statement's tokens.
struct Cursor<'a> {
    toks: &'a [Tok],
    pos: usize,
    line: usize,
}

impl<'a> Cursor<'a> {
    fn peek(&self) -> Option<&'a Tok> {
        self.toks.get(self.pos)
    }
    fn peek_word(&self) -> Option<&'a str> {
        match self.peek() {
            Some(Tok::Word(w)) => Some(w),
            _ => None,
        }
    }
    fn at_end(&self) -> bool {
        self.pos >= self.toks.len()
    }
    fn word(&mut self, what: &str) -> Result<&'a str, ParseError> {
        match self.peek() {
            Some(Tok::Word(w)) => {
                self.pos += 1;
                Ok(w)
            }
            t => err(self.line, format!("expected {what}, found {}", describe(t))),
        }
    }
    fn value(&mut self, what: &str) -> Result<f64, ParseError> {
        let w = self.word(what)?;
        parse_value_at(w, self.line).map_err(|e| ParseError {
            line: self.line,
            message: format!("{what}: {}", e.message),
        })
    }
    fn expect(&mut self, t: Tok) -> Result<(), ParseError> {
        if self.peek() == Some(&t) {
            self.pos += 1;
            Ok(())
        } else {
            err(
                self.line,
                format!(
                    "expected {}, found {}",
                    describe(Some(&t)),
                    describe(self.peek())
                ),
            )
        }
    }
    fn finish(&self, what: &str) -> Result<(), ParseError> {
        if self.at_end() {
            Ok(())
        } else {
            err(
                self.line,
                format!(
                    "unexpected {} after {what} (not supported)",
                    describe(self.peek())
                ),
            )
        }
    }
    fn node(&mut self, what: &str) -> Result<String, ParseError> {
        let n = self.word(what)?;
        Ok(if n == "gnd" { GROUND.into() } else { n.into() })
    }
}

fn is_number(w: &str) -> bool {
    parse_value(w).is_ok()
}

// ---------------------------------------------------------------- statements

/// A logical line: its first physical line number and its text, with
/// continuation lines joined.
struct Statement {
    line: usize,
    text: String,
}

enum Parsed {
    Element(Element),
    Model(String, DiodeModel),
    Analysis(Analysis),
    End,
}

fn parse_statement(st: &Statement) -> Result<Parsed, ParseError> {
    let toks = tokenize(&st.text);
    let mut c = Cursor {
        toks: &toks,
        pos: 0,
        line: st.line,
    };
    let first = c.word("an element or card")?;
    if let Some(card) = first.strip_prefix('.') {
        return parse_card(card, &mut c);
    }
    let name = first.to_owned();
    let kind = match name.as_bytes()[0] {
        b'r' => {
            let (a, b) = (c.node("node")?, c.node("node")?);
            let ohms = c.value("resistance")?;
            c.finish("the resistance")?;
            if ohms == 0.0 {
                return err(st.line, format!("{name} has zero resistance"));
            }
            ElementKind::Resistor { a, b, ohms }
        }
        b'c' => {
            let (a, b) = (c.node("node")?, c.node("node")?);
            let farads = c.value("capacitance")?;
            c.finish("the capacitance")?;
            ElementKind::Capacitor { a, b, farads }
        }
        b'l' => {
            let (a, b) = (c.node("node")?, c.node("node")?);
            let henries = c.value("inductance")?;
            c.finish("the inductance")?;
            ElementKind::Inductor { a, b, henries }
        }
        b'v' => {
            let (pos, neg) = (c.node("node")?, c.node("node")?);
            let spec = parse_source_spec(&mut c)?;
            ElementKind::VoltageSource { pos, neg, spec }
        }
        b'i' => {
            let (pos, neg) = (c.node("node")?, c.node("node")?);
            let spec = parse_source_spec(&mut c)?;
            ElementKind::CurrentSource { pos, neg, spec }
        }
        b'd' => {
            let (anode, cathode) = (c.node("anode")?, c.node("cathode")?);
            let model = c.word("model name")?.to_owned();
            c.finish("the model name")?;
            ElementKind::Diode {
                anode,
                cathode,
                model,
            }
        }
        _ => {
            return err(
                st.line,
                format!(
                    "unsupported element type {:?}",
                    name.chars().next().unwrap_or_default()
                ),
            )
        }
    };
    Ok(Parsed::Element(Element {
        name,
        line: st.line,
        kind,
    }))
}

fn parse_source_spec(c: &mut Cursor) -> Result<SourceSpec, ParseError> {
    let mut spec = SourceSpec::default();
    let line = c.line;
    let mut first = true;
    while let Some(tok) = c.peek() {
        let Tok::Word(w) = tok else {
            return err(line, format!("unexpected {}", describe(Some(tok))));
        };
        match w.as_str() {
            "dc" => {
                c.pos += 1;
                if spec.dc.is_some() {
                    return err(line, "DC value given twice");
                }
                spec.dc = Some(c.value("DC value")?);
            }
            "ac" => {
                c.pos += 1;
                if spec.ac.is_some() {
                    return err(line, "AC value given twice");
                }
                let magnitude = c.value("AC magnitude")?;
                let phase_degrees = match c.peek_word() {
                    Some(p) if is_number(p) => c.value("AC phase")?,
                    _ => 0.0,
                };
                spec.ac = Some(AcSpec {
                    magnitude,
                    phase_degrees,
                });
            }
            "pulse" | "sin" => {
                c.pos += 1;
                if spec.tran.is_some() {
                    return err(line, "more than one time-dependent function");
                }
                let is_pulse = w == "pulse";
                let fname = if is_pulse { "PULSE" } else { "SIN" };
                c.expect(Tok::Open)?;
                let mut p = Vec::new();
                while c.peek() != Some(&Tok::Close) {
                    if c.at_end() {
                        return err(line, format!("{fname}( is missing its \")\""));
                    }
                    p.push(c.value(&format!("{fname} parameter"))?);
                }
                c.expect(Tok::Close)?;
                let max = if is_pulse { 7 } else { 6 };
                if p.len() < 2 || p.len() > max {
                    return err(
                        line,
                        format!("{fname} takes 2 to {max} parameters, found {}", p.len()),
                    );
                }
                let opt = |k: usize| p.get(k).copied();
                spec.tran = Some(if is_pulse {
                    TranFunction::Pulse {
                        v1: p[0],
                        v2: p[1],
                        td: opt(2),
                        tr: opt(3),
                        tf: opt(4),
                        pw: opt(5),
                        per: opt(6),
                    }
                } else {
                    TranFunction::Sin {
                        vo: p[0],
                        va: p[1],
                        freq: opt(2),
                        td: opt(3),
                        theta: opt(4),
                        phase_degrees: opt(5),
                    }
                });
            }
            // A bare number first is the DC value: `V1 a 0 5`.
            _ if first && is_number(w) => {
                spec.dc = Some(c.value("DC value")?);
            }
            _ => return err(line, format!("unsupported source specification {w:?}")),
        }
        first = false;
    }
    Ok(spec)
}

fn parse_card(card: &str, c: &mut Cursor) -> Result<Parsed, ParseError> {
    let line = c.line;
    match card {
        "end" => {
            c.finish(".end")?;
            Ok(Parsed::End)
        }
        "op" => {
            c.finish(".op")?;
            Ok(Parsed::Analysis(Analysis::Op))
        }
        "tran" => {
            let tstep = c.value("tstep")?;
            let tstop = c.value("tstop")?;
            let tstart = if c.at_end() { 0.0 } else { c.value("tstart")? };
            let tmax = if c.at_end() {
                None
            } else {
                Some(c.value("tmax")?)
            };
            c.finish(".tran")?;
            if !(tstep > 0.0 && tstop > 0.0) {
                return err(line, ".tran needs tstep > 0 and tstop > 0");
            }
            if !(0.0..tstop).contains(&tstart) {
                return err(line, ".tran needs 0 <= tstart < tstop");
            }
            if tmax.is_some_and(|t| t <= 0.0) {
                return err(line, ".tran needs tmax > 0");
            }
            Ok(Parsed::Analysis(Analysis::Tran {
                tstep,
                tstop,
                tstart,
                tmax,
            }))
        }
        "ac" => {
            let kind = c.word("sweep type")?;
            if kind != "dec" {
                return err(
                    line,
                    format!(".ac sweep type {kind:?} is not supported (use dec)"),
                );
            }
            let n = c.value("points per decade")?;
            let fstart = c.value("fstart")?;
            let fstop = c.value("fstop")?;
            c.finish(".ac")?;
            if !(n >= 1.0 && n.fract() == 0.0 && n <= f64::from(u32::MAX)) {
                return err(
                    line,
                    format!(".ac points per decade must be a positive integer, got {n}"),
                );
            }
            if !(fstart > 0.0 && fstop >= fstart) {
                return err(line, ".ac needs 0 < fstart <= fstop");
            }
            Ok(Parsed::Analysis(Analysis::AcDec {
                points_per_decade: n as u32,
                fstart,
                fstop,
            }))
        }
        "model" => {
            let name = c.word("model name")?.to_owned();
            let kind = c.word("model type")?;
            if kind != "d" {
                return err(
                    line,
                    format!("model type {kind:?} is not supported (only D)"),
                );
            }
            let parens = c.peek() == Some(&Tok::Open);
            if parens {
                c.pos += 1;
            }
            let mut m = DiodeModel::default();
            let mut seen = HashSet::new();
            loop {
                match c.peek() {
                    Some(Tok::Close) if parens => {
                        c.pos += 1;
                        break;
                    }
                    None if !parens => break,
                    None => return err(line, ".model is missing its \")\""),
                    _ => {}
                }
                let p = c.word("model parameter")?;
                c.expect(Tok::Eq)?;
                let v = c.value(p)?;
                if !seen.insert(p) {
                    return err(line, format!("model parameter {p} given twice"));
                }
                match p {
                    "is" if v > 0.0 => m.is = v,
                    "n" if v > 0.0 => m.n = v,
                    "rs" if v >= 0.0 => m.rs = v,
                    "is" | "n" => return err(line, format!("{p} must be positive")),
                    "rs" => return err(line, "rs must not be negative"),
                    _ => {
                        return err(
                            line,
                            format!("diode model parameter {p:?} is not supported (IS, N, RS)"),
                        )
                    }
                }
            }
            c.finish(".model")?;
            Ok(Parsed::Model(name, m))
        }
        _ => err(line, format!("card .{card} is not supported")),
    }
}

/// Split source text into the title and logical statements, dropping
/// comments and blank lines and joining `+` continuations. Lines end at
/// `\r\n`, `\n` or a lone `\r` (classic Mac), so no line ending can hide
/// the circuit inside the title.
fn statements(src: &str) -> Result<(String, Vec<Statement>), ParseError> {
    let normalized = src.replace("\r\n", "\n").replace('\r', "\n");
    let mut lines = normalized.lines().enumerate().map(|(i, l)| (i + 1, l));
    let title = match lines.next() {
        Some((_, t)) => t.trim().to_owned(),
        None => return err(0, "empty netlist"),
    };
    let mut out: Vec<Statement> = Vec::new();
    for (n, raw) in lines {
        let l = raw.trim();
        if l.is_empty() || l.starts_with('*') {
            continue;
        }
        if let Some(rest) = l.strip_prefix('+') {
            match out.last_mut() {
                Some(prev) => {
                    prev.text.push(' ');
                    prev.text.push_str(rest);
                }
                None => return err(n, "continuation line with nothing to continue"),
            }
            continue;
        }
        out.push(Statement {
            line: n,
            text: l.to_owned(),
        });
    }
    Ok((title, out))
}

/// Parse netlist text into a [`Netlist`].
pub fn parse(src: &str) -> Result<Netlist, ParseError> {
    let (title, stmts) = statements(src)?;

    let mut elements: Vec<Element> = Vec::new();
    let mut models = BTreeMap::new();
    let mut analyses = Vec::new();
    let mut names = HashSet::new();
    for st in &stmts {
        match parse_statement(st)? {
            Parsed::Element(e) => {
                if !names.insert(e.name.clone()) {
                    return err(st.line, format!("element {} is defined twice", e.name));
                }
                elements.push(e);
            }
            Parsed::Model(name, m) => {
                if models.insert(name.clone(), m).is_some() {
                    return err(st.line, format!("model {name} is defined twice"));
                }
            }
            Parsed::Analysis(a) => analyses.push(a),
            Parsed::End => break,
        }
    }
    for e in &elements {
        if let ElementKind::Diode { model, .. } = &e.kind {
            if !models.contains_key(model) {
                return err(e.line, format!("{}: no .model named {model}", e.name));
            }
        }
    }
    Ok(Netlist {
        title,
        elements,
        models,
        analyses,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one(src_body: &str) -> Result<Netlist, ParseError> {
        parse(&format!("title\n{src_body}\n.end\n"))
    }

    #[test]
    fn values_round_once() {
        assert_eq!(parse_value("4.7k").unwrap(), 4700.0);
        assert_eq!(parse_value("2.2Meg").unwrap(), 2.2e6);
        assert_eq!(parse_value("0.47k").unwrap(), 470.0);
        assert_eq!(parse_value("159.155n").unwrap(), 159.155e-9);
        // MIL is not a power of ten, so it costs one more rounding.
        assert!((parse_value("1mil").unwrap() / 25.4e-6 - 1.0).abs() <= 2.0 * f64::EPSILON);
        assert_eq!(parse_value("-0").unwrap(), 0.0);
        assert_eq!(parse_value("0e0").unwrap(), 0.0);
        assert_eq!(parse_value("+5").unwrap(), 5.0);
    }

    #[test]
    fn values_reject_junk_and_range() {
        for s in [
            "1e", "1e+", "1k5", "5%", "1.", "", ".", "1..2", "1e99999", "1e400", "1e-400", "1 k",
        ] {
            // "1." is valid (digits before the point).
            if s == "1." {
                assert_eq!(parse_value(s).unwrap(), 1.0);
                continue;
            }
            assert!(
                parse_value(s).is_err(),
                "{s:?} accepted: {:?}",
                parse_value(s)
            );
        }
    }

    #[test]
    fn parses_every_element_kind() {
        let n = parse(
            "t\nR1 A gnd 1k\nC1 a 0 1u\nL1 a b 1m\nV1 in 0 DC 2 AC 1 45\n\
             I1 0 a AC 1m\nVp p 0 PULSE(0 5 10u 1u 1u 100u 250u)\n\
             Vs s 0 SIN(0 1 1k)\nD1 a 0 dmod\n.model DMOD D(IS=2.52n RS=0.568 N=1.752)\n\
             .op\n.tran 2u 5m\n.ac dec 20 10 1meg\n.end\n",
        )
        .unwrap();
        assert_eq!(n.elements.len(), 8);
        assert_eq!(
            n.elements[0].kind,
            ElementKind::Resistor {
                a: "a".into(),
                b: "0".into(),
                ohms: 1e3
            }
        );
        let ElementKind::VoltageSource { spec, .. } = &n.elements[3].kind else {
            panic!()
        };
        assert_eq!(spec.dc, Some(2.0));
        assert_eq!(
            spec.ac,
            Some(AcSpec {
                magnitude: 1.0,
                phase_degrees: 45.0
            })
        );
        let ElementKind::CurrentSource { spec, .. } = &n.elements[4].kind else {
            panic!()
        };
        assert_eq!(spec.dc, None);
        assert_eq!(spec.ac.unwrap().magnitude, 1e-3);
        let ElementKind::VoltageSource { spec, .. } = &n.elements[5].kind else {
            panic!()
        };
        assert_eq!(
            spec.tran,
            Some(TranFunction::Pulse {
                v1: 0.0,
                v2: 5.0,
                td: Some(10e-6),
                tr: Some(1e-6),
                tf: Some(1e-6),
                pw: Some(100e-6),
                per: Some(250e-6)
            })
        );
        assert_eq!(
            n.models["dmod"],
            DiodeModel {
                is: 2.52e-9,
                n: 1.752,
                rs: 0.568
            }
        );
        assert_eq!(
            n.analyses,
            vec![
                Analysis::Op,
                Analysis::Tran {
                    tstep: 2e-6,
                    tstop: 5e-3,
                    tstart: 0.0,
                    tmax: None
                },
                Analysis::AcDec {
                    points_per_decade: 20,
                    fstart: 10.0,
                    fstop: 1e6
                }
            ]
        );
    }

    #[test]
    fn bare_value_is_dc_and_continuations_join() {
        let n = one("V1 a 0\n+ 5\nR1 a 0 1k").unwrap();
        let ElementKind::VoltageSource { spec, .. } = &n.elements[0].kind else {
            panic!()
        };
        assert_eq!(spec.dc, Some(5.0));
        assert_eq!(n.elements[0].line, 2);
    }

    #[test]
    fn rejects_unsupported_or_ambiguous_input() {
        let cases = [
            "R1 a 0",                   // missing value
            "R1 a 0 1k tc=1",           // ignored parameter
            "R1 a 0 0",                 // zero resistance
            "R1 a 0 1k\nR1 b 0 1k",     // duplicate name
            "Q1 a b c qmod",            // unsupported element
            "V1 a 0 DC 1 DC 2",         // twice
            "V1 a 0 1 2",               // stray number
            "V1 a 0 PULSE(0)",          // too few params
            "V1 a 0 PULSE(0 1",         // unclosed
            "V1 a 0 EXP(0 1 1n)",       // unsupported function
            "D1 a 0 nomodel",           // missing model
            "D1 a 0 dm 2\n.model dm D", // area not supported
            ".model dm D(CJO=1p)",      // unsupported parameter
            ".model dm D(IS=0)",        // invalid parameter
            ".model q1 NPN",            // unsupported model type
            ".options reltol=1e-6",
            ".tran 0 1m",
            ".tran 1u 1m 2m",
            ".ac lin 10 1 1k",
            ".ac dec 2.5 1 1k",
            ".op extra",
            "+ 5",
        ];
        for body in cases {
            assert!(one(body).is_err(), "accepted:\n{body}");
        }
    }

    #[test]
    fn errors_carry_line_numbers() {
        let e = parse("t\n* c\nR1 a 0 1k\nR2 a 0 1q%\n").unwrap_err();
        assert_eq!(e.line, 4, "{e}");
    }

    #[test]
    fn the_first_line_is_always_the_title() {
        // Titles that read like elements or cards are still just titles.
        for t in [
            "Voltage divider circuit",
            "Diode forward bias test",
            "R1 a 0 1k",
            ".op",
            "µA current source test",
            "",
        ] {
            let n = parse(&format!("{t}\nR1 a 0 1k\n.op\n.end\n")).unwrap();
            assert_eq!(n.title, t);
            assert_eq!(n.elements.len(), 1, "{t:?}");
        }
    }

    #[test]
    fn non_ascii_names_are_errors_not_panics() {
        for body in ["Ω1 a 0 1k", "µ1 a 0 1k", "R1 a 0 1µ", "R1 a 0 1kΩ"] {
            assert!(one(body).is_err(), "accepted: {body}");
        }
        // Non-ASCII node names are just names.
        assert!(one("R1 µ 0 1k").is_ok());
    }

    #[test]
    fn lines_after_end_are_ignored_and_end_is_optional() {
        let n = parse("t\nR1 a 0 1k\n.end\nthis is not parsed\n").unwrap();
        assert_eq!(n.elements.len(), 1);
        let n = parse("t\nR1 a 0 1k\n.op\n").unwrap();
        assert_eq!(n.analyses, vec![Analysis::Op]);
    }

    #[test]
    fn every_line_ending_splits_lines() {
        for eol in ["\n", "\r\n", "\r"] {
            let src = ["title", "R1 a 0 1k", "V1 a 0 DC 1", ".op", ".end", ""].join(eol);
            let n = parse(&src).unwrap();
            assert_eq!(n.title, "title", "{eol:?}");
            assert_eq!(n.elements.len(), 2, "{eol:?}");
            assert_eq!(n.analyses, vec![Analysis::Op], "{eol:?}");
        }
        // Line numbers count lone CRs too.
        let e = parse("t\rR1 a 0 1k\rR2 a 0 1q%\r").unwrap_err();
        assert_eq!(e.line, 3, "{e}");
        // Mixed endings.
        let n = parse("t\r\nR1 a 0 1k\rR2 a 0 2k\n.op\r").unwrap();
        assert_eq!(n.elements.len(), 2);
    }

    #[test]
    fn empty_input_is_an_error() {
        assert!(parse("").is_err());
    }
}
