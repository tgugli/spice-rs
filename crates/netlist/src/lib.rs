//! Netlist parser: SPICE netlist text to a circuit description, values in SI units.
//!
//! The first line of a netlist is its title. Lines starting with `*` are
//! comments, and a line starting with `+` continues the previous line.
//! Element and node names are case-insensitive and are stored in lowercase.
//! Node `0` (alias `gnd`) is ground, and is stored as [`GROUND`].
//!
//! The parser knows the syntax of a netlist, not what its devices mean:
//! - each element line becomes a generic [`Card`] (nodes, referenced element
//!   names, model name, values, `key=value` parameters, flags, and a source
//!   specification for `V` and `I`), laid out by its letter's entry in
//!   [`layout`]; one whose output is an expression is read by
//!   [`behavioral`] instead;
//! - each `.model name TYPE(k=v ...)` becomes a generic [`Model`] (type,
//!   parameters, line), for the types [`MODEL_TYPES`] lists;
//! - the analysis cards are `.op`, `.dc srcname start stop incr` (one swept
//!   independent `V` or `I` source; see [`DcSweep`]), `.tran tstep tstop
//!   [tstart [tmax]]` and `.ac dec n fstart fstop`, and `.end` ends the
//!   netlist.
//!
//! Which letters, parameters and values each device accepts, and what they
//! mean, is up to the device's own module in `spice-devices`: it rejects
//! anything it doesn't support with a line-numbered error. Every number is
//! converted to SI by [`parse_value`] at parse time, so code downstream
//! never sees a suffix.
//!
//! Anything outside the syntax is a [`ParseError`], never skipped: an
//! ignored parameter or card would give a plausible circuit that isn't the
//! one the netlist describes. The first line is always the title, whatever
//! it says, as in SPICE.

pub mod behavioral;
pub mod expr;
pub mod layout;

use std::collections::{BTreeMap, HashSet};
use std::fmt;

/// The name ground is stored under (`0` and `gnd` in the input).
pub const GROUND: &str = "0";

/// The `.model` types the parser accepts, in lowercase. Whether a type is
/// implemented is up to the devices.
pub const MODEL_TYPES: &[&str] = &["d", "npn", "pnp", "njf", "pjf", "nmos", "pmos", "sw", "csw"];

/// A parsed circuit and its analysis cards.
#[derive(Debug, Clone, PartialEq)]
pub struct Netlist {
    pub title: String,
    /// Elements in netlist order. Names are unique.
    pub elements: Vec<Element>,
    /// Models by lowercase name. Every element's model is present here.
    pub models: BTreeMap<String, Model>,
    /// Analysis cards in netlist order.
    pub analyses: Vec<Analysis>,
}

impl Netlist {
    /// The element named `name` (lowercase), if any.
    pub fn element(&self, name: &str) -> Option<&Element> {
        self.elements.iter().find(|e| e.name == name)
    }
}

/// One circuit element.
#[derive(Debug, Clone, PartialEq)]
pub struct Element {
    /// Lowercase name, including its type letter (`r1`, `v1`).
    pub name: String,
    /// The 1-based line the element starts on.
    pub line: usize,
    pub card: Card,
}

impl Element {
    /// The element's type letter, lowercase (`'r'` for `r1`).
    pub fn letter(&self) -> char {
        self.name
            .chars()
            .next()
            .expect("element names are not empty")
    }
}

/// An element line, split as its letter's [`layout::Layout`] says, with
/// every number in SI units. Node names are lowercase; ground is
/// [`GROUND`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Card {
    /// Terminal nodes, in netlist order.
    pub nodes: Vec<String>,
    /// Names of other elements this one refers to (lowercase), such as the
    /// controlling source of a current-controlled source.
    pub refs: Vec<String>,
    /// Lowercase model name, a key of [`Netlist::models`].
    pub model: Option<String>,
    /// Positional values, in netlist order: the required ones, then any of
    /// the optional ones given.
    pub values: Vec<f64>,
    /// `key=value` parameters after the values, keys lowercase, in netlist
    /// order. Keys are unique.
    pub params: Vec<(String, f64)>,
    /// Bare words after the values, lowercase, such as `off`.
    pub flags: Vec<String>,
    /// The value specification of an independent source (`V`, `I`).
    pub source: Option<SourceSpec>,
    /// The output expression of a behavioral source (`B`, or a controlled
    /// source with `VALUE`, `TABLE` or `POLY`), which then has two nodes and
    /// nothing else. Every node it names is one an element connects to.
    pub behavior: Option<behavioral::Behavior>,
}

/// `.model name TYPE(k=v ...)`, as written: what the parameters mean is up
/// to the device that uses the model type.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    /// Lowercase type, one of [`MODEL_TYPES`].
    pub kind: String,
    /// Parameters in netlist order, keys lowercase. Keys are unique.
    pub params: Vec<(String, f64)>,
    /// The 1-based line of the `.model` card.
    pub line: usize,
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

/// An analysis card.
#[derive(Debug, Clone, PartialEq)]
pub enum Analysis {
    /// `.op`
    Op,
    /// `.dc srcname start stop incr`
    Dc(DcSweep),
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

/// `.dc srcname start stop incr`: a DC transfer curve, sweeping the DC
/// value of one independent voltage or current source.
///
/// After [`parse`], `source` names a `V` or `I` element of the netlist and
/// [`DcSweep::points`] succeeds.
#[derive(Debug, Clone, PartialEq)]
pub struct DcSweep {
    /// Lowercase element name of the swept source.
    pub source: String,
    pub start: f64,
    pub stop: f64,
    /// Nonzero, with the sign that goes from `start` towards `stop`.
    pub incr: f64,
    /// The 1-based line of the `.dc` card.
    pub line: usize,
}

/// How far past `stop` ngspice still counts a sweep value as reaching it:
/// an absolute `1e3 * DBL_EPSILON`, in the swept source's units, as in its
/// `dctrcurv.c`.
pub const DC_SWEEP_END_SLACK: f64 = 1e3 * f64::EPSILON;

/// The most points a `.dc` sweep may have.
pub const MAX_DC_SWEEP_POINTS: usize = 1_000_000;

impl DcSweep {
    /// The swept values, exactly as ngspice 42 computes them: `start`, then
    /// `incr` added once per point (so `.dc v1 0 1 0.1` has
    /// `0.30000000000000004` and ends at `0.9999999999999999`), for as long
    /// as the value is within [`DC_SWEEP_END_SLACK`] of `stop` or short of
    /// it.
    ///
    /// Errors (as messages for the `.dc` card's line): a zero `incr`, one
    /// whose sign moves away from `stop`, more than [`MAX_DC_SWEEP_POINTS`]
    /// points, and a sweep whose `incr` is so small that ngspice's absolute
    /// slack would carry it past `stop` by more than rounding (more than a
    /// thousandth of `incr`): `.dc i1 0 1p 10f` would run to 1.22 pA in
    /// ngspice. That sweep is refused rather than either going past the
    /// requested `stop` or disagreeing with ngspice.
    pub fn points(&self) -> Result<Vec<f64>, String> {
        let DcSweep {
            start, stop, incr, ..
        } = *self;
        if !start.is_finite() || !stop.is_finite() || !incr.is_finite() {
            return Err(".dc start, stop and incr must be finite".into());
        }
        if incr == 0.0 {
            return Err(".dc incr must not be zero".into());
        }
        if (stop - start) * incr < 0.0 {
            return Err(format!(
                ".dc incr {incr:e} can't reach stop {stop:e} from start {start:e}: \
                 use a{} incr",
                if incr > 0.0 { " negative" } else { " positive" }
            ));
        }
        let too_many = || {
            format!(
                ".dc sweep from {start:e} to {stop:e} by {incr:e} has more than \
                 {MAX_DC_SWEEP_POINTS} points"
            )
        };
        // Checked first, so a huge sweep is refused without being built.
        // Finite, with incr nonzero, so the quotient is a number.
        if (stop - start) / incr >= MAX_DC_SWEEP_POINTS as f64 {
            return Err(too_many());
        }
        let dir = incr.signum();
        let mut points = Vec::new();
        let mut v = start;
        while dir * (v - stop) <= DC_SWEEP_END_SLACK {
            if points.len() == MAX_DC_SWEEP_POINTS {
                return Err(too_many());
            }
            points.push(v);
            v += incr;
        }
        let last = *points.last().expect("start is always a point");
        if dir * (last - stop) > 1e-3 * incr.abs() {
            return Err(format!(
                ".dc incr {incr:e} is too small: ngspice treats any value within \
                 {DC_SWEEP_END_SLACK:e} of stop as reaching it, so it would continue \
                 this sweep past stop {stop:e} to {last:e}. Use a larger incr"
            ));
        }
        Ok(points)
    }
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
    Element(Box<Element>),
    Model(String, Model),
    Analysis(Analysis),
    End,
}

fn cursor<'a>(toks: &'a [Tok], line: usize) -> Cursor<'a> {
    Cursor { toks, pos: 0, line }
}

fn parse_statement(st: &Statement, models: &BTreeMap<String, Model>) -> Result<Parsed, ParseError> {
    let toks = tokenize(&st.text);
    let mut c = cursor(&toks, st.line);
    let first = c.word("an element or card")?;
    if let Some(card) = first.strip_prefix('.') {
        return parse_card(card, &mut c);
    }
    let name = first.to_owned();
    let letter = name.chars().next().unwrap_or_default();
    let Some(layout) = layout::layout(letter) else {
        return err(st.line, format!("unsupported element type {letter:?}"));
    };
    let card = if behavioral::is_behavioral(letter, &st.text) {
        behavioral::parse(letter, &st.text, &mut c)?
    } else {
        parse_element(&mut c, &layout, models)?
    };
    Ok(Parsed::Element(Box::new(Element {
        name,
        line: st.line,
        card,
    })))
}

/// The rest of an element line, after its name, as `layout` says.
fn parse_element(
    c: &mut Cursor,
    layout: &layout::Layout,
    models: &BTreeMap<String, Model>,
) -> Result<Card, ParseError> {
    let mut card = Card::default();
    for what in layout.nodes {
        card.nodes.push(c.node(what)?);
    }
    if let Some(what) = layout.optional_node {
        // The extra node is there when the next word isn't a model but the
        // one after it is (so a model can't be mistaken for a node).
        let next_is_model = |k: usize| match c.toks.get(c.pos + k) {
            Some(Tok::Word(w)) => models.contains_key(w),
            _ => false,
        };
        if !next_is_model(0) && next_is_model(1) {
            card.nodes.push(c.node(what)?);
        }
    }
    for what in layout.refs {
        card.refs.push(c.word(what)?.to_owned());
    }
    if layout.model {
        card.model = Some(c.word("model name")?.to_owned());
    }
    if layout.source {
        card.source = Some(parse_source_spec(c)?);
        return Ok(card);
    }
    for what in layout.values {
        card.values.push(c.value(what)?);
    }
    for what in layout.optional_values {
        match c.peek_word() {
            Some(w) if is_number(w) && c.toks.get(c.pos + 1) != Some(&Tok::Eq) => {
                card.values.push(c.value(what)?);
            }
            _ => break,
        }
    }
    let after = if !card.values.is_empty() {
        "the values"
    } else if card.model.is_some() {
        "the model name"
    } else {
        "the nodes"
    };
    let mut seen = HashSet::new();
    while let Some(tok) = c.peek() {
        let Tok::Word(w) = tok else {
            return err(
                c.line,
                format!(
                    "unexpected {} after {after} (not supported)",
                    describe(Some(tok))
                ),
            );
        };
        if c.toks.get(c.pos + 1) == Some(&Tok::Eq) {
            c.pos += 2;
            let v = c.value(w)?;
            if !seen.insert(w.as_str()) {
                return err(c.line, format!("parameter {w} given twice"));
            }
            card.params.push((w.clone(), v));
        } else if is_number(w) {
            return err(
                c.line,
                format!(
                    "unexpected {} after {after} (not supported)",
                    describe(Some(tok))
                ),
            );
        } else {
            c.pos += 1;
            card.flags.push(w.clone());
        }
    }
    Ok(card)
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
        "dc" => {
            let source = c.word("swept source name")?.to_owned();
            let start = c.value("start")?;
            let stop = c.value("stop")?;
            let incr = c.value("incr")?;
            if !c.at_end() {
                return err(
                    line,
                    format!(
                        "unexpected {} after .dc srcname start stop incr: a second \
                         (nested) sweep is not supported",
                        describe(c.peek())
                    ),
                );
            }
            let sweep = DcSweep {
                source,
                start,
                stop,
                incr,
                line,
            };
            sweep.points().or_else(|m| err(line, m))?;
            Ok(Parsed::Analysis(Analysis::Dc(sweep)))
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
            let kind = c.word("model type")?.to_owned();
            if !MODEL_TYPES.contains(&kind.as_str()) {
                return err(line, format!("model type {kind:?} is not supported"));
            }
            let parens = c.peek() == Some(&Tok::Open);
            if parens {
                c.pos += 1;
            }
            let mut params: Vec<(String, f64)> = Vec::new();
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
                if params.iter().any(|(q, _)| q == p) {
                    return err(line, format!("model parameter {p} given twice"));
                }
                params.push((p.to_owned(), v));
            }
            c.finish(".model")?;
            Ok(Parsed::Model(name, Model { kind, params, line }))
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

/// Read and parse the netlist file at `path`.
///
/// Files a netlist pulls in (`.include`, `.lib`) are found relative to
/// `path`'s directory, as in ngspice, once those cards are supported; until
/// then this is [`parse`] of the file's text. A file that can't be read is a
/// [`ParseError`] at line 0.
pub fn parse_file(path: &std::path::Path) -> Result<Netlist, ParseError> {
    let src = std::fs::read_to_string(path).map_err(|e| ParseError {
        line: 0,
        message: format!("reading {}: {e}", path.display()),
    })?;
    parse(&src)
}

/// Parse netlist text into a [`Netlist`].
///
/// Models are read first, so an element can be split knowing which words
/// are model names (see [`layout::Layout::optional_node`]); then every
/// statement in order.
pub fn parse(src: &str) -> Result<Netlist, ParseError> {
    let (title, stmts) = statements(src)?;

    let mut models = BTreeMap::new();
    for st in &stmts {
        let toks = tokenize(&st.text);
        match toks.first() {
            Some(Tok::Word(w)) if w == ".end" => break,
            Some(Tok::Word(w)) if w == ".model" => {
                let mut c = cursor(&toks, st.line);
                c.pos = 1;
                if let Parsed::Model(name, m) = parse_card("model", &mut c)? {
                    if models.insert(name.clone(), m).is_some() {
                        return err(st.line, format!("model {name} is defined twice"));
                    }
                }
            }
            _ => {}
        }
    }

    let mut elements: Vec<Element> = Vec::new();
    let mut analyses = Vec::new();
    let mut names = HashSet::new();
    for st in &stmts {
        match parse_statement(st, &models)? {
            Parsed::Element(e) => {
                if !names.insert(e.name.clone()) {
                    return err(st.line, format!("element {} is defined twice", e.name));
                }
                elements.push(*e);
            }
            Parsed::Model(..) => {}
            Parsed::Analysis(a) => analyses.push(a),
            Parsed::End => break,
        }
    }
    for e in &elements {
        if let Some(model) = &e.card.model {
            if !models.contains_key(model) {
                return err(e.line, format!("{}: no .model named {model}", e.name));
            }
        }
    }
    let connected: HashSet<&str> = elements
        .iter()
        .flat_map(|e| e.card.nodes.iter().map(String::as_str))
        .collect();
    for e in &elements {
        let Some(b) = &e.card.behavior else { continue };
        let unknown = b
            .expr
            .nodes()
            .into_iter()
            .find(|n| *n != GROUND && !connected.contains(n));
        if let Some(n) = unknown {
            return err(
                e.line,
                format!("{}: no element connects to node {n}", e.name),
            );
        }
    }
    for a in &analyses {
        if let Analysis::Dc(sweep) = a {
            let name = &sweep.source;
            match elements.iter().find(|e| &e.name == name) {
                None => return err(sweep.line, format!(".dc: no element named {name}")),
                Some(e) if !matches!(e.letter(), 'v' | 'i') => {
                    return err(
                        sweep.line,
                        format!(
                            ".dc: {name} is not an independent voltage or current source; \
                             only V and I sources can be swept"
                        ),
                    )
                }
                Some(_) => {}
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

    fn card(src_body: &str) -> Card {
        let mut n = one(src_body).unwrap();
        n.elements.remove(0).card
    }

    #[test]
    fn parses_every_supported_element_into_a_card() {
        let n = parse(
            "t\nR1 A gnd 1k\nC1 a 0 1u\nL1 a b 1m\nV1 in 0 DC 2 AC 1 45\n\
             I1 0 a AC 1m\nVp p 0 PULSE(0 5 10u 1u 1u 100u 250u)\n\
             Vs s 0 SIN(0 1 1k)\nD1 a 0 dmod\n.model DMOD D(IS=2.52n RS=0.568 N=1.752)\n\
             .op\n.tran 2u 5m\n.ac dec 20 10 1meg\n.end\n",
        )
        .unwrap();
        assert_eq!(n.elements.len(), 8);
        assert_eq!(n.elements[0].letter(), 'r');
        assert_eq!(
            n.elements[0].card,
            Card {
                nodes: vec!["a".into(), "0".into()],
                values: vec![1e3],
                ..Card::default()
            }
        );
        let spec = n.elements[3].card.source.as_ref().unwrap();
        assert_eq!(spec.dc, Some(2.0));
        assert_eq!(
            spec.ac,
            Some(AcSpec {
                magnitude: 1.0,
                phase_degrees: 45.0
            })
        );
        let spec = n.elements[4].card.source.as_ref().unwrap();
        assert_eq!(spec.dc, None);
        assert_eq!(spec.ac.unwrap().magnitude, 1e-3);
        assert_eq!(
            n.elements[5].card.source.as_ref().unwrap().tran,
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
            n.elements[7].card,
            Card {
                nodes: vec!["a".into(), "0".into()],
                model: Some("dmod".into()),
                ..Card::default()
            }
        );
        assert_eq!(
            n.models["dmod"],
            Model {
                kind: "d".into(),
                params: vec![
                    ("is".into(), 2.52e-9),
                    ("rs".into(), 0.568),
                    ("n".into(), 1.752)
                ],
                line: 10,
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
    fn every_planned_letter_has_a_layout() {
        // Cards for the devices that aren't implemented yet parse, so the
        // devices can refuse them with their own errors.
        let c = card("E1 out 0 in 0 -2");
        assert_eq!((c.nodes.len(), c.values.as_slice()), (4, &[-2.0][..]));
        let c = card("F1 a 0 Vsense 3\nVsense b 0 0");
        assert_eq!(
            (c.nodes.len(), c.refs.as_slice()),
            (2, &["vsense".to_owned()][..])
        );
        let c = card("K1 L1 L2 0.99");
        assert_eq!((c.refs.len(), c.values.as_slice()), (2, &[0.99][..]));
        let c = card("S1 a 0 c 0 smod OFF\n.model smod SW(VT=1)");
        assert_eq!(c.flags, ["off"]);
        let c = card("W1 a 0 vc wmod\n.model wmod CSW");
        assert_eq!((c.refs.len(), c.model.as_deref()), (1, Some("wmod")));
        let c = card("M1 d g s b nm L=2u W=10u\n.model nm NMOS");
        assert_eq!(c.params, [("l".to_owned(), 2e-6), ("w".to_owned(), 10e-6)]);
        let c = card("J1 d g s jm 2\n.model jm NJF");
        assert_eq!(c.values, [2.0]);
        for letter in "rclvibdefghkswjmq".chars() {
            assert!(layout::layout(letter).is_some(), "{letter}");
        }
        assert!(layout::layout('t').is_none());
    }

    #[test]
    fn a_bjt_substrate_node_is_told_from_its_model_name() {
        let c = card("Q1 c b e qm\n.model qm NPN");
        assert_eq!((c.nodes.len(), c.model.as_deref()), (3, Some("qm")));
        let c = card("Q1 c b e s qm 2\n.model qm NPN");
        assert_eq!((c.nodes.len(), c.model.as_deref()), (4, Some("qm")));
        assert_eq!(c.values, [2.0]);
        // A node named like the model is still the model.
        let c = card("Q1 c b e qm qm\n.model qm NPN");
        assert_eq!(
            (c.nodes.len(), c.flags.as_slice()),
            (3, &["qm".to_owned()][..])
        );
    }

    #[test]
    fn parameters_and_flags_are_kept_for_the_device_to_judge() {
        let c = card("R1 a 0 1k tc=1 off");
        assert_eq!(c.params, [("tc".to_owned(), 1.0)]);
        assert_eq!(c.flags, ["off"]);
        let c = card("D1 a 0 dm 2\n.model dm D(CJO=1p)");
        assert_eq!(c.values, [2.0]);
    }

    #[test]
    fn bare_value_is_dc_and_continuations_join() {
        let n = one("V1 a 0\n+ 5\nR1 a 0 1k").unwrap();
        assert_eq!(n.elements[0].card.source.as_ref().unwrap().dc, Some(5.0));
        assert_eq!(n.elements[0].line, 2);
    }

    #[test]
    fn rejects_malformed_input() {
        let cases = [
            "R1 a 0",                     // missing value
            "R1 a 0 1k 2k",               // stray number
            "R1 a 0 1k tc=",              // parameter without a value
            "R1 a 0 1k tc=1 tc=2",        // parameter twice
            "R1 a 0 1k (",                // stray punctuation
            "R1 a 0 1k\nR1 b 0 1k",       // duplicate name
            "Y1 a 0 1",                   // unknown element letter
            "V1 a 0 DC 1 DC 2",           // twice
            "V1 a 0 1 2",                 // stray number
            "V1 a 0 PULSE(0)",            // too few params
            "V1 a 0 PULSE(0 1",           // unclosed
            "V1 a 0 EXP(0 1 1n)",         // unsupported function
            "D1 a 0 nomodel",             // missing model
            "D1 a 0 dm 2 3\n.model dm D", // two areas
            ".model dm D(IS=1 IS=2)",     // parameter twice
            ".model dm D(IS=1",           // unclosed
            ".model q1 XYZ",              // unknown model type
            ".model dm D\n.model dm D",   // model twice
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

    fn sweep(start: f64, stop: f64, incr: f64) -> Result<Vec<f64>, String> {
        DcSweep {
            source: "v1".into(),
            start,
            stop,
            incr,
            line: 1,
        }
        .points()
    }

    #[test]
    fn dc_sweep_card() {
        let n = parse("t\n.dc V1 -1 1 0.5\nV1 a 0 DC 3\nR1 a 0 1k\n.end\n").unwrap();
        assert_eq!(
            n.analyses,
            vec![Analysis::Dc(DcSweep {
                source: "v1".into(),
                start: -1.0,
                stop: 1.0,
                incr: 0.5,
                line: 2,
            })]
        );
        // Suffixes are converted, and a reverse sweep is fine.
        let n = parse("t\nI1 0 a 1m\nR1 a 0 1k\n.dc i1 1m -1m -500u\n").unwrap();
        match &n.analyses[..] {
            [Analysis::Dc(s)] => {
                assert_eq!((s.start, s.stop, s.incr), (1e-3, -1e-3, -500e-6));
                assert_eq!(s.points().unwrap().len(), 5);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn dc_sweep_errors_are_line_numbered() {
        let base = "V1 a 0 1\nR1 a 0 1k\nI1 0 a 1m";
        for card in [
            ".dc v9 0 1 0.1",            // no such element
            ".dc r1 0 1 0.1",            // not a source
            ".dc temp 0 100 10",         // temperature sweeps aren't supported
            ".dc v1 0 1 0",              // zero incr
            ".dc v1 0 1 -0.1",           // can't reach stop
            ".dc v1 1 0 0.1",            // nor in reverse
            ".dc v1 0 1",                // missing incr
            ".dc v1 0 1 0.1 i1 0 1m 1u", // nested sweep
            ".dc v1 0 1 0.1 extra",
            ".dc v1 0 1 0.1.2", // bad value
            ".dc v1 0 1meg 1u", // too many points
            ".dc i1 0 1p 10f",  // ngspice would run past stop
        ] {
            let e = parse(&format!("t\n{base}\n{card}\n.end\n")).unwrap_err();
            assert_eq!(e.line, 5, "{card}: {e}");
        }
    }

    #[test]
    fn dc_sweep_points_are_ngspices() {
        // Each checked against ngspice-42's own sweep values (wrdata, 16
        // digits): the value is accumulated, one incr per point.
        let p = sweep(-1.0, 1.0, 0.1).unwrap();
        assert_eq!(p.len(), 21);
        assert_eq!(p[0], -1.0);
        let mut v = -1.0;
        for x in &p {
            assert_eq!(*x, v, "accumulated, not start + k * incr");
            v += 0.1;
        }
        assert_eq!(format!("{:.15e}", p[20]), "9.999999999999998e-1");
        // A sweep that overshoots stop by rounding keeps its last point:
        // 0.1 + 0.1 + 0.1 = 0.30000000000000004.
        assert_eq!(sweep(0.0, 0.3, 0.1).unwrap().len(), 4);
        assert_eq!(sweep(0.0, 0.3, 0.1).unwrap()[3], 0.1 + 0.1 + 0.1);
        // Reverse sweeps mirror forward ones.
        let r = sweep(1.0, -1.0, -0.1).unwrap();
        assert_eq!(r.len(), 21);
        assert!(r.iter().zip(&p).all(|(a, b)| *a == -b), "{r:?}");
        // A single point, and a stop that isn't on the grid.
        assert_eq!(sweep(2.0, 2.0, 0.5).unwrap(), [2.0]);
        assert_eq!(sweep(2.0, 2.0, -0.5).unwrap(), [2.0]);
        assert_eq!(sweep(0.0, 1.0, 0.4).unwrap(), [0.0, 0.4, 0.8]);
    }

    #[test]
    fn dc_sweep_refuses_what_ngspice_would_run_past_stop() {
        // ngspice runs `.dc i1 0 1p 10f` to 1.22e-12 (123 points), because
        // its end-of-sweep slack is an absolute 2.2e-13.
        let e = sweep(0.0, 1e-12, 1e-14).unwrap_err();
        assert!(e.contains("to 1.21999") && e.contains("larger incr"), "{e}");
        // Where the slack is only rounding, the sweep is fine.
        assert_eq!(sweep(0.0, 1e-6, 1e-8).unwrap().len(), 101);
        let e = sweep(0.0, 1.0, 1e-7).unwrap_err();
        assert!(e.contains("more than 1000000 points"), "{e}");
        assert!(sweep(0.0, 1.0, f64::NAN).is_err());
    }

    #[test]
    fn models_after_end_are_not_read() {
        let e = parse("t\nD1 a 0 dm\n.end\n.model dm D\n").unwrap_err();
        assert_eq!(e.line, 2, "{e}");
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
