//! Netlist parser: SPICE netlist text to a circuit description, values in SI units.
//!
//! The first line of a netlist is its title. Comments, continuation lines and
//! the files `.include` and `.lib` read are described in the `source`
//! module; `.param`, `.func`, `.subckt` and `.global`, and where each name is
//! visible, in the `scope` module; and the expressions they take in
//! [`expr`]. An expression in `{}` or `''` can stand for any number.
//! Element and node names are case-insensitive and are stored in lowercase.
//! Node `0` (alias `gnd`) is ground, and is stored as [`GROUND`].
//!
//! The result is flat: each `X` instance is replaced by its subcircuit's
//! elements, named as ngspice names them. Element `r1` in instance `x1` is
//! `r.x1.r1`, and node `mid` is `x1.mid`.
//!
//! The parser knows the syntax of a netlist, not what its devices mean:
//! - each element line becomes a generic [`Card`] (nodes, referenced element
//!   names, model name, values, `key=value` parameters, flags, and a source
//!   specification for `V` and `I`), laid out by its letter's entry in
//!   [`layout`]; one whose output is an expression is read by
//!   [`behavioral`] instead;
//! - each `.model name TYPE(k=v ...)` becomes a generic [`Model`] (type,
//!   parameters, line), for the types [`MODEL_TYPES`] lists;
//! - `.hdl file` names a Verilog-A file ([`VerilogA`]), whose modules are more
//!   such types, and `N` elements are instances of them. Which modules it has
//!   isn't known here;
//! - the analysis cards are `.op`, `.dc name start stop incr [name2 start2
//!   stop2 incr2]` (sweeping independent `V` and `I` sources, resistors and
//!   `temp`; see [`DcSweep`]), `.tran tstep tstop [tstart [tmax]] [uic]` and `.ac
//!   dec|oct|lin n fstart fstop` (see [`FreqSweep`]), the other small-signal
//!   analyses (`.tf`, `.sens`, `.noise` and `.pz`, see [`smallsignal`]), and
//!   `.end` ends the netlist;
//! - `.ic v(node)=volts ...` and `.nodeset v(node)=volts ...` become
//!   [`NodeVoltage`]s; what they do is up to the analyses;
//! - `.options name[=value] ...` entries are kept in [`Netlist::options`];
//! - `.temp t` sets the option `temp`, the circuit's temperature in °C;
//! - `.meas` and `.four` cards say what to compute from an analysis's result
//!   (see [`measure`]).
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
pub mod measure;
mod scope;
pub mod smallsignal;
mod source;

pub use smallsignal::{Noise, Output, PoleZero, Sensitivity, TransferFunction};

use scope::{Item, Line, Scope};
use source::Loader;
use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::sync::Arc;

pub use source::Included;

use measure::{Fourier, Measure};

/// The name ground is stored under (`0` and `gnd` in the input).
pub const GROUND: &str = "0";

/// The `.model` types the parser accepts, in lowercase. Whether a type is
/// implemented is up to the devices.
pub const MODEL_TYPES: &[&str] = &[
    "d", "npn", "pnp", "njf", "pjf", "nmos", "pmos", "sw", "csw", "r", "c", "ltra", "urc",
];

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
    /// `.ic` node voltages, in netlist order. Nodes are unique, and each
    /// is a node of some element.
    pub initial_voltages: Vec<NodeVoltage>,
    /// `.nodeset` node voltages, in netlist order, likewise.
    pub nodesets: Vec<NodeVoltage>,
    /// `.meas` cards in netlist order. Names are unique, and the analysis
    /// each reads is in `analyses` exactly once.
    pub measures: Vec<Measure>,
    /// `.four` cards in netlist order. `analyses` has exactly one `.tran`
    /// if there are any.
    pub fouriers: Vec<Fourier>,
    /// Every `.options` (or `.option`, `.opt`) entry by lowercase name. The
    /// last card to give a name wins; a name repeated on one card is an
    /// error, because there ngspice takes the first. `temp`
    /// is `.temp`'s if there is one (as in ngspice, wherever it stands). Which
    /// ones are supported is up to the analyses, which refuse the rest.
    pub options: BTreeMap<String, OptionValue>,
    /// The files `.include` and `.lib` read. Lines are numbered through all
    /// of them: see [`Netlist::place`].
    pub included: Vec<Included>,
    /// The `.hdl` files, in netlist order, each once.
    pub verilog_a: Vec<VerilogA>,
}

/// A Verilog-A file that a `.hdl` card names. Its modules are the types of
/// `.model` cards, and `N` elements are instances of those.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerilogA {
    pub path: std::path::PathBuf,
    /// The line of the card, from 1 (see [`Netlist::place`]).
    pub line: usize,
}

/// The value of one `.options` entry.
#[derive(Debug, Clone, PartialEq)]
pub enum OptionValue {
    /// `gmin=1e-9`, in SI units.
    Number(f64),
    /// `method=gear`, lowercase.
    Word(String),
    /// A bare name, such as `noacct`.
    Flag,
}

impl Netlist {
    /// `line` and `message` for a reader: a `line` of an included file
    /// becomes the line of the netlist that includes it, and the message
    /// says which line of which file it is.
    pub fn place(&self, line: usize, message: String) -> (usize, String) {
        source::place(&self.included, line, message)
    }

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
    /// The line the element starts on, from 1 (see [`Netlist::place`]).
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

/// One `v(node)=volts` of an `.ic` or `.nodeset` card.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeVoltage {
    /// Lowercase node name; never ground.
    pub node: String,
    pub volts: f64,
    /// The 1-based line of the card.
    pub line: usize,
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
    /// the optional ones given. A resistor or capacitor with a model may
    /// have none.
    pub values: Vec<f64>,
    /// `key=value` parameters after the values, keys lowercase, in netlist
    /// order. Keys are unique.
    pub params: Vec<(String, f64)>,
    /// Bare words after the values, lowercase, such as `off`.
    pub flags: Vec<String>,
    /// The values of `ic=a[,b[,c]]` (initial conditions), in netlist order,
    /// at most [`layout::Layout::initial`] of them; empty when not given.
    /// Kept apart from `params` because it's the one parameter that is a
    /// list.
    pub ic: Vec<f64>,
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
    /// Lowercase type: one of [`MODEL_TYPES`], or in a netlist with
    /// [`Netlist::verilog_a`] files the name of a module.
    pub kind: String,
    /// Parameters in netlist order, keys lowercase. Keys are unique.
    pub params: Vec<(String, f64)>,
    /// The line of the `.model` card, from 1 (see [`Netlist::place`]).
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
#[derive(Debug, Clone, PartialEq)]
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
    /// `EXP(v1 v2 [td1 [tau1 [td2 [tau2]]]])`.
    Exp {
        v1: f64,
        v2: f64,
        td1: Option<f64>,
        tau1: Option<f64>,
        td2: Option<f64>,
        tau2: Option<f64>,
    },
    /// `SFFM(vo va [fc [mdi [fs]]])`.
    Sffm {
        vo: f64,
        va: f64,
        fc: Option<f64>,
        mdi: Option<f64>,
        fs: Option<f64>,
    },
    /// `PWL(t1 v1 t2 v2 ...) [r=time] [td=delay]`.
    Pwl {
        /// `(time, value)`, at least one, times strictly increasing.
        /// Shared, so that a copy of the function is cheap.
        points: Arc<[(f64, f64)]>,
        /// The index of the point the waveform repeats from after its last
        /// one (`r=`), which is not the last; `None` if it doesn't repeat.
        repeat_from: Option<usize>,
        td: Option<f64>,
    },
}

/// An analysis card.
#[derive(Debug, Clone, PartialEq)]
pub enum Analysis {
    /// `.op`
    Op,
    /// `.dc name start stop incr [name2 start2 stop2 incr2]`
    Dc(DcSweep),
    /// `.tran tstep tstop [tstart [tmax]] [uic]`; `0 <= tstart < tstop`.
    Tran {
        tstep: f64,
        tstop: f64,
        /// When the output starts (the run itself starts at 0).
        tstart: f64,
        tmax: Option<f64>,
        /// Start from the initial conditions, with no operating point.
        uic: bool,
    },
    /// `.ac dec|oct|lin points fstart fstop`
    Ac(FreqSweep),
    /// `.tf output source`
    Tf(TransferFunction),
    /// `.sens output`
    Sens(Sensitivity),
    /// `.noise output source dec|oct|lin points fstart fstop`
    Noise(Noise),
    /// `.pz in+ in- out+ out- vol|cur pol|zer|pz`
    Pz(PoleZero),
}

/// The name `.dc` sweeps the circuit's temperature under.
pub const SWEEP_TEMPERATURE: &str = "temp";

/// How the frequencies of a [`FreqSweep`] are spaced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spacing {
    /// `dec`: logarithmic, a number of points per decade.
    Decade,
    /// `oct`: logarithmic, a number of points per octave.
    Octave,
    /// `lin`: evenly spaced, a number of points in all.
    Linear,
}

/// `dec|oct|lin points fstart fstop`: the frequencies of a small-signal
/// analysis. `points >= 1` and `fstart <= fstop`; `fstart` is positive, or
/// may be 0 in a linear sweep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreqSweep {
    pub spacing: Spacing,
    /// Points per decade or octave, or in all for a linear sweep.
    pub points: u32,
    /// In Hz.
    pub fstart: f64,
    pub fstop: f64,
}

/// ngspice's relative tolerance on the last point of a logarithmic sweep: a
/// point is included while `f <= fstop + delta * fstop * reltol`, where
/// `delta` is the ratio between points. The golden data was generated with
/// `reltol = 1e-6`, so that is the value matched here.
const FREQ_SWEEP_RELTOL: f64 = 1e-6;

impl FreqSweep {
    /// The frequencies, in Hz, stepped as ngspice steps them (its
    /// `acan.c`): `fstart`, then the previous one times (`dec`, `oct`) or
    /// plus (`lin`) a fixed amount.
    ///
    /// A linear sweep always has the `points` points asked for, ending at
    /// `fstop`. (ngspice gives only `fstart` when `points` is 2, which
    /// looks like a slip in its test for a one-point sweep.)
    pub fn frequencies(&self) -> Vec<f64> {
        let FreqSweep {
            spacing,
            points,
            fstart,
            fstop,
        } = *self;
        let n = f64::from(points);
        let ratio = match spacing {
            // As ngspice-47: a sweep of a decade or more is
            // stretched slightly, where it must be, to end at fstop.
            Spacing::Decade if fstop / fstart >= 10.0 => {
                let steps = ((fstop / fstart).log10() * n).floor();
                ((fstop / fstart).ln() / steps).exp()
            }
            Spacing::Decade => (10f64.ln() / n).exp(),
            Spacing::Octave => (2f64.ln() / n).exp(),
            Spacing::Linear => {
                if points == 1 || fstop == fstart {
                    return vec![fstart];
                }
                let delta = (fstop - fstart) / (n - 1.0);
                return std::iter::successors(Some(fstart), |f| Some(f + delta))
                    .take(points as usize)
                    .collect();
            }
        };
        let limit = fstop + ratio * fstop * FREQ_SWEEP_RELTOL;
        std::iter::successors(Some(fstart), |f| Some(f * ratio))
            .take_while(|f| *f <= limit)
            .collect()
    }
}

/// `.dc name start stop incr [name2 start2 stop2 incr2]`: a DC transfer
/// curve, sweeping the DC value of an independent voltage or current source
/// or the value of a resistor, or the circuit's temperature in °C (`temp`),
/// and optionally a second one around it.
///
/// After [`parse`], `source` names a `V`, `I` or `R` element of the
/// netlist or is [`SWEEP_TEMPERATURE`], and [`DcSweep::points`] succeeds, for the outer sweep too.
#[derive(Debug, Clone, PartialEq)]
pub struct DcSweep {
    /// Lowercase name of the swept element, or `temp`.
    pub source: String,
    pub start: f64,
    pub stop: f64,
    /// Nonzero, with the sign that goes from `start` towards `stop`.
    pub incr: f64,
    /// The second sweep: this one is run in full at each of its values. It
    /// has no `outer` of its own.
    pub outer: Option<Box<DcSweep>>,
    /// The 1-based line of the `.dc` card.
    pub line: usize,
}

/// How far past `stop` ngspice still counts a sweep value as reaching it:
/// an absolute `1e3 * DBL_EPSILON`, in the swept source's units, as in its
/// `dctrcurv.c`.
pub const DC_SWEEP_END_SLACK: f64 = 1e3 * f64::EPSILON;

/// The most points a `.dc` sweep may have (in all, if it is nested).
pub const MAX_DC_SWEEP_POINTS: usize = 1_000_000;

impl DcSweep {
    /// The swept values (of this sweep alone, not `outer`), exactly as ngspice computes them: `start`, then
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
/// `P`=1e-12, `F`=1e-15, `A`=1e-18. Letters after the number or suffix are
/// ignored, so `10uF`, `1kohm` and `3.3V` parse as 10e-6, 1e3 and 3.3. As in
/// ngspice, a suffix wins over a unit: `1F` is 1e-15 and `5A` is 5e-18.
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
            Some(b'a') => (-18, 1.0, 1),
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
/// `PULSE(...)` and `D(IS=...)`, or an expression in `{}` or `''`, as
/// written. Commas are separators, like whitespace.
#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Word(String),
    Expr(String),
    Open,
    Close,
    Eq,
}

fn tokenize(text: &str, line: usize) -> Result<Vec<Tok>, ParseError> {
    let mut out = Vec::new();
    let mut word = String::new();
    let flush = |word: &mut String, out: &mut Vec<Tok>| {
        if !word.is_empty() {
            out.push(Tok::Word(std::mem::take(word)));
        }
    };
    let separate = |c: char| c.is_whitespace() || matches!(c, ',' | '(' | ')' | '=');
    let mut chars = text.char_indices();
    while let Some((i, c)) = chars.next() {
        match c {
            '(' | ')' | '=' => {
                flush(&mut word, &mut out);
                out.push(match c {
                    '(' => Tok::Open,
                    ')' => Tok::Close,
                    _ => Tok::Eq,
                });
            }
            '{' | '\'' => {
                let mut depth = 1;
                let end = chars.find(|&(_, d)| {
                    match (c, d) {
                        ('{', '{') => depth += 1,
                        ('{', '}') | ('\'', '\'') => depth -= 1,
                        _ => {}
                    }
                    depth == 0
                });
                let Some((end, _)) = end else {
                    return err(line, format!("{c} is missing its partner"));
                };
                // `{r}k` would read as a suffix, and isn't one in ngspice.
                let glued = |c: Option<char>| c.is_some_and(|c| !separate(c));
                if !word.is_empty() || glued(text[end + 1..].chars().next()) {
                    return err(line, format!("{} must stand on its own", &text[i..=end]));
                }
                out.push(Tok::Expr(text[i + 1..end].to_owned()));
            }
            c if separate(c) => flush(&mut word, &mut out),
            c => word.push(c.to_ascii_lowercase()),
        }
    }
    flush(&mut word, &mut out);
    Ok(out)
}

fn describe(t: Option<&Tok>) -> String {
    match t {
        None => "end of line".into(),
        Some(Tok::Word(w)) => format!("{w:?}"),
        Some(Tok::Expr(e)) => format!("{{{e}}}"),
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
    /// One to `max` numbers in a row, as in `ic=0.5,1.5,0`: a number
    /// followed by `=` starts the next parameter instead.
    fn value_list(&mut self, what: &str, max: usize) -> Result<Vec<f64>, ParseError> {
        let mut out = vec![self.value(what)?];
        while self.peek_word().is_some_and(is_number)
            && self.toks.get(self.pos + 1) != Some(&Tok::Eq)
        {
            out.push(self.value(what)?);
        }
        if out.len() > max {
            return err(
                self.line,
                format!(
                    "{what} takes at most {max} values here, found {}",
                    out.len()
                ),
            );
        }
        Ok(out)
    }
    /// `( ... )` around numbers, for source function `fname`.
    fn arguments(&mut self, fname: &str) -> Result<Vec<f64>, ParseError> {
        self.expect(Tok::Open)?;
        let mut p = Vec::new();
        while self.peek() != Some(&Tok::Close) {
            if self.at_end() {
                return err(self.line, format!("{fname}( is missing its \")\""));
            }
            p.push(self.value(&format!("{fname} parameter"))?);
        }
        self.expect(Tok::Close)?;
        Ok(p)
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

enum Parsed {
    Element(Box<Element>),
    Options(Vec<(String, OptionValue)>),
    Temp(f64),
    Analysis(Analysis),
    InitialVoltages(Vec<NodeVoltage>),
    Nodesets(Vec<NodeVoltage>),
    Measure(Box<Measure>),
    Fourier(Fourier),
}

fn cursor<'a>(toks: &'a [Tok], line: usize) -> Cursor<'a> {
    Cursor { toks, pos: 0, line }
}

/// Parse an element, `.options` or analysis card from its tokens, every
/// expression among them already replaced by its value, in `scope`. `text` is
/// the statement as written, for a line the `behavioral` module reads.
fn parse_statement(
    toks: &[Tok],
    line: usize,
    text: Option<&str>,
    scope: &Scope,
) -> Result<Parsed, ParseError> {
    let mut c = cursor(toks, line);
    let first = c.word("an element or card")?;
    if let Some(card) = first.strip_prefix('.') {
        return parse_card(card, &mut c);
    }
    let name = first.to_owned();
    let letter = name.chars().next().unwrap_or_default();
    let Some(layout) = layout::layout(letter) else {
        return err(line, format!("unsupported element type {letter:?}"));
    };
    let card = match text {
        Some(text) => behavioral::parse(letter, text, &mut c, scope)?,
        None => parse_element(&mut c, &layout, &|w| scope.model(w).is_some())?,
    };
    Ok(Parsed::Element(Box::new(Element { name, line, card })))
}

/// The rest of an element line, after its name, as `layout` says.
fn parse_element(
    c: &mut Cursor,
    layout: &layout::Layout,
    is_model: &dyn Fn(&str) -> bool,
) -> Result<Card, ParseError> {
    let mut card = Card::default();
    for what in layout.nodes {
        card.nodes.push(c.node(what)?);
    }
    if let Some(what) = layout.optional_node {
        // The extra node is there when the next word isn't a model but the
        // one after it is (so a model can't be mistaken for a node).
        let next_is_model = |k: usize| match c.toks.get(c.pos + k) {
            Some(Tok::Word(w)) => is_model(w),
            _ => false,
        };
        if !next_is_model(0) && next_is_model(1) {
            card.nodes.push(c.node(what)?);
        }
    }
    if layout.open_nodes {
        // The word before a `=` is a parameter's name.
        let is_name = |k: usize| {
            matches!(c.toks.get(k), Some(Tok::Word(_))) && c.toks.get(k + 1) != Some(&Tok::Eq)
        };
        let words = (c.pos..).take_while(|&k| is_name(k)).count();
        for _ in 1..words {
            card.nodes.push(c.node("node")?);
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
    }
    // The next word, if it names a model (and not a parameter: `rmod=`).
    let model_next = |c: &Cursor| {
        c.peek_word()
            .filter(|w| is_model(w) && c.toks.get(c.pos + 1) != Some(&Tok::Eq))
            .map(str::to_owned)
    };
    if layout.value_or_model {
        // (A word that is a number is the value, as in ngspice, even if a
        // model has that name.)
        if c.peek_word().is_some_and(is_number) || model_next(c).is_none() {
            for what in layout.values {
                card.values.push(c.value(what)?);
            }
        }
        if let Some(model) = model_next(c) {
            c.pos += 1;
            card.model = Some(model);
        }
    } else {
        for what in layout.values {
            card.values.push(c.value(what)?);
        }
    }
    for what in layout.optional_values {
        match c.peek_word() {
            Some(w) if is_number(w) && c.toks.get(c.pos + 1) != Some(&Tok::Eq) => {
                card.values.push(c.value(what)?);
            }
            _ => break,
        }
    }
    let after = if layout.source {
        "the source specification"
    } else if !card.values.is_empty() {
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
        if c.toks.get(c.pos + 1) == Some(&Tok::Eq) && w == "ic" && layout.initial > 0 {
            c.pos += 2;
            if !card.ic.is_empty() {
                return err(c.line, "parameter ic given twice");
            }
            card.ic = c.value_list("ic", layout.initial)?;
        } else if c.toks.get(c.pos + 1) == Some(&Tok::Eq) {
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

/// A source's value specification, up to the end of the line or the first
/// `key=value` parameter.
fn parse_source_spec(c: &mut Cursor) -> Result<SourceSpec, ParseError> {
    let mut spec = SourceSpec::default();
    let line = c.line;
    let mut first = true;
    while let Some(tok) = c.peek() {
        let Tok::Word(w) = tok else {
            return err(line, format!("unexpected {}", describe(Some(tok))));
        };
        if c.toks.get(c.pos + 1) == Some(&Tok::Eq) {
            break;
        }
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
            "pulse" | "sin" | "exp" | "sffm" | "pwl" => {
                c.pos += 1;
                if spec.tran.is_some() {
                    return err(line, "more than one time-dependent function");
                }
                spec.tran = Some(parse_tran_function(w, c)?);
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

/// The arguments of time function `name` (lowercase), after its name.
fn parse_tran_function(name: &str, c: &mut Cursor) -> Result<TranFunction, ParseError> {
    let fname = name.to_ascii_uppercase();
    let p = c.arguments(&fname)?;
    if name == "pwl" {
        return parse_pwl(&p, c);
    }
    let max = match name {
        "pulse" => 7,
        "sffm" => 5,
        _ => 6,
    };
    if p.len() < 2 || p.len() > max {
        return err(
            c.line,
            format!("{fname} takes 2 to {max} parameters, found {}", p.len()),
        );
    }
    let opt = |k: usize| p.get(k).copied();
    Ok(match name {
        "pulse" => TranFunction::Pulse {
            v1: p[0],
            v2: p[1],
            td: opt(2),
            tr: opt(3),
            tf: opt(4),
            pw: opt(5),
            per: opt(6),
        },
        "sin" => TranFunction::Sin {
            vo: p[0],
            va: p[1],
            freq: opt(2),
            td: opt(3),
            theta: opt(4),
            phase_degrees: opt(5),
        },
        "exp" => TranFunction::Exp {
            v1: p[0],
            v2: p[1],
            td1: opt(2),
            tau1: opt(3),
            td2: opt(4),
            tau2: opt(5),
        },
        "sffm" => TranFunction::Sffm {
            vo: p[0],
            va: p[1],
            fc: opt(2),
            mdi: opt(3),
            fs: opt(4),
        },
        _ => unreachable!("not a time function: {name}"),
    })
}

/// A PWL from its numbers `p`, and its `r=` and `td=` from the tokens after
/// them. As in ngspice, `r` must be the time of one of the points before
/// the last, and a negative one means no repetition.
fn parse_pwl(p: &[f64], c: &mut Cursor) -> Result<TranFunction, ParseError> {
    let line = c.line;
    if p.is_empty() || !p.len().is_multiple_of(2) {
        return err(
            line,
            format!(
                "PWL takes pairs of time and value, found {} numbers",
                p.len()
            ),
        );
    }
    let points: Arc<[(f64, f64)]> = p.as_chunks().0.iter().map(|&[t, v]| (t, v)).collect();
    if let Some(q) = points.windows(2).find(|q| q[1].0 <= q[0].0) {
        return err(
            line,
            format!(
                "PWL times must increase, but {:e} is followed by {:e}",
                q[0].0, q[1].0
            ),
        );
    }
    let (mut r, mut td) = (None, None);
    while let (Some(key @ ("r" | "td")), Some(Tok::Eq)) = (c.peek_word(), c.toks.get(c.pos + 1)) {
        c.pos += 2;
        let v = c.value(key)?;
        let slot = if key == "r" { &mut r } else { &mut td };
        if slot.replace(v).is_some() {
            return err(line, format!("PWL parameter {key} given twice"));
        }
    }
    let repeat_from = match r {
        Some(r) if r >= 0.0 => {
            let before_last = &points[..points.len() - 1];
            let Some(k) = before_last.iter().position(|q| q.0 == r) else {
                return err(
                    line,
                    format!("PWL r={r:e} must be the time of one of its points before the last"),
                );
            };
            Some(k)
        }
        _ => None,
    };
    Ok(TranFunction::Pwl {
        points,
        repeat_from,
        td,
    })
}

/// `name start stop incr` of a `.dc` card.
fn parse_dc_sweep(c: &mut Cursor) -> Result<DcSweep, ParseError> {
    let sweep = DcSweep {
        source: c.word("swept element name")?.to_owned(),
        start: c.value("start")?,
        stop: c.value("stop")?,
        incr: c.value("incr")?,
        outer: None,
        line: c.line,
    };
    sweep.points().or_else(|m| err(c.line, m))?;
    Ok(sweep)
}

/// The `dec|oct|lin points fstart fstop` of `.card`.
fn parse_freq_sweep(card: &str, c: &mut Cursor) -> Result<FreqSweep, ParseError> {
    let line = c.line;
    let (spacing, what) = match c.word("sweep type")? {
        "dec" => (Spacing::Decade, "points per decade"),
        "oct" => (Spacing::Octave, "points per octave"),
        "lin" => (Spacing::Linear, "number of points"),
        kind => {
            return err(
                line,
                format!(".{card} sweep type {kind:?} is not supported (dec, oct, lin)"),
            )
        }
    };
    let n = c.value(what)?;
    let fstart = c.value("fstart")?;
    let fstop = c.value("fstop")?;
    if !(n >= 1.0 && n.fract() == 0.0 && n <= f64::from(u32::MAX)) {
        return err(
            line,
            format!(".{card} {what} must be a positive integer, got {n}"),
        );
    }
    if spacing == Spacing::Linear {
        if !(fstart >= 0.0 && fstop >= fstart) {
            return err(line, format!(".{card} lin needs 0 <= fstart <= fstop"));
        }
    } else if !(fstart > 0.0 && fstop >= fstart) {
        return err(line, format!(".{card} needs 0 < fstart <= fstop"));
    }
    Ok(FreqSweep {
        spacing,
        points: n as u32,
        fstart,
        fstop,
    })
}

/// The `v(node)=volts ...` of an `.ic` or `.nodeset` card.
fn parse_node_voltages(card: &str, c: &mut Cursor) -> Result<Vec<NodeVoltage>, ParseError> {
    let line = c.line;
    let mut out = Vec::new();
    while out.is_empty() || !c.at_end() {
        let v = c.word("v(node)=value")?;
        if v != "v" {
            return err(line, format!(".{card} takes v(node)=value, found {v:?}"));
        }
        c.expect(Tok::Open)?;
        let node = c.node("node")?;
        c.expect(Tok::Close)?;
        c.expect(Tok::Eq)?;
        let volts = c.value(&format!("v({node})"))?;
        if node == GROUND {
            return err(line, format!(".{card} can't set the voltage of ground"));
        }
        out.push(NodeVoltage { node, volts, line });
    }
    Ok(out)
}

/// A model's version in three parts as a number, the way ngspice takes both
/// for the same: `3.2.4` is 3.24. `None` for anything else.
fn version(w: &str) -> Option<f64> {
    let (start, patch) = w.rsplit_once('.')?;
    let (major, minor) = start.split_once('.')?;
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if !(digits(major) && digits(minor) && digits(patch)) {
        return None;
    }
    format!("{start}{patch}").parse().ok()
}

/// A `.model` card.
/// Parse a `.model` card. With `modules`, its type may be a Verilog-A module, which
/// the parser doesn't know.
fn parse_model(c: &mut Cursor, modules: bool) -> Result<Model, ParseError> {
    let line = c.line;
    c.pos += 1; // .model
    c.word("model name")?;
    let kind = c.word("model type")?.to_owned();
    if !MODEL_TYPES.contains(&kind.as_str()) && !modules {
        return err(
            line,
            format!(
                "model type {kind:?} is not supported (a Verilog-A module needs a .hdl card \
                 with its file)"
            ),
        );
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
        let v = match c.peek_word().filter(|_| p == "version").map(version) {
            Some(Some(v)) => {
                c.pos += 1;
                v
            }
            _ => c.value(p)?,
        };
        if params.iter().any(|(q, _)| q == p) {
            return err(line, format!("model parameter {p} given twice"));
        }
        params.push((p.to_owned(), v));
    }
    c.finish(".model")?;
    Ok(Model { kind, params, line })
}

fn parse_card(card: &str, c: &mut Cursor) -> Result<Parsed, ParseError> {
    let line = c.line;
    match card {
        "op" => {
            c.finish(".op")?;
            Ok(Parsed::Analysis(Analysis::Op))
        }
        "tran" => {
            let tstep = c.value("tstep")?;
            let tstop = c.value("tstop")?;
            let more = |c: &Cursor| !c.at_end() && c.peek_word() != Some("uic");
            let tstart = if more(c) { c.value("tstart")? } else { 0.0 };
            let tmax = if more(c) {
                Some(c.value("tmax")?)
            } else {
                None
            };
            let uic = c.peek_word() == Some("uic");
            if uic {
                c.pos += 1;
            }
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
                uic,
            }))
        }
        "dc" => {
            let mut sweep = parse_dc_sweep(c)?;
            if !c.at_end() {
                let outer = parse_dc_sweep(c)?;
                c.finish(".dc with two sweeps")?;
                if outer.source == sweep.source {
                    return err(line, format!(".dc sweeps {} twice", outer.source));
                }
                let count = |s: &DcSweep| s.points().map_or(0, |p| p.len());
                if count(&sweep).saturating_mul(count(&outer)) > MAX_DC_SWEEP_POINTS {
                    return err(
                        line,
                        format!(".dc has more than {MAX_DC_SWEEP_POINTS} points in all"),
                    );
                }
                sweep.outer = Some(Box::new(outer));
            }
            Ok(Parsed::Analysis(Analysis::Dc(sweep)))
        }
        "ac" => {
            let sweep = parse_freq_sweep(card, c)?;
            c.finish(".ac")?;
            Ok(Parsed::Analysis(Analysis::Ac(sweep)))
        }
        "ic" => Ok(Parsed::InitialVoltages(parse_node_voltages(card, c)?)),
        "nodeset" => Ok(Parsed::Nodesets(parse_node_voltages(card, c)?)),
        "options" | "option" | "opt" => {
            let mut options: Vec<(String, OptionValue)> = Vec::new();
            while !c.at_end() {
                let name = c.word("option name")?.to_owned();
                if options.iter().any(|(o, _)| *o == name) {
                    return err(line, format!("option {name} given twice"));
                }
                let value = if c.peek() == Some(&Tok::Eq) {
                    c.pos += 1;
                    match c.peek_word() {
                        // A value that starts like a number must be one.
                        Some(w) if w.starts_with(|ch: char| ch.is_ascii_alphabetic()) => {
                            OptionValue::Word(c.word(&name)?.to_owned())
                        }
                        _ => OptionValue::Number(c.value(&name)?),
                    }
                } else {
                    OptionValue::Flag
                };
                options.push((name, value));
            }
            Ok(Parsed::Options(options))
        }
        "meas" | "measure" => measure::parse_measure(c).map(|m| Parsed::Measure(Box::new(m))),
        "four" | "fourier" => measure::parse_four(c).map(Parsed::Fourier),
        "temp" => {
            // `.temp = 85` is ngspice's other spelling.
            if c.peek() == Some(&Tok::Eq) {
                c.pos += 1;
            }
            let t = c.value("temperature")?;
            c.finish(".temp")?;
            Ok(Parsed::Temp(t))
        }
        _ => match smallsignal::parse_card(card, c)? {
            Some(a) => Ok(Parsed::Analysis(a)),
            None => err(line, format!("card .{card} is not supported")),
        },
    }
}

/// Read and parse the netlist file at `path`.
///
/// Files it pulls in (`.include`, `.lib`) are found relative to the
/// directory of the file that names them. A `path` that can't be read is a
/// [`ParseError`] at line 0.
pub fn parse_file(path: &std::path::Path) -> Result<Netlist, ParseError> {
    let src = std::fs::read_to_string(path).map_err(|e| ParseError {
        line: 0,
        message: format!("reading {}: {e}", path.display()),
    })?;
    parse_source(&src, Some(path))
}

/// Parse netlist text into a [`Netlist`]. Text has no directory to find
/// other files from, so `.include` and `.lib` are errors: use
/// [`parse_file`].
pub fn parse(src: &str) -> Result<Netlist, ParseError> {
    parse_source(src, None)
}

fn parse_source(src: &str, path: Option<&std::path::Path>) -> Result<Netlist, ParseError> {
    let mut loader = Loader::new();
    let netlist = loader.netlist(src, path).and_then(|(title, statements)| {
        let mut flat = Flat {
            modules: !loader.verilog_a.is_empty(),
            ..Flat::default()
        };
        let body = scope::collect(&statements, &mut flat.globals)?;
        flat.add(&Scope::netlist(&body))?;
        flat.check_nodes()?;
        flat.check_sweeps()?;
        check_node_voltages(".ic", &flat.initial_voltages, &flat.elements)?;
        check_node_voltages(".nodeset", &flat.nodesets, &flat.elements)?;
        smallsignal::check(&flat.analyses, &flat.elements)?;
        measure::check_analyses(&flat.measures, &flat.fouriers, &flat.analyses)?;
        if let Some(t) = flat.temp {
            flat.options.insert("temp".into(), OptionValue::Number(t));
        }
        Ok(Netlist {
            title,
            elements: flat.elements,
            models: flat.models,
            analyses: flat.analyses,
            initial_voltages: flat.initial_voltages,
            nodesets: flat.nodesets,
            measures: flat.measures,
            fouriers: flat.fouriers,
            options: flat.options,
            included: Vec::new(),
            verilog_a: Vec::new(),
        })
    });
    match netlist {
        Ok(n) => Ok(Netlist {
            included: loader.files,
            verilog_a: loader.verilog_a,
            ..n
        }),
        Err(e) => {
            let (line, message) = source::place(&loader.files, e.line, e.message);
            Err(ParseError { line, message })
        }
    }
}

/// The netlist with every subcircuit instance replaced by its elements.
#[derive(Default)]
struct Flat {
    /// Whether there are Verilog-A modules.
    modules: bool,
    /// The `.global` nodes.
    globals: HashSet<String>,
    elements: Vec<Element>,
    names: HashSet<String>,
    models: BTreeMap<String, Model>,
    analyses: Vec<Analysis>,
    initial_voltages: Vec<NodeVoltage>,
    nodesets: Vec<NodeVoltage>,
    measures: Vec<Measure>,
    fouriers: Vec<Fourier>,
    options: BTreeMap<String, OptionValue>,
    /// The `.temp` card's temperature, in degrees Celsius.
    temp: Option<f64>,
}

impl Flat {
    /// Add everything in `scope`, and in the instances it has. Models come
    /// first, so an element can be split knowing which words are model names
    /// (see [`layout::Layout::optional_node`]).
    fn add(&mut self, scope: &Scope) -> Result<(), ParseError> {
        // An error in a subcircuit is on its definition's line, so say which
        // instance it is about.
        let context = |mut e: ParseError| {
            if !scope.path.is_empty() {
                e.message += &format!(" (in {})", scope.path);
            }
            e
        };
        scope.check_params().map_err(context)?;
        for (name, l) in &scope.body.models {
            let toks = scope.resolve(&l.toks, true, l.line).map_err(context)?;
            let model = parse_model(&mut cursor(&toks, l.line), self.modules).map_err(context)?;
            self.models.insert(scope.own_model(name), model);
        }
        for item in &scope.body.items {
            match item {
                Item::Instance(x) => {
                    let nodes = x.nodes.iter().map(|n| scope.node(n, &self.globals));
                    let inner = Scope::instance(scope, x, nodes.collect())
                        .or_else(|message| err(x.line, message))
                        .map_err(context)?;
                    self.add(&inner)?;
                }
                Item::Line(l) => self.statement(l, scope).map_err(context)?,
            }
        }
        Ok(())
    }

    fn statement(&mut self, l: &Line, scope: &Scope) -> Result<(), ParseError> {
        let is_card = matches!(l.toks.first(), Some(Tok::Word(w)) if w.starts_with('.'));
        let toks = scope.resolve(&l.toks, !is_card, l.line)?;
        match parse_statement(&toks, l.line, l.text.as_deref(), scope)? {
            Parsed::Element(mut e) => {
                if let Some(model) = &mut e.card.model {
                    match scope.model(model) {
                        Some(full) => *model = full,
                        None => return err(e.line, format!("{}: no .model named {model}", e.name)),
                    }
                }
                // The names inside a subcircuit become netlist-wide ones.
                // Every field of `Card` that names something belongs here.
                if !scope.path.is_empty() {
                    e.name = scope.element(&e.name);
                    for n in &mut e.card.nodes {
                        *n = scope.node(n, &self.globals);
                    }
                    for r in &mut e.card.refs {
                        *r = scope.element(r);
                    }
                    if let Some(b) = &mut e.card.behavior {
                        b.expr
                            .rename(&|n| scope.node(n, &self.globals), &|n| scope.element(n));
                    }
                }
                if !self.names.insert(e.name.clone()) {
                    return err(e.line, format!("element {} is defined twice", e.name));
                }
                self.elements.push(*e);
            }
            Parsed::Options(o) => self.options.extend(o),
            Parsed::Temp(t) => {
                if self.temp.replace(t).is_some() {
                    return err(l.line, ".temp given twice");
                }
            }
            Parsed::Analysis(a) => self.analyses.push(a),
            Parsed::InitialVoltages(v) => self.initial_voltages.extend(v),
            Parsed::Nodesets(v) => self.nodesets.extend(v),
            Parsed::Measure(m) => {
                if self.measures.iter().any(|other| other.name == m.name) {
                    return err(m.line, format!("measurement {} is defined twice", m.name));
                }
                self.measures.push(*m);
            }
            Parsed::Fourier(f) => self.fouriers.push(f),
        }
        Ok(())
    }

    /// Every node an expression names is connected to an element.
    fn check_nodes(&self) -> Result<(), ParseError> {
        let connected: HashSet<&str> = self
            .elements
            .iter()
            .flat_map(|e| e.card.nodes.iter().map(String::as_str))
            .collect();
        for e in &self.elements {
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
        Ok(())
    }

    /// Every `.dc` sweeps a source or a resistor the netlist has, or the temperature.
    fn check_sweeps(&self) -> Result<(), ParseError> {
        for a in &self.analyses {
            let Analysis::Dc(inner) = a else { continue };
            for sweep in std::iter::once(inner).chain(inner.outer.as_deref()) {
                let name = &sweep.source;
                if name == SWEEP_TEMPERATURE {
                    continue;
                }
                match self.elements.iter().find(|e| &e.name == name) {
                    None => return err(sweep.line, format!(".dc: no element named {name}")),
                    Some(e) if !matches!(e.letter(), 'v' | 'i' | 'r') => {
                        return err(
                            sweep.line,
                            format!(
                                ".dc: {name} is not an independent source or a resistor; \
                                 only V, I and R elements and temp can be swept"
                            ),
                        )
                    }
                    Some(_) => {}
                }
            }
        }
        Ok(())
    }
}

/// Every node of an `.ic` or `.nodeset` card must be in the circuit, once.
fn check_node_voltages(
    card: &str,
    voltages: &[NodeVoltage],
    elements: &[Element],
) -> Result<(), ParseError> {
    if voltages.is_empty() {
        return Ok(());
    }
    let nodes: HashSet<&str> = elements
        .iter()
        .flat_map(|e| e.card.nodes.iter().map(String::as_str))
        .collect();
    let mut seen = HashSet::new();
    for v in voltages {
        let node = v.node.as_str();
        if !nodes.contains(node) {
            return err(v.line, format!("{card}: no node named {node}"));
        }
        if !seen.insert(node) {
            return err(v.line, format!("{card}: v({node}) is given twice"));
        }
    }
    Ok(())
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
        // Atto, whatever letters follow it. ngspice-47 agrees on each.
        assert_eq!(parse_value("1a").unwrap(), 1e-18);
        assert_eq!(parse_value("2.5aF").unwrap(), 2.5e-18);
        assert_eq!(parse_value("5A").unwrap(), 5e-18);
        assert_eq!(parse_value("1e3amp").unwrap(), 1e-15);
        assert_eq!(parse_value("1ka").unwrap(), 1e3);
        // MIL is not a power of ten, so it costs one more rounding.
        assert!((parse_value("1mil").unwrap() / 25.4e-6 - 1.0).abs() <= 2.0 * f64::EPSILON);
        assert_eq!(parse_value("-0").unwrap(), 0.0);
        assert_eq!(parse_value("0e0").unwrap(), 0.0);
        assert_eq!(parse_value("+5").unwrap(), 5.0);
    }

    #[test]
    fn a_models_version_can_have_three_parts() {
        let version = |v: &str| {
            let n = parse(&format!("t\n.model m NMOS(VERSION={v} L=1)\n.end\n"))?;
            Ok::<f64, ParseError>(n.models["m"].params[0].1)
        };
        for (text, want) in [("3.3.0", 3.3), ("4.8.3", 4.83), ("3.24", 3.24), ("4", 4.0)] {
            assert_eq!(version(text).unwrap(), want);
        }
        for text in ["3.3.", "3..3", "3.3.0.1", "3.3.x"] {
            assert!(version(text).unwrap_err().message.contains("version"));
        }
        assert!(parse("t\n.model m NMOS(TOX=3.3.0)\n.end\n").is_err());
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
                    tmax: None,
                    uic: false
                },
                Analysis::Ac(FreqSweep {
                    spacing: Spacing::Decade,
                    points: 20,
                    fstart: 10.0,
                    fstop: 1e6
                })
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
        let c = card("T1 a 0 b 0 Z0=50 TD=1n");
        assert_eq!((c.nodes.len(), c.params.len()), (4, 2));
        let c = card("O1 a 0 b 0 lm\n.model lm LTRA(R=1)");
        assert_eq!((c.nodes.len(), c.model.as_deref()), (4, Some("lm")));
        let c = card("U1 a b 0 um L=1u\n.model um URC");
        assert_eq!((c.nodes.len(), c.model.as_deref()), (3, Some("um")));
        for letter in "rclvibdefghkswjmqtoun".chars() {
            assert!(layout::layout(letter).is_some(), "{letter}");
        }
        assert!(layout::layout('z').is_none());
    }

    #[test]
    fn a_resistor_or_capacitor_takes_a_value_or_a_model_or_both() {
        let models = "\n.model rm R(RSH=1)\n.model 10k R(RSH=1)";
        for (line, values, model) in [
            ("R1 a 0 2", &[2.0][..], None),
            ("R1 a 0 rm L=1u", &[], Some("rm")),
            ("R1 a 0 2 rm L=1u", &[2.0], Some("rm")),
            // A number is a value even if a model has that name.
            ("R1 a 0 10k", &[1e4], None),
            ("C1 a 0 1p rm=3", &[1e-12], None),
        ] {
            let c = card(&format!("{line}{models}"));
            assert_eq!((c.values.as_slice(), c.model.as_deref()), (values, model));
        }
        let e = one("R1 a 0 other").unwrap_err();
        assert!(e.message.contains("resistance"), "{e}");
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
            "V1 a 0 AM(0 1 1k)",          // unsupported function
            "D1 a 0 nomodel",             // missing model
            "D1 a 0 dm 2 3\n.model dm D", // two areas
            ".model dm D(IS=1 IS=2)",     // parameter twice
            ".model dm D(IS=1",           // unclosed
            ".model q1 XYZ",              // unknown model type
            ".model dm D\n.model dm D",   // model twice
            ".options reltol=",           // option without a value
            ".options reltol=1e-6x3",     // bad number
            ".options (gmin=1)",          // stray punctuation
            ".tran 0 1m",
            ".tran 1u 1m 2m",
            ".ac log 10 1 1k",
            ".ac dec 2.5 1 1k",
            ".op extra",
            "+ 5",
        ];
        for body in cases {
            assert!(one(body).is_err(), "accepted:\n{body}");
        }
    }

    #[test]
    fn nested_dc_sweep_card() {
        let n = one("V1 a 0 1\nR1 a 0 1k\n.dc R1 1k 2k 500 v1 0 1 0.5").unwrap();
        let [Analysis::Dc(s)] = &n.analyses[..] else {
            panic!("{:?}", n.analyses)
        };
        assert_eq!((s.source.as_str(), s.points().unwrap().len()), ("r1", 3));
        let outer = s.outer.as_ref().unwrap();
        assert_eq!((outer.source.as_str(), outer.incr), ("v1", 0.5));
    }

    #[test]
    fn tran_card_takes_uic_in_any_length() {
        for (card, want) in [
            (".tran 1u 1m", (0.0, None, false)),
            (".tran 1u 1m UIC", (0.0, None, true)),
            (".tran 1u 1m 0.5m uic", (0.5e-3, None, true)),
            (".tran 1u 1m 0.5m 2u uic", (0.5e-3, Some(2e-6), true)),
            (".tran 1u 1m 0.5m 2u", (0.5e-3, Some(2e-6), false)),
        ] {
            let n = one(card).unwrap();
            match n.analyses[..] {
                [Analysis::Tran {
                    tstart, tmax, uic, ..
                }] => assert_eq!((tstart, tmax, uic), want, "{card}"),
                ref other => panic!("{card}: {other:?}"),
            }
        }
        assert!(one(".tran 1u 1m uic 0.5m").is_err());
    }

    #[test]
    fn ic_and_nodeset_cards() {
        let n = one("R1 a b 1k\nR2 b 0 1k\n.ic V(A)=2.5 v(b) = -1m\n.nodeset v(b)=3").unwrap();
        let nv = |node: &str, volts, line| NodeVoltage {
            node: node.into(),
            volts,
            line,
        };
        assert_eq!(n.initial_voltages, [nv("a", 2.5, 4), nv("b", -1e-3, 4)]);
        assert_eq!(n.nodesets, [nv("b", 3.0, 5)]);
        for card in [
            ".ic",
            ".ic v(a)",
            ".ic v(a)=",
            ".ic a=1",
            ".ic i(a)=1",
            ".ic v(a,b)=1",
            ".ic v(0)=1",
            ".ic v(x)=1",
            ".ic v(a)=1 v(a)=2",
            ".nodeset all=1",
            ".nodeset v(gnd)=1",
        ] {
            let e = one(&format!("R1 a b 1k\nR2 b 0 1k\n{card}")).unwrap_err();
            assert_eq!(e.line, 4, "{card}: {e}");
        }
    }

    #[test]
    fn element_initial_conditions_are_a_list() {
        assert_eq!(card("C1 a 0 1u IC=5").ic, [5.0]);
        let c = card("M1 d g s b nm ic=0.5,1.5, 0 L=1u\n.model nm NMOS");
        assert_eq!(c.ic, [0.5, 1.5, 0.0]);
        assert_eq!(c.params, [("l".to_owned(), 1e-6)]);
        for body in [
            "C1 a 0 1u ic=",
            "C1 a 0 1u ic=1,2",
            "L1 a 0 1u ic=1 ic=2",
            "Q1 c b 0 qn ic=1,2,3\n.model qn NPN",
        ] {
            assert!(one(body).is_err(), "accepted: {body}");
        }
        // Where it has no meaning it stays a parameter, which the device
        // refuses.
        assert_eq!(card("R1 a 0 1k ic=1").params.len(), 1);
    }

    #[test]
    fn source_functions() {
        let f = |src: &str| {
            one(&format!("V1 a 0 {src}")).map(|n| n.elements[0].card.source.clone().unwrap())
        };
        match f("DC 1 PWL(0 0, 1u 2, 3u -1) R=1u TD=2u AC 1").unwrap() {
            SourceSpec {
                dc: Some(1.0),
                ac: Some(_),
                tran:
                    Some(TranFunction::Pwl {
                        points,
                        repeat_from,
                        td,
                    }),
            } => {
                assert_eq!(&points[..], [(0.0, 0.0), (1e-6, 2.0), (3e-6, -1.0)]);
                assert_eq!((repeat_from, td), (Some(1), Some(2e-6)));
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(
            f("PWL(0 0 1u 2) r=-1").unwrap().tran,
            Some(TranFunction::Pwl {
                repeat_from: None,
                td: None,
                ..
            })
        ));
        assert_eq!(
            f("EXP(0 1 1n)").unwrap().tran,
            Some(TranFunction::Exp {
                v1: 0.0,
                v2: 1.0,
                td1: Some(1e-9),
                tau1: None,
                td2: None,
                tau2: None
            })
        );
        for src in [
            "PWL()",
            "PWL(0 1 2)",
            "PWL(0 0 1u 1 1u 2)",   // times must increase
            "PWL(0 0 1u 1) r=0.5u", // not a time point
            "PWL(0 0 1u 1) r=1u",   // the last point
            "PWL(0 0 1u 1) r=0 r=0",
            "EXP(0)",
            "EXP(0 1 1 1 1 1 1)",
            "SFFM(0 1 1k 2 100 0)", // only the standard five
        ] {
            assert!(f(src).is_err(), "accepted: {src}");
        }
        // Any other parameter is left for the device to use or refuse.
        for (src, key) in [("PWL(0 0 1u 1) r=0 m=2", "m"), ("PULSE(0 1) td=2", "td")] {
            let c = card(&format!("I1 a 0 {src}"));
            assert_eq!(c.params, [(key.to_owned(), 2.0)]);
        }
    }

    #[test]
    fn frequency_sweeps() {
        let f = |spacing, points, fstart, fstop| {
            FreqSweep {
                spacing,
                points,
                fstart,
                fstop,
            }
            .frequencies()
        };
        let p = f(Spacing::Decade, 10, 1.0, 1e3);
        assert_eq!((p.len(), p[0]), (31, 1.0));
        assert!((p[30] - 1e3).abs() <= 1e-12 * 1e3, "{}", p[30]);
        // A stop frequency off the grid: the 26 whole steps that fit are
        // stretched to end there (ngspice-47's second point is
        // 1.270008239698278).
        let p = f(Spacing::Decade, 10, 1.0, 500.0);
        assert_eq!(p.len(), 27);
        assert!((p[1] - 1.270008239698278).abs() < 1e-14, "{}", p[1]);
        assert!((p[26] - 500.0).abs() < 1e-10, "{}", p[26]);
        // Within a decade, or by octaves, the sweep ends below it instead.
        let p = f(Spacing::Decade, 10, 100.0, 500.0);
        assert_eq!(p.len(), 7); // 10^(26/10) = 398 Hz is the last
        assert!((p[6] - 398.107).abs() < 1e-3, "{}", p[6]);
        assert_eq!(f(Spacing::Decade, 20, 50.0, 50.0), [50.0]);
        let p = f(Spacing::Octave, 2, 100.0, 800.0);
        assert_eq!(p.len(), 7);
        assert!((p[2] - 200.0).abs() < 1e-10, "{p:?}");
        assert_eq!(
            f(Spacing::Linear, 5, 0.0, 1e3),
            [0.0, 250.0, 500.0, 750.0, 1e3]
        );
        assert_eq!(f(Spacing::Linear, 2, 1.0, 3.0), [1.0, 3.0]);
        assert_eq!(f(Spacing::Linear, 1, 1.0, 3.0), [1.0]);
        assert_eq!(f(Spacing::Linear, 100, 4e3, 6e3).len(), 100);
        for card in [
            ".ac lin 10 -1 1k",
            ".ac oct 10 0 1k",
            ".ac lin 0 1 1k",
            ".ac lin 10 2k 1k",
        ] {
            assert!(one(card).is_err(), "accepted: {card}");
        }
    }

    #[test]
    fn options_are_kept_by_name_and_the_last_wins() {
        let n = one(".options GMIN=1n ITL1 = 300 noacct\n.option method=Gear gmin=2n").unwrap();
        assert_eq!(
            n.options,
            BTreeMap::from([
                ("gmin".into(), OptionValue::Number(2e-9)),
                ("itl1".into(), OptionValue::Number(300.0)),
                ("noacct".into(), OptionValue::Flag),
                ("method".into(), OptionValue::Word("gear".into())),
            ])
        );
        // The last card wins, as in ngspice.
        let n = one(".options gmin=2n\n.opt gmin=1n").unwrap();
        assert_eq!(n.options["gmin"], OptionValue::Number(1e-9));
        // On one card ngspice takes the first, so a repeat is refused.
        for card in ["gmin=1n gmin=5n", "gmin=1n\n+ GMIN=5n"] {
            let e = one(&format!(".options {card}")).unwrap_err();
            assert_eq!(e.message, "option gmin given twice", "{card}");
        }
    }

    #[test]
    fn temp_sets_the_option_wherever_it_stands() {
        for body in [
            ".temp 85",
            ".temp = 85",
            ".options temp=20\n.temp 85",
            ".temp 85\n.options temp=20",
        ] {
            let n = one(body).unwrap();
            assert_eq!(n.options["temp"], OptionValue::Number(85.0), "{body}");
        }
        for body in [".temp", ".temp hot", ".temp 1 2", ".temp 1\n.temp 2"] {
            assert!(one(body).is_err(), "{body}");
        }
        let n = one(".dc TEMP -40 125 15").unwrap();
        assert!(matches!(&n.analyses[..], [Analysis::Dc(s)] if s.source == "temp"));
    }

    fn sweep(start: f64, stop: f64, incr: f64) -> Result<Vec<f64>, String> {
        DcSweep {
            source: "v1".into(),
            start,
            stop,
            incr,
            outer: None,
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
                outer: None,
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
        let base = "V1 a 0 1\nC1 a 0 1n\nI1 0 a 1m";
        for card in [
            ".dc v9 0 1 0.1",            // no such element
            ".dc c1 0 1 0.1",            // not a source or resistor
            ".dc v1 0 1 0",              // zero incr
            ".dc v1 0 1 -0.1",           // can't reach stop
            ".dc v1 1 0 0.1",            // nor in reverse
            ".dc v1 0 1",                // missing incr
            ".dc v1 0 1 0.1 i1 0 1m",    // incomplete nested sweep
            ".dc v1 0 1 0.1 i9 0 1m 1u", // no such outer element
            ".dc v1 0 1 0.1 v1 0 1 0.1", // the same element twice
            ".dc v1 0 1 0.1 i1 0 1 0.1 v1",
            ".dc v1 0 1 1m i1 0 1 0.1m", // too many points in all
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
