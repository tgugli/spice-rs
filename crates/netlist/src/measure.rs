//! The post-processing cards: `.meas` (or `.measure`) and `.four` (or
//! `.fourier`), which compute numbers from an analysis's result.
//!
//! ```text
//! .meas tran|ac|dc name TRIG sig VAL=x [edge] [TD=t] TARG sig VAL=x [edge] [TD=t]
//! .meas tran|ac|dc name WHEN sig=x|sig [edge] [TD=t] [FROM=x] [TO=x]
//! .meas tran|ac|dc name FIND sig WHEN sig=x|sig [edge] [TD=t] [FROM=x] [TO=x]
//! .meas tran|ac|dc name FIND sig AT=x
//! .meas tran|ac|dc name AVG|RMS|MIN|MAX|PP|INTEG sig [FROM=x] [TO=x]
//! .four freq sig [sig ...]
//! ```
//!
//! - `edge` is `RISE=n`, `FALL=n` or `CROSS=n`, with `n` counting from 1, or
//!   `LAST`; without one, the first crossing in either direction. `TRIG` and
//!   `TARG` also take `AT=x` in place of a crossing.
//! - `TD` (a transient only) ignores crossings before that time.
//! - `sig` is `v(node)`, `v(node,node)` or `i(element)`. In `.meas ac` it
//!   says which part of the phasor it means: `vm`, `vp` (radians), `vr`,
//!   `vi` or `vdb`, and `im`, `ip`, `ir`, `ii` or `idb`.
//!
//! What each measurement computes is up to `spice-analysis`. Anything else
//! is a line-numbered error, as everywhere in the parser.

use crate::{describe, err, is_number, Analysis, Cursor, ParseError, Tok, GROUND};
use std::fmt;

/// The analysis a `.meas` card reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeasuredAnalysis {
    Dc,
    Tran,
    Ac,
}

impl MeasuredAnalysis {
    /// Whether `a` is an analysis of this kind.
    pub fn reads(self, a: &Analysis) -> bool {
        match self {
            MeasuredAnalysis::Dc => matches!(a, Analysis::Dc(..)),
            MeasuredAnalysis::Tran => matches!(a, Analysis::Tran { .. }),
            MeasuredAnalysis::Ac => matches!(a, Analysis::Ac(..)),
        }
    }

    /// The analysis's name, as its card and `.meas` write it.
    pub fn name(self) -> &'static str {
        match self {
            MeasuredAnalysis::Dc => "dc",
            MeasuredAnalysis::Tran => "tran",
            MeasuredAnalysis::Ac => "ac",
        }
    }
}

/// A `.meas` card.
#[derive(Debug, Clone, PartialEq)]
pub struct Measure {
    /// Lowercase result name, unique in the netlist.
    pub name: String,
    pub analysis: MeasuredAnalysis,
    pub what: Measurement,
    /// The 1-based line of the card.
    pub line: usize,
}

/// What a `.meas` card computes. Positions are on the analysis's scale: the
/// time, frequency or swept value.
#[derive(Debug, Clone, PartialEq)]
pub enum Measurement {
    /// `TRIG ... TARG ...`: the target's position minus the trigger's.
    Between { trig: Event, targ: Event },
    /// `WHEN ...`: the position of a crossing.
    When(Crossing),
    /// `FIND sig WHEN ...` or `FIND sig AT=x`: the signal's value there.
    Find { signal: Signal, at: Event },
    /// `AVG`, `RMS`, `MIN`, `MAX`, `PP` or `INTEG` over a window.
    Over {
        statistic: Statistic,
        signal: Signal,
        window: Window,
    },
}

impl Measure {
    /// Every signal the measurement reads.
    pub fn signals(&self) -> Vec<&Signal> {
        fn of_crossing(c: &Crossing) -> Vec<&Signal> {
            match &c.level {
                Level::Value(_) => vec![&c.signal],
                Level::Signal(level) => vec![&c.signal, level],
            }
        }
        fn of_event(e: &Event) -> Vec<&Signal> {
            match e {
                Event::At(_) => Vec::new(),
                Event::Crossing(c) => of_crossing(c),
            }
        }
        match &self.what {
            Measurement::Between { trig, targ } => [of_event(trig), of_event(targ)].concat(),
            Measurement::When(c) => of_crossing(c),
            Measurement::Find { signal, at } => [vec![signal], of_event(at)].concat(),
            Measurement::Over { signal, .. } => vec![signal],
        }
    }
}

/// A position on the scale.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    At(f64),
    Crossing(Crossing),
}

/// The `occurrence`-th time `signal` crosses `level` in the direction
/// `edge`, counting only crossings inside `window`.
#[derive(Debug, Clone, PartialEq)]
pub struct Crossing {
    pub signal: Signal,
    pub level: Level,
    pub edge: Edge,
    pub occurrence: Occurrence,
    pub window: Window,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Level {
    Value(f64),
    Signal(Signal),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Edge {
    Rise,
    Fall,
    /// Either direction.
    Cross,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Occurrence {
    /// Counting from 1.
    Nth(u32),
    Last,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Statistic {
    Avg,
    Rms,
    Min,
    Max,
    PeakToPeak,
    Integral,
}

/// Part of the scale; an end that isn't given is the analysis's own.
/// `from <= to` when both are given.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Window {
    pub from: Option<f64>,
    pub to: Option<f64>,
}

/// A measured voltage or current.
#[derive(Debug, Clone, PartialEq)]
pub struct Signal {
    pub source: SignalSource,
    /// `Some` in `.meas ac`, where the signal is complex, and only there.
    pub part: Option<Part>,
}

/// Names are lowercase; ground is [`GROUND`].
#[derive(Debug, Clone, PartialEq)]
pub enum SignalSource {
    /// `v(node)` or `v(node,reference)`.
    Voltage {
        node: String,
        reference: Option<String>,
    },
    /// `i(element)`.
    Current(String),
}

/// The real number taken from a complex signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Magnitude,
    /// In radians, in `(-pi, pi]`.
    Phase,
    Real,
    Imaginary,
    /// `20 log10(magnitude)`.
    Decibels,
}

/// The signal as ngspice names it: `v(out)`, `vm(out)`, `i(v1)`, and
/// `v(a)-v(b)` for a difference (no comma, so it can head a CSV column).
impl fmt::Display for Signal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let part = match self.part {
            None => "",
            Some(Part::Magnitude) => "m",
            Some(Part::Phase) => "p",
            Some(Part::Real) => "r",
            Some(Part::Imaginary) => "i",
            Some(Part::Decibels) => "db",
        };
        match (&self.source, part) {
            (SignalSource::Current(e), _) => write!(f, "i{part}({e})"),
            (
                SignalSource::Voltage {
                    node,
                    reference: Some(r),
                },
                "",
            ) => write!(f, "v({node})-v({r})"),
            (
                SignalSource::Voltage {
                    node,
                    reference: Some(r),
                },
                _,
            ) => write!(f, "v{part}({node},{r})"),
            (SignalSource::Voltage { node, .. }, _) => write!(f, "v{part}({node})"),
        }
    }
}

/// A `.four freq sig ...` card: the harmonics of `freq` in each signal of
/// the transient.
#[derive(Debug, Clone, PartialEq)]
pub struct Fourier {
    /// The fundamental, in Hz; positive.
    pub frequency: f64,
    /// At least one.
    pub signals: Vec<Signal>,
    /// The 1-based line of the card.
    pub line: usize,
}

/// Check that the analysis each card reads is in the netlist, once: with two
/// of a kind, which one is meant would be a guess.
pub(crate) fn check_analyses(
    measures: &[Measure],
    fouriers: &[Fourier],
    analyses: &[Analysis],
) -> Result<(), ParseError> {
    let cards = measures
        .iter()
        .map(|m| (m.line, ".meas", m.analysis))
        .chain(
            fouriers
                .iter()
                .map(|f| (f.line, ".four", MeasuredAnalysis::Tran)),
        );
    for (line, card, kind) in cards {
        let name = kind.name();
        match analyses.iter().filter(|a| kind.reads(a)).count() {
            1 => {}
            0 => return err(line, format!("{card} needs a .{name} analysis")),
            n => {
                return err(
                    line,
                    format!(
                        "{card} reads the .{name} analysis, but there are {n}: \
                         only one is supported"
                    ),
                )
            }
        }
    }
    Ok(())
}

/// The rest of a `.four` card.
pub(crate) fn parse_four(c: &mut Cursor) -> Result<Fourier, ParseError> {
    let frequency = c.value("fundamental frequency")?;
    if frequency <= 0.0 {
        return err(c.line, ".four needs a fundamental frequency > 0");
    }
    let mut signals = vec![signal(c, MeasuredAnalysis::Tran)?];
    while !c.at_end() {
        signals.push(signal(c, MeasuredAnalysis::Tran)?);
    }
    Ok(Fourier {
        frequency,
        signals,
        line: c.line,
    })
}

/// The rest of a `.meas` card.
pub(crate) fn parse_measure(c: &mut Cursor) -> Result<Measure, ParseError> {
    let line = c.line;
    let analysis = match c.word("the measured analysis (tran, ac or dc)")? {
        "tran" => MeasuredAnalysis::Tran,
        "ac" => MeasuredAnalysis::Ac,
        "dc" => MeasuredAnalysis::Dc,
        other => {
            return err(
                line,
                format!(".meas {other} is not supported (use tran, ac or dc)"),
            )
        }
    };
    let name = c.word("measurement name")?.to_owned();
    let function = c.word("measurement function")?;
    let statistic = match function {
        "avg" => Some(Statistic::Avg),
        "rms" => Some(Statistic::Rms),
        "min" => Some(Statistic::Min),
        "max" => Some(Statistic::Max),
        "pp" => Some(Statistic::PeakToPeak),
        "integ" | "integral" => Some(Statistic::Integral),
        _ => None,
    };
    let what = match (function, statistic) {
        (_, Some(statistic)) => {
            let signal = signal(c, analysis)?;
            if signal.part == Some(Part::Phase)
                && matches!(
                    statistic,
                    Statistic::Avg | Statistic::Rms | Statistic::Integral
                )
            {
                return err(
                    line,
                    format!(".meas {function} of a phase is not supported: a phase wraps at pi"),
                );
            }
            let o = options(c, analysis, &["from", "to"])?;
            Measurement::Over {
                statistic,
                signal,
                window: o.window,
            }
        }
        ("trig", _) => {
            let trig = trig_or_targ(c, analysis)?;
            match c.word("TARG")? {
                "targ" => {}
                other => return err(line, format!("expected TARG, found {other:?}")),
            }
            Measurement::Between {
                trig,
                targ: trig_or_targ(c, analysis)?,
            }
        }
        ("when", _) => Measurement::When(when(c, analysis)?),
        ("find", _) => {
            let signal = signal(c, analysis)?;
            let at = match c.word("WHEN or AT")? {
                "when" => Event::Crossing(when(c, analysis)?),
                "at" => {
                    c.expect(Tok::Eq)?;
                    Event::At(c.value("AT")?)
                }
                other => return err(line, format!("expected WHEN or AT, found {other:?}")),
            };
            Measurement::Find { signal, at }
        }
        (other, _) => {
            return err(
                line,
                format!(
                    ".meas function {other:?} is not supported (use trig, when, find, avg, \
                     rms, min, max, pp or integ)"
                ),
            )
        }
    };
    c.finish("the measurement")?;
    Ok(Measure {
        name,
        analysis,
        what,
        line,
    })
}

/// `v(a)`, `v(a,b)`, `i(e)`, or in an AC measurement `vm(a)` and so on.
fn signal(c: &mut Cursor, analysis: MeasuredAnalysis) -> Result<Signal, ParseError> {
    let line = c.line;
    let w = c.word("a signal such as v(out)")?;
    let is_signal = c.peek() == Some(&Tok::Open);
    let unsupported = || {
        err(
            line,
            format!("{w:?} is not a supported signal (use v(node), v(node,node) or i(element))"),
        )
    };
    let (is_voltage, suffix) = match (w.strip_prefix('v'), w.strip_prefix('i')) {
        (Some(s), _) if is_signal => (true, s),
        (_, Some(s)) if is_signal => (false, s),
        _ => return unsupported(),
    };
    let part = match suffix {
        "" => None,
        "m" => Some(Part::Magnitude),
        "p" => Some(Part::Phase),
        "r" => Some(Part::Real),
        "i" => Some(Part::Imaginary),
        "db" => Some(Part::Decibels),
        _ => return unsupported(),
    };
    match (analysis, part) {
        (MeasuredAnalysis::Ac, None) => {
            return err(
                line,
                format!(
                    "{w}(...) is complex in an AC analysis: use {w}m, {w}p, {w}r, {w}i or {w}db"
                ),
            )
        }
        (MeasuredAnalysis::Dc | MeasuredAnalysis::Tran, Some(_)) => {
            return err(
                line,
                format!("{w}(...) is only for .meas ac: use {}(...)", &w[..1]),
            )
        }
        _ => {}
    }
    c.expect(Tok::Open)?;
    let source = if is_voltage {
        let node = c.node("node name")?;
        let reference = if c.peek() == Some(&Tok::Close) {
            None
        } else {
            Some(c.node("reference node name")?).filter(|n| n != GROUND)
        };
        SignalSource::Voltage { node, reference }
    } else {
        SignalSource::Current(c.word("element name")?.to_owned())
    };
    c.expect(Tok::Close)?;
    Ok(Signal { source, part })
}

/// The `key=value` options that may follow a clause.
struct Options {
    val: Option<f64>,
    at: Option<f64>,
    edge: Edge,
    occurrence: Occurrence,
    window: Window,
}

/// Read `key=value` options up to `TARG` or the end of the card. Only the
/// `allowed` keys are taken, where `rise` stands for all three edges.
fn options(
    c: &mut Cursor,
    analysis: MeasuredAnalysis,
    allowed: &[&str],
) -> Result<Options, ParseError> {
    let line = c.line;
    let mut o = Options {
        val: None,
        at: None,
        edge: Edge::Cross,
        occurrence: Occurrence::Nth(1),
        window: Window::default(),
    };
    let mut td = None;
    let mut seen: Vec<&str> = Vec::new();
    while !c.at_end() && c.peek_word() != Some("targ") {
        let key = c.word("an option such as rise=1")?;
        let kind = match key {
            "fall" | "cross" => "rise",
            k => k,
        };
        if !allowed.contains(&kind) {
            return err(line, format!("{key:?} is not supported here"));
        }
        if seen.contains(&kind) {
            return err(
                line,
                if kind == "rise" {
                    "more than one of rise, fall and cross".to_owned()
                } else {
                    format!("{key} given twice")
                },
            );
        }
        seen.push(kind);
        c.expect(Tok::Eq)?;
        if kind == "rise" {
            o.edge = match key {
                "rise" => Edge::Rise,
                "fall" => Edge::Fall,
                _ => Edge::Cross,
            };
            o.occurrence = if c.peek_word() == Some("last") {
                c.pos += 1;
                Occurrence::Last
            } else {
                let n = c.value(key)?;
                if !(n >= 1.0 && n.fract() == 0.0 && n <= f64::from(u32::MAX)) {
                    return err(
                        line,
                        format!("{key} must be a positive integer or LAST, got {n}"),
                    );
                }
                Occurrence::Nth(n as u32)
            };
            continue;
        }
        let v = c.value(key)?;
        match key {
            "val" => o.val = Some(v),
            "at" => o.at = Some(v),
            "td" => td = Some(v),
            "from" => o.window.from = Some(v),
            "to" => o.window.to = Some(v),
            _ => unreachable!("every allowed key is handled"),
        }
    }
    if let (Some(from), Some(to)) = (o.window.from, o.window.to) {
        if from > to {
            // A sweep can run downwards, so its window may be written so too.
            if analysis != MeasuredAnalysis::Dc {
                return err(line, format!("from={from:e} is after to={to:e}"));
            }
            o.window = Window {
                from: Some(to),
                to: Some(from),
            };
        }
    }
    if let Some(td) = td {
        if analysis != MeasuredAnalysis::Tran {
            return err(line, "td is only for .meas tran");
        }
        o.window.from = Some(o.window.from.map_or(td, |f| f.max(td)));
    }
    Ok(o)
}

/// What follows `WHEN`: `sig=x` or `sig=sig`, then options.
fn when(c: &mut Cursor, analysis: MeasuredAnalysis) -> Result<Crossing, ParseError> {
    let measured = signal(c, analysis)?;
    c.expect(Tok::Eq)?;
    let level = match c.peek_word() {
        Some(w) if is_number(w) => Level::Value(c.value("the crossed value")?),
        Some(_) => Level::Signal(signal(c, analysis)?),
        None => {
            return err(
                c.line,
                format!("expected a value or a signal, found {}", describe(c.peek())),
            )
        }
    };
    let o = options(c, analysis, &["rise", "td", "from", "to"])?;
    Ok(Crossing {
        signal: measured,
        level,
        edge: o.edge,
        occurrence: o.occurrence,
        window: o.window,
    })
}

/// What follows `TRIG` or `TARG`: `AT=x`, or `sig VAL=x` and options.
fn trig_or_targ(c: &mut Cursor, analysis: MeasuredAnalysis) -> Result<Event, ParseError> {
    if c.peek_word() == Some("at") {
        let o = options(c, analysis, &["at"])?;
        return Ok(Event::At(o.at.expect("at was read")));
    }
    let signal = signal(c, analysis)?;
    let o = options(c, analysis, &["val", "rise", "td"])?;
    let Some(val) = o.val else {
        return err(c.line, format!("{signal} needs VAL=, the value it crosses"));
    };
    Ok(Event::Crossing(Crossing {
        signal,
        level: Level::Value(val),
        edge: o.edge,
        occurrence: o.occurrence,
        window: o.window,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse;

    const DECK: &str = "t\nV1 a 0 1\nR1 a b 1k\nR2 b 0 1k\n\
                        .tran 1u 1m\n.dc v1 0 1 0.1\n.ac dec 10 1 1k\n";

    fn meas(card: &str) -> Result<Measurement, ParseError> {
        parse(&format!("{DECK}{card}\n.end\n")).map(|mut n| n.measures.remove(0).what)
    }

    fn v(node: &str) -> Signal {
        Signal {
            source: SignalSource::Voltage {
                node: node.into(),
                reference: None,
            },
            part: None,
        }
    }

    fn crossing(signal: Signal, level: f64, edge: Edge, occurrence: Occurrence) -> Crossing {
        Crossing {
            signal,
            level: Level::Value(level),
            edge,
            occurrence,
            window: Window::default(),
        }
    }

    #[test]
    fn trig_targ() {
        let got =
            meas(".MEAS TRAN tr TRIG V(b) VAL=100m RISE=2 TD=1u\n+ TARG v(b) val = 0.9 fall=LAST")
                .unwrap();
        let mut trig = crossing(v("b"), 0.1, Edge::Rise, Occurrence::Nth(2));
        trig.window.from = Some(1e-6);
        assert_eq!(
            got,
            Measurement::Between {
                trig: Event::Crossing(trig),
                targ: Event::Crossing(crossing(v("b"), 0.9, Edge::Fall, Occurrence::Last)),
            }
        );
        assert_eq!(
            meas(".measure tran d trig at=1u targ at=3u").unwrap(),
            Measurement::Between {
                trig: Event::At(1e-6),
                targ: Event::At(3e-6)
            }
        );
    }

    #[test]
    fn when_and_find() {
        assert_eq!(
            meas(".meas tran x when v(b)=0.5").unwrap(),
            Measurement::When(crossing(v("b"), 0.5, Edge::Cross, Occurrence::Nth(1)))
        );
        let mut c = crossing(v("a"), 0.0, Edge::Fall, Occurrence::Nth(2));
        c.level = Level::Signal(v("b"));
        c.window = Window {
            from: Some(2e-6),
            to: Some(1e-3),
        };
        assert_eq!(
            meas(".meas tran x find i(V1) when v(a)=v(b) fall=2 from=2u to=1m td=1u").unwrap(),
            Measurement::Find {
                signal: Signal {
                    source: SignalSource::Current("v1".into()),
                    part: None
                },
                at: Event::Crossing(c)
            }
        );
        assert_eq!(
            meas(".meas tran x find v(a,gnd) at=2.5u").unwrap(),
            Measurement::Find {
                signal: v("a"),
                at: Event::At(2.5e-6)
            }
        );
    }

    #[test]
    fn statistics_and_windows() {
        for (name, statistic) in [
            ("avg", Statistic::Avg),
            ("rms", Statistic::Rms),
            ("min", Statistic::Min),
            ("max", Statistic::Max),
            ("pp", Statistic::PeakToPeak),
            ("integ", Statistic::Integral),
        ] {
            assert_eq!(
                meas(&format!(".meas tran x {name} v(b) from=1u")).unwrap(),
                Measurement::Over {
                    statistic,
                    signal: v("b"),
                    window: Window {
                        from: Some(1e-6),
                        to: None
                    }
                }
            );
        }
        // A DC window may be written downwards.
        match meas(".meas dc x avg v(b) from=1 to=0.5").unwrap() {
            Measurement::Over { window, .. } => {
                assert_eq!((window.from, window.to), (Some(0.5), Some(1.0)))
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn signals_and_their_names() {
        for (text, name) in [
            ("vm(b)", "vm(b)"),
            ("vdb(a,b)", "vdb(a,b)"),
            ("ip(v1)", "ip(v1)"),
        ] {
            match meas(&format!(".meas ac x max {text}")).unwrap() {
                Measurement::Over { signal, .. } => assert_eq!(signal.to_string(), name),
                other => panic!("{other:?}"),
            }
        }
        let n = parse(&format!("{DECK}.four 1k v(b) V(a,b) i(v1)\n")).unwrap();
        let four = &n.fouriers[0];
        assert_eq!((four.frequency, four.line), (1e3, 8));
        let names: Vec<String> = four.signals.iter().map(Signal::to_string).collect();
        assert_eq!(names, ["v(b)", "v(a)-v(b)", "i(v1)"]);
    }

    #[test]
    fn malformed_cards_are_line_numbered_errors() {
        for card in [
            ".meas",
            ".meas noise x max v(b)",
            ".meas tran x",
            ".meas tran x deriv v(b) at=1u",
            ".meas tran x max",
            ".meas tran x max b",
            ".meas tran x max p(b)",
            ".meas tran x max vm(b)",      // a complex part of a real signal
            ".meas ac x max v(b)",         // which part?
            ".meas ac x avg vp(b)",        // a phase wraps
            ".meas tran x max v(b) at=1u", // an option it doesn't take
            ".meas tran x max v(b) td=1u",
            ".meas tran x max v(b) from=2u to=1u",
            ".meas tran x max v(b) from=1u from=2u",
            ".meas tran x max v(b) from",
            ".meas tran x when v(b)",
            ".meas tran x when v(b)=",
            ".meas tran x when v(b)=0.5 rise=0",
            ".meas tran x when v(b)=0.5 rise=1.5",
            ".meas tran x when v(b)=0.5 rise=1 fall=1",
            ".meas dc x when v(b)=0.5 td=1",
            ".meas tran x find v(b)",
            ".meas tran x find v(b) at=1u from=0",
            ".meas tran x trig v(b) val=0.1",
            ".meas tran x trig v(b) rise=1 targ v(b) val=1",
            ".meas tran x trig v(b) val=0.1 targ v(b) val=1 targ v(b) val=2",
            ".meas tran x max v(b)\n+\n.meas tran x min v(b)", // name twice
            ".four",
            ".four 1k",
            ".four 0 v(b)",
            ".four v(b)",
            ".four 1k v(b) 10",
            ".four 1k vm(b)",
        ] {
            let e = parse(&format!("{DECK}{card}\n.end\n")).unwrap_err();
            assert!(e.line >= 8, "{card}: {e}");
        }
    }

    #[test]
    fn the_measured_analysis_must_be_there_once() {
        let base = "t\nV1 a 0 1\nR1 a 0 1k\n";
        for (cards, line) in [
            (".meas tran x max v(a)\n.op", 4),
            (".op\n.four 1k v(a)", 5),
            (".tran 1u 1m\n.tran 1u 2m\n.meas tran x max v(a)", 6),
        ] {
            let e = parse(&format!("{base}{cards}\n.end\n")).unwrap_err();
            assert_eq!(e.line, line, "{cards}: {e}");
        }
        // The analysis card may come after the measurement.
        assert!(parse(&format!("{base}.meas tran x max v(a)\n.tran 1u 1m\n")).is_ok());
    }
}
