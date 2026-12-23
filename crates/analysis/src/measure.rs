//! `.meas`: numbers read off an analysis's result.
//!
//! Every measurement treats the result as ngspice and this simulator's own
//! step control do: straight lines between its points. So positions,
//! values, averages and integrals are all exact for that polyline, and a
//! window's ends are interpolated rather than rounded to the nearest point.
//!
//! - A crossing is an interval that starts off the level and ends on it or
//!   past it, so a signal that reaches the level and stays, or starts on it,
//!   isn't counted again at every point. Its direction is as the analysis
//!   runs: rising means towards larger values as time, frequency or the
//!   sweep advances.
//! - `TRIG` and `TARG` are counted independently, each from the start of the
//!   result (or its `TD`), as in ngspice, so the difference can be negative.
//! - Averages and integrals run from the window's lower end to its upper,
//!   also when a DC sweep runs downwards.
//! - A phase is in radians, in `(-pi, pi]`, as ngspice's `vp()` is. The jump
//!   where it wraps isn't a crossing: between two points the phase takes the
//!   shorter way round, so a crossing of `-pi` is found where it happens. A
//!   crossed phase is a direction, so levels 2 pi apart are the same level.
//!   `MIN`, `MAX` and `PP` of a phase that wraps inside the window are errors.
//!
//! A measurement with no answer (a crossing that doesn't happen, a position
//! or window outside the result) is an error naming its line, not a missing
//! or made-up number. ngspice clips a window to the result; here that would
//! be, say, the average over half the time asked for.

use crate::circuit::Unknowns;
use crate::{AnalysisResult, SimError};
use num_complex::Complex64;
use spice_netlist::measure::{
    Crossing, Edge, Event, Level, Measure, MeasuredAnalysis, Measurement, Occurrence, Part, Signal,
    SignalSource, Statistic, Window,
};
use spice_netlist::{Netlist, GROUND};
use std::collections::BTreeMap;
use std::f64::consts::PI;

/// How far outside the result a position may be, relative to the result's
/// span, and still count as its end: rounding, as when a sweep to 1 ends at
/// 0.9999999999999999.
pub(crate) const END_SLACK: f64 = 1e-9;

/// The `.meas` results, in card order (`spice-rs` reports them as one row).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Measurements {
    /// Each measurement's name and value.
    pub values: Vec<(String, f64)>,
}

impl Measurements {
    /// The measurement called `name` (lowercase).
    pub fn get(&self, name: &str) -> Option<f64> {
        self.values.iter().find(|(n, _)| n == name).map(|&(_, v)| v)
    }
}

/// Check, before anything is simulated, that every signal the `.meas` and
/// `.four` cards name exists.
pub(crate) fn check_signals(netlist: &Netlist, u: &Unknowns) -> Result<(), SimError> {
    let measured = netlist
        .measures
        .iter()
        .flat_map(|m| m.signals().into_iter().map(|s| (m.line, s)));
    let transformed = netlist
        .fouriers
        .iter()
        .flat_map(|f| f.signals.iter().map(|s| (f.line, s)));
    for (line, s) in measured.chain(transformed) {
        let missing = match &s.source {
            SignalSource::Voltage { node, reference } => std::iter::once(node)
                .chain(reference)
                .find(|n| *n != GROUND && !u.nodes.contains(n))
                .map(|n| format!("there is no node {n}")),
            SignalSource::Current(e) => (!u.branches.iter().any(|(b, _)| b == e))
                .then(|| format!("{e} has no reported current (voltage sources and inductors do)")),
        };
        if let Some(message) = missing {
            return Err(SimError::Netlist {
                line,
                message: format!("{s}: {message}"),
            });
        }
    }
    Ok(())
}

/// Every `.meas` card's value, from the results of the netlist's analyses
/// (in card order).
pub(crate) fn run(netlist: &Netlist, results: &[AnalysisResult]) -> Result<Measurements, SimError> {
    let mut values = Vec::with_capacity(netlist.measures.len());
    for m in &netlist.measures {
        let value = measure(m, results).and_then(|v| {
            if v.is_finite() {
                Ok(v)
            } else {
                Err(format!("the result is {v}, not a finite number"))
            }
        });
        match value {
            Ok(v) => values.push((m.name.clone(), v)),
            Err(e) => {
                return Err(SimError::Netlist {
                    line: m.line,
                    message: format!(".meas {} {}: {e}", m.analysis.name(), m.name),
                })
            }
        }
    }
    Ok(Measurements { values })
}

fn measure(m: &Measure, results: &[AnalysisResult]) -> Result<f64, String> {
    // The parser checked that the netlist has exactly one.
    let result = results
        .iter()
        .find(|r| {
            matches!(
                (m.analysis, r),
                (MeasuredAnalysis::Dc, AnalysisResult::Dc(_))
                    | (MeasuredAnalysis::Tran, AnalysisResult::Tran(_))
                    | (MeasuredAnalysis::Ac, AnalysisResult::Ac(_))
            )
        })
        .ok_or_else(|| format!("there is no .{} result", m.analysis.name()))?;
    let scale = Scale::new(result)?;
    let position = |e: &Event| match e {
        Event::At(x) => scale.position(*x),
        Event::Crossing(c) => crossing(&scale, result, c),
    };
    match &m.what {
        Measurement::Between { trig, targ } => {
            let trig = position(trig).map_err(|e| format!("TRIG: {e}"))?;
            let targ = position(targ).map_err(|e| format!("TARG: {e}"))?;
            Ok(targ - trig)
        }
        Measurement::When(c) => crossing(&scale, result, c),
        Measurement::Find { signal, at } => {
            let wraps = signal.part == Some(Part::Phase);
            Ok(scale.value_at(&samples(result, signal)?, position(at)?, wraps))
        }
        Measurement::Over {
            statistic,
            signal,
            window,
        } => {
            let wraps = signal.part == Some(Part::Phase);
            over(&scale, &samples(result, signal)?, *statistic, window, wraps)
        }
    }
}

/// An analysis's scale: the time, frequency or swept value of each point.
struct Scale<'a> {
    x: &'a [f64],
}

impl<'a> Scale<'a> {
    fn new(result: &'a AnalysisResult) -> Result<Scale<'a>, String> {
        let x: &[f64] = match result {
            AnalysisResult::Tran(w) => &w.time,
            AnalysisResult::Dc(s) => &s.values,
            AnalysisResult::Ac(s) => &s.freq,
            _ => return Err("this analysis can't be measured".into()),
        };
        if x.is_empty() {
            return Err("the analysis has no points".into());
        }
        // Only a nested sweep repeats a value (its inner sweep may be a single
        // point); a transient may have two points at one time.
        let repeats = matches!(result, AnalysisResult::Dc(_)) && x.windows(2).any(|w| w[0] == w[1]);
        let one_way = x.windows(2).all(|w| w[0] <= w[1]) || x.windows(2).all(|w| w[0] >= w[1]);
        if repeats || !one_way {
            return Err("the sweep doesn't run in one direction (a nested sweep?)".into());
        }
        Ok(Scale { x })
    }

    /// The lowest and highest position.
    fn ends(&self) -> (f64, f64) {
        let (a, b) = (self.x[0], self.x[self.x.len() - 1]);
        (a.min(b), a.max(b))
    }

    /// `x`, if it is inside the result, or its end if `x` is just outside by
    /// rounding (see [`END_SLACK`]).
    fn position(&self, x: f64) -> Result<f64, String> {
        let (lo, hi) = self.ends();
        let slack = END_SLACK * (hi - lo).max(lo.abs()).max(hi.abs());
        if x < lo - slack || x > hi + slack {
            return Err(format!(
                "{x:e} is outside the analysis, which runs from {lo:e} to {hi:e}"
            ));
        }
        Ok(x.clamp(lo, hi))
    }

    /// The signal `y` at position `x`, which is inside the result.
    fn value_at(&self, y: &[f64], x: f64, wraps: bool) -> f64 {
        let up = self.x[0] <= self.x[self.x.len() - 1];
        // The first point at or past x.
        let i = self
            .x
            .partition_point(|&p| if up { p < x } else { p > x })
            .min(self.x.len() - 1);
        if i == 0 || self.x[i] == x {
            return y[i];
        }
        let (x0, x1) = (self.x[i - 1], self.x[i]);
        let step = y[i] - y[i - 1];
        let r = (x - x0) / (x1 - x0);
        if wraps {
            principal(y[i - 1] + r * principal(step))
        } else {
            y[i - 1] + r * step
        }
    }
}

/// `angle` in `(-pi, pi]`.
fn principal(angle: f64) -> f64 {
    if angle > -PI && angle <= PI {
        return angle; // exactly, whatever its sign
    }
    let a = angle.rem_euclid(2.0 * PI);
    if a > PI {
        a - 2.0 * PI
    } else {
        a
    }
}

/// The signal at every point of the result.
pub(crate) fn samples(result: &AnalysisResult, s: &Signal) -> Result<Vec<f64>, String> {
    match (result, s.part) {
        (AnalysisResult::Tran(w), None) => {
            source(&w.voltages, &w.currents, w.time.len(), s, 0.0, |a, b| a - b)
        }
        (AnalysisResult::Dc(d), None) => {
            source(&d.voltages, &d.currents, d.values.len(), s, 0.0, |a, b| {
                a - b
            })
        }
        (AnalysisResult::Ac(a), Some(part)) => {
            let zero = Complex64::new(0.0, 0.0);
            let z = source(&a.voltages, &a.currents, a.freq.len(), s, zero, |a, b| {
                a - b
            })?;
            Ok(z.into_iter()
                .map(|z| match part {
                    Part::Magnitude => z.norm(),
                    Part::Phase => z.arg(),
                    Part::Real => z.re,
                    Part::Imaginary => z.im,
                    Part::Decibels => 20.0 * z.norm().log10(),
                })
                .collect())
        }
        _ => Err(format!("{s} can't be read from this analysis")),
    }
}

fn source<T: Copy>(
    voltages: &BTreeMap<String, Vec<T>>,
    currents: &BTreeMap<String, Vec<T>>,
    points: usize,
    s: &Signal,
    zero: T,
    minus: fn(T, T) -> T,
) -> Result<Vec<T>, String> {
    let missing = || format!("the analysis has no signal {s}");
    let voltage = |n: &str| {
        if n == GROUND {
            Ok(vec![zero; points])
        } else {
            voltages.get(n).cloned().ok_or_else(missing)
        }
    };
    let y = match &s.source {
        SignalSource::Current(e) => currents.get(e).cloned().ok_or_else(missing)?,
        SignalSource::Voltage {
            node,
            reference: None,
        } => voltage(node)?,
        SignalSource::Voltage {
            node,
            reference: Some(r),
        } => {
            let (a, b) = (voltage(node)?, voltage(r)?);
            a.into_iter().zip(b).map(|(a, b)| minus(a, b)).collect()
        }
    };
    if y.len() == points {
        Ok(y)
    } else {
        Err(format!("{s} has {} points, not {points}", y.len()))
    }
}

/// The position of the crossing `c` asks for.
fn crossing(scale: &Scale, result: &AnalysisResult, c: &Crossing) -> Result<f64, String> {
    let mut d = samples(result, &c.signal)?;
    let mut wraps = c.signal.part == Some(Part::Phase);
    let level = match &c.level {
        Level::Value(v) => {
            d.iter_mut().for_each(|y| *y -= v);
            format!("{v:e}")
        }
        Level::Signal(s) => {
            wraps |= s.part == Some(Part::Phase);
            for (y, level) in d.iter_mut().zip(samples(result, s)?) {
                *y -= level;
            }
            s.to_string()
        }
    };
    let inside =
        |x: f64| c.window.from.is_none_or(|from| x >= from) && c.window.to.is_none_or(|to| x <= to);
    let mut count: u32 = 0;
    let mut last = None;
    for (x, d) in scale.x.windows(2).zip(d.windows(2)) {
        let (d0, d1) = if wraps {
            // d1 is the next interval's d0, plus whole turns to follow on
            // from this one: the two intervals must agree, to the last bit,
            // on which side of the level the point between them is.
            let (d0, next) = (principal(d[0]), principal(d[1]));
            let turns = ((d0 + principal(d[1] - d[0]) - next) / (2.0 * PI)).round();
            (d0, next + turns * 2.0 * PI)
        } else {
            (d[0], d[1])
        };
        let edge = if d0 < 0.0 && d1 >= 0.0 {
            Edge::Rise
        } else if d0 > 0.0 && d1 <= 0.0 {
            Edge::Fall
        } else {
            continue;
        };
        let at = x[0] + d0 / (d0 - d1) * (x[1] - x[0]);
        if (c.edge != Edge::Cross && c.edge != edge) || !inside(at) {
            continue;
        }
        count += 1;
        last = Some(at);
        if c.occurrence == Occurrence::Nth(count) {
            return Ok(at);
        }
    }
    let direction = match c.edge {
        Edge::Rise => "rises through",
        Edge::Fall => "falls through",
        Edge::Cross => "crosses",
    };
    match (c.occurrence, last) {
        (Occurrence::Last, Some(at)) => Ok(at),
        (Occurrence::Last, None) => Err(format!("{} never {direction} {level}", c.signal)),
        (Occurrence::Nth(n), _) => Err(format!(
            "{} {direction} {level} {count} times, not {n}",
            c.signal
        )),
    }
}

/// A statistic of the signal `y` over `window`.
fn over(
    scale: &Scale,
    y: &[f64],
    statistic: Statistic,
    window: &Window,
    wraps: bool,
) -> Result<f64, String> {
    let (lo, hi) = scale.ends();
    let from = window.from.map_or(Ok(lo), |x| scale.position(x))?;
    let to = window.to.map_or(Ok(hi), |x| scale.position(x))?;
    // The polyline inside the window, with its ends interpolated.
    let mut points = vec![(from, scale.value_at(y, from, wraps))];
    points.extend(
        scale
            .x
            .iter()
            .copied()
            .zip(y.iter().copied())
            .filter(|&(x, _)| x >= from && x <= to),
    );
    if scale.x[0] > scale.x[scale.x.len() - 1] {
        points[1..].reverse();
    }
    points.push((to, scale.value_at(y, to, wraps)));

    if wraps && points.windows(2).any(|p| (p[1].1 - p[0].1).abs() > PI) {
        return Err(format!(
            "the phase wraps at pi between {from:e} and {to:e}, so its extremes there \
             mean nothing: use a window without the wrap"
        ));
    }

    let min = points.iter().fold(f64::INFINITY, |m, p| m.min(p.1));
    let max = points.iter().fold(f64::NEG_INFINITY, |m, p| m.max(p.1));
    // Exact for straight lines: the mean of f over a segment, times its width.
    let integral = |mean: fn(f64, f64) -> f64| -> f64 {
        points
            .windows(2)
            .map(|p| mean(p[0].1, p[1].1) * (p[1].0 - p[0].0))
            .sum()
    };
    let width = || {
        if to > from {
            Ok(to - from)
        } else {
            Err(format!("the window from {from:e} to {to:e} is empty"))
        }
    };
    let mean = |a: f64, b: f64| 0.5 * (a + b);
    let mean_square = |a: f64, b: f64| (a * a + a * b + b * b) / 3.0;
    Ok(match statistic {
        Statistic::Min => min,
        Statistic::Max => max,
        Statistic::PeakToPeak => max - min,
        Statistic::Integral => integral(mean),
        Statistic::Avg => integral(mean) / width()?,
        Statistic::Rms => (integral(mean_square) / width()?).sqrt(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AcSweep, DcSweep, Waveform};

    /// `card`, measured on `result` with nodes `a` and `b` (or its error).
    fn on(result: &AnalysisResult, card: &str) -> Result<f64, String> {
        let netlist = spice_netlist::parse(&format!(
            "t\nV1 a 0 1\nR1 a b 1k\nR2 b 0 1k\n.tran 1 4\n.dc v1 0 1 1\n.ac dec 1 1 10\n{card}\n"
        ))
        .unwrap();
        match run(&netlist, std::slice::from_ref(result)) {
            Ok(m) => Ok(m.values[0].1),
            Err(e) => Err(e.to_string()),
        }
    }

    fn tran(time: &[f64], a: &[f64]) -> AnalysisResult {
        AnalysisResult::Tran(Waveform {
            time: time.to_vec(),
            voltages: BTreeMap::from([("a".into(), a.to_vec()), ("b".into(), vec![1.0; a.len()])]),
            currents: BTreeMap::from([("v1".into(), a.iter().map(|v| -v).collect())]),
        })
    }

    #[track_caller]
    fn close(got: Result<f64, String>, want: f64) {
        let got = got.unwrap();
        assert!((got - want).abs() <= 1e-12, "got {got}, expected {want}");
    }

    /// 0 to 4 and back, twice: slopes of 4 per unit time.
    fn triangle() -> AnalysisResult {
        tran(&[0.0, 1.0, 2.0, 3.0, 4.0], &[0.0, 4.0, 0.0, 4.0, 0.0])
    }

    #[test]
    fn crossings_count_by_direction_and_window() {
        let w = triangle();
        for (options, want) in [
            ("", 0.25),
            ("rise=1", 0.25),
            ("rise=2", 2.25),
            ("rise=last", 2.25),
            ("fall=1", 1.75),
            ("fall=last", 3.75),
            ("cross=3", 2.25),
            ("cross=last", 3.75),
            ("rise=1 td=0.5", 2.25),
            ("cross=1 from=0.25", 0.25),
            ("cross=last to=2", 1.75),
        ] {
            close(on(&w, &format!(".meas tran x when v(a)=1 {options}")), want);
        }
        close(on(&w, ".meas tran x when v(a)=v(b) fall=1"), 1.75);
        close(on(&w, ".meas tran x when i(v1)=-1 fall=1"), 0.25);
        close(on(&w, ".meas tran x when v(a,b)=0 rise=2"), 2.25);
        let e = on(&w, ".meas tran x when v(a)=1 rise=3").unwrap_err();
        assert!(e.contains("2 times, not 3") && e.contains("line 8"), "{e}");
        let e = on(&w, ".meas tran x when v(a)=5 fall=last").unwrap_err();
        assert!(e.contains("never falls"), "{e}");
    }

    #[test]
    fn touching_or_resting_on_the_level_counts_once() {
        // Reaches 1, rests there, dips and returns, then goes on up.
        let w = tran(
            &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            &[0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 2.0],
        );
        close(on(&w, ".meas tran x when v(a)=1 cross=1"), 1.0);
        close(on(&w, ".meas tran x when v(a)=1 cross=2"), 4.0);
        assert!(on(&w, ".meas tran x when v(a)=1 cross=3").is_err());
        assert!(on(&w, ".meas tran x when v(a)=1 fall=1").is_err());
        // Starting on the level isn't a crossing.
        close(on(&triangle(), ".meas tran x when v(a)=0"), 2.0);
        // A step in zero time (two points at one time) crosses there.
        let w = tran(&[0.0, 1.0, 1.0, 2.0], &[0.0, 0.0, 2.0, 2.0]);
        close(on(&w, ".meas tran x when v(a)=1 rise=1"), 1.0);
    }

    #[test]
    fn delays_and_values() {
        let w = triangle();
        close(
            on(
                &w,
                ".meas tran x trig v(a) val=1 rise=1 targ v(a) val=3 rise=1",
            ),
            0.5,
        );
        // Counted independently, so a target before its trigger is negative.
        close(
            on(
                &w,
                ".meas tran x trig v(a) val=1 fall=1 targ v(a) val=1 rise=1",
            ),
            -1.5,
        );
        close(
            on(&w, ".meas tran x trig at=0.5 targ v(a) val=1 fall=1"),
            1.25,
        );
        close(on(&w, ".meas tran x find v(a) at=1.25"), 3.0);
        close(on(&w, ".meas tran x find v(a) at=4"), 0.0);
        close(on(&w, ".meas tran x find v(a) at=0"), 0.0);
        close(on(&w, ".meas tran x find i(v1) when v(a)=2 fall=1"), -2.0);
        let e = on(&w, ".meas tran x find v(a) at=4.1").unwrap_err();
        assert!(e.contains("outside the analysis"), "{e}");
    }

    #[test]
    fn statistics_are_exact_for_straight_lines() {
        let w = triangle();
        close(on(&w, ".meas tran x avg v(a)"), 2.0);
        close(on(&w, ".meas tran x integ v(a)"), 8.0);
        close(on(&w, ".meas tran x rms v(a)"), (16.0f64 / 3.0).sqrt());
        close(on(&w, ".meas tran x pp v(a)"), 4.0);
        // Window ends between points are interpolated.
        close(on(&w, ".meas tran x max v(a) from=0.25 to=0.5"), 2.0);
        close(on(&w, ".meas tran x min v(a) from=0.25 to=0.5"), 1.0);
        close(on(&w, ".meas tran x avg v(a) from=0.25 to=0.5"), 1.5);
        close(on(&w, ".meas tran x integ v(a) from=0.5 to=1.5"), 3.0);
        close(on(&w, ".meas tran x max v(a) from=0.5 to=0.5"), 2.0);
        assert!(on(&w, ".meas tran x avg v(a) from=0.5 to=0.5").is_err());
        // Half the window asked for isn't the answer.
        assert!(on(&w, ".meas tran x avg v(a) from=3 to=5").is_err());
    }

    #[test]
    fn dc_sweeps_measure_the_same_in_both_directions() {
        let up = DcSweep {
            source: "v1".into(),
            values: vec![-1.0, 0.0, 1.0, 2.0],
            voltages: BTreeMap::from([("a".into(), vec![1.0, 0.0, 3.0, 3.0])]),
            currents: BTreeMap::new(),
        };
        let mut down = up.clone();
        down.values.reverse();
        down.voltages.get_mut("a").unwrap().reverse();
        for s in [up, down.clone()] {
            let s = AnalysisResult::Dc(s);
            close(on(&s, ".meas dc x find v(a) at=0.5"), 1.5);
            close(on(&s, ".meas dc x integ v(a)"), 5.0);
            close(on(&s, ".meas dc x avg v(a) from=0 to=1"), 1.5);
            close(on(&s, ".meas dc x min v(a) from=2 to=0.5"), 1.5);
        }
        // The direction of a crossing is the sweep's.
        let down = AnalysisResult::Dc(down);
        close(on(&down, ".meas dc x when v(a)=1.5 fall=1"), 0.5);
        // A nested sweep repeats its scale, also when the inner is one point.
        for values in [vec![0.0, 1.0, 0.0, 1.0], vec![1.0; 4]] {
            let nested = AnalysisResult::Dc(DcSweep {
                values,
                voltages: BTreeMap::from([("a".into(), vec![0.0; 4])]),
                ..DcSweep::default()
            });
            assert!(on(&nested, ".meas dc x max v(a)").is_err());
        }
    }

    #[test]
    fn ac_parts_and_phase_wrapping() {
        let z = |degrees: f64| Complex64::from_polar(2.0, degrees.to_radians());
        // The phase falls through -180 degrees halfway from -170 to 170.
        let s = AnalysisResult::Ac(AcSweep {
            freq: vec![1.0, 2.0, 3.0, 4.0],
            voltages: BTreeMap::from([("a".into(), vec![z(-90.0), z(-170.0), z(170.0), z(90.0)])]),
            currents: BTreeMap::new(),
        });
        close(on(&s, ".meas ac x max vm(a)"), 2.0);
        close(on(&s, ".meas ac x max vdb(a)"), 20.0 * 2f64.log10());
        close(on(&s, ".meas ac x find vi(a) at=1"), -2.0);
        close(on(&s, ".meas ac x find vr(a) at=1"), 0.0);
        close(on(&s, ".meas ac x find vp(a) at=1"), -PI / 2.0);
        let pi = std::f64::consts::PI;
        close(on(&s, &format!(".meas ac x when vp(a)=-{pi} fall=1")), 2.5);
        close(on(&s, &format!(".meas ac x when vp(a)={pi} fall=1")), 2.5);
        // The jump from -170 to 170 isn't a crossing of 0.
        assert!(on(&s, ".meas ac x when vp(a)=0").is_err());
        let near = on(&s, ".meas ac x find vp(a) at=2.25").unwrap();
        assert!((near - (-175f64).to_radians()).abs() < 1e-12, "{near}");
    }

    fn phases(at: &[(f64, f64)]) -> AnalysisResult {
        AnalysisResult::Ac(AcSweep {
            freq: at.iter().map(|p| p.0).collect(),
            voltages: BTreeMap::from([(
                "a".into(),
                at.iter().map(|p| Complex64::from_polar(1.0, p.1)).collect(),
            )]),
            currents: BTreeMap::new(),
        })
    }

    #[test]
    fn a_phase_crossing_on_a_point_counts_once() {
        for level in [0.0, 1.0, -PI, PI] {
            for i in 1..=300 {
                let t = (0.005 * f64::from(i)).atan();
                let s = phases(&[(1.0, level + t), (2.0, level), (3.0, level - t)]);
                close(
                    on(&s, &format!(".meas ac x when vp(a)={level} fall=last")),
                    2.0,
                );
                let twice = on(&s, &format!(".meas ac x when vp(a)={level} cross=2"));
                assert!(twice.is_err(), "level {level}, t {t}: {twice:?}");
            }
        }
        // Levels a turn apart are one level.
        let s = phases(&[(1.0, -2.0), (2.0, -2.5)]);
        close(
            on(&s, &format!(".meas ac x when vp(a)={}", 2.0 * PI - 2.25)),
            1.5,
        );
    }

    #[test]
    fn extremes_of_a_phase_near_its_wrap() {
        // Falls by 0.2 a point, through -pi halfway between 2 and 3.
        let s = phases(&[
            (1.0, 0.3 - PI),
            (2.0, 0.1 - PI),
            (3.0, PI - 0.1),
            (4.0, PI - 0.3),
        ]);
        // A window ending inside the wrapping interval, on either side of it.
        close(on(&s, ".meas ac x min vp(a) from=1 to=2.25"), 0.05 - PI);
        close(on(&s, ".meas ac x max vp(a) from=2.75 to=4"), PI - 0.05);
        close(on(&s, ".meas ac x pp vp(a) from=2.75 to=3.5"), 0.15);
        for what in ["min", "max", "pp"] {
            let e = on(&s, &format!(".meas ac x {what} vp(a)")).unwrap_err();
            assert!(e.contains("wraps"), "{e}");
            assert!(on(&s, &format!(".meas ac x {what} vp(a) from=2.25 to=2.75")).is_err());
        }
    }

    #[test]
    fn a_result_that_is_not_finite_is_an_error() {
        let s = AnalysisResult::Ac(AcSweep {
            freq: vec![1.0, 2.0],
            voltages: BTreeMap::from([("a".into(), vec![Complex64::new(0.0, 0.0); 2])]),
            currents: BTreeMap::new(),
        });
        let e = on(&s, ".meas ac x max vdb(a)").unwrap_err();
        assert!(e.contains("not a finite number"), "{e}");
    }

    #[test]
    fn unknown_signals_are_refused_before_simulating() {
        for (card, want) in [
            (".meas tran x max v(c)", "no node c"),
            (".meas tran x find v(b) when v(b)=v(c)", "no node c"),
            (".meas tran x trig at=0 targ i(r1) val=1", "r1 has no"),
            (".four 1k v(b,c)", "no node c"),
        ] {
            let n = spice_netlist::parse(&format!(
                "t\nV1 a 0 1\nR1 a b 1k\nR2 b 0 1k\n.tran 1u 1m\n{card}\n"
            ))
            .unwrap();
            match crate::run(&n) {
                Err(SimError::Netlist { line: 6, message }) => {
                    assert!(message.contains(want), "{card}: {message}")
                }
                other => panic!("{card}: {other:?}"),
            }
        }
    }
}
