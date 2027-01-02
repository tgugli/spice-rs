//! Error control of the transient run: whether a solved step is accurate
//! enough, and how long the next one, or another try at this one, may be
//! ([`Control::judge`]).
//!
//! - After each step the local truncation error of every device state
//!   variable ([`spice_devices::Reactive::states`]) is estimated from divided
//!   differences of the accepted points since the last breakpoint
//!   (`h^2 |y[3 points]|` for backward Euler, `h^3 / 2 |y[4 points]|` for
//!   trapezoidal, `h^2 (h + p)^2 / (2 h + p) |y[4 points]|` for Gear after a
//!   step of `p`, the leading error terms). Nothing from before a
//!   breakpoint is used: a state's derivative can jump at a corner (a state
//!   pinned to a driven node follows that node's slope). The first step
//!   after a breakpoint has too few points for an estimate of its own, so
//!   the second step checks it too, with the same curvature estimate and the
//!   first step's length, and if it was too long the run goes back to the breakpoint and retakes it
//!   shorter. A step whose error exceeds `LTE_RELTOL` of the state's
//!   reference (below), plus a small absolute floor, is rejected and retried
//!   with a smaller step; otherwise the next step is sized from the same
//!   estimate.
//! - The result is a list of samples that will be read by linear
//!   interpolation (as the acceptance tests and most plotting do), so a step
//!   is also accepted only if linear interpolation between its two points is
//!   accurate for every reported signal: the chord's error, `h^2 / 8 |x''|`
//!   with `x''` from the last three points of the segment, must stay within
//!   `INTERP_RELTOL` of the signal's reference. Integration error alone
//!   allows coarse steps where a non-state signal bends sharply, such as a
//!   current that switches on abruptly.
//! - The reference both checks measure a voltage's error against is shared by
//!   voltages of similar size ([`VoltageBins`]). Each is binned by its largest
//!   magnitude so far: up to `vrefmin` (0.5 V unless the netlist or
//!   [`crate::Options`] says otherwise), then up to 1, 2, 5, 10, 20, 50 V and
//!   so on. The reference is the largest magnitude in the bin, over every node
//!   voltage and voltage state; a voltage moves up a bin as it grows. Judged
//!   against its own size alone, a node that hasn't switched yet would have
//!   almost no scale, and its first microvolts of movement would force tiny
//!   steps on the whole circuit. A current's reference is its own largest
//!   magnitude so far: circuits' currents span too many decades for one
//!   minimum to suit them. So is a charge's.
//! - Where nothing damps it, the trapezoidal rule leaves an error in a
//!   capacitance's current alternating from step to step, however short they
//!   get, and with it the voltages that current makes. No step length meets
//!   the checks then. Where the worst error alternates and would shorten the
//!   next step, one short backward Euler step ends the ringing, and a new
//!   segment starts after it.
//! - A branch current that changes by as much over a step as over one several
//!   times longer around it jumps there, and no step length can interpolate
//!   it. Once such a step is down to `JUMP_RES` of the gap between two
//!   breakpoints (or of `tmax`), it is accepted, and a new segment starts
//!   after it.

use super::segment::{Rejected, Segment, State};
use super::Trial;
use crate::circuit::Circuit;
use crate::past::Logs;
use crate::{Engine, Options};
use spice_devices::{Method, Quantity};

/// Allowed local truncation error per step, relative to the state's
/// reference.
/// The acceptance tolerance is 2e-3 of full scale for the whole waveform;
/// errors from hundreds of steps add up, so each step gets far less.
///
/// This leaves out what adds up without limit: the phase lag of a circuit that
/// rings, which `ringing` takes out. That isn't perfect. What is left are the
/// first two periods, before a state's frequencies are known (up to 5e-4 of
/// the peak), and states that ring for very long at more than two frequencies
/// far apart. In 30 random networks of up to six tanks with Qs from 10 to
/// 3000, the median error is 7e-4 of the peak and the worst 2%, with no warning
/// (without the correction, 6.5e-3 and 12%).
const LTE_RELTOL: f64 = 1e-6;
/// Absolute floor of the allowed error, for states that stay near zero:
/// volts for voltage states, amps for current states.
const LTE_ABSTOL_V: f64 = 1e-9;
const LTE_ABSTOL_I: f64 = 1e-12;
/// The same for charges, C: 1 nV on 10 pF, small enough for the femtofarads
/// of an integrated transistor to stay under relative control.
const LTE_ABSTOL_Q: f64 = 1e-20;
/// Allowed error of linear interpolation between two accepted points,
/// relative to each reported signal's reference.
const INTERP_RELTOL: f64 = 1e-4;
/// Absolute floor of the allowed interpolation error: volts for node
/// voltages, amps for branch currents.
const INTERP_ABSTOL_V: f64 = 1e-9;
const INTERP_ABSTOL_I: f64 = 1e-12;
/// How much the step may grow after an accepted step, and shrink after a
/// rejected one.
const MAX_GROWTH: f64 = 2.0;
const MAX_SHRINK: f64 = 0.25;
/// A branch current jumps if its change over a step is still more than
/// `JUMP_KEPT` of what it was over one around it `JUMP_CUT` times as long.
/// What curves changes about in proportion to the step. (Where the jump is
/// close to the end of the step, little of it shows. So a smaller change
/// proves nothing before the step is `JUMP_CUT`² times as short.)
const JUMP_KEPT: f64 = 0.5;
const JUMP_CUT: f64 = 4.0;
/// Safety factor on the step predicted from the error estimate.
const SAFETY: f64 = 0.9;
/// The fast engine lets a step stand whose error is up to this many times what
/// is allowed, and only makes the next one shorter, as ngspice does. Most errors
/// that are too large are only just so, and taking those steps again would be a
/// tenth of the work.
const FAST_REJECT: f64 = 1.5;
/// The absolute floor of the allowed local truncation error of a state. (A charge
/// has another one, [`Control::floors`].)
fn lte_abstol(q: Quantity, options: &Options) -> f64 {
    match q {
        Quantity::Voltage => LTE_ABSTOL_V.min(options.vntol),
        Quantity::Current => LTE_ABSTOL_I.min(options.abstol),
        Quantity::Charge => LTE_ABSTOL_Q,
        // No error control: any error is allowed.
        Quantity::Untracked | Quantity::Kept => f64::INFINITY,
    }
}

/// Voltages binned by size, and the largest magnitude in each bin: the
/// reference that errors of the voltages in it are measured against.
struct VoltageBins {
    /// The upper edge of each bin, ascending: `vrefmin`, then 1, 2 and 5
    /// times powers of ten above it. The last bin has no upper edge in
    /// effect. Empty when binning is off (`vrefmin` = 0).
    edges: Vec<f64>,
    /// The largest magnitude in each bin.
    largest: Vec<f64>,
    /// The bin of each voltage of the last [`VoltageBins::fill`].
    bins: Vec<usize>,
}

impl VoltageBins {
    fn new(vrefmin: f64) -> VoltageBins {
        /// Rounding error doesn't move a 5 V signal out of the 5 V bin.
        const SLACK: f64 = 1.0 + 1e-9;
        let mut edges = Vec::new();
        if vrefmin > 0.0 {
            edges.push(vrefmin * SLACK);
            // From the absolute tolerance (below it the reference doesn't
            // matter) to far above any circuit's voltages.
            for decade in -9..=12 {
                for m in [1.0, 2.0, 5.0] {
                    let edge = m * 10f64.powi(decade) * SLACK;
                    if edge > vrefmin * SLACK * SLACK {
                        edges.push(edge);
                    }
                }
            }
        }
        VoltageBins {
            largest: vec![0.0; edges.len()],
            edges,
            bins: Vec::new(),
        }
    }

    /// The bin of a voltage whose largest magnitude so far is `peak`. It is
    /// most likely `guess`. (There must be bins.)
    fn bin(&self, peak: f64, guess: usize) -> usize {
        let edges = &self.edges[..];
        let last = edges.len() - 1;
        let above = guess == 0 || edges[guess - 1] < peak;
        if above && (peak <= edges[guess] || guess == last) {
            return guess;
        }
        edges.partition_point(|&e| e < peak).min(last)
    }

    /// Start over with the voltages whose largest magnitudes are `peaks`: the
    /// same voltages every time.
    fn fill(&mut self, peaks: impl Iterator<Item = f64>) {
        self.largest.fill(0.0);
        if self.edges.is_empty() {
            return;
        }
        for (k, peak) in peaks.enumerate() {
            if k == self.bins.len() {
                self.bins.push(0);
            }
            let b = self.bin(peak, self.bins[k]);
            self.bins[k] = b;
            self.largest[b] = self.largest[b].max(peak);
        }
    }

    /// The reference of voltage `k` of the last `fill`, whose largest
    /// magnitude so far is `peak`: the largest in its bin, or `peak` itself
    /// when binning is off.
    fn reference(&self, k: usize, peak: f64) -> f64 {
        self.bins.get(k).map_or(peak, |&b| self.largest[b])
    }
}

/// The most points a divided difference here takes.
const MAX_POINTS: usize = 4;

/// The divided difference `y[z0, ..., zm]` of the points `(ts, ys)`, at
/// distinct times; at most [`MAX_POINTS`] of them. (Computed in place: it
/// runs for every state and signal at every step.)
pub(super) fn divided_difference(z: &[f64], f: &[f64]) -> f64 {
    let m = z.len();
    assert!((2..=MAX_POINTS).contains(&m) && f.len() == m);
    let mut dd = [0.0; MAX_POINTS];
    for i in 0..m - 1 {
        dd[i] = (f[i + 1] - f[i]) / (z[i + 1] - z[i]);
    }
    for k in 2..m {
        for i in 0..m - k {
            dd[i] = (dd[i + 1] - dd[i]) / (z[i + k] - z[i]);
        }
    }
    dd[0]
}

/// [`divided_difference`] at the times `z`, for each of many signals: `f` has
/// the values of all of them at each time. They are left in `out`.
fn divided_differences<const M: usize>(z: [f64; M], f: [&[f64]; M], out: &mut Vec<f64>) {
    let n = f[0].len();
    let f = f.map(|f| &f[..n]);
    // (Lengths and times known beforehand let the compiler work on several
    // signals at a time.)
    let gaps: [[f64; M]; M] = std::array::from_fn(|k| {
        std::array::from_fn(|i| if i + k < M { z[i + k] - z[i] } else { 0.0 })
    });
    out.resize(n, 0.0);
    for (j, out) in out.iter_mut().enumerate() {
        let mut dd: [f64; M] = std::array::from_fn(|i| f[i][j]);
        for (k, gaps) in gaps.iter().enumerate().skip(1) {
            for i in 0..M - k {
                dd[i] = (dd[i + 1] - dd[i]) / gaps[i];
            }
        }
        *out = dd[0];
    }
}

/// Whether a signal has gone up and down with every one of its last steps,
/// about the straight line between them: how far each of its last three inner
/// points is off the line between its neighbours alternates in sign and is
/// of a similar size. (Next to a jump, one is much larger.) `points` are its
/// times and values, newest first.
fn zigzags(mut points: impl Iterator<Item = (f64, f64)>) -> bool {
    let mut next = || points.next();
    let (Some(a), Some(b), Some(c), Some(d), Some(e)) = (next(), next(), next(), next(), next())
    else {
        return false;
    };
    let off = |p: [(f64, f64); 3]| {
        let (t, y) = (p.map(|p| p.0), p.map(|p| p.1));
        divided_difference(&t, &y) * (t[0] - t[1]) * (t[1] - t[2])
    };
    let (x, y, z) = (off([a, b, c]), off([b, c, d]), off([c, d, e]));
    let size = [x, y, z].map(f64::abs);
    let (least, most) = (
        size.iter().copied().fold(f64::INFINITY, f64::min),
        size.iter().copied().fold(0.0, f64::max),
    );
    x * y < 0.0 && y * z < 0.0 && least > 0.2 * most
}

/// The larger of two errors. A NaN is worse than any number.
fn worse(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// What to do after a solved step.
pub(super) enum Verdict {
    /// The segment's first step was too long: go back to its start and take
    /// one of length `h`.
    GoBack { h: f64 },
    /// The trapezoidal rule is ringing, and shorter steps don't end it.
    Ringing,
    /// The step is not accurate enough: try one of length `h`.
    Retry { h: f64 },
    /// The step is good, and the next may be of length `h`. Where a branch
    /// current `jumps` over it, that starts a new segment.
    Accept { h: f64, jumps: bool },
}

/// Local truncation errors, as multiples of what is allowed.
struct Truncation {
    /// The largest of any state.
    ratio: f64,
    /// The state it belongs to, if it isn't zero.
    worst: Option<usize>,
    /// The largest in the segment's first step, if this is its second.
    first: f64,
}

/// The step control's settings, and the scale it measures voltages on.
pub(super) struct Control<'a> {
    c: &'a Circuit,
    lte_reltol: f64,
    /// Every reported unknown, node voltages first, and the absolute floor
    /// of its allowed interpolation error.
    reported: Vec<(usize, f64)>,
    /// The node voltages, then the voltage states.
    bins: VoltageBins,
    /// Which of the voltages in `bins` each state is, if it is one.
    state_bins: Vec<usize>,
    /// The smallest error that counts of each state: of a charge, what the smallest
    /// that counts of a voltage makes. A large capacitor that starts without a
    /// charge, when a current switches on, would need steps too short to take.
    floors: Vec<f64>,
    /// Every state in the solution that is being judged.
    states: Vec<f64>,
    /// How many times what is allowed an error has to be for the step to be
    /// taken again.
    rejects_above: f64,
    /// See [`Control::differences`].
    differences: Vec<f64>,
    /// The divided difference of each unknown over the last interval that
    /// [`Control::interpolation`] judged (kept for its memory).
    signal_differences: Vec<f64>,
}

impl<'a> Control<'a> {
    /// Control of a run that starts from solution `x`.
    pub(super) fn new(c: &'a Circuit, options: &Options, x: &[f64]) -> Control<'a> {
        let voltages = (0..c.u.nodes.len()).map(|i| (i, INTERP_ABSTOL_V));
        let currents = c.u.branches.iter().map(|&(_, k)| (k, INTERP_ABSTOL_I));
        let mut voltage_states = c.u.nodes.len()..;
        let state_bin = |q: &Quantity| match q {
            Quantity::Voltage => voltage_states.next().unwrap_or(usize::MAX),
            _ => usize::MAX,
        };
        let mut floors = Vec::new();
        for (r, _) in c.reactive() {
            r.capacitances(x, &mut floors);
        }
        for (floor, &q) in floors.iter_mut().zip(&c.states) {
            let volts = lte_abstol(Quantity::Voltage, options);
            *floor = (*floor * volts).max(lte_abstol(q, options));
        }
        Control {
            floors,
            state_bins: c.states.iter().map(state_bin).collect(),
            states: Vec::new(),
            differences: Vec::new(),
            signal_differences: Vec::new(),
            rejects_above: match options.engine {
                Engine::Checked => 1.0,
                Engine::Fast => FAST_REJECT,
            },
            c,
            lte_reltol: LTE_RELTOL.min(options.reltol),
            reported: voltages.chain(currents).collect(),
            bins: VoltageBins::new(options.vrefmin),
        }
    }

    /// Judge the solved step `trial` from the end of `segment`, where the
    /// run's state is `now`. A jump of a branch current is located to within
    /// `resolution`.
    pub(super) fn judge(
        &mut self,
        trial: &Trial,
        now: &State,
        segment: &mut Segment,
        logs: &Logs,
        resolution: f64,
    ) -> Verdict {
        let step = trial.step.h;
        self.states.clear();
        for (r, _) in self.c.reactive() {
            r.all_states(&trial.x, &mut self.states);
        }
        self.fill_bins(trial, now);
        let mut differences = std::mem::take(&mut self.differences);
        let truncation = self.truncation(trial, now, segment, &mut differences);
        self.differences = differences;
        // The delayed devices' records, once there are three points without
        // a corner between them.
        let (delayed, delayed_first) = if segment.len() >= 2 && !trial.event {
            logs.error(self.c, trial.step.t, &trial.x)
        } else {
            (0.0, 0.0)
        };

        // The errors of the segment's first step that only later ones show.
        let first = match segment.len() {
            2 => worse(truncation.first, delayed_first),
            3 if !trial.event && segment.first_step() > resolution => {
                self.second_step_currents(trial, now, segment)
            }
            _ => 0.0,
        };
        if first.is_nan() || first > 1.0 {
            let back = (SAFETY * first.powf(-0.5)).clamp(MAX_SHRINK, 1.0);
            let back = if back.is_nan() { MAX_SHRINK } else { back };
            return Verdict::GoBack {
                h: segment.first_step() * back,
            };
        }

        let (interp, worst_signal) = if segment.len() >= 2 && !trial.event {
            self.interpolation(trial, now, segment)
        } else {
            (0.0, None)
        };

        // The step that would have met every tolerance with the safety
        // margin, relative to this one.
        let mut factor = MAX_GROWTH;
        if truncation.ratio > 0.0 {
            let order = match trial.step.method {
                Method::BackwardEuler => 1.0,
                Method::Trapezoidal | Method::Gear2 { .. } => 2.0,
            };
            factor = SAFETY * truncation.ratio.powf(-1.0 / (order + 1.0));
        }
        for error in [interp, delayed] {
            if error > 0.0 {
                factor = factor.min(SAFETY * error.powf(-0.5));
            }
        }

        // Where nothing damps it, the trapezoidal rule leaves an error in a
        // capacitance's current as it is, but turns its sign every step,
        // however short, and with it that of whatever voltage the current
        // makes. Even within the tolerance, it can make every step shorter
        // than the last (`factor < 1`), for ever.
        let by_signal = worst_signal.filter(|_| interp > truncation.ratio);
        let zigzag = || match (by_signal, truncation.worst) {
            (Some(k), _) => zigzags(segment.points(trial.step.t, trial.x[k], |p| p.x[k])),
            (None, Some(j)) => zigzags(segment.points(trial.step.t, self.states[j], |p| p.y[j])),
            (None, None) => false,
        };
        if factor < 1.0 && zigzag() {
            return Verdict::Ringing;
        }

        let ratio = worse(worse(truncation.ratio, interp), delayed);
        // A branch current's interpolation error, if it is the one that
        // rejects the step.
        let current = by_signal.filter(|&k| k >= self.c.u.nodes.len());
        let jumps = match current {
            Some(k) if ratio > self.rejects_above && ratio == interp => {
                let change = (trial.x[k] - now.x[k]).abs();
                let this = Rejected {
                    current: k,
                    step,
                    end: trial.step.t,
                    change,
                };
                jumps(&mut segment.rejected, this) && step <= resolution
            }
            _ => false,
        };
        if ratio.is_nan() {
            Verdict::Retry {
                h: step * MAX_SHRINK,
            }
        } else if ratio > self.rejects_above && !jumps {
            Verdict::Retry {
                h: step * factor.clamp(MAX_SHRINK, 1.0),
            }
        } else {
            Verdict::Accept {
                h: step * factor.min(MAX_GROWTH),
                jumps,
            }
        }
    }

    /// Bin every voltage by its largest magnitude so far, this step
    /// included.
    fn fill_bins(&mut self, trial: &Trial, now: &State) {
        let c = self.c;
        let nodes = (0..c.u.nodes.len()).map(|k| trial.x[k].abs().max(now.peak[k]));
        let states = c
            .states
            .iter()
            .enumerate()
            .filter(|&(_, &q)| q == Quantity::Voltage)
            .map(|(j, _)| self.states[j].abs().max(now.state_peak[j]));
        self.bins.fill(nodes.chain(states));
    }

    /// The local truncation error of every state. The second step after a
    /// breakpoint also judges the first. `differences` is set to what
    /// [`Control::differences`] gives.
    fn truncation(
        &self,
        trial: &Trial,
        now: &State,
        segment: &Segment,
        differences: &mut Vec<f64>,
    ) -> Truncation {
        let c = self.c;
        let step = trial.step.h;
        let mut errors = Truncation {
            ratio: 0.0,
            worst: None,
            first: 0.0,
        };
        // The newest points of the segment before the new one; the first step
        // after a breakpoint has only one.
        let (t, new) = (trial.step.t, &self.states[..]);
        let mut old = segment.newest_first();
        let (Some(a), Some(b)) = (old.next(), old.next()) else {
            differences.clear();
            return errors;
        };
        // What a state's divided difference times this is its error.
        let scale = match trial.step.method {
            Method::BackwardEuler => step * step,
            Method::Trapezoidal => step * step * step / 2.0,
            Method::Gear2 { ratio } => {
                let p = step / ratio;
                step * step * (step + p) * (step + p) / (2.0 * step + p)
            }
        };
        if trial.step.method == Method::BackwardEuler {
            divided_differences([t, a.t, b.t], [new, &a.y, &b.y], differences);
        } else {
            let Some(c) = old.next() else {
                differences.clear();
                return errors;
            };
            let values = [new, &a.y, &b.y, &c.y];
            divided_differences([t, a.t, b.t, c.t], values, differences);
        }
        let first = (segment.len() == 2).then(|| segment.first_step());
        for (j, (&y_new, dd)) in new.iter().zip(&*differences).enumerate() {
            if !c.states[j].is_tracked() {
                continue;
            }
            let dd = dd.abs();
            let lte = scale * dd;
            let peak = y_new.abs().max(now.state_peak[j]);
            let reference = match c.states[j] {
                Quantity::Voltage => self.bins.reference(self.state_bins[j], peak),
                _ => peak,
            };
            let allowed = self.lte_reltol * reference + self.floors[j];
            if lte / allowed > errors.ratio {
                errors.ratio = lte / allowed;
                errors.worst = Some(j);
            }
            if let Some(h1) = first {
                errors.first = errors.first.max(h1 * h1 * dd / allowed);
            }
        }
        if trial.step.method == Method::BackwardEuler {
            differences.clear();
        }
        errors
    }

    /// The divided difference of each state that is tracked over the last step
    /// that was judged and the three points before it. Empty if there weren't
    /// three.
    pub(super) fn differences(&self) -> &[f64] {
        &self.differences
    }

    /// The second step's own interpolation error of the branch currents,
    /// which [`Control::interpolation`] leaves out, from the three points
    /// after the breakpoint: the segment's last two and the new one.
    fn second_step_currents(&self, trial: &Trial, now: &State, segment: &Segment) -> f64 {
        let [p0, p1] = segment.last_two().expect("the segment has three points");
        let mut worst: f64 = 0.0;
        for &(k, abstol) in &self.reported[self.c.u.nodes.len()..] {
            let x = [trial.x[k], p1.x[k], p0.x[k]];
            let dd = divided_difference(&[trial.step.t, p1.t, p0.t], &x);
            let err = (p1.t - p0.t) * (p1.t - p0.t) / 4.0 * dd.abs();
            let reference = trial.x[k].abs().max(now.peak[k]);
            worst = worst.max(err / (INTERP_RELTOL * reference + abstol));
        }
        worst
    }

    /// The largest interpolation error of the new interval, and the unknown
    /// it belongs to: from the second divided difference over the last three
    /// points of the segment (none yet right after a breakpoint, where a
    /// kink at a sample point is represented exactly anyway).
    fn interpolation(
        &mut self,
        trial: &Trial,
        now: &State,
        segment: &Segment,
    ) -> (f64, Option<usize>) {
        let nodes = self.c.u.nodes.len();
        let step = trial.step.h;
        let Some([p0, p1]) = segment.last_two() else {
            return (0.0, None);
        };
        // A source's corner makes the current of a capacitance jump, and
        // the breakpoint's own sample is from before it. The jump isn't
        // curvature, which would hold the second step to a hundredth of
        // the first. (The third step checks this one's currents.)
        let settled = match segment.len() {
            2 => &self.reported[..nodes],
            _ => &self.reported[..],
        };
        let times = [trial.step.t, p1.t, p0.t];
        let differences = &mut self.signal_differences;
        divided_differences(times, [&trial.x, &p1.x, &p0.x], differences);
        let (mut interp, mut worst): (f64, _) = (0.0, None);
        for &(k, abstol) in settled {
            let dd = differences[k];
            // x'' = 2 dd, and the chord's largest error is h^2/8 |x''|.
            let err = step * step / 4.0 * dd.abs();
            let peak = trial.x[k].abs().max(now.peak[k]);
            // Node voltages come before branch currents.
            let reference = if k >= nodes {
                peak
            } else {
                self.bins.reference(k, peak)
            };
            let err = err / (INTERP_RELTOL * reference + abstol);
            if err > interp || err.is_nan() {
                (interp, worst) = (err, Some(k));
            }
        }
        (interp, worst)
    }
}

/// Whether the branch current that rejects step `this` jumps in it, going
/// by the last rejected step around it. That one is kept in `rejected`, and
/// replaced where it says nothing about this one.
fn jumps(rejected: &mut Option<Rejected>, this: Rejected) -> bool {
    let around = rejected
        .as_ref()
        .filter(|r| r.current == this.current && this.end <= r.end);
    match around {
        Some(r) if r.step < JUMP_CUT * this.step => false,
        Some(r) if this.change > JUMP_KEPT * r.change => true,
        Some(r) if r.step < JUMP_CUT * JUMP_CUT * this.step => false,
        _ => {
            *rejected = Some(this);
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference of each of the voltages with these peaks.
    fn references(vrefmin: f64, peaks: &[f64]) -> Vec<f64> {
        let mut b = VoltageBins::new(vrefmin);
        // Where the voltages were before doesn't matter.
        for start in [0.0, 0.7, 1e30] {
            b.fill(peaks.iter().map(|_| start));
            b.fill(peaks.iter().copied());
            assert!(b.bins.iter().zip(peaks).all(|(&k, &p)| k == b.bin(p, 0)));
        }
        let of = |(k, &p)| b.reference(k, p);
        peaks.iter().enumerate().map(of).collect()
    }

    #[test]
    fn a_voltage_is_judged_against_the_largest_in_its_bin() {
        // 1 mV is the largest below 0.5 V, so it is the reference there.
        assert_eq!(
            references(
                0.5,
                &[0.0, 1e-6, 1e-3, 1.6, 1.8, 3.3, 5.000000000000001, 12.0]
            ),
            [
                1e-3,
                1e-3,
                1e-3,
                1.8,
                1.8,
                5.000000000000001,
                5.000000000000001,
                12.0
            ]
        );
        // Once the 1 mV signal has grown to 1.7 V it is in the 2 V bin, and
        // the 1 uV one is on its own.
        assert_eq!(
            references(0.5, &[0.0, 1e-6, 1.7, 1.8]),
            [1e-6, 1e-6, 1.8, 1.8]
        );
    }

    #[test]
    fn bin_edges_are_1_2_5_above_the_minimum() {
        // Two voltages share a bin exactly when no edge lies between them.
        for (vrefmin, a, b, same) in [
            (0.5, 0.01, 0.5, true),
            (0.5, 0.5, 0.51, false),
            (0.5, 0.51, 1.0, true),
            (0.5, 1.0, 1.01, false),
            (0.5, 2.0, 2.01, false),
            (0.5, 5.0, 5.01, false),
            (0.5, 21.0, 50.0, true),
            (0.5, 50.0, 51.0, false),
            (0.01, 0.01, 0.011, false),
            (0.01, 0.021, 0.05, true),
            (0.3, 0.2, 0.3, true),
            (0.3, 0.31, 0.5, true),
            (7.0, 1e-3, 7.0, true),
            (7.0, 7.1, 10.0, true),
        ] {
            let shared = references(vrefmin, &[a, b])[0] == b;
            assert_eq!(shared, same, "vrefmin {vrefmin}: {a} and {b}");
        }
        // 0 turns binning off.
        assert_eq!(references(0.0, &[1e-3, 0.0, 0.4]), [1e-3, 0.0, 0.4]);
    }

    #[test]
    fn differences_of_many_signals_are_those_of_each() {
        let t = [0.4, 0.3, 0.1, -0.2];
        let y: [Vec<f64>; 4] =
            std::array::from_fn(|i| (0..5).map(|j| (t[i] * j as f64).sin()).collect());
        let (mut all, mut first) = (Vec::new(), vec![1.0; 7]);
        divided_differences(t, y.each_ref().map(|y| &y[..]), &mut all);
        divided_differences([t[0], t[1], t[2]], [&y[0], &y[1], &y[2]], &mut first);
        for j in 0..5 {
            let of = y.each_ref().map(|y| y[j]);
            assert_eq!(all[j], divided_difference(&t, &of));
            assert_eq!(first[j], divided_difference(&t[..3], &of[..3]));
        }
    }

    #[test]
    fn a_nan_error_is_the_worst() {
        assert_eq!(worse(1.0, 2.0), 2.0);
        assert!(worse(f64::NAN, 2.0).is_nan());
        assert!(worse(2.0, f64::NAN).is_nan());
    }

    #[test]
    fn a_current_jumps_if_a_much_shorter_step_keeps_its_change() {
        let step = |step: f64, change: f64| Rejected {
            current: 3,
            step,
            end: 1.0 + step,
            change,
        };
        let mut rejected = None;
        // The first rejected step has nothing to be compared with, and one
        // half as long is too close to it.
        assert!(!jumps(&mut rejected, step(1.0, 1.0)));
        assert!(!jumps(&mut rejected, step(0.5, 1.0)));
        assert!(jumps(&mut rejected, step(0.25, 0.9)));
        // A smaller change proves nothing until the step is 16 times as
        // short. Then that step is the one to compare with.
        assert!(!jumps(&mut rejected, step(0.125, 0.4)));
        assert_eq!(rejected.as_ref().map(|r| r.step), Some(1.0));
        assert!(!jumps(&mut rejected, step(0.0625, 0.4)));
        assert_eq!(rejected.as_ref().map(|r| r.step), Some(0.0625));
        // Another current, or a step past the end of that one, starts over.
        let other = Rejected {
            current: 4,
            ..step(0.01, 0.4)
        };
        assert!(!jumps(&mut rejected, other));
        assert_eq!(rejected.as_ref().map(|r| r.current), Some(4));
    }
}
