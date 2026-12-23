//! Transient analysis (`.tran`).
//!
//! The run starts from its own operating point, computed in DC mode
//! [`spice_devices::DcMode::TranOp`] (ngspice's MODETRANOP: every input at
//! its value at t = 0), or from initial conditions (see the `initial`
//! module), and steps to `tstop`, which it hits exactly. With `tstart`, the
//! run still starts at 0, but the result starts at `tstart`. Each
//! step has every device stamp its companion model for the step
//! ([`spice_devices::Device::tran_linear`]) and solves the resulting
//! circuit with Newton-Raphson, as at the operating point but without node
//! damping (as in ngspice). Newton starts from the straight line through
//! the segment's last two accepted points, extended to the new time (from
//! the last point alone right after a breakpoint, where slopes can jump):
//! a better first guess saves iterations, and the convergence test, not the
//! guess, decides the answer.
//!
//! Step control:
//! - Every device's corner ([`spice_devices::Device::breakpoints`]) is a
//!   breakpoint, hit exactly. The first two steps of the run and after each
//!   breakpoint use backward Euler, whose damping keeps the trapezoidal rule
//!   from ringing on the corner; every other step is trapezoidal, or
//!   second-order Gear with `.options method=gear`. With `maxord=1` every
//!   step is backward Euler. A `maxord` above 2 is met by order 2: it is a
//!   bound, and the error control, not the order, sets the accuracy. The
//!   trapezoidal rule carries each state's derivative from step to step, and
//!   flips the sign of an error in it every time without damping it: where
//!   nothing else pins the derivative (a loop of capacitances through
//!   sources) the currents ring by as much as the first derivative is off.
//!   Backward Euler's is only first-order accurate, so the second step's
//!   is corrected to second order before the trapezoidal rule takes over.
//! - Where a source jumps ([`spice_devices::Corner::jump`]), the run lands
//!   on the breakpoint with the value from before the jump, then crosses it
//!   in a step too short to see (`initial::settle`) and starts the next
//!   segment from there. No error check sees the jump: no step length
//!   could make it smooth. Where a source starts to curve, the first step
//!   is limited to what the source asks for, since the checks below can't
//!   judge it from one point.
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
//! - A step in which a device changes discretely (a switch turning on or
//!   off, [`spice_devices::Nonlinear::discrete_change`]) is retaken at half
//!   the length until it is at most `EVENT_RES` of `tmax`, which locates
//!   the change in time; that step is accepted without the interpolation
//!   check (a switched signal jumps across it), and its end point starts a
//!   new segment, as a breakpoint does.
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
//! - Steps never exceed `tmax` (default `min(tstep, (tstop - tstart) / 50)`,
//!   as ngspice).
//! - A device with a delay ([`spice_devices::Delayed`], a transmission line)
//!   gets everything it recorded at each accepted point. Steps are at most
//!   half of its delay. A corner at one of its ports comes back out at the
//!   other one a delay later, so once the step after a breakpoint shows that
//!   something it records did change slope there (by more than
//!   [`crate::past`]'s tolerance), that later time becomes a breakpoint too.
//! - A time point where Newton-Raphson doesn't converge is retried with an
//!   eighth of the step. A step that would fall below `1e-11 tmax` (ngspice's
//!   minimum), for either reason, ends the run with
//!   [`SimError::NoConvergence`] naming the time: the tolerance is never
//!   loosened to get past it.

use crate::circuit::Circuit;
use crate::initial::{self, Start};
use crate::newton::{self, NewtonError};
use crate::{Integration, Options, SimError, Waveform};
use spice_devices::{Corner, History, Method, Quantity, Step, Tran};
use std::collections::BTreeMap;

/// Allowed local truncation error per step, relative to the state's
/// reference.
/// The acceptance tolerance is 2e-3 of full scale for the whole waveform;
/// errors from hundreds of steps add up, so each step gets far less.
///
/// A ringing circuit sets the limit: the trapezoidal rule lags by
/// `(w h)^3 / 12` radians a step and nothing damps the lag, so it grows for
/// as long as the circuit rings. On a tank with a Q of 20, 1e-5 lets the
/// error reach 2.7e-3 of full scale (4.8e-3 without the interpolation check),
/// and 1e-6 keeps it at 1.0e-3 with or without that check.
///
/// The error grows with the Q, so this doesn't bound it for every circuit:
/// from a Q of about 40 up, free ringing exceeds the 2e-3 acceptance tolerance
/// (2.7e-3 of its peak at a Q of 50, 5.3e-3 at 100, 5.4e-2 at 1000), with no
/// warning.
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
/// The smallest step, relative to the largest (ngspice's `delmin`).
const MIN_STEP_REL: f64 = 1e-11;
/// How much the step may grow after an accepted step, and shrink after a
/// rejected one.
const MAX_GROWTH: f64 = 2.0;
const MAX_SHRINK: f64 = 0.25;
/// How closely a jump of a branch current is located, relative to the gap
/// between the breakpoints around it, or to the largest step if that is
/// shorter. (A capacitance can jump: a BSIM transistor's does where `vds`
/// changes sign, and its current jumps with it.)
const JUMP_RES: f64 = 1e-4;
/// A branch current jumps if its change over a step is still more than
/// `JUMP_KEPT` of what it was over one around it `JUMP_CUT` times as long.
/// What curves changes about in proportion to the step. (Where the jump is
/// close to the end of the step, little of it shows. So a smaller change
/// proves nothing before the step is `JUMP_CUT`² times as short.)
const JUMP_KEPT: f64 = 0.5;
const JUMP_CUT: f64 = 4.0;
/// The length of the step that ends a ringing, relative to the last one.
/// Meyer's gate capacitances are averages over a step, so the longer it is,
/// the more the voltages behind them change once more at the next.
/// (But no shorter than `JUMP_RES` asks for: over a very short step, a
/// charge's rounding is a large current.)
const HEAL: f64 = 1e-2;
/// Safety factor on the step predicted from the error estimate.
const SAFETY: f64 = 0.9;
/// The step is cut by this factor when Newton-Raphson fails at a time point.
const NEWTON_CUT: f64 = 8.0;
/// A step in which a device changes discretely (a switch) is retaken
/// shorter until it is at most this long, relative to the largest step.
const EVENT_RES: f64 = 1e-6;

/// The absolute floor of the allowed local truncation error of a state.
fn lte_abstol(q: Quantity, options: &Options) -> f64 {
    match q {
        Quantity::Voltage => LTE_ABSTOL_V.min(options.vntol),
        Quantity::Current => LTE_ABSTOL_I.min(options.abstol),
        Quantity::Charge => LTE_ABSTOL_Q,
        // No error control: any error is allowed.
        Quantity::Untracked => f64::INFINITY,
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
        }
    }

    /// The bin of a voltage whose largest magnitude so far is `peak`, or
    /// `None` when binning is off.
    fn bin(&self, peak: f64) -> Option<usize> {
        let last = self.edges.len().checked_sub(1)?;
        Some(self.edges.partition_point(|&e| e < peak).min(last))
    }

    /// Start over with the voltages whose largest magnitudes are `peaks`.
    fn fill(&mut self, peaks: impl Iterator<Item = f64>) {
        self.largest.fill(0.0);
        if self.edges.is_empty() {
            return;
        }
        for peak in peaks {
            if let Some(b) = self.bin(peak) {
                self.largest[b] = self.largest[b].max(peak);
            }
        }
    }

    /// The reference of a voltage whose largest magnitude so far is `peak`:
    /// the largest in its bin, or `peak` itself when binning is off.
    fn reference(&self, peak: f64) -> f64 {
        self.bin(peak).map_or(peak, |b| self.largest[b])
    }
}

/// The most points a divided difference here takes.
const MAX_POINTS: usize = 4;

/// The divided difference `y[z0, ..., zm]` of the points `(ts, ys)`, at
/// distinct times; at most [`MAX_POINTS`] of them. (Computed in place: it
/// runs for every state and signal at every step.)
fn divided_difference(z: &[f64], f: &[f64]) -> f64 {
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

/// State variable `j` (counting every device's states in order) in
/// solution `x`.
fn state_value(c: &Circuit, j: usize, x: &[f64]) -> f64 {
    let (d, local) = c.state_owner[j];
    c.devices[d]
        .reactive()
        .expect("states belong to reactive devices")
        .state(local, x)
}

/// Add a breakpoint at `t`, unless there is one within `apart` of it (which
/// includes the end of the run) or the run ends before it.
fn add_break(breaks: &mut Vec<f64>, t: f64, apart: f64) {
    let k = breaks.partition_point(|&b| b < t);
    let near = |b: Option<&f64>| b.is_some_and(|b| (b - t).abs() < apart);
    let before = k.checked_sub(1).and_then(|k| breaks.get(k));
    if k < breaks.len() && !near(before) && !near(breaks.get(k)) {
        breaks.insert(k, t);
    }
}

/// What to restore when going back to the start of a segment.
struct Snapshot {
    x: Vec<f64>,
    hist: Vec<History>,
    state_peak: Vec<f64>,
    peak: Vec<f64>,
    /// The waveform's length there, and the delayed devices' record's.
    len: usize,
    logged: usize,
}

/// Drop the samples before `tstart`, which is before the last one, and
/// start with a sample at `tstart` itself. That one is read off the line
/// between its neighbours, which is as accurate as the step control keeps
/// every line between two samples.
fn start_at(tstart: f64, time: &mut Vec<f64>, columns: &mut [Vec<f64>]) {
    let first = time.partition_point(|&t| t < tstart);
    if time[first] == tstart {
        time.drain(..first);
        for v in columns {
            v.drain(..first);
        }
        return;
    }
    let before = first - 1;
    let w = (tstart - time[before]) / (time[first] - time[before]);
    for v in columns {
        v[before] += w * (v[first] - v[before]);
        v.drain(..before);
    }
    time[before] = tstart;
    time.drain(..before);
}

fn tran_error(t: f64, detail: String) -> SimError {
    SimError::NoConvergence {
        analysis: format!("tran at t={t:e}"),
        detail,
    }
}

/// The largest step of a run: `tmax`, or ngspice's default, and at most half
/// of any device's delay.
pub(crate) fn largest_step(c: &Circuit, tran: &Tran, tstart: f64, tmax: Option<f64>) -> f64 {
    let delays = c.devices.iter().filter_map(|d| d.delayed()?.delay().into());
    delays.filter(|&delay| delay > 0.0).fold(
        tmax.unwrap_or(tran.tstep.min((tran.tstop - tstart) / 50.0)),
        |h, delay: f64| h.min(delay / 2.0),
    )
}

/// Correct each state's derivative in `hist`, which a backward Euler step to
/// `t` left as the slope of that step, to the derivative at `t` of the
/// parabola through it and the segment's two points `seg_t`, `seg_y` before
/// it. A state's `dy` may be its derivative times a constant (a capacitance),
/// so this scales it. That isn't so for an inductor's current, whose `dy` is
/// the voltage across it: a coupling adds a part that follows another
/// inductor's current. Those are left alone.
fn sharpen_derivatives(
    quantities: &[Quantity],
    t: f64,
    seg_t: &[f64],
    seg_y: &[Vec<f64>],
    hist: &mut [History],
) {
    let (t0, t1) = (seg_t[0], seg_t[1]);
    for (j, h) in hist.iter_mut().enumerate() {
        let (y0, y1) = (seg_y[0][j], seg_y[1][j]);
        if quantities[j] == Quantity::Current {
            continue;
        }
        let slope = (h.y - y1) / (t - t1);
        if slope != 0.0 {
            let bend = divided_difference(&[t, t1, t0], &[h.y, y1, y0]);
            h.dy *= 1.0 + (t - t1) * bend / slope;
        }
    }
}

/// The transient run of `c` from `start`, with steps of at most `h_max`,
/// reported from `tstart` on.
pub(crate) fn run(
    c: &Circuit,
    start: Start,
    tran: Tran,
    tstart: f64,
    h_max: f64,
    options: &Options,
) -> Result<Waveform, SimError> {
    let Tran { tstep, tstop } = tran;
    let (x_op, eval_op) = (&start.x[..], &start.eval[..]);
    if c.u.len() == 0 {
        // Nothing but ground: nothing to report, as for an operating point.
        return Ok(Waveform {
            time: vec![tstart, tstop],
            ..Waveform::default()
        });
    }
    let lte_reltol = LTE_RELTOL.min(options.reltol);
    let mut breaks: Vec<f64> = Vec::new();
    let mut corners: Vec<Corner> = Vec::new();
    for d in &c.devices {
        breaks.extend(d.breakpoints(&tran)?);
        corners.extend(d.corners(&tran)?);
    }
    corners.sort_by(|a, b| a.t.total_cmp(&b.t));
    let mut corners = corners.into_iter().peekable();
    let mut logs = start.logs;
    breaks.push(tstop);
    breaks.sort_by(f64::total_cmp);
    let h_min = MIN_STEP_REL * h_max;
    // Corners too close together to step between are one corner: after a
    // breakpoint the first step is a tenth of the gap to the next, which must
    // not be below the minimum step. (Corners meant to coincide can come out
    // an ulp or so apart from different devices' arithmetic.)
    breaks.dedup_by(|later, earlier| *later - *earlier < 10.0 * h_min);
    if let Some(last) = breaks.last_mut() {
        *last = tstop;
    }
    for echo in logs.take_echoes() {
        add_break(&mut breaks, echo, 10.0 * h_min);
    }

    // Every state variable at the last accepted time point, and the largest
    // |y| of each so far.
    let mut hist = vec![History::default(); c.states.len()];
    for (d, slot) in c.devices.iter().zip(&c.slots) {
        if let Some(r) = d.reactive() {
            r.tran_init(x_op, &mut hist[slot.states.clone()]);
        }
    }
    for (d, slot, states) in c.nonlinear() {
        d.accept(&eval_op[slot], &mut hist[states]);
    }
    let mut state_peak: Vec<f64> = hist.iter().map(|h| h.y.abs()).collect();

    // The accepted time points, and every reported unknown at each: node
    // voltages in node order, then branch currents in branch order (put
    // into the waveform's maps at the end).
    let reported_at: Vec<usize> = (0..c.u.nodes.len())
        .chain(c.u.branches.iter().map(|&(_, k)| k))
        .collect();
    let mut time = vec![0.0];
    let x_first = start.reported.as_deref().unwrap_or(x_op);
    let mut columns: Vec<Vec<f64>> = reported_at.iter().map(|&k| vec![x_first[k]]).collect();

    let mut t = 0.0;
    let mut x = x_op.to_vec();
    // Accepted points since the last breakpoint: times, and each state
    // variable. The first is the breakpoint (or t = 0).
    let mut seg_t: Vec<f64> = vec![0.0];
    // Whether the next step ends a ringing of the trapezoidal rule.
    let mut heal = false;
    let mut seg_y: Vec<Vec<f64>> = vec![hist.iter().map(|h| h.y).collect()];
    // The solutions at the segment's last two accepted points (newest last),
    // for the interpolation check, and every reported unknown's largest
    // magnitude so far.
    let mut seg_x: Vec<Vec<f64>> = vec![x.clone()];
    let reported: Vec<(usize, f64)> = (0..c.u.nodes.len())
        .map(|i| (i, INTERP_ABSTOL_V))
        .chain(c.u.branches.iter().map(|&(_, k)| (k, INTERP_ABSTOL_I)))
        .collect();
    let mut peak: Vec<f64> = x.iter().map(|v| v.abs()).collect();
    let mut bins = VoltageBins::new(options.vrefmin);
    let mut next_break = 0;
    let mut last_break = 0.0;
    // A step that a branch current's interpolation error rejected, and that
    // isn't past yet: the current, the step's length and end, and the
    // current's change over it.
    let mut rejected: Option<(usize, f64, f64, f64)> = None;
    let mut h = (tstop / 100.0).min(tstep) / 10.0;
    h = h.min(0.1 * breaks[0]);
    // The state at the segment's start, to go back to if the second step
    // finds the first one was too long.
    let mut snapshot = Snapshot {
        x: x.clone(),
        hist: hist.clone(),
        state_peak: state_peak.clone(),
        peak: peak.clone(),
        len: 1,
        logged: logs.len(),
    };

    while t < tstop {
        // Fit the step to the next breakpoint: land on it, or split the gap
        // evenly rather than leave a sliver.
        let bp = breaks[next_break];
        let resolution = JUMP_RES * h_max.min(bp - last_break);
        let mut step = h.min(h_max);
        let hits = bp - t <= step;
        if hits {
            step = bp - t;
        } else if bp - t < 2.0 * step {
            step = (bp - t) / 2.0;
        }
        if step < h_min {
            return Err(tran_error(
                t,
                format!(
                    "the time step fell to {step:e} s, below the minimum of {h_min:e} s \
                     (the local truncation error couldn't be met with a larger one)"
                ),
            ));
        }
        let t_new = if hits { bp } else { t + step };
        let step = t_new - t;
        // The segment's last step, once there are the points for a
        // second-order step (all since the last breakpoint).
        let h_prev = (seg_t.len() >= 3).then(|| seg_t[seg_t.len() - 1] - seg_t[seg_t.len() - 2]);
        let method = match (h_prev, options.method) {
            _ if options.max_order < 2 => Method::BackwardEuler,
            (None, _) => Method::BackwardEuler,
            (Some(_), Integration::Trapezoidal) => Method::Trapezoidal,
            (Some(p), Integration::Gear) => Method::Gear2 { ratio: step / p },
        };

        let step_info = Step {
            tran,
            t: t_new,
            h: step,
            method,
        };
        let lin = logs.stamps(c, &step_info, &hist)?;

        let mut x_new = x.clone();
        if let [.., x0, x1] = &seg_x[..] {
            let (t0, t1) = (seg_t[seg_t.len() - 2], seg_t[seg_t.len() - 1]);
            let r = (t_new - t1) / (t1 - t0);
            for ((p, a), b) in x_new.iter_mut().zip(x0).zip(x1) {
                *p = b + r * (b - a);
            }
        }
        let mut eval = vec![0.0; c.eval_len];
        for (d, slot, states) in c.nonlinear() {
            d.eval_from(&x_new, &hist[states], &mut eval[slot]);
        }
        let eval_start = eval.clone();
        let context = format!("in the transient analysis at t={t_new:e}");
        let params = newton::Params {
            max_iterations: options.tran_max_iterations,
            context: &context,
            dc_hint: false,
            tol: options.newton_tolerances(),
            damping: false,
            charges: Some((&step_info, &hist)),
            solver: options.solver,
        };
        match newton::solve(c, &lin, &mut x_new, &mut eval, &params) {
            Ok(_) => {}
            // An iterate far from the solution can make the matrix singular
            // to working precision (a junction guessed a volt into breakdown
            // conducts 1e14 S), so a shorter step may succeed here too.
            Err(NewtonError::Solve(e)) => {
                h = step / NEWTON_CUT;
                if h < h_min {
                    return Err(e);
                }
                continue;
            }
            Err(NewtonError::NoConvergence { iterations, detail }) => {
                h = step / NEWTON_CUT;
                if h < h_min {
                    return Err(tran_error(
                        t_new,
                        format!(
                            "Newton-Raphson did not converge in {iterations} iterations \
                             with a step of {step:e} s, and a smaller step would be below \
                             the minimum of {h_min:e} s; {detail}"
                        ),
                    ));
                }
                continue;
            }
        }

        let event = c
            .nonlinear()
            .any(|(d, slot, _)| d.discrete_change(&eval_start[slot.clone()], &eval[slot]));
        if event && step > EVENT_RES * h_max {
            h = step / 2.0;
            continue;
        }

        // Every voltage's largest magnitude so far, this step included.
        let node_peaks = (0..c.u.nodes.len()).map(|k| x_new[k].abs().max(peak[k]));
        let state_peaks = c
            .states
            .iter()
            .enumerate()
            .filter(|&(_, &q)| q == Quantity::Voltage)
            .map(|(j, _)| state_value(c, j, &x_new).abs().max(state_peak[j]));
        bins.fill(node_peaks.chain(state_peaks));

        // Local truncation error, as a multiple of what is allowed.
        let mut ratio: f64 = 0.0;
        let mut worst_state = None;
        let points = match method {
            Method::BackwardEuler => 3,
            Method::Trapezoidal | Method::Gear2 { .. } => 4,
        };
        // The second step after a breakpoint also judges the first, whose
        // length is `first`.
        let mut first_ratio: f64 = 0.0;
        let first = (seg_t.len() == 2).then(|| seg_t[1] - seg_t[0]);
        // The newest `points - 1` points of the segment before the new one;
        // the first step after a breakpoint has only one.
        if seg_t.len() >= points - 1 {
            let mut ts = [0.0; MAX_POINTS];
            ts[0] = t_new;
            for (slot, &t) in ts[1..points].iter_mut().zip(seg_t.iter().rev()) {
                *slot = t;
            }
            let ts = &ts[..points];
            for j in 0..hist.len() {
                let y_new = state_value(c, j, &x_new);
                let mut ys = [0.0; MAX_POINTS];
                ys[0] = y_new;
                for (slot, y) in ys[1..points].iter_mut().zip(seg_y.iter().rev()) {
                    *slot = y[j];
                }
                let dd = divided_difference(ts, &ys[..points]).abs();
                let lte = match method {
                    Method::BackwardEuler => step * step * dd,
                    Method::Trapezoidal => step * step * step / 2.0 * dd,
                    Method::Gear2 { ratio } => {
                        let p = step / ratio;
                        step * step * (step + p) * (step + p) / (2.0 * step + p) * dd
                    }
                };
                let peak = y_new.abs().max(state_peak[j]);
                let reference = match c.states[j] {
                    Quantity::Voltage => bins.reference(peak),
                    Quantity::Current | Quantity::Charge | Quantity::Untracked => peak,
                };
                let allowed = lte_reltol * reference + lte_abstol(c.states[j], options);
                if lte / allowed > ratio {
                    ratio = lte / allowed;
                    worst_state = Some(j);
                }
                if let Some(h1) = first {
                    first_ratio = first_ratio.max(h1 * h1 * dd / allowed);
                }
            }
        }
        // The delayed devices' records, once there are three points without
        // a corner between them.
        let (delayed_ratio, delayed_first) = if seg_t.len() >= 2 && !event {
            logs.error(c, t_new, &x_new)
        } else {
            (0.0, 0.0)
        };
        if first.is_some() && (delayed_first.is_nan() || delayed_first > first_ratio) {
            first_ratio = delayed_first;
        }
        // The second step's own interpolation of the branch currents, which
        // is left out below, is checked at the third, from the three points
        // after the breakpoint.
        if seg_t.len() == 3 && !event && seg_t[1] - seg_t[0] > resolution {
            let [t0, t1] = [seg_t[1], seg_t[2]];
            for &(k, abstol) in &reported[c.u.nodes.len()..] {
                let (x0, x1) = (seg_x[1][k], seg_x[2][k]);
                let dd = divided_difference(&[t_new, t1, t0], &[x_new[k], x1, x0]);
                let err = (t1 - t0) * (t1 - t0) / 4.0 * dd.abs();
                let reference = x_new[k].abs().max(peak[k]);
                first_ratio = first_ratio.max(err / (INTERP_RELTOL * reference + abstol));
            }
        }
        if first_ratio.is_nan() || first_ratio > 1.0 {
            // Back to the breakpoint, for a shorter first step.
            let h1 = seg_t[1] - seg_t[0];
            let back = (SAFETY * first_ratio.powf(-0.5)).clamp(MAX_SHRINK, 1.0);
            h = h1 * if back.is_nan() { MAX_SHRINK } else { back };
            x = snapshot.x.clone();
            hist = snapshot.hist.clone();
            state_peak = snapshot.state_peak.clone();
            peak = snapshot.peak.clone();
            time.truncate(snapshot.len);
            for v in &mut columns {
                v.truncate(snapshot.len);
            }
            logs.truncate(snapshot.logged);
            t = seg_t[0];
            seg_t.truncate(1);
            seg_y.truncate(1);
            seg_x.truncate(1);
            continue;
        }
        let order = match method {
            Method::BackwardEuler => 1.0,
            Method::Trapezoidal | Method::Gear2 { .. } => 2.0,
        };
        // The step that would have met the tolerance with the safety margin.
        let mut factor = if ratio > 0.0 {
            SAFETY * ratio.powf(-1.0 / (order + 1.0))
        } else {
            MAX_GROWTH
        };

        // Interpolation error of the new interval, from the second divided
        // difference over the last three points of the segment (none yet
        // right after a breakpoint, where a kink at a sample point is
        // represented exactly anyway).
        let points_of = |k: usize| {
            let old = seg_t.iter().zip(&seg_x).rev().map(move |(&t, x)| (t, x[k]));
            [(t_new, x_new[k])].into_iter().chain(old)
        };
        let mut zigzag = worst_state.is_some_and(|j| {
            let old = seg_t.iter().zip(&seg_y).rev().map(|(&t, y)| (t, y[j]));
            let new = (t_new, state_value(c, j, &x_new));
            zigzags([new].into_iter().chain(old))
        });
        // The interpolation error, if it is a branch current's and larger
        // than every other error, and that current.
        let mut by_current: Option<(f64, usize)> = None;
        if seg_x.len() >= 2 && !event {
            let (x1, x0) = (&seg_x[seg_x.len() - 1], &seg_x[seg_x.len() - 2]);
            let (t1, t0) = (seg_t[seg_t.len() - 1], seg_t[seg_t.len() - 2]);
            let mut interp: f64 = 0.0;
            let mut worst = None;
            // A source's corner makes the current of a capacitance jump, and
            // the breakpoint's own sample is from before it. The jump isn't
            // curvature, which would hold the second step to a hundredth of
            // the first. (The third step checks this one's currents, above.)
            let settled = match seg_t.len() {
                2 => &reported[..c.u.nodes.len()],
                _ => &reported[..],
            };
            for &(k, abstol) in settled {
                let dd = divided_difference(&[t_new, t1, t0], &[x_new[k], x1[k], x0[k]]);
                // x'' = 2 dd, and the chord's largest error is h^2/8 |x''|.
                let err = step * step / 4.0 * dd.abs();
                let peak = x_new[k].abs().max(peak[k]);
                // Node voltages come before branch currents.
                let is_current = k >= c.u.nodes.len();
                let reference = if is_current {
                    peak
                } else {
                    bins.reference(peak)
                };
                let err = err / (INTERP_RELTOL * reference + abstol);
                if err > interp || err.is_nan() {
                    (interp, worst) = (err, Some(k));
                }
            }
            if interp > ratio {
                by_current = worst.filter(|&k| k >= c.u.nodes.len()).map(|k| (interp, k));
                zigzag = worst.is_some_and(|k| zigzags(points_of(k)));
            }
            if interp > 0.0 {
                factor = factor.min(SAFETY * interp.powf(-0.5));
            }
            ratio = if interp.is_nan() {
                interp
            } else {
                ratio.max(interp)
            };
        }
        if delayed_ratio > 0.0 {
            factor = factor.min(SAFETY * delayed_ratio.powf(-0.5));
        }
        ratio = if delayed_ratio.is_nan() {
            delayed_ratio
        } else {
            ratio.max(delayed_ratio)
        };
        // Where nothing damps it, the trapezoidal rule leaves an error in a
        // capacitance's current as it is, but turns its sign every step,
        // however short, and with it that of whatever voltage the current
        // makes. Even within the tolerance, it can make every step shorter
        // than the last (`factor < 1`), for ever.
        if zigzag && factor < 1.0 {
            // Start a new segment at the last point instead: its backward
            // Euler steps end the ringing.
            heal = true;
            logs.corner();
            seg_t.drain(..seg_t.len() - 1);
            seg_y.drain(..seg_y.len() - 1);
            seg_x.drain(..seg_x.len() - 1);
            snapshot = Snapshot {
                x: x.clone(),
                hist: hist.clone(),
                state_peak: state_peak.clone(),
                peak: peak.clone(),
                len: time.len(),
                logged: logs.len(),
            };
            h = (HEAL * step).max(step.min(resolution));
            continue;
        }
        let mut jumps = false;
        if let Some((_, k)) = by_current.filter(|&(r, _)| r > 1.0 && r == ratio) {
            let change = (x_new[k] - x[k]).abs();
            match rejected.filter(|&(j, _, end, _)| j == k && t_new <= end) {
                Some((_, longer, ..)) if longer < JUMP_CUT * step => {}
                Some((.., before)) if change > JUMP_KEPT * before => {
                    jumps = step <= resolution;
                }
                Some((_, longer, ..)) if longer < JUMP_CUT * JUMP_CUT * step => {}
                _ => rejected = Some((k, step, t_new, change)),
            }
        }
        if ratio.is_nan() || (ratio > 1.0 && !jumps) {
            h = step * factor.clamp(MAX_SHRINK, 1.0);
            if h.is_nan() {
                h = step * MAX_SHRINK;
            }
            continue;
        }

        // Accept.
        initial::accept(c, &step_info, &x_new, &eval, &mut hist);
        if method == Method::BackwardEuler && seg_t.len() == 2 {
            sharpen_derivatives(&c.states, t_new, &seg_t, &seg_y, &mut hist);
        }
        for (p, h) in state_peak.iter_mut().zip(&hist) {
            *p = p.max(h.y.abs());
        }
        t = t_new;
        x = x_new;
        for (p, v) in peak.iter_mut().zip(&x) {
            *p = p.max(v.abs());
        }
        time.push(t);
        for (v, &k) in columns.iter_mut().zip(&reported_at) {
            v.push(x[k]);
        }
        logs.record(c, t, &x);
        for echo in logs.take_echoes() {
            add_break(&mut breaks, echo, 10.0 * h_min);
        }
        h = step * factor.min(MAX_GROWTH);
        if (event || jumps || heal) && !hits {
            logs.corner();
            // A discrete change: start a new segment here, as at a
            // breakpoint, with a step a tenth of the way to the next one.
            rejected = None;
            seg_t = vec![t];
            seg_y = vec![hist.iter().map(|h| h.y).collect()];
            seg_x = vec![x.clone()];
            snapshot = Snapshot {
                x: x.clone(),
                hist: hist.clone(),
                state_peak: state_peak.clone(),
                peak: peak.clone(),
                len: time.len(),
                logged: logs.len(),
            };
            // The step that ends a ringing changes what rang by as much as
            // that was off, however short it is, so no segment includes it.
            if !heal {
                h = (0.1 * (breaks[next_break] - t)).min(h_max);
            }
            heal = false;
        } else if hits {
            heal = false;
            last_break = bp;
            next_break += 1;
            logs.corner();
            // The corners this breakpoint stands for (those merged into it
            // are less than 10 h_min later).
            let (mut jump, mut first_step) = (false, f64::INFINITY);
            while let Some(k) = corners.next_if(|k| k.t < t + 10.0 * h_min) {
                jump |= k.jump;
                first_step = first_step.min(k.first_step);
            }
            if let (true, Some(&next)) = (jump, breaks.get(next_break)) {
                t = initial::settle(
                    c,
                    options,
                    tran,
                    h_max,
                    (t, next),
                    &mut x,
                    &mut eval,
                    &mut hist,
                    &mut logs,
                )?;
                for echo in logs.take_echoes() {
                    add_break(&mut breaks, echo, 10.0 * h_min);
                }
                for (p, h) in state_peak.iter_mut().zip(&hist) {
                    *p = p.max(h.y.abs());
                }
                for (p, v) in peak.iter_mut().zip(&x) {
                    *p = p.max(v.abs());
                }
                time.push(t);
                for (v, &k) in columns.iter_mut().zip(&reported_at) {
                    v.push(x[k]);
                }
            }
            h = h.min(first_step.max(10.0 * h_min));
            seg_t = vec![t];
            seg_y = vec![hist.iter().map(|h| h.y).collect()];
            seg_x = vec![x.clone()];
            snapshot = Snapshot {
                x: x.clone(),
                hist: hist.clone(),
                state_peak: state_peak.clone(),
                peak: peak.clone(),
                len: time.len(),
                logged: logs.len(),
            };
            if let Some(&next) = breaks.get(next_break) {
                h = h.min(0.1 * (next - t));
            }
        } else {
            seg_t.push(t);
            seg_y.push(hist.iter().map(|h| h.y).collect());
            seg_x.push(x.clone());
            // The estimate uses three points (with the new one, four), and
            // `zigzags` four. Once there are more than three, the method is
            // trapezoidal for good.
            if seg_t.len() > 4 {
                seg_t.remove(0);
                seg_y.remove(0);
                seg_x.remove(0);
            }
        }
    }
    if tstart > 0.0 {
        start_at(tstart, &mut time, &mut columns);
    }
    let mut columns = columns.into_iter();
    let voltages: BTreeMap<String, Vec<f64>> =
        c.u.nodes.iter().cloned().zip(columns.by_ref()).collect();
    let currents: BTreeMap<String, Vec<f64>> =
        c.u.branches
            .iter()
            .map(|(name, _)| name.clone())
            .zip(columns)
            .collect();
    Ok(Waveform {
        time,
        voltages,
        currents,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bins(vrefmin: f64, peaks: &[f64]) -> VoltageBins {
        let mut b = VoltageBins::new(vrefmin);
        b.fill(peaks.iter().copied());
        b
    }

    #[test]
    fn a_voltage_is_judged_against_the_largest_in_its_bin() {
        // 1 mV is the largest below 0.5 V, so it is the reference there.
        let b = bins(
            0.5,
            &[0.0, 1e-6, 1e-3, 1.6, 1.8, 3.3, 5.000000000000001, 12.0],
        );
        for (peak, want) in [
            (0.0, 1e-3),
            (1e-6, 1e-3),
            (1e-3, 1e-3),
            (1.6, 1.8),
            (1.8, 1.8),
            (3.3, 5.000000000000001),
            (12.0, 12.0),
        ] {
            assert_eq!(b.reference(peak), want, "{peak}");
        }
        // Once the 1 mV signal has grown to 1.7 V it is in the 2 V bin, and
        // the 1 uV one is on its own.
        let b = bins(0.5, &[0.0, 1e-6, 1.7, 1.8]);
        assert_eq!(b.reference(1.7), 1.8);
        assert_eq!(b.reference(1e-6), 1e-6);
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
            let shared = bins(vrefmin, &[a, b]).reference(a) == b;
            assert_eq!(shared, same, "vrefmin {vrefmin}: {a} and {b}");
        }
        // 0 turns binning off.
        let b = bins(0.0, &[1e-3, 0.4]);
        assert_eq!((b.reference(1e-3), b.reference(0.0)), (1e-3, 0.0));
    }

    #[test]
    fn sharpened_derivatives_are_exact_for_a_parabola() {
        // y = 3 - 2 t + 5 t^2, as the voltage of a 2 F capacitor: at t = 0.3
        // its derivative is 1, and the last step's slope was 0.5.
        let y = |t: f64| 3.0 - 2.0 * t + 5.0 * t * t;
        let (t0, t1, t) = (0.0, 0.2, 0.3);
        let mut hist = [History {
            y: y(t),
            dy: 2.0 * (y(t) - y(t1)) / (t - t1),
            ..History::default()
        }];
        assert!((hist[0].dy - 1.0).abs() < 1e-12);
        sharpen_derivatives(
            &[Quantity::Charge],
            t,
            &[t0, t1],
            &[vec![y(t0)], vec![y(t1)]],
            &mut hist,
        );
        assert!((hist[0].dy - 2.0).abs() < 1e-12, "{}", hist[0].dy);
    }
}
