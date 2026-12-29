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
//! The run is a [`Stepper`], which holds everything that changes from step to
//! step and takes one step at a time ([`Stepper::step`]). Its parts:
//! - `segment`: the accepted points since the last corner. Every corner,
//!   jump, switch and repair of the integration starts a new segment, in one
//!   place ([`Stepper::restart`]).
//! - `control`: whether a step is accurate enough, and the next one's length.
//! - `ringing`: the correction of the integration formula's phase lag.
//! - `cross`: jumps that no step is short enough to follow.
//! - `breaks`: the times that steps must end at.
//! - `output`: the reported samples.
//!
//! Step control (see `control` for the error checks):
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
//! - Both second-order formulas lag behind a circuit that rings, a little more
//!   every step. Each state that rings has its derivative corrected for that
//!   (see `ringing`), at no cost in steps.
//! - Where a source jumps ([`spice_devices::Corner::jump`]), the run lands
//!   on the breakpoint with the value from before the jump, then crosses it
//!   in a step too short to see (`initial::settle`) and starts the next
//!   segment from there. No error check sees the jump: no step length
//!   could make it smooth. Where a source starts to curve, the first step
//!   is limited to what the source asks for, since the checks below can't
//!   judge it from one point.
//! - A step in which a device changes discretely (a switch turning on or
//!   off, [`spice_devices::Nonlinear::discrete_change`]) is retaken at half
//!   the length until it is at most `EVENT_RES` of `tmax`, which locates
//!   the change in time; that step is accepted without the interpolation
//!   check (a switched signal jumps across it), and its end point starts a
//!   new segment, as a breakpoint does.
//! - Steps never exceed `tmax` (default `min(tstep, (tstop - tstart) / 50)`,
//!   as ngspice).
//! - A device with a delay ([`spice_devices::Delayed`], a transmission line)
//!   gets everything it recorded at each accepted point. Steps are at most
//!   half of its delay. A corner at one of its ports comes back out at the
//!   other one a delay later, so once the step after a breakpoint shows that
//!   something it records did change slope there (by more than
//!   [`crate::past`]'s tolerance), that later time becomes a breakpoint too.
//! - A time point where Newton-Raphson doesn't converge is retried with an
//!   eighth of the step. Where that, or the error checks, leave next to
//!   nothing of the step because a voltage jumps, the run crosses the jump
//!   (see `cross`). Otherwise a step that would fall below `1e-11 tmax` (ngspice's
//!   minimum), for either reason, ends the run with
//!   [`SimError::NoConvergence`] naming the time: the tolerance is never
//!   loosened to get past it.

mod breaks;
mod control;
mod cross;
mod output;
mod ringing;
mod segment;

use crate::circuit::Circuit;
use crate::initial::{self, Start};
use crate::newton::{self, NewtonError};
use crate::past::Logs;
use crate::{Engine, Integration, Options, SimError, Waveform};
use breaks::Breakpoints;
use control::{divided_difference, Control, Verdict};
use output::Samples;
use segment::{Point, Segment, State};
use spice_devices::{History, Method, Quantity, Step, Tran};
use spice_timing::{self as timing, Counter, Phase};

/// The smallest step, relative to the largest (ngspice's `delmin`).
const MIN_STEP_REL: f64 = 1e-11;
/// How closely a jump of a branch current is located, relative to the gap
/// between the breakpoints around it, or to the largest step if that is
/// shorter. (A capacitance can jump: a BSIM transistor's does where `vds`
/// changes sign, and its current jumps with it.)
const JUMP_RES: f64 = 1e-4;
/// The length of the step that ends a ringing, relative to the last one.
/// Meyer's gate capacitances are averages over a step, so the longer it is,
/// the more the voltages behind them change once more at the next.
/// (But no shorter than `JUMP_RES` asks for: over a very short step, a
/// charge's rounding is a large current.)
const HEAL: f64 = 1e-2;
/// The step is cut by this factor when Newton-Raphson fails at a time point.
const NEWTON_CUT: f64 = 8.0;
/// A step in which a device changes discretely (a switch) is retaken
/// shorter until it is at most this long, relative to the largest step.
const EVENT_RES: f64 = 1e-6;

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
/// parabola through it and the segment's two points `p0`, `p1` before it. A state's `dy` may be its derivative times a constant (a capacitance),
/// so this scales it. That isn't so for an inductor's current, whose `dy` is
/// the voltage across it: a coupling adds a part that follows another
/// inductor's current. Those are left alone.
fn sharpen_derivatives(
    quantities: &[Quantity],
    t: f64,
    [p0, p1]: [&Point; 2],
    hist: &mut [History],
) {
    for (j, h) in hist.iter_mut().enumerate() {
        let (y0, y1) = (p0.y[j], p1.y[j]);
        if quantities[j] == Quantity::Current {
            continue;
        }
        let slope = (h.y - y1) / (t - p1.t);
        if slope != 0.0 {
            let bend = divided_difference(&[t, p1.t, p0.t], &[h.y, y1, y0]);
            h.dy *= 1.0 + (t - p1.t) * bend / slope;
        }
    }
}

/// A solved step that hasn't been accepted yet.
struct Trial {
    step: Step,
    /// Whether it ends at a breakpoint.
    hits: bool,
    x: Vec<f64>,
    /// The nonlinear devices' evaluation points.
    eval: Vec<f64>,
    /// Whether a device changes discretely in it.
    event: bool,
}

/// A transient run in progress.
struct Stepper<'a> {
    c: &'a Circuit,
    options: &'a Options,
    tran: Tran,
    /// The largest and the smallest step.
    h_max: f64,
    h_min: f64,
    control: Control<'a>,
    breaks: Breakpoints,
    /// The last accepted time point.
    now: State,
    segment: Segment,
    logs: Logs,
    samples: Samples,
    /// The length of the next step, before it is fitted to the breakpoints.
    h: f64,
    /// The longest next step that the devices allow.
    bound: f64,
    /// Whether the next step ends a ringing of the trapezoidal rule, or
    /// crosses a jump: the next segment starts after it.
    healing: bool,
    /// How many jumps of a voltage it has crossed since its last step of an
    /// ordinary length.
    crossings: usize,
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
    if c.u.len() == 0 {
        // Nothing but ground: nothing to report, as for an operating point.
        return Ok(Waveform {
            time: vec![tstart, tran.tstop],
            ..Waveform::default()
        });
    }
    c.share_evaluations(options.share_evaluations);
    let _t = timing::enter(Phase::StepControl);
    let mut stepper = Stepper::new(c, start, tran, h_max, options)?;
    while let Some(next) = stepper.breaks.next() {
        stepper.step(next)?;
    }
    let _t = timing::enter(Phase::Results);
    Ok(stepper.samples.into_waveform(c, tstart))
}

impl<'a> Stepper<'a> {
    fn new(
        c: &'a Circuit,
        start: Start,
        tran: Tran,
        h_max: f64,
        options: &'a Options,
    ) -> Result<Stepper<'a>, SimError> {
        let h_min = MIN_STEP_REL * h_max;
        let mut logs = start.logs;
        let mut breaks = Breakpoints::new(c, &tran, h_min)?;
        breaks.add(logs.take_echoes());
        let h = (tran.tstop / 100.0).min(tran.tstep) / 10.0;
        let samples = Samples::new(c, start.reported.as_deref().unwrap_or(&start.x));
        let asked = c.approve(&start.eval)?;
        breaks.add(asked.breakpoints);
        let now = State::new(c, start.x, &start.eval);
        Ok(Stepper {
            c,
            options,
            tran,
            h_max,
            h_min,
            control: Control::new(c, options, &now.x),
            h: breaks.next().map_or(h, |next| h.min(0.1 * next)),
            bound: asked.longest_step,
            breaks,
            segment: Segment::new(&now, &samples, &logs),
            now,
            logs,
            samples,
            healing: false,
            crossings: 0,
        })
    }

    /// Try one step towards the breakpoint `next`: accept it, or set the
    /// length of the next try.
    fn step(&mut self, next: f64) -> Result<(), SimError> {
        if self.cross(next)? {
            return Ok(());
        }
        let (step, hits) = self.plan(next)?;
        let Some(trial) = self.solve(step, hits)? else {
            return Ok(());
        };
        if trial.event && step.h > EVENT_RES * self.h_max {
            timing::count(Counter::StepsSwitching, 1);
            self.h = step.h / 2.0;
            return Ok(());
        }
        let resolution = JUMP_RES * self.scale(next);
        let verdict =
            self.control
                .judge(&trial, &self.now, &mut self.segment, &self.logs, resolution);
        match verdict {
            Verdict::GoBack { h } => {
                // This step, and the segment's first, or first two.
                let kept = self.samples.len();
                self.now = self.segment.go_back(&mut self.samples, &mut self.logs);
                let undone = kept - self.samples.len();
                timing::count(Counter::StepsInaccurate, 1 + undone as u64);
                self.h = h;
            }
            // Start a new segment at the last point instead: its backward
            // Euler steps end the ringing.
            Verdict::Ringing => {
                timing::count(Counter::StepsInaccurate, 1);
                self.restart();
                self.healing = true;
                self.h = (HEAL * step.h).max(step.h.min(resolution));
            }
            Verdict::Retry { h } => {
                timing::count(Counter::StepsInaccurate, 1);
                self.h = h;
            }
            Verdict::Accept { h, jumps } => {
                if step.h > resolution {
                    self.crossings = 0;
                }
                self.accept(trial, h, jumps)?;
            }
        }
        Ok(())
    }

    /// What the step control's time resolutions are relative to: the gap
    /// between the breakpoints around the run, or the largest step if that is
    /// shorter.
    fn scale(&self, next: f64) -> f64 {
        self.h_max.min(self.breaks.gap(next))
    }

    /// The next step, and whether it ends at the breakpoint `next`.
    fn plan(&self, next: f64) -> Result<(Step, bool), SimError> {
        let t = self.now.t;
        // Fit the step to the breakpoint: land on it, or split the gap
        // evenly rather than leave a sliver.
        let left = next - t;
        let mut h = self.h.min(self.h_max).min(self.bound);
        let hits = left <= h;
        if hits {
            h = left;
        } else if left < 2.0 * h {
            h = left / 2.0;
        }
        if h < self.h_min {
            return Err(tran_error(
                t,
                format!(
                    "the time step fell to {h:e} s, below the minimum of {:e} s \
                     (the local truncation error couldn't be met with a larger one)",
                    self.h_min
                ),
            ));
        }
        let t_new = if hits { next } else { t + h };
        let h = t_new - t;
        // The segment's last step, once there are the points for a
        // second-order step.
        let previous = self.segment.last_two().filter(|_| self.segment.len() >= 3);
        let method = match (previous, self.options.method) {
            _ if self.options.max_order < 2 => Method::BackwardEuler,
            (None, _) => Method::BackwardEuler,
            (Some(_), Integration::Trapezoidal) => Method::Trapezoidal,
            (Some([a, b]), Integration::Gear) => Method::Gear2 {
                ratio: h / (b.t - a.t),
            },
        };
        let step = Step {
            tran: self.tran,
            t: t_new,
            h,
            method,
        };
        Ok((step, hits))
    }

    /// Solve `step` from the last accepted point. If that fails, this cuts
    /// the next step and returns `None`, or an error if it would be too
    /// short.
    fn solve(&mut self, step: Step, hits: bool) -> Result<Option<Trial>, SimError> {
        let c = self.c;
        let State { ringing, hist, .. } = &mut self.now;
        ringing.correct(step.method, step.h, hist);
        let hist = &self.now.hist;
        let mut x = self.now.x.clone();
        if let Some([p0, p1]) = self.segment.last_two() {
            let r = (step.t - p1.t) / (p1.t - p0.t);
            for ((p, a), b) in x.iter_mut().zip(&p0.x).zip(&p1.x) {
                *p = b + r * (b - a);
            }
        }
        let mut eval = self.eval_at(&x);
        let eval_start = eval.clone();
        let context = format!("in the transient analysis at t={:e}", step.t);
        let params = self.newton_params(&step, &context);
        timing::count(Counter::StepsTried, 1);
        let mut solved = false;
        if self.options.engine == Engine::Fast {
            let changing = self.logs.changing_stamps(c, &step, hist)?;
            solved = newton::solve_fast(c, &changing, &mut x, &mut eval, &params).is_some();
        }
        let checked = if solved {
            Ok(0)
        } else {
            let lin = self.logs.stamps(c, &step, hist)?;
            newton::solve(c, &lin, &mut x, &mut eval, &params)
        };
        if let Err(e) = checked {
            timing::count(Counter::StepsUnconverged, 1);
            self.h = step.h / NEWTON_CUT;
            if self.h >= self.h_min {
                return Ok(None);
            }
            return Err(match e {
                NewtonError::Solve(e) => e,
                NewtonError::NoConvergence { iterations, detail } => tran_error(
                    step.t,
                    format!(
                        "Newton-Raphson did not converge in {iterations} iterations \
                         with a step of {:e} s, and a smaller step would be below \
                         the minimum of {:e} s; {detail}",
                        step.h, self.h_min
                    ),
                ),
            });
        }
        let event = c
            .nonlinear()
            .any(|(d, slot, _)| d.discrete_change(&eval_start[slot.clone()], &eval[slot]));
        Ok(Some(Trial {
            step,
            hits,
            x,
            eval,
            event,
        }))
    }

    /// The nonlinear devices' evaluation points at `x`, after the last
    /// accepted point.
    fn eval_at(&self, x: &[f64]) -> Vec<f64> {
        let _t = timing::enter(Phase::EvalPoints);
        let mut eval = vec![0.0; self.c.eval_len];
        for (d, slot, states) in self.c.nonlinear() {
            d.eval_from(x, &self.now.hist[states], &mut eval[slot]);
        }
        eval
    }

    /// How to solve `step` from the last accepted point.
    fn newton_params<'p>(&'p self, step: &'p Step, context: &'p str) -> newton::Params<'p> {
        newton::Params {
            max_iterations: self.options.tran_max_iterations,
            context,
            dc_hint: false,
            tol: self.options.newton_tolerances(),
            damping: false,
            charges: Some((step, &self.now.hist)),
            solver: self.options.solver,
        }
    }

    /// Accept `trial`. The next step is `h` long unless a new segment starts
    /// here: at a breakpoint, where a device or a branch current `jumps`, or
    /// after a ringing.
    fn accept(&mut self, mut trial: Trial, h: f64, jumps: bool) -> Result<(), SimError> {
        let (c, step) = (self.c, &trial.step);
        initial::accept(c, step, &trial.x, &trial.eval, &mut self.now.hist);
        let asked = c.approve(&trial.eval)?;
        self.bound = asked.longest_step;
        self.breaks.add(asked.breakpoints);
        if step.method == Method::BackwardEuler && self.segment.len() == 2 {
            if let Some(points) = self.segment.last_two() {
                sharpen_derivatives(&c.states, step.t, points, &mut self.now.hist);
            }
        }
        self.now.x = trial.x;
        self.logs.record(c, step.t, &self.now.x);
        self.arrive(step.t);
        self.h = h;
        if trial.hits {
            self.pass_breakpoint(&mut trial.eval)?;
        } else if trial.event || jumps || self.healing {
            self.restart();
            // The step that ends a ringing changes what rang by as much as
            // that was off, however short it is, so no segment includes it.
            // After a discrete change, start as at a breakpoint, with a step
            // a tenth of the way to the next one.
            if !self.healing {
                self.h = self.tenth_of_gap().min(self.h_max);
            }
            self.healing = false;
        } else {
            self.segment.push(&self.now);
            let known = self.control.differences();
            self.segment.track_ringing(&mut self.now, &c.states, known);
        }
        Ok(())
    }

    /// Go on from the breakpoint the run has just reached: cross the jump of
    /// a source there, and start a new segment. `eval` are the evaluation
    /// points there.
    fn pass_breakpoint(&mut self, eval: &mut Vec<f64>) -> Result<(), SimError> {
        let t = self.now.t;
        self.healing = false;
        let (jump, first_step) = self.breaks.pass(t);
        self.logs.corner();
        if let (true, Some(next)) = (jump, self.breaks.next()) {
            let t = initial::settle(
                self.c,
                self.options,
                self.tran,
                self.h_max,
                (t, next),
                &mut self.now.x,
                eval,
                &mut self.now.hist,
                &mut self.logs,
            )?;
            self.arrive(t);
        }
        self.restart();
        self.h = self.h.min(first_step.max(self.breaks.apart()));
        self.h = self.h.min(self.tenth_of_gap());
        Ok(())
    }

    /// Record that the run has reached time `t`, with the solution, state
    /// variables and delayed devices' records of that time already in place.
    fn arrive(&mut self, t: f64) {
        self.now.t = t;
        self.now.raise_peaks();
        self.samples.push(t, &self.now.x);
        self.breaks.add(self.logs.take_echoes());
    }

    /// Start a new segment at the last accepted point: nothing before it is
    /// used from here on, and integration starts again with backward Euler.
    fn restart(&mut self) {
        self.logs.corner();
        self.segment = Segment::new(&self.now, &self.samples, &self.logs);
    }

    /// A tenth of the way to the next breakpoint: the longest first step
    /// after a corner. (Infinite at the end of the run.)
    fn tenth_of_gap(&self) -> f64 {
        self.breaks
            .next()
            .map_or(f64::INFINITY, |next| 0.1 * (next - self.now.t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sharpened_derivatives_are_exact_for_a_parabola() {
        // y = 3 - 2 t + 5 t^2, as the voltage of a 2 F capacitor: at t = 0.3
        // its derivative is 1, and the last step's slope was 0.5.
        let y = |t: f64| 3.0 - 2.0 * t + 5.0 * t * t;
        let (t0, t1, t) = (0.0, 0.2, 0.3);
        let point = |t: f64| Point {
            t,
            y: vec![y(t)],
            x: Vec::new(),
        };
        let mut hist = [History {
            y: y(t),
            dy: 2.0 * (y(t) - y(t1)) / (t - t1),
            ..History::default()
        }];
        assert!((hist[0].dy - 1.0).abs() < 1e-12);
        sharpen_derivatives(&[Quantity::Charge], t, [&point(t0), &point(t1)], &mut hist);
        assert!((hist[0].dy - 2.0).abs() < 1e-12, "{}", hist[0].dy);
    }
}
