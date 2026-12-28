//! Node voltages set by the netlist: `.nodeset`, `.ic`, and the start of a
//! transient run from initial conditions (`uic`).
//!
//! - `.nodeset v(n)=x` is a hint for every operating point of a nonlinear
//!   circuit (`.op`, `.ac`, `.tran`, and each point of `.dc` that is solved
//!   from scratch). The circuit is first solved with those nodes held at
//!   their voltages; then the hold is released and Newton-Raphson goes on
//!   from there. The answer passes the same convergence test as without
//!   the hint, which only decides where the iteration starts: it matters
//!   for circuits with several operating points. If the held circuit can't
//!   be solved, that is an error, rather than an answer that may be another
//!   operating point than the one the hint asked for.
//! - `.ic v(n)=x` holds the node during a transient run's own operating
//!   point, and lets it go at t = 0. Other analyses don't use it, as in
//!   ngspice. A node that can't be held there (such as one that a voltage
//!   source or an inductor ties to another voltage) is an error.
//! - With `uic` there is no operating point. The run starts from the state
//!   the initial conditions give: each capacitor's voltage and inductor's
//!   current is its `ic=`, or else follows from the `.ic` voltages, which
//!   are 0 where not given. `.nodeset` is not used.
//!
//! Releasing held nodes, or starting from given states, makes the rest of
//! the circuit jump at t = 0. [`release`] finds the solution just after:
//! the one where every state still has its value and every other unknown
//! satisfies the circuit's equations. [`settle`] does the same where a
//! source jumps during the run.

use crate::circuit::Circuit;
use crate::newton::{self, NewtonError};
use crate::past::Logs;
use crate::stepping::dc_solve;
use crate::{dc_newton, dc_start, Options, SimError};
use spice_devices::{DcMode, History, Lin, Method, Step, Tran};
use spice_timing::{self as timing, Phase};

/// The conductance that holds a node at its voltage, S (ngspice's).
const HOLD_G: f64 = 1e10;
/// How far a held node may be from its voltage, relative (to at least 1 V).
/// With [`HOLD_G`] that is 10 kA for 1 V: more means that something else
/// fixes the node's voltage.
const HOLD_RELTOL: f64 = 1e-6;
/// The length of the step in [`release`], relative to the run's largest
/// step: short enough that no state moves by an amount that matters to the
/// run, long enough that rounding doesn't drown a capacitor's current
/// (`C / h` times the change of its voltage).
const RELEASE_STEP_REL: f64 = 1e-6;

/// A node voltage from an `.ic` or `.nodeset` card.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Hold {
    /// The node's unknown index.
    pub node: usize,
    pub volts: f64,
    /// The card's line.
    pub line: usize,
}

impl Hold {
    fn stamp(&self, out: &mut Vec<Lin>) {
        out.push(Lin::G {
            a: Some(self.node),
            b: None,
            g: HOLD_G,
        });
        out.push(Lin::I {
            from: None,
            to: Some(self.node),
            amps: HOLD_G * self.volts,
        });
    }
}

/// One DC solve from scratch, with the fallbacks of [`dc_solve`], following
/// the `.nodeset` voltages: the solution and the evaluation points. `lin` is the circuit's linear part;
/// `context` and `analysis` are as in [`dc_newton`].
pub(crate) fn dc_from_scratch(
    c: &Circuit,
    lin: &[Lin],
    options: &Options,
    context: &str,
    analysis: &str,
) -> Result<(Vec<f64>, Vec<f64>), SimError> {
    let mut x = vec![0.0; c.u.len()];
    let mut eval = dc_start(c);
    // A linear circuit has one answer, which takes no guess.
    if !c.nodesets.is_empty() && !c.nonlinear.is_empty() {
        let mut held = lin.to_vec();
        for h in &c.nodesets {
            h.stamp(&mut held);
        }
        dc_solve(
            c,
            &held,
            &mut x,
            &mut eval,
            options,
            &format!("{context} with the .nodeset voltages held"),
            &format!("{analysis} with the .nodeset voltages held"),
        )?;
        // No stepping here: it starts over, so it could end at another
        // operating point than the hint's.
        dc_newton(c, lin, &mut x, &mut eval, options, context, analysis)?;
    } else {
        dc_solve(c, lin, &mut x, &mut eval, options, context, analysis)?;
    }
    Ok((x, eval))
}

/// Where a transient run starts.
pub(crate) struct Start {
    /// The solution at t = 0, and the nonlinear devices' evaluation points.
    pub x: Vec<f64>,
    pub eval: Vec<f64>,
    /// The solution to report at t = 0, where that is another one: with
    /// `.ic`, the operating point with the nodes still held, as ngspice
    /// reports it.
    pub reported: Option<Vec<f64>>,
    /// The delayed devices' record up to then.
    pub logs: Logs,
}

/// The start of a transient run: its operating point, with any `.ic` nodes
/// held and then released, or with `uic` the initial conditions. `h_max` is
/// the run's largest step.
pub(crate) fn start(
    c: &Circuit,
    options: &Options,
    tran: Tran,
    h_max: f64,
    uic: bool,
) -> Result<Start, SimError> {
    if uic && c.u.len() > 0 {
        return from_initial_conditions(c, options, tran, h_max);
    }
    if c.ics.is_empty() {
        let (x, eval) = crate::dc_solution(c, options, DcMode::TranOp)?;
        return Ok(Start {
            logs: Logs::new(c, 0.0, &x, h_max),
            x,
            eval,
            reported: None,
        });
    }
    let mut lin = c.dc_stamps(DcMode::TranOp)?;
    for h in &c.ics {
        h.stamp(&mut lin);
    }
    let (held, mut eval) = dc_from_scratch(
        c,
        &lin,
        options,
        "in the operating point with the .ic voltages held",
        "op with the .ic voltages held",
    )?;
    for h in &c.ics {
        let v = held[h.node];
        if (v - h.volts).abs() > HOLD_RELTOL * h.volts.abs().max(1.0) {
            let name = c.u.describe(h.node);
            return Err(SimError::Netlist {
                line: h.line,
                message: format!(
                    ".ic can't hold {name} at {:e} V: the rest of the circuit keeps it at \
                     {v:e} V (look for a voltage source, an inductor, a junction or a very \
                     small resistance there)",
                    h.volts
                ),
            });
        }
    }
    let mut hist = vec![History::default(); c.states.len()];
    for (d, slot) in c.devices.iter().zip(&c.slots) {
        if let Some(r) = d.reactive() {
            r.tran_init(&held, &mut hist[slot.states.clone()]);
        }
    }
    for (d, slot, states) in c.nonlinear() {
        d.accept(&eval[slot], &mut hist[states]);
    }
    restart(c, &held, &hist, &mut eval);
    let (x, eval, logs) = release(c, options, tran, h_max, hist, &held, &eval)?;
    Ok(Start {
        x,
        eval,
        reported: Some(held),
        logs,
    })
}

/// The start of a transient run with `uic`.
fn from_initial_conditions(
    c: &Circuit,
    options: &Options,
    tran: Tran,
    h_max: f64,
) -> Result<Start, SimError> {
    let mut x = vec![0.0; c.u.len()];
    for h in &c.ics {
        x[h.node] = h.volts;
    }
    for d in &c.devices {
        d.uic_unknowns(&mut x);
    }
    let mut hist = vec![History::default(); c.states.len()];
    for (d, slot) in c.devices.iter().zip(&c.slots) {
        if let Some(r) = d.reactive() {
            r.uic_init(&x, &mut hist[slot.states.clone()]);
        }
    }
    let mut eval = vec![0.0; c.eval_len];
    for (d, slot, states) in c.nonlinear() {
        d.uic_start(&x, &hist[states.clone()], &mut eval[slot.clone()]);
        d.accept(&eval[slot], &mut hist[states]);
    }
    let (x, eval, logs) = release(c, options, tran, h_max, hist, &x, &eval)?;
    Ok(Start {
        x,
        eval,
        reported: None,
        logs,
    })
}

/// The solution just after t = 0, with every state at its value in `hist`:
/// a backward Euler step at t = 0 too short for any state to move, in which
/// a capacitor is a voltage source in all but name, and an inductor a
/// current source.
///
/// Where the states contradict each other or a source, as when a discharged
/// capacitor sits across a voltage source, they jump in that step, with a
/// current (or voltage) impulse that has no meaningful height. So a second
/// step is taken from where the first one ends. It has nothing left to
/// jump, and gives the values after the impulse.
///
/// A transmission line had been in the state of solution `x` forever before
/// that. For its record, which must have increasing times, the two steps are
/// the last ones up to t = 0.
///
/// Newton-Raphson starts from guess `x` and evaluation points `eval`; if
/// that fails, from scratch.
fn release(
    c: &Circuit,
    options: &Options,
    tran: Tran,
    h_max: f64,
    mut hist: Vec<History>,
    x: &[f64],
    eval: &[f64],
) -> Result<(Vec<f64>, Vec<f64>, Logs), SimError> {
    let h = RELEASE_STEP_REL * h_max;
    let mut logs = Logs::new(c, -2.0 * h, x, h_max);
    let step = Step {
        tran,
        t: 0.0,
        h,
        method: Method::BackwardEuler,
    };
    let scratch = || Some((vec![0.0; c.u.len()], dc_start(c)));
    let (x, mut eval) = short_step(c, options, &step, (&hist, &logs), x, eval, scratch)?;
    accept(c, &step, &x, &eval, &mut hist);
    logs.record(c, -h, &x);
    logs.corner();
    restart(c, &x, &hist, &mut eval);
    let (x, eval) = short_step(c, options, &step, (&hist, &logs), &x, &eval, scratch)?;
    logs.record(c, 0.0, &x);
    logs.corner();
    Ok((x, eval, logs))
}

/// Cross a jump of a source at time `t` in the middle of a run, as
/// [`release`] crosses t = 0: two short steps, of which the first takes
/// the impulse. `x`, `eval` and `hist` are the solution, evaluation points
/// and history at `t`, before the jump, and become those at the time
/// returned, after it; `logs` gets both steps. That is at most a quarter of the way to `next`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn settle(
    c: &Circuit,
    options: &Options,
    tran: Tran,
    h_max: f64,
    (t, next): (f64, f64),
    x: &mut Vec<f64>,
    eval: &mut Vec<f64>,
    hist: &mut [History],
    logs: &mut Logs,
) -> Result<f64, SimError> {
    let h = (RELEASE_STEP_REL * h_max).min((next - t) / 8.0);
    let mut now = t;
    for _ in 0..2 {
        let step = Step {
            tran,
            t: now + h,
            h,
            method: Method::BackwardEuler,
        };
        now = step.t;
        restart(c, x, hist, eval);
        // Starting from scratch would forget the state of a switch.
        (*x, *eval) = short_step(c, options, &step, (hist, logs), x, eval, || None)?;
        accept(c, &step, x, eval, hist);
        logs.record(c, now, x);
        logs.corner();
    }
    Ok(now)
}

/// Set every nonlinear device's evaluation points to start a step from the
/// accepted solution `x` and its history. The points the last solve ended
/// at won't do: a switch's hold its state from before that solve.
fn restart(c: &Circuit, x: &[f64], hist: &[History], eval: &mut [f64]) {
    let _t = timing::enter(Phase::EvalPoints);
    for (d, slot, states) in c.nonlinear() {
        d.eval_from(x, &hist[states], &mut eval[slot]);
    }
}

/// Record an accepted step in the history.
pub(crate) fn accept(c: &Circuit, step: &Step, x: &[f64], eval: &[f64], hist: &mut [History]) {
    let _t = timing::enter(Phase::Currents);
    let before: Vec<f64> = hist.iter().map(|h| h.y).collect();
    for (d, slot) in c.devices.iter().zip(&c.slots) {
        if let Some(r) = d.reactive() {
            r.tran_accept(x, step, &mut hist[slot.states.clone()]);
        }
    }
    for (d, slot, states) in c.nonlinear() {
        d.accept(&eval[slot], &mut hist[states]);
    }
    for (h, y) in hist.iter_mut().zip(before) {
        h.y_prev = y;
    }
}

/// Solve `step` from guess `x` and evaluation points `eval`, with the
/// iterations and damping of an operating point, as its solution can be far
/// from the guess; if that fails, from the guess `fallback` gives, if any.
fn short_step(
    c: &Circuit,
    options: &Options,
    step: &Step,
    (hist, logs): (&[History], &Logs),
    x: &[f64],
    eval: &[f64],
    fallback: impl Fn() -> Option<(Vec<f64>, Vec<f64>)>,
) -> Result<(Vec<f64>, Vec<f64>), SimError> {
    let t = step.t;
    let context = format!("in the transient analysis at t={t:e}");
    let params = newton::Params {
        max_iterations: options.dc_max_iterations,
        context: &context,
        dc_hint: false,
        tol: options.newton_tolerances(),
        damping: true,
        charges: Some((step, hist)),
        solver: options.solver,
    };
    let lin = logs.stamps(c, step, hist)?;
    let solve_from = |mut x: Vec<f64>, mut eval: Vec<f64>| {
        newton::solve(c, &lin, &mut x, &mut eval, &params).map(|_| (x, eval))
    };
    solve_from(x.to_vec(), eval.to_vec())
        .or_else(|e| match fallback() {
            Some((x, eval)) => solve_from(x, eval),
            None => Err(e),
        })
        .map_err(|e| match e {
            NewtonError::Solve(e) => e,
            NewtonError::NoConvergence { iterations, detail } => SimError::NoConvergence {
                analysis: format!("tran at t={t:e}"),
                detail: format!(
                    "Newton-Raphson did not converge in {iterations} iterations; {detail}"
                ),
            },
        })
}
