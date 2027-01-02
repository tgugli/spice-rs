//! Newton-Raphson for circuits with nonlinear devices.
//!
//! Each iteration stamps the linear part of the circuit and every nonlinear
//! device linearized at its evaluation points, solves, and then:
//! - damps the update, as ngspice's node damping does: an update that moves
//!   some node by more than 10 V is scaled down to move it by 10 V (but by no
//!   less than a tenth of the step). This applies only when the step was
//!   solved at unlimited evaluation points: after a limited step the
//!   iterate can be far from the evaluation points, and damping would keep
//!   it there, so that each limiting call pushed the evaluation point
//!   further up (a hard-driven exponential characteristic then never
//!   converges). Not on the first iteration either, whose update is from
//!   the arbitrary starting guess;
//! - has each device limit its next evaluation points
//!   ([`spice_devices::Nonlinear::limit`], SPICE-style step limiting).
//!
//! Iterates on the way are solved with `spice_mna::solve_unverified`, which
//! skips the solver's condition estimate and error bound (most of the cost
//! of a solve). The iterate that is accepted has its system solved again
//! with every check, and the answer is that solve's, or its refusal; one
//! that never converges has its last system checked too, so a refusal is
//! reported as such.
//!
//! An iteration has converged only if it was neither damped nor limited, its
//! update is small (`RELTOL` relative plus `VNTOL` / `ABSTOL` absolute), and
//! the circuit's own equations, with the nonlinear currents evaluated
//! exactly at the new solution, balance to `RELTOL` of the currents meeting
//! at each node plus `ABSTOL`. In DC the first iteration never counts: its
//! update is from the starting guess, so it is small by coincidence when the
//! answer is the guess (all zeros, for two diodes back to back with no
//! input), while the devices are still linearized far from it. Otherwise,
//! after the iteration cap, the answer is an error: the last iterate is never
//! returned as a result.

mod fast;

pub(crate) use fast::{solve as solve_fast, FastState};

use crate::circuit::{solve_error, Circuit};
use crate::SimError;
use spice_devices::{History, Lin, Step};
use spice_mna::{LinearSolver, System};
use spice_timing::{self as timing, Counter, Phase};

/// Relative convergence tolerance on updates and on equation residuals.
/// Far tighter than ngspice's default 1e-3 (and the golden data's 1e-6), so
/// the iteration's own error is negligible against the acceptance
/// tolerances; Newton converges quadratically, so this costs an iteration
/// or two.
pub(crate) const RELTOL: f64 = 1e-9;
/// Absolute tolerance on node voltages and on branch (KVL) equations, V.
pub(crate) const VNTOL: f64 = 1e-12;
/// Absolute tolerance on branch currents and on node (KCL) equations, A.
pub(crate) const ABSTOL: f64 = 1e-15;
/// The convergence test's tolerances. A netlist's `.options` can only tighten
/// them (see the `options` module).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Tolerances {
    pub reltol: f64,
    pub vntol: f64,
    pub abstol: f64,
}

impl Default for Tolerances {
    fn default() -> Self {
        Tolerances {
            reltol: RELTOL,
            vntol: VNTOL,
            abstol: ABSTOL,
        }
    }
}

/// The rounding of the unknowns allowed for in equation residuals, relative
/// (a few ulps: the linear solver refines each unknown to about one).
const ROUNDING: f64 = 16.0 * f64::EPSILON;
/// ngspice's node damping threshold, V.
const DAMP_THRESHOLD: f64 = 10.0;
/// ngspice's smallest node damping factor.
const DAMP_MIN: f64 = 0.1;

/// Why a Newton solve stopped without an answer.
pub(crate) enum NewtonError {
    /// The linear solver refused a step; already a complete error.
    Solve(SimError),
    /// No convergence within the iteration cap.
    NoConvergence { iterations: usize, detail: String },
}

/// The circuit's equations `F(x) = A x - b` (KCL rows: current leaving the
/// node; branch rows: KVL), with the nonlinear devices evaluated exactly
/// at `x`. For each row:
/// - `F`;
/// - the sum of the magnitudes of the device terms that make it up (per
///   device, as a device's terms move together), the scale its tolerance is
///   relative to;
/// - how much `F` moves when every unknown moves by one relative unit (each
///   conductance times the magnitudes of its node voltages), so a tolerance
///   can allow for the rounding of the unknowns themselves: a 1 S conductance
///   between two nodes near 1 kV carries a current known only to about
///   `ulp(1000) * 1 S`, 1e-13 A, however exact the solution.
#[derive(Debug, Clone, Copy, Default)]
struct Residual {
    f: f64,
    scale: f64,
    rounding: f64,
}

/// A transient step's charge currents: the step, and every state variable's
/// history at its start.
type Charges<'a> = Option<(&'a Step, &'a [History])>;

fn residual(c: &Circuit, lin: &[Lin], x: &[f64], charges: Charges) -> Vec<Residual> {
    let mut r = vec![Residual::default(); c.u.len()];
    let v = |k: Option<usize>| k.map_or(0.0, |i| x[i]);
    // Current `i` leaving node `k`, from a device whose current moves by
    // `rounding` when its node voltages move by one relative unit.
    let node = |k: Option<usize>, i: f64, rounding: f64, r: &mut [Residual]| {
        if let Some(k) = k {
            let row = &mut r[k];
            row.f += i;
            row.scale += i.abs();
            row.rounding += rounding;
        }
    };
    for l in lin {
        match *l {
            Lin::G { a, b, g } => {
                let i = g * (v(a) - v(b));
                let rounding = g.abs() * (v(a).abs() + v(b).abs());
                node(a, i, rounding, &mut r);
                node(b, -i, rounding, &mut r);
            }
            Lin::I { from, to, amps } => {
                node(from, amps, 0.0, &mut r);
                node(to, -amps, 0.0, &mut r);
            }
            Lin::Branch {
                pos,
                neg,
                k,
                ohms,
                volts,
            } => {
                node(pos, x[k], x[k].abs(), &mut r);
                node(neg, -x[k], x[k].abs(), &mut r);
                let terms = [v(pos), -v(neg), -ohms * x[k], -volts];
                let magnitude: f64 = terms.iter().map(|t| t.abs()).sum();
                let row = &mut r[k];
                row.f += terms.iter().sum::<f64>();
                row.scale += magnitude;
                row.rounding += magnitude;
            }
            Lin::Terms { row, terms, rhs } => {
                let parts = terms.map(|(u, coeff)| coeff * v(u));
                let rounding = parts.iter().map(|p| p.abs()).sum();
                node(row, parts.iter().sum::<f64>() - rhs, rounding, &mut r);
            }
        }
    }
    let _t = timing::enter(Phase::Currents);
    for (d, _, states) in c.nonlinear() {
        let mut add = |k: Option<usize>, i: f64, rounding: f64| node(k, i, rounding, &mut r);
        d.currents(x, &mut add);
        if let (Some((step, hist)), false) = (charges, states.is_empty()) {
            d.charge_currents(x, step, &hist[states], &mut add);
        }
    }
    r
}

/// The circuit linearized at `eval`, transposed: its solution for an output
/// at one unknown is how far that unknown moves per unit in each equation.
fn adjoint(c: &Circuit, lin: &[Lin], eval: &[f64], charges: Charges) -> System {
    let _t = timing::enter(Phase::Linearize);
    let mut sys = System::new(c.u.len());
    let mut ends = Vec::new();
    for l in lin {
        l.stamp(&mut sys);
        ends.push(sys.term_count());
    }
    for (d, slot, states) in c.nonlinear() {
        d.load(&mut sys, &eval[slot.clone()]);
        if let (Some((step, hist)), false) = (charges, states.is_empty()) {
            d.load_charges(&mut sys, &eval[slot], step, &hist[states]);
        }
        ends.push(sys.term_count());
    }
    sys.transposed(&ends)
}

/// Whether rounding explains every one of `updates`, `(unknown, size)`.
///
/// Rounding leaves each equation off by up to [`ROUNDING`] times its
/// `rounding` (a residual's), and the inverse of the matrix carries that to
/// the unknowns. A source's current shows it most: it is what is left of the
/// other currents at its nodes, and when those are large and cancel, as the
/// capacitors' on a driven node do in a short step, it moves by more than
/// its own size says. So does whatever that current controls.
fn only_rounding(
    updates: &[(usize, f64)],
    residual: &[Residual],
    mut adjoint: System,
    solver: LinearSolver,
) -> bool {
    updates.iter().all(|&(i, size)| {
        adjoint.clear_rhs();
        adjoint.add_rhs(Some(i), 1.0);
        let Ok(row) = spice_mna::solve_unverified_with_solver(&adjoint, solver) else {
            return false;
        };
        let moves: f64 = {
            let rows = row.iter().zip(residual);
            rows.map(|(w, r)| w.abs() * r.rounding).sum()
        };
        size <= ROUNDING * moves
    })
}

/// How to run one Newton solve.
pub(crate) struct Params<'a> {
    pub max_iterations: usize,
    /// Where, for solver errors: "in the DC operating point".
    pub context: &'a str,
    /// Whether a singular matrix gets the DC hints (see `solve_error`).
    pub dc_hint: bool,
    /// The convergence tolerances (see [`Tolerances`]).
    pub tol: Tolerances,
    /// Node damping, as ngspice applies it: in the DC operating point only.
    pub damping: bool,
    /// In a transient step, what the devices' charge currents need; `None`
    /// at DC, where charges carry no current.
    pub charges: Charges<'a>,
    /// The linear solver.
    pub solver: LinearSolver,
}

/// Solve the circuit with linear part `lin` and every nonlinear device.
///
/// `x` is the starting guess and receives the answer; `eval` holds every
/// nonlinear device's starting evaluation points (from
/// [`spice_devices::Nonlinear::dc_start`] for a DC operating point, from the
/// previous time point in a transient). A circuit without nonlinear devices
/// is solved with one linear solve. Returns the number of iterations taken.
pub(crate) fn solve(
    c: &Circuit,
    lin: &[Lin],
    x: &mut [f64],
    eval: &mut [f64],
    p: &Params,
) -> Result<usize, NewtonError> {
    let _t = timing::newton();
    c.allow_tangents(false);
    let result = iterate(c, lin, x, eval, p);
    if result.is_err() {
        timing::count(Counter::NewtonFailures, 1);
    }
    result
}

/// What [`solve`] does.
fn iterate(
    c: &Circuit,
    lin: &[Lin],
    x: &mut [f64],
    eval: &mut [f64],
    p: &Params,
) -> Result<usize, NewtonError> {
    let Params {
        max_iterations,
        context,
        dc_hint,
        damping,
        tol: limits,
        charges,
        solver,
    } = *p;
    let iterations = match charges {
        Some(_) => Counter::TranIterations,
        None => Counter::DcIterations,
    };
    let n = c.u.len();
    // The linear part is the same in every iteration: stamp it once, and
    // go back to it before stamping each new linearization.
    let mut sys = c.scratch.take().unwrap_or_else(|| System::new(n));
    sys.restart(n);
    let stamping = timing::enter(Phase::LinearParts);
    for l in lin {
        l.stamp(&mut sys);
    }
    drop(stamping);
    let linear_part = sys.mark();
    // Linearize the circuit at `eval`.
    let load = |sys: &mut System, eval: &[f64]| {
        let _t = timing::enter(Phase::Linearize);
        sys.reset(&linear_part);
        for (d, slot, states) in c.nonlinear() {
            d.load(sys, &eval[slot.clone()]);
            if let (Some((step, hist)), false) = (charges, states.is_empty()) {
                d.load_charges(sys, &eval[slot], step, &hist[states]);
            }
        }
    };
    let refused = |e| NewtonError::Solve(solve_error(e, &c.u, context, dc_hint));
    // Solve that system with every check of `spice_mna::solve`.
    // `spice_mna::solve_unverified`, for an iterate that isn't being accepted,
    // leaves out the condition estimate and error bound. The two give the same
    // answer, bit for bit, when the full solve accepts it with the same
    // arithmetic.
    let verified = |sys: &System, solver: LinearSolver| {
        let solution = spice_mna::solve_with_solver(sys, solver);
        solution.map(|s| s.x).map_err(refused)
    };
    if c.nonlinear.is_empty() {
        timing::count(iterations, 1);
        load(&mut sys, eval);
        x.copy_from_slice(&verified(&sys, solver)?);
        c.scratch.set(Some(sys));
        return Ok(1);
    }

    let mut solver = solver;
    let nodes = c.u.node_count();
    let mut last = String::from("no iterations were allowed");
    let mut last_worst = f64::INFINITY;
    // Whether the evaluation points of this iteration's solve were limited.
    let mut limited = false;
    // The evaluation points each iteration's system was linearized at.
    let mut used = eval.to_vec();
    for iteration in 1..=max_iterations {
        timing::count(iterations, 1);
        used.copy_from_slice(eval);
        load(&mut sys, eval);
        let full = spice_mna::solve_unverified_with_solver(&sys, solver).map_err(refused)?;

        let mut damped = false;
        let mut x_new = full.clone();
        if damping && iteration > 1 && !limited {
            let max_move = (0..nodes)
                .map(|i| (full[i] - x[i]).abs())
                .fold(0.0, f64::max);
            if max_move > DAMP_THRESHOLD {
                let factor = (DAMP_THRESHOLD / max_move).max(DAMP_MIN);
                for i in 0..n {
                    x_new[i] = x[i] + factor * (full[i] - x[i]);
                }
                damped = true;
            }
        }

        limited = false;
        let limiting = timing::enter(Phase::EvalPoints);
        for (d, slot, _) in c.nonlinear() {
            limited |= d.limit(&x_new, &mut eval[slot]);
        }
        drop(limiting);

        let res = residual(c, lin, &x_new, charges);

        // The largest update, relative to its tolerance, and every one that
        // is over it.
        let (mut worst, mut worst_at) = (0.0, 0);
        let mut over = Vec::new();
        for i in 0..n {
            let abs = if i < nodes {
                limits.vntol
            } else {
                limits.abstol
            };
            let tol = limits.reltol * x_new[i].abs().max(x[i].abs()) + abs;
            let size = (x_new[i] - x[i]).abs();
            let r = size / tol;
            if r.is_nan() || r > worst {
                (worst, worst_at) = (r, i);
            }
            if r.is_nan() || r > 1.0 {
                over.push((i, size));
            }
        }
        // (`damping` is on in DC only.)
        let mut update_small = worst <= 1.0 && !(damping && iteration == 1);
        let shrinking = worst < last_worst;
        last_worst = worst;
        let delta = x_new[worst_at] - x[worst_at];
        x.copy_from_slice(&x_new);

        let (mut worst_res, mut worst_res_at) = (0.0, 0);
        for (i, row) in res.iter().enumerate() {
            let abs = if i < nodes {
                limits.abstol
            } else {
                limits.vntol
            };
            let tol = limits.reltol * row.scale + ROUNDING * row.rounding + abs;
            let r = row.f.abs() / tol;
            if r.is_nan() || r > worst_res {
                (worst_res, worst_res_at) = (r, i);
            }
        }
        let balanced = worst_res <= 1.0;

        // Updates that stopped shrinking although every equation holds may
        // be all rounding, which more iterations don't reduce and a shorter
        // step makes larger.
        if !update_small && !shrinking && balanced && !damped && !limited {
            let adjoint = adjoint(c, lin, &used, charges);
            update_small = only_rounding(&over, &res, adjoint, solver);
        }

        if update_small && balanced && !damped && !limited {
            // Accept this iterate only as the fully checked solve of its
            // system answers it: that solve refuses an ill-conditioned or
            // inaccurate system, and otherwise gives this same answer.
            let checked = verified(&sys, solver)?;
            if checked
                .iter()
                .zip(&full)
                .all(|(a, b)| a.to_bits() == b.to_bits())
            {
                c.scratch.set(Some(sys));
                return Ok(iteration);
            }
            // The check refused that answer, and solved the system again with
            // more digits. The iteration goes on from there, with as many.
            solver = LinearSolver::Extended;
            x.copy_from_slice(&checked);
        }
        last = format!(
            "after the last iteration {} moved by {delta:e}{}{}, and the equation at {} \
             is off by {:e} ({:.3e} times its tolerance)",
            c.u.describe(worst_at),
            if damped { " (damped)" } else { "" },
            if limited {
                "; a device was still limiting its evaluation point"
            } else {
                ""
            },
            c.u.describe(worst_res_at),
            res[worst_res_at].f,
            worst_res,
        );
    }
    // A refused solve says more than "no convergence": check the last
    // iteration's system as every iteration's used to be.
    if max_iterations > 0 {
        verified(&sys, solver)?;
    }
    Err(NewtonError::NoConvergence {
        iterations: max_iterations,
        detail: last,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use spice_devices::DcMode;

    #[test]
    fn terms_stamp_and_residual_agree() {
        // A transconductance of 1 mS from v(a), pushing its current into b
        // (through 1k to ground, so v(b) = v(a)), and a term in v1's branch
        // row making it v(a) - 0.5 v(b) = 2 + 1. A ground column is dropped.
        let n = spice_netlist::parse("t\nV1 a 0 2\nR1 b 0 1k\n.end\n").unwrap();
        let c = Circuit::compile(&n, &Default::default()).unwrap();
        let (a, b, k) = (Some(0), Some(1), 2);
        let mut lin = c.dc_stamps(DcMode::Op).unwrap();
        lin.push(Lin::Terms {
            row: b,
            terms: [(a, -1e-3), (None, 0.0)],
            rhs: 0.0,
        });
        lin.push(Lin::Terms {
            row: Some(k),
            terms: [(b, -0.5), (None, 7.0)],
            rhs: 1.0,
        });
        let mut sys = System::new(c.u.len());
        for l in &lin {
            l.stamp(&mut sys);
        }
        let x = spice_mna::solve(&sys).unwrap().x;
        // v(a) - 0.5 v(b) = 3 and v(b) = v(a): v(a) = v(b) = 6.
        assert!(
            (x[0] - 6.0).abs() < 1e-12 && (x[1] - 6.0).abs() < 1e-12,
            "{x:?}"
        );
        let r = residual(&c, &lin, &x, None);
        for (i, r) in r.iter().enumerate() {
            let (f, tol) = (r.f, RELTOL * r.scale + ROUNDING * r.rounding + ABSTOL);
            assert!(f.abs() <= tol, "row {i}: {f:e} vs {tol:e}");
        }
        // Off the solution, each row is A x - b.
        let y = [1.0, 3.0, 0.25];
        let r = residual(&c, &lin, &y, None);
        let ay = sys.matrix().mul(&y);
        for i in 0..3 {
            let want = ay[i] - sys.rhs()[i];
            assert!(
                (r[i].f - want).abs() < 1e-15,
                "row {i}: {} vs {want}",
                r[i].f
            );
        }
    }
}
