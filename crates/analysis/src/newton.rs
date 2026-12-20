//! Newton-Raphson for circuits with diodes.
//!
//! Each iteration stamps the linear part of the circuit and every junction
//! linearized at its evaluation point, solves, and then:
//! - damps the update, as ngspice's node damping does: an update that moves
//!   some node by more than 10 V is scaled down to move it by 10 V (but by no
//!   less than a tenth of the step). This applies only when the step was
//!   solved at unlimited junction voltages: after a limited step the
//!   iterate's junction voltages can be far from the evaluation points, and
//!   damping would keep them there, so that each `pnjlim` call pushed the
//!   evaluation point further up (a 1 kV source through 1 ohm into a diode
//!   then never converges). Not on the first iteration either, whose update
//!   is from the arbitrary starting guess;
//! - limits each junction's next evaluation point with SPICE's `pnjlim`
//!   ([`spice_devices::Diode::limit`]).
//!
//! An iteration has converged only if it was neither damped nor limited, its
//! update is small (`RELTOL` relative plus `VNTOL` / `ABSTOL` absolute), and
//! the circuit's own equations, with the junction currents evaluated
//! exactly at the new solution, balance to `RELTOL` of the currents meeting
//! at each node plus `ABSTOL`. Otherwise, after the iteration cap, the
//! answer is an error: the last iterate is never returned as a result.

use crate::circuit::{solve_error, Circuit, Lin};
use crate::SimError;
use spice_mna::System;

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
/// node; branch rows: KVL), with the junctions evaluated exactly at their
/// voltages in `x`. Returns, per row:
/// - `F`;
/// - the sum of the magnitudes of the device terms that make it up (per
///   device, as a device's terms move together), the scale its tolerance is
///   relative to;
/// - how much `F` moves when every unknown moves by one relative unit (each
///   conductance times the magnitudes of its node voltages), so a tolerance
///   can allow for the rounding of the unknowns themselves: a 1 ohm resistor
///   between two nodes near 1 kV carries a current known only to about
///   `ulp(1000) / 1 ohm`, 1e-13 A, however exact the solution.
struct Residual {
    f: Vec<f64>,
    scale: Vec<f64>,
    rounding: Vec<f64>,
}

fn residual(c: &Circuit, lin: &[Lin], x: &[f64]) -> Residual {
    let n = c.u.len();
    let mut r = Residual {
        f: vec![0.0; n],
        scale: vec![0.0; n],
        rounding: vec![0.0; n],
    };
    let v = |k: Option<usize>| k.map_or(0.0, |i| x[i]);
    // Current `i` leaving node `k`, from a device whose current moves by
    // `rounding` when its node voltages move by one relative unit.
    let node = |k: Option<usize>, i: f64, rounding: f64, r: &mut Residual| {
        if let Some(k) = k {
            r.f[k] += i;
            r.scale[k] += i.abs();
            r.rounding[k] += rounding;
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
                r.f[k] += terms.iter().sum::<f64>();
                r.scale[k] += magnitude;
                r.rounding[k] += magnitude;
            }
        }
    }
    for d in &c.diodes {
        let (i, g) = d.model.eval(d.vj(x));
        let rounding = g * (v(d.junction).abs() + v(d.cathode).abs());
        node(d.junction, i, rounding, &mut r);
        node(d.cathode, -i, rounding, &mut r);
    }
    r
}

/// How to run one Newton solve.
pub(crate) struct Params<'a> {
    pub max_iterations: usize,
    /// Where, for solver errors: "in the DC operating point".
    pub context: &'a str,
    /// Whether a singular matrix gets the DC hints (see `solve_error`).
    pub dc_hint: bool,
    /// Node damping, as ngspice applies it: in the DC operating point only.
    pub damping: bool,
}

/// Solve the circuit with linear part `lin` and every diode junction.
///
/// `x` is the starting guess and receives the answer; `vj` holds each
/// junction's starting evaluation point (`vcrit` for a DC operating point,
/// the previous time point's junction voltage in a transient). A circuit
/// without diodes is solved with one linear solve. Returns the number of
/// iterations taken.
pub(crate) fn solve(
    c: &Circuit,
    lin: &[Lin],
    x: &mut [f64],
    vj: &mut [f64],
    p: &Params,
) -> Result<usize, NewtonError> {
    let Params {
        max_iterations,
        context,
        dc_hint,
        damping,
    } = *p;
    let n = c.u.len();
    let linear_solve = |vj: &[f64]| -> Result<Vec<f64>, NewtonError> {
        let mut sys = System::new(n);
        for l in lin {
            l.stamp(&mut sys);
        }
        for (d, &v) in c.diodes.iter().zip(vj) {
            d.model.stamp(&mut sys, d.junction, d.cathode, v);
        }
        spice_mna::solve(&sys)
            .map(|s| s.x)
            .map_err(|e| NewtonError::Solve(solve_error(e, &c.u, context, dc_hint)))
    };
    if c.diodes.is_empty() {
        x.copy_from_slice(&linear_solve(vj)?);
        return Ok(1);
    }

    let nodes = c.u.node_count();
    let mut last = String::from("no iterations were allowed");
    // Whether the evaluation points of this iteration's solve were limited.
    let mut limited = false;
    for iteration in 1..=max_iterations {
        let full = linear_solve(vj)?;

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
        for (d, v) in c.diodes.iter().zip(vj.iter_mut()) {
            let (next, l) = d.model.limit(d.vj(&x_new), *v);
            *v = next;
            limited |= l;
        }

        // The largest update, relative to its tolerance.
        let (mut worst, mut worst_at) = (0.0, 0);
        for i in 0..n {
            let abs = if i < nodes { VNTOL } else { ABSTOL };
            let tol = RELTOL * x_new[i].abs().max(x[i].abs()) + abs;
            let r = (x_new[i] - x[i]).abs() / tol;
            if r.is_nan() || r > worst {
                (worst, worst_at) = (r, i);
            }
        }
        let update_small = worst <= 1.0;
        let delta = x_new[worst_at] - x[worst_at];
        x.copy_from_slice(&x_new);

        let res = residual(c, lin, x);
        let f = &res.f;
        let (mut worst_res, mut worst_res_at) = (0.0, 0);
        for i in 0..n {
            let abs = if i < nodes { ABSTOL } else { VNTOL };
            let tol = RELTOL * res.scale[i] + ROUNDING * res.rounding[i] + abs;
            let r = f[i].abs() / tol;
            if r.is_nan() || r > worst_res {
                (worst_res, worst_res_at) = (r, i);
            }
        }
        let balanced = worst_res <= 1.0;

        if update_small && balanced && !damped && !limited {
            return Ok(iteration);
        }
        last = format!(
            "after the last iteration {} moved by {delta:e}{}{}, and the equation at {} \
             is off by {:e} ({:.3e} times its tolerance)",
            c.u.describe(worst_at),
            if damped { " (damped)" } else { "" },
            if limited {
                "; a junction voltage was still being limited"
            } else {
                ""
            },
            c.u.describe(worst_res_at),
            f[worst_res_at],
            worst_res,
        );
    }
    Err(NewtonError::NoConvergence {
        iterations: max_iterations,
        detail: last,
    })
}
