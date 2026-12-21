//! Small-signal AC analysis (`.ac dec`).
//!
//! Every device stamps its small-signal model, linearized at the DC
//! operating point ([`spice_devices::Device::load_ac`]). Each frequency's
//! complex system is solved as the real system `[[G, -B], [B, G]]` of twice
//! the size with [`spice_mna::solve`], so it gets the same refinement and
//! accuracy checks as a DC solve, and a refused solve at any frequency fails
//! the whole sweep.

use crate::circuit::{solve_error, Circuit};
use crate::{AcSweep, SimError};
use num_complex::Complex64;
use spice_devices::Ac;
use spice_mna::System;

/// ngspice's relative tolerance on the last point of a sweep: a point is
/// included while `f <= fstop + delta * fstop * RELTOL`, where `delta` is the
/// ratio between points. The golden data was generated with
/// `reltol = 1e-6`, so that is the value matched here.
const SWEEP_RELTOL: f64 = 1e-6;

/// The frequencies of `.ac dec points fstart fstop`, computed as ngspice
/// does: `fstart`, then repeated multiplication by `10^(1/points)` while the
/// result stays within the stop frequency (see [`SWEEP_RELTOL`]).
pub(crate) fn decade_points(points: u32, fstart: f64, fstop: f64) -> Vec<f64> {
    let delta = (10f64.ln() / f64::from(points)).exp();
    let limit = fstop + delta * fstop * SWEEP_RELTOL;
    let mut out = Vec::new();
    let mut f = fstart;
    while f <= limit {
        out.push(f);
        f *= delta;
    }
    out
}

/// The AC sweep of `c` linearized at operating point `x_op`, where the
/// nonlinear devices' evaluation points are `eval_op`.
pub(crate) fn sweep(
    c: &Circuit,
    x_op: &[f64],
    eval_op: &[f64],
    freqs: Vec<f64>,
) -> Result<AcSweep, SimError> {
    let n = c.u.len();
    if n == 0 {
        // Nothing but ground: nothing to report, as for an operating point.
        return Ok(AcSweep {
            freq: freqs,
            ..AcSweep::default()
        });
    }
    let mut solutions = Vec::with_capacity(freqs.len());
    for &f in &freqs {
        let omega = 2.0 * std::f64::consts::PI * f;
        let mut sys = System::new(2 * n);
        for (d, slot) in c.devices.iter().zip(&c.slots) {
            let ac = Ac {
                n,
                omega,
                x_op,
                eval_op: &eval_op[slot.eval.clone()],
            };
            d.load_ac(&mut sys, &ac);
        }
        let x = spice_mna::solve(&sys)
            .map_err(|e| {
                // Unknown k + n is the imaginary part of unknown k.
                let e = match e {
                    spice_mna::SolveError::Singular { index } => {
                        spice_mna::SolveError::Singular { index: index % n }
                    }
                    spice_mna::SolveError::NonFinite { row } => {
                        spice_mna::SolveError::NonFinite { row: row % n }
                    }
                    other => other,
                };
                solve_error(e, &c.u, &format!("in the AC analysis at {f:e} Hz"), false)
            })?
            .x;
        solutions.push(x);
    }
    let at = |k: usize| -> Vec<Complex64> {
        solutions
            .iter()
            .map(|x| Complex64::new(x[k], x[k + n]))
            .collect()
    };
    Ok(AcSweep {
        voltages: c
            .u
            .nodes
            .iter()
            .enumerate()
            .map(|(i, name)| (name.clone(), at(i)))
            .collect(),
        currents: c
            .u
            .branches
            .iter()
            .map(|(name, k)| (name.clone(), at(*k)))
            .collect(),
        freq: freqs,
    })
}
