//! Small-signal AC analysis (`.ac dec`).
//!
//! Every device is linearized at the DC operating point: a diode junction
//! is its small-signal conductance there (including `gmin`), capacitors are
//! `jωC`, inductors `jωL` in their branch. Each frequency's complex system is
//! solved as the real system `[[G, -B], [B, G]]` of twice the size with
//! [`spice_mna::solve`], so it gets the same refinement and accuracy checks as
//! a DC solve, and a refused solve at any frequency fails the whole sweep.

use crate::circuit::{solve_error, Circuit, Elem};
use crate::{AcSweep, SimError};
use num_complex::Complex64;
use spice_devices::ac;
use spice_mna::System;
use spice_netlist::SourceSpec;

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

fn phasor(spec: &SourceSpec) -> (f64, f64) {
    match spec.ac {
        Some(a) => {
            let ph = a.phase_degrees.to_radians();
            (a.magnitude * ph.cos(), a.magnitude * ph.sin())
        }
        None => (0.0, 0.0),
    }
}

/// The AC sweep of `c` linearized at operating point `x_op`.
pub(crate) fn sweep(c: &Circuit, x_op: &[f64], freqs: Vec<f64>) -> Result<AcSweep, SimError> {
    let n = c.u.len();
    if n == 0 {
        // Nothing but ground: nothing to report, as for an operating point.
        return Ok(AcSweep {
            freq: freqs,
            ..AcSweep::default()
        });
    }
    let gd: Vec<f64> = c
        .diodes
        .iter()
        .map(|d| d.model.eval(d.vj(x_op)).1)
        .collect();
    let mut solutions = Vec::with_capacity(freqs.len());
    for &f in &freqs {
        let omega = 2.0 * std::f64::consts::PI * f;
        let mut sys = System::new(2 * n);
        for e in &c.elems {
            match *e {
                Elem::R { a, b, ohms } => ac::conductance(&mut sys, n, a, b, 1.0 / ohms),
                Elem::C { a, b, farads } => ac::capacitor(&mut sys, n, a, b, omega, farads),
                Elem::L { a, b, k, henries } => ac::inductor(&mut sys, n, a, b, k, omega, henries),
                Elem::V {
                    pos, neg, k, spec, ..
                } => ac::voltage_source(&mut sys, n, pos, neg, k, phasor(spec)),
                Elem::I { pos, neg, spec, .. } => {
                    ac::current_source(&mut sys, n, pos, neg, phasor(spec))
                }
                Elem::D(i) => {
                    let d = &c.diodes[i];
                    if d.rs > 0.0 {
                        ac::conductance(&mut sys, n, d.anode, d.junction, 1.0 / d.rs);
                    }
                    ac::conductance(&mut sys, n, d.junction, d.cathode, gd[i]);
                }
            }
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
