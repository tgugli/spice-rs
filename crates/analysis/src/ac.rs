//! Small-signal AC analysis (`.ac`).
//!
//! Every device stamps its small-signal model, linearized at the DC
//! operating point ([`spice_devices::Device::load_ac`]). Each frequency's
//! complex system is solved as the real system `[[G, -B], [B, G]]` of twice
//! the size with [`spice_mna::solve`], so it gets the same refinement and
//! accuracy checks as a DC solve, and a refused solve at any frequency fails
//! the whole sweep.

use crate::linear::Linearized;
use crate::{AcSweep, SimError};
use num_complex::Complex64;
use spice_timing::{self as timing, Phase};

/// The AC sweep of a linearized circuit at `freqs`, in Hz.
pub(crate) fn sweep(l: &Linearized, freqs: Vec<f64>) -> Result<AcSweep, SimError> {
    let c = l.c;
    if c.u.len() == 0 {
        // Nothing but ground: nothing to report, as for an operating point.
        return Ok(AcSweep {
            freq: freqs,
            ..AcSweep::default()
        });
    }
    let mut solutions = Vec::with_capacity(freqs.len());
    for &f in &freqs {
        let sys = l.system(2.0 * std::f64::consts::PI * f);
        solutions.push(l.solve(&sys, &format!("in the AC analysis at {f:e} Hz"))?);
    }
    let _t = timing::enter(Phase::Results);
    let at =
        |k: usize| -> Vec<Complex64> { solutions.iter().map(|x| l.value(x, Some(k))).collect() };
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
