//! Small-signal noise (`.noise v(out) source dec|oct|lin ...`).
//!
//! At each frequency every device's noise currents
//! ([`spice_devices::Device::noise`]), which are independent of each other,
//! reach the output through the circuit linearized at the operating point,
//! and their powers add up. One solve of the transposed system gives the
//! transfer from every one of them.
//!
//! - Output noise: the square root of that sum, V/√Hz.
//! - Input noise: the output noise divided by the gain from the named
//!   source, so it is in V/√Hz or A/√Hz. The gain is per unit of that
//!   source alone. ngspice uses the output of an `.ac` analysis instead,
//!   which is the same when the source has `AC 1` and no other source has an
//!   AC value; here the AC values don't matter.
//!
//! The totals integrated over the sweep, and each device's own part, are not
//! reported.

use crate::linear::Linearized;
use crate::{NoiseSpectrum, SimError};
use spice_netlist::Netlist;

pub(crate) fn run(
    netlist: &Netlist,
    l: &Linearized,
    card: &spice_netlist::Noise,
) -> Result<NoiseSpectrum, SimError> {
    let error = |message: String| SimError::Netlist {
        line: card.line,
        message,
    };
    // The equations the source is in, per unit of its value (its `m=` copies
    // all follow it).
    let drive = netlist
        .elements
        .iter()
        .zip(&l.c.devices)
        .find(|(e, _)| e.name == card.source)
        .and_then(|(_, d)| d.value_derivative(l.x_op))
        .expect("the parser checked that it is an independent source");
    let freq = card.sweep.frequencies();
    let mut result = NoiseSpectrum::default();
    for &f in &freq {
        let omega = 2.0 * std::f64::consts::PI * f;
        let mut sys = l.adjoint_system(omega);
        l.drive_output(&mut sys, &card.output);
        let y = l.solve(&sys, &format!("in the noise analysis at {f:e} Hz"))?;
        let mut power = 0.0;
        for (i, (e, d)) in netlist.elements.iter().zip(&l.c.devices).enumerate() {
            let sources = d.noise(&l.ac(i, omega)).ok_or_else(|| {
                error(format!(
                    ".noise: the noise of {} is not supported yet",
                    e.name
                ))
            })?;
            for s in sources {
                power += (l.value(&y, s.a) - l.value(&y, s.b)).norm_sqr() * s.density;
            }
        }
        let gain = drive
            .iter()
            .map(|&(k, v)| l.value(&y, k) * v)
            .sum::<num_complex::Complex64>()
            .norm();
        if gain == 0.0 {
            return Err(error(format!(
                ".noise: {} has no effect on the output at {f:e} Hz, so there is no \
                 input-referred noise",
                card.source
            )));
        }
        result.output.push(power.sqrt());
        result.input.push(power.sqrt() / gain);
    }
    result.freq = freq;
    Ok(result)
}
