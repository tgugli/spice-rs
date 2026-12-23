//! The DC transfer function (`.tf output source`): the small-signal gain
//! from an independent source to an output, and the resistance seen at
//! each, at the DC operating point.
//!
//! - The gain is the output's change per unit of the source: for a current
//!   source with `m=` copies, per ampere of all of them together, as in
//!   ngspice.
//! - The input resistance is what the source sees; the output resistance is
//!   what a current pushed into the output nodes sees or, for an output
//!   current `i(vx)`, what a voltage in series with `vx` sees.
//! - A resistance through which a voltage source drives less than 1e-20 A
//!   per volt is reported as 1e20, ngspice's stand-in for infinity.
//!
//! ngspice up to 47 reports every output resistance of an output current as
//! 1e20: it takes the largest of 1e-20 and the current per volt, which is
//! negative (SPICE's sign for a source's current) for any passive circuit.
//! Here it is the resistance.

use crate::linear::Linearized;
use crate::{SimError, TransferFunction};
use spice_netlist::Netlist;

/// What stands for an infinite resistance.
const OPEN: f64 = 1e20;

/// The resistance that a unit voltage source with branch current `i` sees.
fn resistance(i: f64) -> f64 {
    if i.abs() < 1.0 / OPEN {
        OPEN
    } else {
        -1.0 / i
    }
}

pub(crate) fn run(
    netlist: &Netlist,
    l: &Linearized,
    card: &spice_netlist::TransferFunction,
) -> Result<TransferFunction, SimError> {
    let context = "in the transfer function (.tf)";
    let mut sys = l.system(0.0);
    let (pos, neg) = l.output(&card.output);
    let output = |x: &[f64]| l.value(x, pos).re - l.value(x, neg).re;

    sys.clear_rhs();
    let drive = l.source_drive(netlist, &card.source);
    for (row, v) in drive {
        sys.add_rhs(row, v);
    }
    let x = l.solve(&sys, context)?;
    let gain = output(&x);
    let input_resistance = if card.source.starts_with('v') {
        resistance(x[l.branch(&card.source)])
    } else {
        drive.iter().map(|&(k, v)| v * l.value(&x, k).re).sum()
    };

    sys.clear_rhs();
    l.drive_output(&mut sys, &card.output);
    let x = l.solve(&sys, context)?;
    let output_resistance = match card.output {
        spice_netlist::Output::Voltage { .. } => output(&x),
        spice_netlist::Output::Current(_) => resistance(output(&x)),
    };
    Ok(TransferFunction {
        gain,
        output_resistance,
        input_resistance,
    })
}
