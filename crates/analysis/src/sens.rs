//! DC sensitivity (`.sens output`): how much an output moves at the DC
//! operating point per unit of each element's value.
//!
//! Every element with a single value that matters at DC is listed:
//! resistors (per ohm), independent sources (per volt or ampere of their DC
//! value) and linear controlled sources (per unit of gain). Model
//! parameters, which ngspice also lists, are not.
//!
//! The derivatives are exact, from one solve of the transposed small-signal
//! system: with the circuit's equations `F(x, p) = 0`, `d out / dp = -y .
//! dF/dp` where `(dF/dx)^T y` is the output's weights. (ngspice perturbs
//! each parameter instead, so its values carry a finite-difference error.)

use crate::linear::Linearized;
use crate::{Sensitivities, SimError};
use spice_netlist::Netlist;

pub(crate) fn run(
    netlist: &Netlist,
    l: &Linearized,
    card: &spice_netlist::Sensitivity,
) -> Result<Sensitivities, SimError> {
    let mut sys = l.adjoint_system(0.0);
    l.drive_output(&mut sys, &card.output);
    let y = l.solve(&sys, "in the sensitivity analysis (.sens)")?;
    let values = netlist
        .elements
        .iter()
        .zip(&l.c.devices)
        .filter_map(|(e, d)| {
            let terms = d.value_derivative(l.x_op)?;
            let s: f64 = terms.iter().map(|&(k, v)| l.value(&y, k).re * v).sum();
            // `0.0 -` rather than a negation, so that none is -0.
            Some((e.name.clone(), 0.0 - s))
        })
        .collect();
    Ok(Sensitivities { values })
}
