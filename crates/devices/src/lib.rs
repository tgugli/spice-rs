//! Device models: R, C, L, independent V/I sources, diode.
//!
//! Each function stamps one device into an MNA [`System`]. Node arguments
//! are unknown indices, with `None` for ground; branch arguments are the
//! index of the device's branch-current unknown.
//!
//! Branch currents follow the ngspice convention: positive current flows
//! into the element's first (+) node, through the element, and out of its
//! second node.

use spice_mna::System;

/// A resistor of `ohms` (non-zero) between `a` and `b`.
pub fn resistor(sys: &mut System, a: Option<usize>, b: Option<usize>, ohms: f64) {
    sys.conductance(a, b, 1.0 / ohms);
}

/// An independent current source driving `amps` from `pos`, through the
/// source, to `neg`.
pub fn current_source(sys: &mut System, pos: Option<usize>, neg: Option<usize>, amps: f64) {
    sys.current(pos, neg, amps);
}

/// An independent voltage source holding `v(pos) - v(neg) = volts`, with
/// branch current unknown `branch`.
pub fn voltage_source(
    sys: &mut System,
    pos: Option<usize>,
    neg: Option<usize>,
    branch: usize,
    volts: f64,
) {
    sys.branch(pos, neg, branch);
    sys.add_rhs(Some(branch), volts);
}

/// An inductor at DC: a short circuit (a 0 V source), so its current is
/// solved for as branch unknown `branch`.
pub fn inductor_dc(sys: &mut System, a: Option<usize>, b: Option<usize>, branch: usize) {
    voltage_source(sys, a, b, branch, 0.0);
}

/// A capacitor at DC: an open circuit, so it stamps nothing. It exists so
/// the DC treatment of every element is stated in one place.
pub fn capacitor_dc(_sys: &mut System, _a: Option<usize>, _b: Option<usize>) {}

#[cfg(test)]
mod tests {
    use super::*;
    use spice_mna::solve;

    #[test]
    fn divider_through_an_inductor() {
        // V1 in 0 10; L1 in a; R1 a mid 1k; R2 mid 0 3k; C1 mid 0.
        // Unknowns: in, a, mid, i(v1), i(l1).
        let (vin, va, vmid, iv, il) = (0, 1, 2, 3, 4);
        let mut s = System::new(5);
        voltage_source(&mut s, Some(vin), None, iv, 10.0);
        inductor_dc(&mut s, Some(vin), Some(va), il);
        resistor(&mut s, Some(va), Some(vmid), 1e3);
        resistor(&mut s, Some(vmid), None, 3e3);
        capacitor_dc(&mut s, Some(vmid), None);
        let x = solve(&s).unwrap().x;
        let want = [10.0, 10.0, 7.5, -2.5e-3, 2.5e-3];
        for (got, want) in x.iter().zip(want) {
            assert!((got - want).abs() <= 1e-15 * want.abs().max(1.0), "{x:?}");
        }
    }

    #[test]
    fn current_source_direction() {
        // I1 a 0 1m pulls 1 mA out of a, through 1k: v(a) = -1 V.
        let mut s = System::new(1);
        current_source(&mut s, Some(0), None, 1e-3);
        resistor(&mut s, Some(0), None, 1e3);
        let x = solve(&s).unwrap().x;
        assert!((x[0] + 1.0).abs() < 1e-15);
    }
}
