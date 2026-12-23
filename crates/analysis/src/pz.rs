//! Poles and zeros (`.pz in+ in- out+ out- vol|cur pol|zer|pz`) of the
//! circuit linearized at the DC operating point, in rad/s.
//!
//! With `Y(s) = G + s C` the small-signal matrix without the input's
//! source, `b` the input port and `c` the output port (+1 and -1 at their
//! nodes), the transfer functions are ratios of determinants of bordered
//! matrices:
//!
//! - `v(out) / i(in)` (`cur`): `-det [Y b; c' 0] / det Y`;
//! - `v(out) / v(in)` (`vol`): `det [Y b; c' 0] / det [Y b; b' 0]`.
//!
//! The zeros are the roots of the numerator and the poles those of the
//! denominator ([`spice_mna::pencil`]). As in ngspice, a mode of the circuit
//! that the input can't move or the output can't see is both a pole and a
//! zero.
//!
//! The input's own source must not be part of `Y`. A voltage source
//! connected straight across the input port is taken out for `vol`, and
//! for `cur` if it has an `AC` value (without one it would short the
//! input, an error). ngspice takes out every voltage source with an `AC`
//! value, wherever it is; one that isn't across the input is refused here,
//! as opening it would change the circuit.
//!
//! `G` and `C` are read from the devices' AC stamps, so any device works
//! whose stamps are a constant plus something proportional to frequency;
//! others (delays) have no finite set of poles and are refused.

use crate::linear::Linearized;
use crate::{PolesZeros, SimError};
use num_complex::Complex64;
use spice_devices::Node;
use spice_mna::{pencil, Matrix, System};
use spice_netlist::{Netlist, PoleZero};

pub(crate) fn run(
    netlist: &Netlist,
    l: &Linearized,
    card: &PoleZero,
) -> Result<PolesZeros, SimError> {
    let error = |message: String| SimError::Netlist {
        line: card.line,
        message: format!(".pz: {message}"),
    };
    let n = l.c.u.len();
    let port = |nodes: &[String; 2]| [l.c.u.node(&nodes[0]), l.c.u.node(&nodes[1])];
    let (input, output) = (port(&card.input), port(&card.output));

    // Y, with room for the border.
    let mut g = Matrix::zeros(n + 1);
    let mut c = Matrix::zeros(n + 1);
    for (i, (e, d)) in netlist.elements.iter().zip(&l.c.devices).enumerate() {
        if e.letter() == 'v' {
            let across = card.input.iter().all(|k| e.card.nodes.contains(k));
            let has_ac = e.card.source.as_ref().is_some_and(|s| s.ac.is_some());
            if across && (has_ac || !card.current_input) {
                // Open: its current is zero.
                let k = l.branch(&e.name);
                g.add(k, k, 1.0);
                continue;
            }
            if across {
                return Err(error(format!(
                    "{} shorts the input: give it an AC value to have it left out",
                    e.name
                )));
            }
            if has_ac {
                return Err(error(format!(
                    "{} has an AC value but is not across the input",
                    e.name
                )));
            }
        }
        let stamps = |omega: f64| {
            let mut sys = System::new(2 * n);
            d.load_ac(&mut sys, &l.ac(i, omega));
            sys.entries()
        };
        let (one, two) = (stamps(1.0), stamps(2.0));
        // Row r + n, column c of [G, -B; B, G] is B, which is s C at s = j.
        let proportional = one.len() == two.len()
            && one.iter().zip(&two).all(|(a, b)| {
                let scale = if (a.0 < n) == (a.1 < n) { 1.0 } else { 2.0 };
                (a.0, a.1) == (b.0, b.1) && (scale * a.2 - b.2).abs() <= 1e-12 * b.2.abs()
            });
        if !proportional {
            return Err(error(format!(
                "{} is not made of resistances, capacitances and inductances alone",
                e.name
            )));
        }
        for (r, col, v) in one {
            if col < n {
                if r < n {
                    g.add(r, col, v);
                } else {
                    c.add(r - n, col, v);
                }
            }
        }
    }

    let roots = |g: &Matrix, undefined: &str| -> Result<Vec<Complex64>, SimError> {
        match pencil::roots(g, &c) {
            Ok(r) => Ok(r.iter().map(|&(re, im)| Complex64::new(re, im)).collect()),
            Err(pencil::PencilError::Singular) => Err(error(undefined.into())),
            Err(e) => Err(error(e.to_string())),
        }
    };
    let bordered = |row: [Node; 2]| {
        let mut m = g.clone();
        for (k, v) in input.into_iter().zip([1.0, -1.0]) {
            if let Some(k) = k {
                m.add(k, n, v);
            }
        }
        for (k, v) in row.into_iter().zip([1.0, -1.0]) {
            if let Some(k) = k {
                m.add(n, k, v);
            }
        }
        m
    };
    let mut result = PolesZeros::default();
    if card.poles {
        let m = if card.current_input {
            let mut m = g.clone();
            m.add(n, n, 1.0);
            m
        } else {
            bordered(input)
        };
        result.poles = roots(
            &m,
            "the circuit's matrix is singular at every frequency (check for a floating \
             node or a loop of voltage sources)",
        )?;
    }
    if card.zeros {
        result.zeros = roots(
            &bordered(output),
            "the input has no effect on the output, or the circuit's matrix is singular, \
             so there are no zeros to find",
        )?;
    }
    Ok(result)
}
