//! Poles and zeros (`.pz in+ in- out+ out- vol|cur pol|zer|pz`) of the
//! circuit linearized at the DC operating point, in rad/s.
//!
//! With `Y(s) = G + s C` the small-signal matrix with the input at zero, `b`
//! the equations a unit of input drives and `c` the output port (+1 and -1
//! at its nodes), the transfer function is `-det [Y b; c' 0] / det Y`. The
//! zeros are the roots of the numerator and the poles those of the
//! denominator ([`spice_mna::pencil`]). As in ngspice, a mode of the circuit
//! that the input can't move or the output can't see is both a pole and a
//! zero.
//!
//! What the input is:
//!
//! - `vol`: a voltage source across the input port. If the netlist has one
//!   there it is the input, whether or not it has an `AC` value; otherwise
//!   one is added.
//! - `cur`: a current into the port. A voltage source across it with an
//!   `AC` value becomes that current source; one without would short the
//!   input, an error.
//!
//! Either way the source's branch stays in the circuit, so a controlled
//! source that senses its current still does. ngspice instead takes out
//! every voltage source with an `AC` value, wherever it is, and its current
//! then reads zero. One that isn't across the input is refused here, as
//! opening it would change the circuit.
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

    // The branch of the netlist's own source across the input.
    let mut source: Option<usize> = None;
    // Y, with room for the border.
    let mut g = Matrix::zeros(n + 1);
    let mut c = Matrix::zeros(n + 1);
    for (i, (e, d)) in netlist.elements.iter().zip(&l.c.devices).enumerate() {
        if e.letter() == 'v' {
            let across = card.input.iter().all(|k| e.card.nodes.contains(k));
            let has_ac = e.card.source.as_ref().is_some_and(|s| s.ac.is_some());
            if across && source.is_some() {
                return Err(error(format!(
                    "{} is a second voltage source across the input",
                    e.name
                )));
            }
            if across && card.current_input && !has_ac {
                return Err(error(format!(
                    "{} shorts the input: give it an AC value to make it the input",
                    e.name
                )));
            }
            if across {
                // Its current in its nodes, and then either its voltage or
                // its current is zero.
                let k = l.branch(&e.name);
                source = Some(k);
                for (node, v) in e.card.nodes.iter().zip([1.0, -1.0]) {
                    if let Some(i) = l.c.u.node(node) {
                        g.add(i, k, v);
                        if !card.current_input {
                            g.add(k, i, v);
                        }
                    }
                }
                if card.current_input {
                    g.add(k, k, 1.0);
                }
                continue;
            }
            if has_ac {
                return Err(error(format!(
                    "{} has an AC value but is not across the input",
                    e.name
                )));
            }
        }
        if d.delayed().is_some() {
            // Checked by name: a short delay's stamps are proportional to
            // frequency to within rounding at the frequencies below.
            return Err(error(format!(
                "{} is a transmission line or has another delay, so the circuit has no finite \
                 set of poles",
                e.name
            )));
        }
        let stamps = |omega: f64| {
            let mut sys = System::new(2 * n);
            d.load_ac(&mut sys, &l.ac(i, omega));
            sys.entries()
        };
        // Far apart, so that a delay as short as a transistor's excess
        // phase shows.
        const HIGH: f64 = 1e12;
        let (one, high) = (stamps(1.0), stamps(HIGH));
        // Row r + n, column c of [G, -B; B, G] is B, which is s C at s = j.
        let proportional = one.len() == high.len()
            && one.iter().zip(&high).all(|(a, b)| {
                let scale = if (a.0 < n) == (a.1 < n) { 1.0 } else { HIGH };
                (a.0, a.1) == (b.0, b.1) && (scale * a.2 - b.2).abs() <= 1e-12 * b.2.abs()
            });
        if !proportional {
            return Err(error(format!(
                "{} is not made of resistances, capacitances and inductances alone (a \
                 delay, such as a BJT's PTF, has no finite set of poles)",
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
    // Add `[b; r' 0]` to Y, where b is the input and r is +1 and -1 at
    // `row`.
    let bordered = |row: [Node; 2]| {
        let mut m = g.clone();
        let drive = match source {
            Some(k) => [Some(k), None],
            None => input,
        };
        for (to_row, port) in [(false, drive), (true, row)] {
            for (k, v) in port.into_iter().zip([1.0, -1.0]) {
                if let Some(k) = k {
                    let (r, c) = if to_row { (n, k) } else { (k, n) };
                    m.add(r, c, v);
                }
            }
        }
        m
    };
    let mut result = PolesZeros::default();
    if card.poles {
        let m = if source.is_none() && !card.current_input {
            // The border is a voltage source across the input.
            bordered(input)
        } else {
            let mut m = g.clone();
            m.add(n, n, 1.0);
            m
        };
        result.poles = Some(roots(
            &m,
            "the circuit's matrix is singular at every frequency (check for a floating \
             node or a loop of voltage sources)",
        )?);
    }
    if card.zeros {
        result.zeros = Some(roots(
            &bordered(output),
            "the input has no effect on the output, or the circuit's matrix is singular, \
             so there are no zeros to find",
        )?);
    }
    Ok(result)
}
