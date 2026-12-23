//! What every transmission line has in common: two ports, a current unknown
//! for each, and the exact two-port equations of a uniform line at one
//! frequency. Used by [`crate::tline`] (T) and [`crate::ltra`] (O).
//!
//! A line of series impedance `z` and shunt admittance `y`, both for its
//! whole length, has `u = sqrt(z y)`, `e = exp(-u)` and `phi = (1 - e) / u`.
//! With both port currents flowing into the line at the port's first node,
//! its equations are
//!
//! - `(1 + e) (v1 - v2) = z phi (i1 - i2)`
//! - `(1 + e) (i1 + i2) = y phi (v1 + v2)`
//!
//! These are the sum and difference of the usual travelling wave equations.
//! In this form nothing cancels or blows up at low frequency, so DC is the
//! same equations at zero frequency: a line without shunt conductance is
//! its series resistance.

use crate::{Bind, Lin, Node, Unknowns};
use num_complex::Complex64;
use spice_mna::System;

/// A line's terminals and port currents.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Ports {
    /// Each port's node and return node.
    pub nodes: [(Node, Node); 2],
    /// Each port's current unknown, set in [`Ports::bind`]: the current
    /// into the line at the port's node, and out at its return node.
    pub i: [usize; 2],
}

impl Ports {
    /// Ports at four nodes, in netlist order.
    pub fn new(n: [Node; 4]) -> Ports {
        Ports {
            nodes: [(n[0], n[1]), (n[2], n[3])],
            i: [usize::MAX; 2],
        }
    }

    /// The two port currents, named as ngspice names them: `t1#i1` and
    /// `t1#i2`.
    pub fn unknowns(name: &str) -> Unknowns {
        Unknowns {
            branches: vec![format!("{name}#i1"), format!("{name}#i2")],
            ..Unknowns::default()
        }
    }

    pub fn bind(&mut self, b: &Bind) {
        self.i = [b.branches[0], b.branches[1]];
    }

    /// `[v1, i1, v2, i2]` in solution `x`.
    pub fn record(&self, x: &[f64], out: &mut Vec<f64>) {
        for ((p, q), k) in self.nodes.into_iter().zip(self.i) {
            out.extend([crate::device::voltage(x, p, q), x[k]]);
        }
    }

    /// The port currents' part in the nodes' equations.
    pub fn currents(&self, out: &mut Vec<Lin>) {
        for ((p, q), k) in self.nodes.into_iter().zip(self.i) {
            for (row, sign) in [(p, 1.0), (q, -1.0)] {
                out.push(Lin::Terms {
                    row,
                    terms: [(Some(k), sign), (None, 0.0)],
                    rhs: 0.0,
                });
            }
        }
    }

    /// Port `port`'s own equation: `v[0] v1 + v[1] v2 + i[0] i1 + i[1] i2 =
    /// rhs`, in volts.
    pub fn equation(&self, port: usize, v: [f64; 2], i: [f64; 2], rhs: f64, out: &mut Vec<Lin>) {
        let row = Some(self.i[port]);
        for ((p, q), v) in self.nodes.into_iter().zip(v) {
            if v != 0.0 {
                out.push(Lin::Terms {
                    row,
                    terms: [(p, v), (q, -v)],
                    rhs: 0.0,
                });
            }
        }
        out.push(Lin::Terms {
            row,
            terms: [(Some(self.i[0]), i[0]), (Some(self.i[1]), i[1])],
            rhs,
        });
    }

    /// The line's DC equations, for its whole series resistance `r` and
    /// shunt conductance `g`. `scale`, ohms, puts the second one in volts.
    pub fn dc(&self, r: f64, g: f64, scale: f64, out: &mut Vec<Lin>) {
        let (one_plus_e, phi) = two_port(Complex64::from(r), Complex64::from(g));
        let (d, z) = (one_plus_e.re, r * phi.re);
        let (s, y) = (scale * d, scale * g * phi.re);
        self.currents(out);
        self.equation(0, [d, -d], [-z, z], 0.0, out);
        self.equation(1, [-y, -y], [s, s], 0.0, out);
    }

    /// The line's small-signal equations, for its whole series impedance
    /// `z` and shunt admittance `y`, in a system of `n` complex unknowns.
    pub fn ac(&self, sys: &mut System, n: usize, z: Complex64, y: Complex64, scale: f64) {
        for ((p, q), k) in self.nodes.into_iter().zip(self.i) {
            for (row, sign) in [(p, 1.0), (q, -1.0)] {
                stamp(sys, n, row, &[(Some(k), Complex64::from(sign))]);
            }
        }
        let (d, phi) = two_port(z, y);
        let [(p1, q1), (p2, q2)] = self.nodes;
        let [i1, i2] = self.i.map(Some);
        let zp = z * phi;
        let terms = [(p1, d), (q1, -d), (p2, -d), (q2, d), (i1, -zp), (i2, zp)];
        stamp(sys, n, i1, &terms);
        let (s, yp) = (d * scale, y * phi * scale);
        let terms = [(p1, -yp), (q1, yp), (p2, -yp), (q2, yp), (i1, s), (i2, s)];
        stamp(sys, n, i2, &terms);
    }
}

/// `1 + exp(-u)` and `(1 - exp(-u)) / u`, with `u = sqrt(z y)`.
fn two_port(z: Complex64, y: Complex64) -> (Complex64, Complex64) {
    let u = (z * y).sqrt();
    let e = (-u).exp();
    let phi = if u.norm() < 1e-2 {
        // The series: the next term is below 1e-16.
        1.0 - u / 2.0 * (1.0 - u / 3.0 * (1.0 - u / 4.0 * (1.0 - u / 5.0 * (1.0 - u / 6.0))))
    } else {
        (1.0 - e) / u
    };
    (1.0 + e, phi)
}

/// Add complex `terms` to equation `row` of a system of `n` complex
/// unknowns (see [`crate::ac`]).
fn stamp(sys: &mut System, n: usize, row: Node, terms: &[(Node, Complex64)]) {
    let im = |k: Node| crate::ac::im(n, k);
    for &(col, c) in terms {
        sys.add_group(row, &[(col, c.re), (im(col), -c.im)]);
        sys.add_group(im(row), &[(col, c.im), (im(col), c.re)]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_port_is_smooth_through_zero() {
        for (z, y) in [
            (Complex64::new(1e-2, 0.9e-2), Complex64::new(0.0, 1e-2)),
            (Complex64::new(1.0, 0.0), Complex64::new(1e-4, 0.0)),
        ] {
            // Either side of where the series takes over.
            let k = 1e-2 / (z * y).sqrt().norm();
            let (a, b) = (k * (1.0 - 1e-9), k * (1.0 + 1e-9));
            let (_, below) = two_port(z * a, y * a);
            let (_, above) = two_port(z * b, y * b);
            assert!((below - above).norm() < 1e-10, "{below} {above}");
        }
        let (d, phi) = two_port(Complex64::from(5.0), Complex64::from(0.0));
        assert_eq!((d, phi), (Complex64::from(2.0), Complex64::from(1.0)));
    }
}
