//! Devices: one module per element type, each implementing [`Device`].
//!
//! [`registry`] maps every element letter and `.model` type to its module.
//! What each device accepts and how it behaves in each analysis is
//! documented in its own module:
//!
//! - [`resistor`] (R), [`capacitor`] (C), [`inductor`] (L), [`vsource`]
//!   (V), [`isource`] (I), [`diode`] (D, `.model D`), [`vcvs`] (E),
//!   [`vccs`] (G), [`cccs`] (F), [`ccvs`] (H), [`mutual`] (K), [`vswitch`]
//!   (S, `.model SW`), [`cswitch`] (W, `.model CSW`), [`jfet`] (J,
//!   `.model NJF/PJF`), [`mosfet`] (M, `.model NMOS/PMOS`), [`bjt`] (Q,
//!   `.model NPN/PNP`), [`behavioral`] (B, and the expression forms of E, F,
//!   G and H), [`tline`] (T), [`ltra`] (O, `.model LTRA`), [`urc`] (U,
//!   `.model URC`), [`verilog_a`] (N, `.hdl`). A resistor and a capacitor can have a model too
//!   (`.model R`, `.model C`).
//!
//! Node arguments are unknown indices, with `None` for ground; branch
//! arguments are the index of a branch-current unknown.
//!
//! Branch currents follow the ngspice convention: positive current flows
//! into the element's first (+) node, through the element, and out of its
//! second node.
//!
//! The [`ac`] module stamps small-signal (complex) terms into a real system
//! of twice the size; see there.

pub mod constants;
pub mod device;
pub mod limiting;
pub mod noise;
pub mod registry;
mod series;
pub mod temperature;

pub mod capacitor;
pub mod diode;
pub mod inductor;
pub mod isource;
pub mod resistor;
pub mod vsource;
mod waveform;

pub mod behavioral;
pub mod bjt;
pub mod cccs;
pub mod ccvs;
mod compact;
pub mod cswitch;
pub mod jfet;
mod jfet2;
mod line;
pub mod ltra;
mod mos2;
mod mos23;
mod mos3;
mod mos_process;
pub mod mosfet;
pub mod mutual;
mod recent;
mod shared;
pub mod tline;
mod transistor;
pub mod urc;
pub mod vccs;
pub mod vcvs;
pub mod verilog_a;
pub mod vswitch;

pub use constants::{thermal_voltage, BOLTZMANN, CHARGE, GMIN, T_NOMINAL};
pub use device::{
    Ac, Approval, Bind, Build, Corner, Dc, DcMode, Delayed, Device, History, Method, Nonlinear,
    Past, Quantity, Reactive, Step, Tran, Unknowns, SETTLED,
};
pub use diode::Diode;
pub use temperature::{Temps, ZERO_CELSIUS};

pub use noise::NoiseSource;
pub use spice_compact::DeviceError;

use spice_mna::System;

/// A node: an unknown index, or `None` for ground.
pub type Node = Option<usize>;

/// The hint for a singular matrix at DC: the element topologies that leave
/// the MNA matrix singular there.
pub const SINGULAR_DC_HINT: &str = "Check for a node with no DC path to ground \
     (connected only through capacitors or current sources), a loop of \
     voltage sources and inductors, or a circuit with no ground node";

/// The hint for a singular matrix outside DC.
pub const SINGULAR_HINT: &str = "Check for a floating node or a loop of voltage sources";

/// A linear stamp, as a device hands it to the DC and transient analyses (a
/// capacitor in a transient step is a conductance and a current source).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Lin {
    /// A conductance between `a` and `b`.
    G { a: Node, b: Node, g: f64 },
    /// A fixed current from `from`, through the element, to `to`.
    I { from: Node, to: Node, amps: f64 },
    /// Branch current `k` from `pos` to `neg`, with
    /// `v(pos) - v(neg) - ohms * i = volts`.
    Branch {
        pos: Node,
        neg: Node,
        k: usize,
        ohms: f64,
        volts: f64,
    },
    /// Terms `c1 x[u1] + c2 x[u2]` added to the left-hand side of equation
    /// `row` and `rhs` to its right-hand side (a node's KCL row: current
    /// leaving it; a branch's row: volts), for controlled sources and
    /// couplings. A ground unknown contributes nothing. For example, a
    /// transconductance `gm` from control nodes `cp`, `cn`, driving its
    /// current out of `p` into `n`, is
    /// `Terms { row: p, terms: [(cp, gm), (cn, -gm)], rhs: 0.0 }` and
    /// `Terms { row: n, terms: [(cp, -gm), (cn, gm)], rhs: 0.0 }`.
    Terms {
        row: Node,
        terms: [(Node, f64); 2],
        rhs: f64,
    },
}

impl Lin {
    pub fn stamp(&self, sys: &mut System) {
        match *self {
            Lin::G { a, b, g } => sys.conductance(a, b, g),
            Lin::I { from, to, amps } => sys.current(from, to, amps),
            Lin::Branch {
                pos,
                neg,
                k,
                ohms,
                volts,
            } => thevenin_branch(sys, pos, neg, k, ohms, volts),
            Lin::Terms { row, terms, rhs } => {
                sys.add_group(row, &terms);
                if rhs != 0.0 {
                    sys.add_rhs(row, rhs);
                }
            }
        }
    }
}

/// A branch from `pos` to `neg` with current unknown `branch`, obeying
/// `v(pos) - v(neg) - ohms * i = volts`: a voltage source in series with a
/// resistance (a Thevenin source). With `ohms == 0` it is exactly an ideal
/// voltage source.
pub fn thevenin_branch(
    sys: &mut System,
    pos: Node,
    neg: Node,
    branch: usize,
    ohms: f64,
    volts: f64,
) {
    sys.branch(pos, neg, branch);
    sys.add_rhs(Some(branch), volts);
    if ohms != 0.0 {
        sys.add(Some(branch), Some(branch), -ohms);
    }
}

// ----------------------------------------------------------------------- AC

/// Small-signal (AC) stamps.
///
/// The complex system `(G + jB)(xr + j xi) = br + j bi` of `n` unknowns is
/// stamped as the real system `[[G, -B], [B, G]] [xr; xi] = [br; bi]` of
/// `2 n` unknowns: unknown `k` is the real part of complex unknown `k`, and
/// unknown `k + n` its imaginary part. Each function takes that `n`.
pub mod ac {
    use crate::Node;
    use spice_mna::System;

    /// The imaginary-part unknown of `x`.
    pub fn im(n: usize, x: Node) -> Node {
        x.map(|i| i + n)
    }

    /// A real conductance `g` between `a` and `b`.
    pub fn conductance(sys: &mut System, n: usize, a: Node, b: Node, g: f64) {
        sys.conductance(a, b, g);
        sys.conductance(im(n, a), im(n, b), g);
    }

    /// A susceptance `jB` between `a` and `b`: the current from `a` to `b` is
    /// `jB (v(a) - v(b))`.
    pub fn susceptance(sys: &mut System, n: usize, a: Node, b: Node, b_: f64) {
        let (ai, bi) = (im(n, a), im(n, b));
        // Real KCL rows: Re(jB v) = -B Im(v).
        sys.add_group(a, &[(ai, -b_), (bi, b_)]);
        sys.add_group(b, &[(bi, -b_), (ai, b_)]);
        // Imaginary KCL rows: Im(jB v) = B Re(v).
        sys.add_group(ai, &[(a, b_), (b, -b_)]);
        sys.add_group(bi, &[(b, b_), (a, -b_)]);
    }

    /// A current from `from` to `to` that `v(p) - v(q)` controls through the
    /// admittance `g + jB`.
    pub fn transadmittance(
        sys: &mut System,
        n: usize,
        (from, to): (Node, Node),
        (p, q): (Node, Node),
        g: f64,
        b: f64,
    ) {
        let (pi, qi) = (im(n, p), im(n, q));
        for (row, sign) in [(from, 1.0), (to, -1.0)] {
            let (g, b) = (sign * g, sign * b);
            if g != 0.0 {
                sys.add_group(row, &[(p, g), (q, -g)]);
                sys.add_group(im(n, row), &[(pi, g), (qi, -g)]);
            }
            if b != 0.0 {
                sys.add_group(row, &[(pi, -b), (qi, b)]);
                sys.add_group(im(n, row), &[(p, b), (q, -b)]);
            }
        }
    }

    /// The incidence of branch current `k` in both halves (see
    /// [`System::branch`]).
    pub fn branch(sys: &mut System, n: usize, pos: Node, neg: Node, k: usize) {
        sys.branch(pos, neg, k);
        sys.branch(im(n, pos), im(n, neg), k + n);
    }
}

#[cfg(test)]
pub(crate) mod testing {
    //! A minimal circuit harness for device unit tests: build devices from
    //! netlist text and number their unknowns as the analyses do.

    use crate::{
        registry, Bind, Build, Device, History, Method, Node, Nonlinear, Step, Tran, SETTLED,
    };
    use spice_mna::{Block, Quick, System};
    use spice_netlist::{parse, GROUND};

    pub struct Bench {
        pub devices: Vec<Box<dyn Device>>,
        /// Total unknowns.
        pub n: usize,
    }

    /// Check a device's transient charges at solution `x`, over a step from
    /// a nearby bias: with its static part, what it stamps equals what it
    /// reports there, and the matrix is the derivative of the reported
    /// currents. And that from a steady state at `x` the charges carry no
    /// current. Its block and its tangents are checked too.
    pub fn assert_charges_consistent(d: &dyn Device, x: &[f64]) {
        let (nl, re) = (d.nonlinear().unwrap(), d.reactive().unwrap());
        let step = Step {
            tran: Tran {
                tstep: 1e-9,
                tstop: 1e-6,
            },
            t: 1e-9,
            h: 1e-10,
            method: Method::Trapezoidal,
        };
        let n = x.len();
        let mut hist = vec![History::default(); re.states().len()];
        let before: Vec<f64> = x.iter().map(|v| 0.97 * v).collect();
        re.tran_init(&before, &mut hist);
        let currents = |x: &[f64]| {
            let mut out = vec![0.0; n];
            let mut add = |k: Node, i: f64, _: f64| {
                if let Some(k) = k {
                    out[k] += i
                }
            };
            nl.currents(x, &mut add);
            nl.charge_currents(x, &step, &hist, &mut add);
            out
        };
        let mut eval = vec![0.0; nl.eval_points()];
        nl.eval_from(x, &hist, &mut eval);
        let mut sys = System::new(n);
        nl.load(&mut sys, &eval);
        nl.load_charges(&mut sys, &eval, &step, &hist);
        let (matrix, exact) = (sys.matrix(), currents(x));
        let ax = matrix.mul(x);
        let scale = exact.iter().fold(0.0f64, |m, i| m.max(i.abs()));
        for i in 0..n {
            let stamped = ax[i] - sys.rhs()[i];
            assert!(
                (stamped - exact[i]).abs() < 1e-10 * scale,
                "{x:?} row {i}: {stamped:e} vs {:e}",
                exact[i]
            );
        }
        let largest = (0..n).fold(0.0f64, |m, i| m.max(matrix.get(i, i).abs()));
        for j in 0..n {
            let h = 1e-6;
            let moved = |h: f64| {
                let mut x = x.to_vec();
                x[j] += h;
                currents(&x)
            };
            let (up, down) = (moved(h), moved(-h));
            for i in 0..n {
                let fd = (up[i] - down[i]) / (2.0 * h);
                let got = matrix.get(i, j);
                assert!(
                    (got - fd).abs() < 1e-5 * largest,
                    "{x:?} d row {i} / d x{j}: {got:e} vs {fd:e}"
                );
            }
        }
        assert_block_is_the_stamps(nl, n, &eval, (&step, &hist));
        assert_tangents_are_close(d, x, &currents);
        re.tran_init(x, &mut hist);
        nl.charge_currents(x, &step, &hist, &mut |_, i, _| {
            assert!(i.abs() < 1e-12 * scale, "{x:?}: {i:e}");
        });
    }

    /// Check that what `d` adds to a [`Block`] solves to the same as what it
    /// stamps, with a conductance as large as its own from each of the `n`
    /// unknowns to ground.
    fn assert_block_is_the_stamps(
        d: &dyn Nonlinear,
        n: usize,
        eval: &[f64],
        charges: (&Step, &[History]),
    ) {
        for charges in [None, Some(charges)] {
            let stamp = |sys: &mut System| {
                d.load(sys, eval);
                if let Some((step, hist)) = charges {
                    d.load_charges(sys, eval, step, hist);
                }
            };
            let mut own = System::new(n);
            stamp(&mut own);
            let own = own.matrix();
            let g = (0..n).fold(1e-3, |m: f64, k| m.max(own.get(k, k).abs()));
            let mut sys = System::new(n);
            for k in 0..n {
                sys.conductance(Some(k), None, g);
                sys.add_rhs(Some(k), 1e-3 * g * k as f64);
            }
            let first = sys.end();
            stamp(&mut sys);
            let ends = [first, sys.end()];
            let mut quick = Quick::default();
            quick.load(&sys, &ends, &[]);
            let want = quick.solve().unwrap();
            quick.load(&sys, &ends, &[d.ends()]);
            let mut block = Block::default();
            d.load_block(eval, charges, &mut block);
            assert!(quick.replace_block(1, &block));
            let got = quick.solve().unwrap();
            let largest = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-11 * largest, "{eval:?}: {g:e} vs {w:e}");
            }
        }
    }

    /// Check that the states and `currents` of `d` close to `x`, from the
    /// tangent there, are off by far less than they changed.
    fn assert_tangents_are_close(d: &dyn Device, x: &[f64], currents: &dyn Fn(&[f64]) -> Vec<f64>) {
        let (nl, re) = (d.nonlinear().unwrap(), d.reactive().unwrap());
        // (Each voltage changes by its own amount, and by less than `SETTLED`.)
        let near: Vec<f64> = (0..x.len())
            .map(|k| x[k] + 1e-6 * [3.0, -2.0, 0.5, 1.2][k % 4])
            .collect();
        let at = |x: &[f64]| {
            let mut states = Vec::new();
            re.all_states(x, &mut states);
            [currents(x), states]
        };
        let exact = at(&near);
        // (Two others in between, so that what is known there is forgotten.)
        for shift in [0.1, 0.2] {
            at(&x
                .iter()
                .map(|v| v * (1.0 + shift) + shift)
                .collect::<Vec<_>>());
        }
        let here = at(x);
        nl.allow_tangents(SETTLED);
        let tangent = at(&near);
        nl.allow_tangents(0.0);
        for ((exact, here), tangent) in exact.iter().zip(&here).zip(&tangent) {
            let largest = |v: &[f64]| v.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let change: Vec<f64> = exact.iter().zip(here).map(|(a, b)| a - b).collect();
            let allowed = 1e-3 * largest(&change) + 1e-12 * largest(exact);
            for (j, (e, t)) in exact.iter().zip(tangent).enumerate() {
                assert!((e - t).abs() <= allowed, "{x:?} {j}: {t:e} vs {e:e}");
            }
        }
    }

    pub fn bench(body: &str) -> Bench {
        let netlist = parse(&format!("t\n{body}\n.end\n")).unwrap();
        let mut nodes: Vec<String> = Vec::new();
        for e in &netlist.elements {
            for n in &e.card.nodes {
                if n != GROUND && !nodes.contains(n) {
                    nodes.push(n.clone());
                }
            }
        }
        let node = |name: &str| nodes.iter().position(|n| n == name);
        let b = Build::new(&netlist, &node);
        let mut devices: Vec<Box<dyn Device>> = netlist
            .elements
            .iter()
            .map(|e| registry::build(e, &b).unwrap())
            .collect();
        let reqs: Vec<_> = devices.iter().map(|d| d.unknowns()).collect();
        let mut next = nodes.len();
        let internal: Vec<Vec<usize>> = reqs
            .iter()
            .map(|r| {
                (0..r.internal.len())
                    .map(|_| {
                        next += 1;
                        next - 1
                    })
                    .collect()
            })
            .collect();
        let branches: Vec<Vec<usize>> = reqs
            .iter()
            .map(|r| {
                (0..r.branches.len())
                    .map(|_| {
                        next += 1;
                        next - 1
                    })
                    .collect()
            })
            .collect();
        let names: Vec<String> = netlist.elements.iter().map(|e| e.name.clone()).collect();
        let branch_of = |name: &str| {
            let i = names.iter().position(|n| n == name)?;
            branches[i].first().copied()
        };
        for (i, d) in devices.iter_mut().enumerate() {
            d.bind(&Bind::new(&internal[i], &branches[i], &netlist, &branch_of))
                .unwrap();
        }
        Bench { n: next, devices }
    }
}
