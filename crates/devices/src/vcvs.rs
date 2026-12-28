//! `Exxx n+ n- nc+ nc- gain`: a linear voltage-controlled voltage source.
//!
//! Supported input: four nodes and a gain (any real number, including zero
//! and negative values). No parameters or flags; the `POLY`, `VALUE=`
//! and `TABLE` forms are in [`crate::behavioral`].
//!
//! It holds `v(n+) - v(n-) = gain (v(nc+) - v(nc-))`. Its current is a
//! branch unknown, reported as `i(exxx)`, with the same sign as an
//! independent voltage source's (positive flowing into `n+`, through the
//! source, out of `n-`), as in ngspice. The controlling nodes draw no
//! current.
//!
//! - DC and transient: the branch equation above, with no right-hand side.
//! - AC: the same real gain in the real and imaginary halves.

use crate::device::{reject_extras, voltage};
use crate::{
    ac, Ac, Bind, Build, Dc, Device, DeviceError, History, Lin, Node, NoiseSource, Nonlinear,
    Reactive, Step, Tran, Unknowns,
};
use spice_mna::System;
use spice_netlist::Element;

pub struct Vcvs {
    name: String,
    p: Node,
    n: Node,
    cp: Node,
    cn: Node,
    gain: f64,
    /// The branch current unknown, set in `bind`.
    k: usize,
}

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    reject_extras(e, 1)?;
    let node = |i: usize| b.node(&e.card.nodes[i]);
    Ok(Box::new(Vcvs {
        name: e.name.clone(),
        p: node(0),
        n: node(1),
        cp: node(2),
        cn: node(3),
        gain: e.card.values[0],
        k: usize::MAX,
    }))
}

impl Vcvs {
    /// `v(p) - v(n) - gain (v(cp) - v(cn)) = 0` in branch row `k`, and the
    /// branch current's incidence in the KCL rows of `p` and `n`.
    fn lin(&self, out: &mut Vec<Lin>) {
        let (k, g) = (self.k, self.gain);
        out.push(Lin::Branch {
            pos: self.p,
            neg: self.n,
            k,
            ohms: 0.0,
            volts: 0.0,
        });
        out.push(Lin::Terms {
            row: Some(k),
            terms: [(self.cp, -g), (self.cn, g)],
            rhs: 0.0,
        });
    }
}

impl Device for Vcvs {
    fn unknowns(&self) -> Unknowns {
        Unknowns {
            branches: vec![self.name.clone()],
            ..Unknowns::default()
        }
    }

    fn bind(&mut self, b: &Bind) -> Result<(), DeviceError> {
        self.k = b.branches[0];
        Ok(())
    }

    fn dc_linear(&self, _: &Dc, out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        self.lin(out);
        Ok(())
    }

    fn nonlinear(&self) -> Option<&dyn Nonlinear> {
        None
    }

    fn load_ac(&self, sys: &mut System, a: &Ac) {
        let (n, k, g) = (a.n, self.k, self.gain);
        ac::branch(sys, n, self.p, self.n, k);
        sys.add_group(Some(k), &[(self.cp, -g), (self.cn, g)]);
        sys.add_group(
            Some(k + n),
            &[(ac::im(n, self.cp), -g), (ac::im(n, self.cn), g)],
        );
    }

    fn noise(&self, _: &Ac) -> Option<Vec<NoiseSource>> {
        Some(Vec::new())
    }

    fn value_derivative(&self, x: &[f64]) -> Option<Vec<(Node, f64)>> {
        Some(vec![(Some(self.k), -voltage(x, self.cp, self.cn))])
    }

    fn steady(&self) -> bool {
        true
    }

    fn tran_linear(&self, _: &Step, _: &[History], out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        self.lin(out);
        Ok(())
    }

    fn breakpoints(&self, _: &Tran) -> Result<Vec<f64>, DeviceError> {
        Ok(Vec::new())
    }

    fn reactive(&self) -> Option<&dyn Reactive> {
        None
    }
}

#[cfg(test)]
mod tests {
    use crate::testing::{bench, Bench};
    use crate::{Ac, Dc, DcMode, Lin};
    use spice_mna::{solve, System};
    use spice_netlist::parse;

    fn dc(b: &Bench) -> Vec<f64> {
        let mut s = System::new(b.n);
        let mut lin = Vec::new();
        for d in &b.devices {
            d.dc_linear(&Dc { mode: DcMode::Op }, &mut lin).unwrap();
        }
        for l in &lin {
            l.stamp(&mut s);
        }
        solve(&s).unwrap().x
    }

    fn ac(b: &Bench) -> Vec<f64> {
        let mut s = System::new(2 * b.n);
        let x_op = vec![0.0; b.n];
        let a = Ac {
            n: b.n,
            omega: 1.0,
            x_op: &x_op,
            eval_op: &[],
        };
        for d in &b.devices {
            d.load_ac(&mut s, &a);
        }
        solve(&s).unwrap().x
    }

    // Unknowns: nodes in order of first appearance, then branches in
    // netlist order (v1, then e1).
    const STAGE: &str = "V1 c 0 2\nE1 o 0 c 0 GAIN\nR1 o 0 1k";

    #[test]
    fn output_is_gain_times_control_and_current_is_ngspice_signed() {
        for gain in [3.0, -2.5, 0.0] {
            let b = bench(&STAGE.replace("GAIN", &gain.to_string()));
            let x = dc(&b);
            // Nodes c, o; branches v1, e1.
            assert_eq!(b.n, 4);
            assert_eq!(x[1], 2.0 * gain, "gain {gain}");
            // 2 gain volts across 1k: the load current leaves o through
            // R1, so it enters E1 at its - node: i(e1) is negative.
            assert!((x[3] + 2.0 * gain / 1e3).abs() < 1e-18, "gain {gain}");
            // The control port draws nothing from V1.
            assert_eq!(x[2], 0.0, "gain {gain}");
        }
    }

    #[test]
    fn floating_output_follows_both_control_nodes() {
        // v(o, m) = 4 (v(a) - v(b)) with m held at 1 V.
        let b = bench("V1 a 0 3\nV2 b 0 1\nV3 m 0 1\nE1 o m a b 4\nR1 o m 2k");
        let x = dc(&b);
        // Nodes a, b, o, m.
        assert!((x[3] - x[2] - 8.0).abs() < 1e-12);
        assert_eq!(x[2], 1.0);
    }

    #[test]
    fn ac_gain_applies_to_both_halves() {
        let b = bench("V1 c 0 AC 1 90\nE1 o 0 c 0 -5\nR1 o 0 1k");
        let x = ac(&b);
        // V1's phasor is j (up to rounding of cos 90°); v(o) = -5 j.
        assert!(x[1].abs() < 1e-12, "{}", x[1]);
        assert!((x[1 + b.n] + 5.0).abs() < 1e-12, "{}", x[1 + b.n]);
    }

    #[test]
    fn stamps_are_the_branch_and_gain_terms() {
        let b = bench("E1 o 0 a b 2");
        let mut lin = Vec::new();
        b.devices[0]
            .dc_linear(&Dc { mode: DcMode::Op }, &mut lin)
            .unwrap();
        // Nodes o, a, b; branch 3.
        assert_eq!(
            lin,
            [
                Lin::Branch {
                    pos: Some(0),
                    neg: None,
                    k: 3,
                    ohms: 0.0,
                    volts: 0.0
                },
                Lin::Terms {
                    row: Some(3),
                    terms: [(Some(1), -2.0), (Some(2), 2.0)],
                    rhs: 0.0
                }
            ]
        );
    }

    #[test]
    fn extras_are_refused_with_the_line() {
        // (A second value is refused by the parser, with its line.)
        for (body, what) in [
            ("E1 o 0 a 0 2 off", "e1: \"off\" is not supported"),
            ("E1 o 0 a 0 2 m=2", "e1: parameter m is not supported"),
        ] {
            let n = parse(&format!("t\nR1 a 0 1\n{body}\n.end\n")).unwrap();
            let node = |_: &str| Some(0);
            let b = crate::Build::new(&n, &node);
            let e = super::build(&n.elements[1], &b).err().unwrap();
            assert_eq!(e.to_string(), format!("line 3: {what}"), "{body}");
        }
    }
}
