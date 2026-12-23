//! `Hxxx n+ n- vname r`: a linear current-controlled voltage source.
//!
//! Supported input: two nodes, the name of the controlling independent
//! voltage source, and a transresistance in ohms (any real number, zero and
//! negative included). No parameters or flags.
//!
//! It holds `v(n+) - v(n-) = r * i(vname)`, where `i(vname)` is the
//! controlling source's branch current (positive into its `+` node, through
//! it, and out of its `-` node). Its own current is a branch unknown,
//! reported as `i(hxxx)` with the same convention as an independent voltage
//! source. The controlling source is resolved as for
//! [`crate::cccs`]: it may appear anywhere in the netlist, and a name that is
//! no element, or names anything but an independent voltage source, is a
//! line-numbered error.
//!
//! - DC and transient: a voltage-source branch with `-r` in the
//!   controlling branch's column of its own row.
//! - AC: the same, in both halves of the system.

use crate::cccs::controlling_branch;
use crate::device::reject_extras;
use crate::{
    ac, Ac, Bind, Build, Dc, Device, DeviceError, History, Lin, Node, NoiseSource, Nonlinear,
    Reactive, Step, Tran, Unknowns,
};
use spice_mna::System;
use spice_netlist::Element;

pub struct Ccvs {
    name: String,
    line: usize,
    pos: Node,
    neg: Node,
    /// The controlling source's name, as written (lowercase).
    control: String,
    /// Its own branch current unknown, set in `bind`.
    k: usize,
    /// The controlling source's branch current unknown, set in `bind`.
    kc: usize,
    ohms: f64,
}

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    reject_extras(e, 1)?;
    Ok(Box::new(Ccvs {
        name: e.name.clone(),
        line: e.line,
        pos: b.node(&e.card.nodes[0]),
        neg: b.node(&e.card.nodes[1]),
        control: e.card.refs[0].clone(),
        k: usize::MAX,
        kc: usize::MAX,
        ohms: e.card.values[0],
    }))
}

impl Ccvs {
    fn lin(&self, out: &mut Vec<Lin>) {
        out.push(Lin::Branch {
            pos: self.pos,
            neg: self.neg,
            k: self.k,
            ohms: 0.0,
            volts: 0.0,
        });
        out.push(Lin::Terms {
            row: Some(self.k),
            terms: [(Some(self.kc), -self.ohms), (None, 0.0)],
            rhs: 0.0,
        });
    }
}

impl Device for Ccvs {
    fn unknowns(&self) -> Unknowns {
        Unknowns {
            branches: vec![self.name.clone()],
            ..Unknowns::default()
        }
    }

    fn bind(&mut self, b: &Bind) -> Result<(), DeviceError> {
        self.k = b.branches[0];
        self.kc = controlling_branch(b, &self.name, self.line, &self.control)?;
        Ok(())
    }

    fn dc_linear(&self, _dc: &Dc, out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        self.lin(out);
        Ok(())
    }

    fn nonlinear(&self) -> Option<&dyn Nonlinear> {
        None
    }

    fn load_ac(&self, sys: &mut System, ac: &Ac) {
        let n = ac.n;
        ac::branch(sys, n, self.pos, self.neg, self.k);
        sys.add(Some(self.k), Some(self.kc), -self.ohms);
        sys.add(Some(self.k + n), Some(self.kc + n), -self.ohms);
    }

    fn noise(&self, _: &Ac) -> Option<Vec<NoiseSource>> {
        Some(Vec::new())
    }

    fn value_derivative(&self, x: &[f64]) -> Option<Vec<(Node, f64)>> {
        Some(vec![(Some(self.k), -x[self.kc])])
    }

    fn breakpoints(&self, _tran: &Tran) -> Result<Vec<f64>, DeviceError> {
        Ok(Vec::new())
    }

    fn tran_linear(&self, _: &Step, _: &[History], out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        self.lin(out);
        Ok(())
    }

    fn reactive(&self) -> Option<&dyn Reactive> {
        None
    }
}

#[cfg(test)]
mod tests {
    use crate::cccs::tests::{bind_error, solve_ac, solve_dc};
    use crate::testing::bench;
    use crate::{Build, Dc, DcMode, DeviceError, Lin};

    #[test]
    fn output_is_r_times_the_control_current() {
        // 1 mA flows into V1's + node (i(v1) = +1 mA), so H1 holds
        // v(o) = r * 1 mA, and delivers v(o) / 1k into R2: its own current,
        // into its + node, is -v(o) / 1k. Nodes a, b, o; i(v1) is 3, i(h1) 4.
        for r in [2e3, -500.0, 0.0] {
            let b = bench(&format!(
                "I1 0 a DC 1m\nV1 a b DC 0\nR1 b 0 1k\nH1 o 0 v1 {r}\nR2 o 0 1k"
            ));
            let x = solve_dc(&b);
            let vo = r * 1e-3;
            assert!((x[3] - 1e-3).abs() < 1e-15, "i(v1) = {}", x[3]);
            assert!((x[2] - vo).abs() < 1e-12, "r {r}: v(o) = {}", x[2]);
            assert!((x[4] + vo / 1e3).abs() < 1e-15, "r {r}: i(h1) = {}", x[4]);
        }
    }

    #[test]
    fn output_moves_by_r_times_the_control() {
        // A finite difference of the solved circuit: dv(o) / dI = r, with a
        // floating H1 and the control defined after it.
        let out = |i: f64| {
            let b = bench(&format!(
                "H1 p q v1 -330\nR2 p 0 1k\nR3 q 0 2k\nI1 0 a DC {i}\nV1 b a DC 0.2\nR1 b 0 1k"
            ));
            let x = solve_dc(&b);
            x[0] - x[1]
        };
        let (i, di) = (1e-3, 1e-6);
        let fd = (out(i + di) - out(i - di)) / (2.0 * di);
        // V1 is turned around, so i(v1) = -I and dv / dI = +330.
        assert!((fd - 330.0).abs() < 1e-6, "{fd}");
    }

    #[test]
    fn stamps_are_a_branch_with_minus_r_in_the_control_column() {
        let b = bench("V1 a 0 DC 1\nR1 a 0 1\nH1 o 0 v1 47\nR2 o 0 1");
        let mut lin = Vec::new();
        b.devices[2]
            .dc_linear(&Dc { mode: DcMode::Op }, &mut lin)
            .unwrap();
        // Nodes a, o; then i(v1) = 2, i(h1) = 3.
        assert_eq!(
            lin,
            [
                Lin::Branch {
                    pos: Some(1),
                    neg: None,
                    k: 3,
                    ohms: 0.0,
                    volts: 0.0
                },
                Lin::Terms {
                    row: Some(3),
                    terms: [(Some(2), -47.0), (None, 0.0)],
                    rhs: 0.0
                },
            ]
        );
        let step = crate::Step {
            tran: crate::Tran {
                tstep: 1e-6,
                tstop: 1e-3,
            },
            t: 1e-6,
            h: 1e-6,
            method: crate::Method::BackwardEuler,
        };
        let mut tran = Vec::new();
        b.devices[2].tran_linear(&step, &[], &mut tran).unwrap();
        assert_eq!(tran, lin);
    }

    #[test]
    fn ac_transresistance_is_real_in_both_halves() {
        // A j A AC current through V1; H1 of 4 ohms: v(o) = 4j.
        let b = bench("I1 0 a AC 1 90\nV1 a 0 DC 0\nH1 o 0 v1 4\nR2 o 0 1");
        let (re, im) = solve_ac(&b, 1e3);
        // Nodes a, o; i(v1) is 2, i(h1) 3.
        assert!(re[1].abs() < 1e-12 && (im[1] - 4.0).abs() < 1e-12);
        assert!(re[3].abs() < 1e-12 && (im[3] + 4.0).abs() < 1e-12);
    }

    #[test]
    fn bad_controls_and_extras_are_refused() {
        let e = bind_error("R1 a 0 1\nH1 a 0 vx 2");
        assert_eq!(
            e.to_string(),
            "line 3: h1: controlling source vx is not in the netlist"
        );
        let e = bind_error("L1 a 0 1m\nH1 b 0 l1 2");
        assert_eq!(
            e.to_string(),
            "line 3: h1: controlling source l1 is not an independent voltage source"
        );
        let e = bind_error("R1 a 0 1\nH1 a 0 h1 2");
        assert_eq!(
            e.to_string(),
            "line 3: h1: controlling source h1 is not an independent voltage source"
        );
        for body in ["H1 a 0 v1 2 m=2", "H1 a 0 v1 2 off"] {
            let n = spice_netlist::parse(&format!("t\nV1 a 0 1\n{body}\n.end\n")).unwrap();
            let node = |_: &str| None;
            let b = Build::new(&n, &node);
            match super::build(&n.elements[1], &b) {
                Err(DeviceError::Netlist { line: 3, .. }) => {}
                Err(other) => panic!("{body}: {other}"),
                Ok(_) => panic!("{body} was built"),
            }
        }
    }
}
