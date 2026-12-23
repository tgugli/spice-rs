//! `Fxxx n+ n- vname gain [m=..]`: a linear current-controlled current source.
//!
//! Supported input: two nodes, the name of the controlling independent
//! voltage source, and a current gain (any real number, zero and negative
//! included), and `m=`, the number of copies in parallel (1 by default). No
//! other parameters or flags.
//!
//! The source carries `gain * i(vname)` from `n+`, through the source, to
//! `n-`: the current leaves node `n+` and enters node `n-`, as in ngspice.
//! `i(vname)` is the controlling source's branch current, positive when it
//! flows into that source's `+` node, through it, and out of its `-` node.
//! The controlling source may appear anywhere in the netlist. A name that
//! is no element, or names anything but an independent voltage source, is
//! a line-numbered error.
//!
//! - DC and transient: the same linear stamp, `±gain` in the controlling
//!   branch's column of the `n+` and `n-` KCL rows.
//! - AC: the same real gain, in both halves of the system.

use crate::device::Extras;
use crate::{
    Ac, Bind, Build, Dc, Device, DeviceError, History, Lin, Node, NoiseSource, Nonlinear, Reactive,
    Step, Tran,
};
use spice_mna::System;
use spice_netlist::Element;

pub struct Cccs {
    name: String,
    line: usize,
    pos: Node,
    neg: Node,
    /// The controlling source's name, as written (lowercase).
    control: String,
    /// The controlling source's branch current unknown, set in `bind`.
    kc: usize,
    /// All copies together.
    gain: f64,
    /// The number of copies.
    m: f64,
}

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    let mut x = Extras::new(e, 1);
    let m = x.multiplier()?;
    x.finish()?;
    Ok(Box::new(Cccs {
        name: e.name.clone(),
        line: e.line,
        pos: b.node(&e.card.nodes[0]),
        neg: b.node(&e.card.nodes[1]),
        control: e.card.refs[0].clone(),
        kc: usize::MAX,
        gain: m * e.card.values[0],
        m,
    }))
}

/// The branch current unknown of `control`, the controlling source of
/// current-controlled element `name` on line `line`: it must name an
/// independent voltage source in the netlist.
pub(crate) fn controlling_branch(
    b: &Bind,
    name: &str,
    line: usize,
    control: &str,
) -> Result<usize, DeviceError> {
    let Some(e) = b.netlist.elements.iter().find(|e| e.name == control) else {
        return Err(DeviceError::at(
            line,
            format!("{name}: controlling source {control} is not in the netlist"),
        ));
    };
    if e.letter() != 'v' {
        return Err(DeviceError::at(
            line,
            format!("{name}: controlling source {control} is not an independent voltage source"),
        ));
    }
    b.branch_of(control).ok_or_else(|| {
        DeviceError::Unsupported(format!(
            "{name}: controlling source {control} has no branch current"
        ))
    })
}

impl Cccs {
    fn lin(&self, out: &mut Vec<Lin>) {
        let kc = Some(self.kc);
        for (row, g) in [(self.pos, self.gain), (self.neg, -self.gain)] {
            out.push(Lin::Terms {
                row,
                terms: [(kc, g), (None, 0.0)],
                rhs: 0.0,
            });
        }
    }
}

impl Device for Cccs {
    fn bind(&mut self, b: &Bind) -> Result<(), DeviceError> {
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
        for half in [0, n] {
            let at = |x: Node| x.map(|i| i + half);
            let kc = Some(self.kc + half);
            sys.add(at(self.pos), kc, self.gain);
            sys.add(at(self.neg), kc, -self.gain);
        }
    }

    fn noise(&self, _: &Ac) -> Option<Vec<NoiseSource>> {
        Some(Vec::new())
    }

    fn value_derivative(&self, x: &[f64]) -> Option<Vec<(Node, f64)>> {
        let i = self.m * x[self.kc];
        Some(vec![(self.pos, i), (self.neg, -i)])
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
pub(crate) mod tests {
    use crate::testing::{bench, Bench};
    use crate::{registry, Ac, Bind, Build, Dc, DcMode, DeviceError, Lin};
    use spice_mna::System;

    /// The DC solution of `b`.
    pub(crate) fn solve_dc(b: &Bench) -> Vec<f64> {
        let mut sys = System::new(b.n);
        let mut lin = Vec::new();
        for d in &b.devices {
            d.dc_linear(&Dc { mode: DcMode::Op }, &mut lin).unwrap();
        }
        for l in &lin {
            l.stamp(&mut sys);
        }
        spice_mna::solve(&sys).unwrap().x
    }

    /// The AC solution of `b` at `omega`, as (real parts, imaginary parts).
    pub(crate) fn solve_ac(b: &Bench, omega: f64) -> (Vec<f64>, Vec<f64>) {
        let x_op = vec![0.0; b.n];
        let mut sys = System::new(2 * b.n);
        let ac = Ac {
            n: b.n,
            omega,
            x_op: &x_op,
            eval_op: &[],
        };
        for d in &b.devices {
            d.load_ac(&mut sys, &ac);
        }
        let x = spice_mna::solve(&sys).unwrap().x;
        (x[..b.n].to_vec(), x[b.n..].to_vec())
    }

    /// The error from binding the devices of `body`.
    pub(crate) fn bind_error(body: &str) -> DeviceError {
        let n = spice_netlist::parse(&format!("t\n{body}\n.end\n")).unwrap();
        let node = |_: &str| None;
        let b = Build::new(&n, &node);
        let names: Vec<&str> = n.elements.iter().map(|e| e.name.as_str()).collect();
        let branch_of = |name: &str| names.iter().position(|&m| m == name);
        let mut errors = n.elements.iter().enumerate().filter_map(|(i, e)| {
            let mut d = registry::build(e, &b).unwrap();
            let br = [i];
            d.bind(&Bind::new(&[], &br, &n, &branch_of)).err()
        });
        errors.next().expect("an element fails to bind")
    }

    #[test]
    fn current_leaves_the_positive_node() {
        // 1 mA flows into V1's + node and through it (i(v1) = +1 mA), so F1
        // with gain 3 draws 3 mA out of node `o` through itself to ground,
        // and R2 sets v(o) = -3 mA * 1k. Node order: a, b, o; i(v1) is 3.
        for (gain, vo) in [(3.0, -3.0), (-0.5, 0.5), (0.0, 0.0)] {
            let b = bench(&format!(
                "I1 0 a DC 1m\nV1 a b DC 0\nR1 b 0 1k\nF1 o 0 v1 {gain}\nR2 o 0 1k"
            ));
            let x = solve_dc(&b);
            assert!((x[3] - 1e-3).abs() < 1e-15, "i(v1) = {}", x[3]);
            assert!((x[2] - vo).abs() < 1e-12, "gain {gain}: v(o) = {}", x[2]);
        }
    }

    #[test]
    fn output_current_moves_by_gain_times_the_control() {
        // A finite difference of the solved circuit: moving the controlling
        // current by dI moves F1's current (v(o) / -R2) by gain * dI.
        let out = |i: f64| {
            let b = bench(&format!(
                "I1 0 a DC {i}\nV1 a b DC 0.3\nR1 b 0 1k\nF1 o 0 v1 -1.75\nR2 o 0 2k"
            ));
            -solve_dc(&b)[2] / 2e3
        };
        let (i, di) = (2e-3, 1e-6);
        let fd = (out(i + di) - out(i - di)) / (2.0 * di);
        assert!((fd - -1.75).abs() < 1e-9, "{fd}");
    }

    #[test]
    fn forward_reference_and_reversed_control() {
        // The controlling source after F1, and turned around: i(v1) = -1 mA.
        let b = bench("F1 0 o v1 2\nR2 o 0 1k\nI1 0 a DC 1m\nV1 b a DC 0\nR1 b 0 1k");
        let x = solve_dc(&b);
        // Nodes: o, a, b; i(v1) is 3. F1 carries 2 * -1 mA from 0 to o:
        // 2 mA leaves o through F1, so v(o) = -2 V.
        assert!((x[3] + 1e-3).abs() < 1e-15, "i(v1) = {}", x[3]);
        assert!((x[0] + 2.0).abs() < 1e-12, "v(o) = {}", x[0]);
    }

    #[test]
    fn stamps_are_the_gain_in_the_control_column() {
        // The DC and transient stamps are the same, and exactly `±gain`.
        let b = bench("V1 a 0 DC 1\nR1 a 0 1\nF1 o 0 v1 -2.5\nR2 o 0 1");
        let mut lin = Vec::new();
        b.devices[2]
            .dc_linear(&Dc { mode: DcMode::Op }, &mut lin)
            .unwrap();
        let k = 2; // nodes a, o; then i(v1)
        assert_eq!(
            lin,
            [
                Lin::Terms {
                    row: Some(1),
                    terms: [(Some(k), -2.5), (None, 0.0)],
                    rhs: 0.0
                },
                Lin::Terms {
                    row: None,
                    terms: [(Some(k), 2.5), (None, 0.0)],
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
            method: crate::Method::Trapezoidal,
        };
        let mut tran = Vec::new();
        b.devices[2].tran_linear(&step, &[], &mut tran).unwrap();
        assert_eq!(tran, lin);
    }

    #[test]
    fn ac_gain_is_real_in_both_halves() {
        // A 1 A AC current through V1; F1 gain 4 into 1 ohm: v(o) = -4.
        let b = bench("I1 0 a AC 1 90\nV1 a 0 DC 0\nF1 o 0 v1 4\nR2 o 0 1");
        let (re, im) = solve_ac(&b, 1e3);
        // Nodes a, o; i(v1) is 2. I1's phasor is j.
        assert!(re[1].abs() < 1e-12 && (im[1] + 4.0).abs() < 1e-12);
        assert!(re[2].abs() < 1e-12 && (im[2] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn bad_controls_and_extras_are_refused() {
        let e = bind_error("R1 a 0 1\nF1 a 0 vx 2");
        assert_eq!(
            e.to_string(),
            "line 3: f1: controlling source vx is not in the netlist"
        );
        let e = bind_error("R1 a 0 1\nF1 a 0 r1 2");
        assert_eq!(
            e.to_string(),
            "line 3: f1: controlling source r1 is not an independent voltage source"
        );
        for body in ["F1 a 0 v1 2 tc=2", "F1 a 0 v1 2 off"] {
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
