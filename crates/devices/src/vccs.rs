//! `Gxxx n+ n- nc+ nc- gm [m=..]`: a linear voltage-controlled current source.
//!
//! Supported input: four nodes and a transconductance in siemens (any real
//! number, including zero and negative values), and `m=`, the number of
//! copies in parallel (1 by default). No other parameters or flags; the
//! `POLY`, `VALUE=` and `TABLE` forms are in [`crate::behavioral`].
//!
//! It drives `gm (v(nc+) - v(nc-))` from `n+`, through the source, to `n-`,
//! as in ngspice: `G1 0 out in 0 1m` pushes 1 mA per volt of `v(in)` into
//! `out`. It has no branch unknown, and the controlling nodes draw no
//! current.
//!
//! - DC and transient: the transconductance terms in the KCL rows of `n+`
//!   and `n-`.
//! - AC: the same real transconductance in the real and imaginary halves.

use crate::device::{voltage, Extras};
use crate::{
    ac, Ac, Build, Dc, Device, DeviceError, History, Lin, Node, NoiseSource, Nonlinear, Reactive,
    Step, Tran,
};
use spice_mna::System;
use spice_netlist::Element;

pub struct Vccs {
    p: Node,
    n: Node,
    cp: Node,
    cn: Node,
    /// All copies together.
    gm: f64,
    /// The number of copies.
    m: f64,
}

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    let mut x = Extras::new(e, 1);
    let m = x.multiplier()?;
    x.finish()?;
    let node = |i: usize| b.node(&e.card.nodes[i]);
    Ok(Box::new(Vccs {
        p: node(0),
        n: node(1),
        cp: node(2),
        cn: node(3),
        gm: m * e.card.values[0],
        m,
    }))
}

impl Vccs {
    /// The current `gm (v(cp) - v(cn))` leaves `p` and enters `n`.
    fn lin(&self, out: &mut Vec<Lin>) {
        let (cp, cn, gm) = (self.cp, self.cn, self.gm);
        out.push(Lin::Terms {
            row: self.p,
            terms: [(cp, gm), (cn, -gm)],
            rhs: 0.0,
        });
        out.push(Lin::Terms {
            row: self.n,
            terms: [(cp, -gm), (cn, gm)],
            rhs: 0.0,
        });
    }
}

impl Device for Vccs {
    fn dc_linear(&self, _: &Dc, out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        self.lin(out);
        Ok(())
    }

    fn nonlinear(&self) -> Option<&dyn Nonlinear> {
        None
    }

    fn load_ac(&self, sys: &mut System, a: &Ac) {
        let gm = self.gm;
        for half in [|_: usize, x: Node| x, ac::im] {
            let (cp, cn) = (half(a.n, self.cp), half(a.n, self.cn));
            sys.add_group(half(a.n, self.p), &[(cp, gm), (cn, -gm)]);
            sys.add_group(half(a.n, self.n), &[(cp, -gm), (cn, gm)]);
        }
    }

    fn noise(&self, _: &Ac) -> Option<Vec<NoiseSource>> {
        Some(Vec::new())
    }

    fn value_derivative(&self, x: &[f64]) -> Option<Vec<(Node, f64)>> {
        let v = self.m * voltage(x, self.cp, self.cn);
        Some(vec![(self.p, v), (self.n, -v)])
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
    use crate::{Ac, Dc, DcMode};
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

    #[test]
    fn current_flows_from_plus_to_minus_node_through_the_source() {
        for gm in [2e-3, -2e-3, 0.0] {
            // G1 0 o: gm v(c) leaves ground and enters o, then R1 to ground.
            let b = bench(&format!("V1 c 0 1.5\nG1 0 o c 0 {gm}\nR1 o 0 1k"));
            let x = dc(&b);
            // Nodes c, o; branch v1.
            assert!((x[1] - gm * 1.5 * 1e3).abs() < 1e-15, "gm {gm}");
            // The control port draws nothing from V1.
            assert_eq!(x[2], 0.0, "gm {gm}");
            // Reversing the output nodes reverses the output.
            let b = bench(&format!("V1 c 0 1.5\nG1 o 0 c 0 {gm}\nR1 o 0 1k"));
            assert!((dc(&b)[1] + gm * 1.5 * 1e3).abs() < 1e-15, "gm {gm}");
        }
    }

    #[test]
    fn floating_control_and_output() {
        // 1 mS times v(a, b) = 2 V, from m to o: 2 mA leaves m into the
        // source and enters o, returning through R1 (o to m, 500 ohms).
        let b = bench("V1 a 0 3\nV2 b 0 1\nV3 m 0 1\nG1 m o a b 1m\nR1 o m 500");
        let x = dc(&b);
        // Nodes a, b, m, o.
        assert!((x[3] - x[2] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn self_controlled_source_is_a_conductance() {
        // G1 a 0 a 0 gm draws gm v(a) out of a: a conductance. 1 mA into a
        // through 1 mS gives 1 V.
        let b = bench("I1 0 a 1m\nG1 a 0 a 0 1m");
        assert!((dc(&b)[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn ac_transconductance_applies_to_both_halves() {
        let b = bench("V1 c 0 AC 2 90\nG1 0 o c 0 1m\nR1 o 0 1k");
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
        let x = solve(&s).unwrap().x;
        // v(c) = 2j, so v(o) = 1 mS * 1k * 2j = 2j.
        assert!(x[1].abs() < 1e-12, "{}", x[1]);
        assert!((x[1 + b.n] - 2.0).abs() < 1e-12, "{}", x[1 + b.n]);
    }

    #[test]
    fn extras_are_refused_with_the_line() {
        // (A second value is refused by the parser, with its line.)
        for (body, what) in [
            ("G1 o 0 a 0 1m off", "g1: \"off\" is not supported"),
            ("G1 o 0 a 0 1m tc=2", "g1: parameter tc is not supported"),
        ] {
            let n = parse(&format!("t\nR1 a 0 1\n{body}\n.end\n")).unwrap();
            let node = |_: &str| Some(0);
            let b = crate::Build::new(&n, &node);
            let e = super::build(&n.elements[1], &b).err().unwrap();
            assert_eq!(e.to_string(), format!("line 3: {what}"), "{body}");
        }
    }
}
