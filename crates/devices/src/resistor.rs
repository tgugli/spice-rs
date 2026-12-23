//! `Rxxx n1 n2 value [m=..]`: a linear resistor.
//!
//! Supported input: two nodes, a resistance, which must not be zero
//! (it may be negative), and `m=`, the number of copies in parallel (1 by
//! default). No model, other parameters or flags.
//!
//! - DC and transient: a conductance `1 / R`.
//! - AC: the same real conductance.

use crate::device::Extras;
use crate::{
    ac, Ac, Build, Dc, Device, DeviceError, History, Lin, Node, Nonlinear, Reactive, Step, Tran,
};
use spice_mna::System;
use spice_netlist::Element;

pub struct Resistor {
    a: Node,
    b: Node,
    ohms: f64,
}

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    let mut x = Extras::new(e, 1);
    let m = x.multiplier()?;
    x.finish()?;
    let ohms = e.card.values[0];
    if ohms == 0.0 {
        return Err(DeviceError::at(
            e.line,
            format!("{} has zero resistance", e.name),
        ));
    }
    Ok(Box::new(Resistor {
        a: b.node(&e.card.nodes[0]),
        b: b.node(&e.card.nodes[1]),
        ohms: ohms / m,
    }))
}

impl Resistor {
    fn lin(&self) -> Lin {
        Lin::G {
            a: self.a,
            b: self.b,
            g: 1.0 / self.ohms,
        }
    }
}

impl Device for Resistor {
    fn dc_linear(&self, _dc: &Dc, out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        out.push(self.lin());
        Ok(())
    }

    fn nonlinear(&self) -> Option<&dyn Nonlinear> {
        None
    }

    fn load_ac(&self, sys: &mut System, ac: &Ac) {
        ac::conductance(sys, ac.n, self.a, self.b, 1.0 / self.ohms);
    }

    fn tran_linear(&self, _: &Step, _: &[History], out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        out.push(self.lin());
        Ok(())
    }

    fn breakpoints(&self, _tran: &Tran) -> Result<Vec<f64>, DeviceError> {
        Ok(Vec::new())
    }

    fn reactive(&self) -> Option<&dyn Reactive> {
        None
    }
}

#[cfg(test)]
mod tests {
    use crate::testing::bench;
    use crate::{Dc, DcMode};

    #[test]
    fn zero_resistance_and_extras_are_refused() {
        for body in ["R1 a 0 0", "R1 a 0 1k tc=1", "R1 a 0 1k off"] {
            let n = spice_netlist::parse(&format!("t\n{body}\n.end\n")).unwrap();
            let node = |_: &str| Some(0);
            let b = crate::Build::new(&n, &node);
            assert!(super::build(&n.elements[0], &b).is_err(), "{body}");
        }
        let b = bench("R1 a 0 -2k");
        let mut lin = Vec::new();
        b.devices[0]
            .dc_linear(&Dc { mode: DcMode::Op }, &mut lin)
            .unwrap();
        assert_eq!(
            lin,
            [crate::Lin::G {
                a: Some(0),
                b: None,
                g: -0.5e-3
            }]
        );
    }
}
