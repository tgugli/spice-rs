//! `Rxxx n1 n2 value [m=..] [tc1=..] [tc2=..] [temp=.. | dtemp=..]`: a linear
//! resistor.
//!
//! Supported input: two nodes, a resistance, which must not be zero
//! (it may be negative), and `m=`, the number of copies in parallel (1 by
//! default). `tc1=` (or `tc=`) and `tc2=` are temperature coefficients, 1/K
//! and 1/K²: the resistance is `value (1 + tc1 dt + tc2 dt²)`, with `dt` the
//! resistor's temperature (`temp=`, or the circuit's plus `dtemp=`) less
//! `.options tnom`. It must not reach zero either. No model, other
//! parameters or flags.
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
    let temps = b.temperatures(&mut x, None)?;
    let tc1 = match (x.take("tc"), x.take("tc1")) {
        (Some(_), Some(_)) => {
            return Err(DeviceError::at(
                e.line,
                format!("{}: tc and tc1 are the same parameter, given twice", e.name),
            ))
        }
        (a, b) => a.or(b).unwrap_or(0.0),
    };
    let tc2 = x.take("tc2").unwrap_or(0.0);
    x.finish()?;
    let ohms = e.card.values[0];
    if ohms == 0.0 {
        return Err(DeviceError::at(
            e.line,
            format!("{} has zero resistance", e.name),
        ));
    }
    let factor = temps.quadratic(tc1, tc2);
    if factor.is_nan() || factor <= 0.0 {
        return Err(DeviceError::at(
            e.line,
            format!(
                "{}: its temperature coefficients take its resistance to zero or \
                 past it (by a factor of {factor:e})",
                e.name
            ),
        ));
    }
    let ohms = ohms * factor;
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
        for body in ["R1 a 0 0", "R1 a 0 1k tce=1", "R1 a 0 1k off"] {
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

    /// The resistance `R1` of `body` stamps.
    fn ohms(body: &str) -> Result<f64, String> {
        let n = spice_netlist::parse(&format!("t\n{body}\n.end\n")).unwrap();
        let node = |_: &str| None;
        let b = crate::Build::new(&n, &node);
        let r = super::build(&n.elements[0], &b).map_err(|e| e.to_string())?;
        let mut lin = Vec::new();
        r.dc_linear(&Dc { mode: DcMode::Op }, &mut lin).unwrap();
        match lin[..] {
            [crate::Lin::G { g, .. }] => Ok(1.0 / g),
            _ => panic!("{lin:?}"),
        }
    }

    #[test]
    fn temperature_coefficients() {
        for (body, want) in [
            ("R1 a 0 1k tc1=1m tc2=10u", 1e3),
            ("R1 a 0 1k tc1=1m tc2=10u temp=127", 1.2e3),
            ("R1 a 0 1k tc=1m dtemp=-50", 0.95e3),
            ("R1 a 0 1k tc1=1m\n.options temp=127", 1.1e3),
            ("R1 a 0 1k tc1=1m dtemp=50\n.options temp=77 tnom=27", 1.1e3),
            ("R1 a 0 1k tc1=1m temp=77\n.options temp=0 tnom=-23", 1.1e3),
            ("R1 a 0 1k temp=500", 1e3),
        ] {
            let got = ohms(body).unwrap();
            assert!((got - want).abs() < 1e-10 * want, "{body}: {got}");
        }
        for (body, want) in [
            (
                "R1 a 0 1k temp=20 dtemp=5",
                "temp and dtemp can't both be given",
            ),
            ("R1 a 0 1k temp=-300", "above absolute zero"),
            ("R1 a 0 1k dtemp=-301", "above absolute zero"),
            ("R1 a 0 1k tc=1m tc1=1m", "given twice"),
            ("R1 a 0 1k tc1=-10m temp=127", "to zero or past it"),
        ] {
            let e = ohms(body).unwrap_err();
            assert!(
                e.contains(want) && e.starts_with("line 2: r1: "),
                "{body}: {e}"
            );
        }
    }
}
