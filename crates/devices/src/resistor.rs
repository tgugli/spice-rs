//! `Rxxx n1 n2 value [m=..] [tc1=..] [tc2=..] [temp=.. | dtemp=..]`: a linear
//! resistor.
//!
//! Supported input: two nodes, a resistance, which must not be zero
//! (it may be negative), and `m=`, the number of copies in parallel (1 by
//! default). `tc1=` (or `tc=`) and `tc2=` are temperature coefficients, 1/K
//! and 1/K²: the resistance is `value (1 + tc1 dt + tc2 dt²)`, with `dt` the
//! resistor's temperature (`temp=`, or the circuit's plus `dtemp=`) less
//! `.options tnom`. It must not reach zero either. No other parameters or
//! flags.
//!
//! With `.model name R(...)`, `Rxxx n1 n2 [value] name [l=..] [w=..]`: a
//! semiconductor resistor. A given value is used as it is. Otherwise, as in
//! ngspice, the resistance is `RSH (l - 2 SHORT) / (w - 2 NARROW)` when the
//! model has a sheet resistance `RSH` (ohms per square), or its `R`. `l` and
//! `w` default to the model's `L` and `W` (or `DEFW`), 10 um each. The model
//! also takes `TC1`, `TC2` (used where the line has none) and `TNOM` (°C).
//! Any other model parameter is refused.
//!
//! - DC and transient: a conductance `1 / R`.
//! - AC: the same real conductance.
//! - Noise: thermal, `4 k T / R`.

use crate::device::{voltage, Extras};
use crate::temperature::kelvin;
use crate::{
    ac, noise, Ac, Build, Dc, Device, DeviceError, History, Lin, Node, NoiseSource, Nonlinear,
    Reactive, Step, Tran,
};
use spice_mna::System;
use spice_netlist::{Element, Model};

pub struct Resistor {
    a: Node,
    b: Node,
    /// At its temperature, all copies together.
    ohms: f64,
    /// The value on its line, or the one its model gives it.
    nominal: f64,
    /// Thermal voltage at its temperature, V.
    vt: f64,
}

/// `.model <name> R(...)`, with ngspice's defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ResistorModel {
    /// Resistance of a square, ohms. Default 0: not sized by geometry.
    rsh: f64,
    /// Default resistance, ohms.
    r: Option<f64>,
    /// Default length and width, m.
    l: f64,
    w: f64,
    /// How much each end and each side falls short of the drawn size, m.
    short: f64,
    narrow: f64,
    tc1: f64,
    tc2: f64,
    /// Kelvin.
    tnom: Option<f64>,
}

impl ResistorModel {
    fn from_model(name: &str, m: &Model) -> Result<ResistorModel, DeviceError> {
        let mut p = ResistorModel {
            rsh: 0.0,
            r: None,
            l: 10e-6,
            w: 10e-6,
            short: 0.0,
            narrow: 0.0,
            tc1: 0.0,
            tc2: 0.0,
            tnom: None,
        };
        let refuse = |why: String| {
            Err(DeviceError::at(
                m.line,
                format!("resistor model {name}: {why}"),
            ))
        };
        for (k, v) in &m.params {
            let v = *v;
            match k.as_str() {
                "rsh" if v >= 0.0 => p.rsh = v,
                "r" | "res" if v != 0.0 => p.r = Some(v),
                "l" if v > 0.0 => p.l = v,
                "w" | "defw" if v > 0.0 => p.w = v,
                "short" | "dlr" => p.short = v,
                "narrow" | "dw" => p.narrow = v,
                "tc1" | "tc1r" => p.tc1 = v,
                "tc2" | "tc2r" => p.tc2 = v,
                "tnom" => match kelvin(v) {
                    Some(t) => p.tnom = Some(t),
                    None => return refuse("tnom must be above absolute zero".into()),
                },
                "rsh" => return refuse("rsh must not be negative".into()),
                "r" | "res" => return refuse(format!("{k} must not be zero")),
                "l" | "w" | "defw" => return refuse(format!("{k} must be positive")),
                _ => {
                    return refuse(format!(
                        "parameter {k:?} is not supported (RSH, R, L, W, DEFW, SHORT, NARROW, \
                         TC1, TC2, TNOM)"
                    ))
                }
            }
        }
        Ok(p)
    }
}

/// Check a `.model ... R(...)` card.
pub fn check_model(name: &str, m: &Model) -> Result<(), DeviceError> {
    ResistorModel::from_model(name, m).map(|_| ())
}

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    let refuse = |why: String| Err(DeviceError::at(e.line, format!("{}: {why}", e.name)));
    let model = match b.model(e) {
        Some((name, m)) if m.kind != "r" => {
            return refuse(format!("model {name} is not a resistor (R) model"))
        }
        Some((name, m)) => Some(ResistorModel::from_model(name, m)?),
        None => None,
    };
    let mut x = Extras::new(e, e.card.values.len());
    let m = x.multiplier()?;
    let temps = b.temperatures(&mut x, model.and_then(|p| p.tnom))?;
    let tc1 = match (x.take("tc"), x.take("tc1")) {
        (Some(_), Some(_)) => {
            return refuse("tc and tc1 are the same parameter, given twice".into())
        }
        (a, b) => a.or(b).or(model.map(|p| p.tc1)).unwrap_or(0.0),
    };
    let tc2 = x.take("tc2").or(model.map(|p| p.tc2)).unwrap_or(0.0);
    let nominal = match (e.card.values.first(), model) {
        (Some(0.0), _) => return refuse("it has zero resistance".into()),
        // A given resistance is used as it is: the size doesn't matter.
        (Some(r), Some(_)) => {
            x.take_positive("l")?;
            x.take_positive("w")?;
            *r
        }
        (Some(r), None) => *r,
        (None, None) => return refuse("it has no resistance and no model".into()),
        (None, Some(p)) => {
            let l = x.take_positive("l")?.unwrap_or(p.l) - 2.0 * p.short;
            let w = x.take_positive("w")?.unwrap_or(p.w) - 2.0 * p.narrow;
            if p.rsh > 0.0 {
                if !(l > 0.0 && w > 0.0) {
                    return refuse(format!(
                        "nothing is left of its size after the model's short and narrow \
                         ({l:e} m by {w:e} m)"
                    ));
                }
                l / w * p.rsh
            } else if let Some(r) = p.r {
                r
            } else {
                return refuse("neither it nor its model gives a resistance (R or RSH)".into());
            }
        }
    };
    x.finish()?;
    let factor = temps.quadratic(tc1, tc2);
    if factor.is_nan() || factor <= 0.0 {
        return refuse(format!(
            "its temperature coefficients take its resistance to zero or past it (by a \
             factor of {factor:e})"
        ));
    }
    Ok(Box::new(Resistor {
        a: b.node(&e.card.nodes[0]),
        b: b.node(&e.card.nodes[1]),
        ohms: nominal * factor / m,
        nominal,
        vt: temps.vt(),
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

    fn noise(&self, _: &Ac) -> Option<Vec<NoiseSource>> {
        Some(vec![noise::thermal(
            self.a,
            self.b,
            1.0 / self.ohms,
            self.vt,
        )])
    }

    fn value_derivative(&self, x: &[f64]) -> Option<Vec<(Node, f64)>> {
        // i = v / ohms, with ohms proportional to the nominal value R, so
        // di/dR = -v / (ohms R).
        let d = -voltage(x, self.a, self.b) / (self.ohms * self.nominal);
        Some(vec![(self.a, d), (self.b, -d)])
    }

    fn steady(&self) -> bool {
        true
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
    fn sized_by_its_model() {
        for (body, want) in [
            ("R1 a 0 rm L=20u W=2u\n.model rm R(RSH=100)", 1e3),
            ("R1 a 0 rm\n.model rm R(RSH=100)", 100.0),
            ("R1 a 0 rm W=5u M=2\n.model rm R(RSH=100 L=20u)", 200.0),
            (
                "R1 a 0 rm L=22u W=3u\n.model rm R(RSH=100 SHORT=1u NARROW=0.5u)",
                1e3,
            ),
            ("R1 a 0 rm\n.model rm R(R=2k RSH=0 DEFW=1u)", 2e3),
            ("R1 a 0 5k rm L=20u\n.model rm R(RSH=100)", 5e3),
            ("R1 a 0 1k rm temp=127\n.model rm R(TC1=1m TC2=10u)", 1.2e3),
            (
                "R1 a 0 1k rm temp=127 tc1=2m\n.model rm R(TC1=1m TNOM=77)",
                1.1e3,
            ),
        ] {
            let got = ohms(body).unwrap();
            assert!((got - want).abs() < 1e-10 * want, "{body}: {got}");
        }
        for (body, want) in [
            ("R1 a 0 rm\n.model rm R(TC1=1m)", "gives a resistance"),
            ("R1 a 0 rm W=1u\n.model rm R(RSH=1 NARROW=1u)", "is left"),
            ("R1 a 0 rm L=0\n.model rm R(RSH=1)", "l must be positive"),
            ("R1 a 0 rm\n.model rm R(RSH=-1)", "rsh must not be"),
            ("R1 a 0 rm\n.model rm R(RSH=1 KF=1)", "\"kf\" is not"),
            ("R1 a 0 cm\n.model cm C(CJ=1)", "not a resistor"),
            ("R1 a 0 1k L=1u", "parameter l is not supported"),
        ] {
            let e = ohms(body).unwrap_err();
            assert!(e.contains(want), "{body}: {e}");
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
