//! `Cxxx n1 n2 value [ic=volts] [m=..]`: a linear capacitor.
//!
//! Supported input: two nodes, a capacitance, an initial voltage, and `m=`,
//! the number of copies in parallel (1 by default). No other
//! parameters or flags. As in SPICE, `ic=` is used only by a transient run
//! with `uic`; without it the run starts from the operating point.
//!
//! With `.model name C(...)`, `Cxxx n1 n2 [value] name [l=..] [w=..] [m=..]
//! [tc1=..] [tc2=..] [temp=.. | dtemp=..]`: a semiconductor capacitor. A
//! given value, or else the model's `CAP`, is used as it is. Otherwise, as
//! in ngspice, with `l' = l - SHORT` and `w' = w - NARROW`, the capacitance
//! is `CJ l' w' + 2 CJSW (l' + w')`. `l` is then required, and `w` defaults
//! to the model's `DEFW` (10 um). `CJ` (F/m²) can come from the insulator's
//! thickness `THICK` (m) and relative permittivity `DI` (silicon dioxide by
//! default), and `DEL` sets `SHORT` and `NARROW` to twice its value. The
//! result grows by `1 + tc1 dt + tc2 dt²`, with the line's coefficients or
//! else the model's `TC1` and `TC2`, `dt` being relative to the model's
//! `TNOM` (°C) or `.options tnom`. Any other model parameter is refused.
//!
//! - DC: an open circuit (no stamps).
//! - AC: a susceptance `jωC`.
//! - Transient: its voltage is a state variable; each step is the
//!   companion model of [`Step::companion`], a conductance in parallel with a
//!   current source.

use crate::device::{voltage, Extras};
use crate::temperature::kelvin;
use crate::{
    ac, Ac, Build, Dc, Device, DeviceError, History, Lin, Node, NoiseSource, Nonlinear, Quantity,
    Reactive, Step, Tran,
};
use spice_mna::System;
use spice_netlist::{Element, Model};

pub struct Capacitor {
    a: Node,
    b: Node,
    farads: f64,
    /// `ic=`, V.
    ic: Option<f64>,
}

/// Permittivity of free space (`1 / (mu0 c²)` with `mu0 = 4e-7 pi`, as
/// ngspice has it) and of silicon dioxide, F/m.
const EPS_0: f64 = 8.854_187_817_620_389e-12;
const EPS_SIO2: f64 = 3.9 * EPS_0;

/// `.model <name> C(...)`, with ngspice's defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
struct CapacitorModel {
    /// Default capacitance, F.
    cap: Option<f64>,
    /// Capacitance per area, F/m², and per length of edge, F/m.
    cj: f64,
    cjsw: f64,
    /// Default width, m.
    w: f64,
    /// How much the length and the width fall short of the drawn size, m.
    short: f64,
    narrow: f64,
    tc1: f64,
    tc2: f64,
    /// Kelvin.
    tnom: Option<f64>,
}

impl CapacitorModel {
    fn from_model(name: &str, m: &Model) -> Result<CapacitorModel, DeviceError> {
        let refuse = |why: String| {
            Err(DeviceError::at(
                m.line,
                format!("capacitor model {name}: {why}"),
            ))
        };
        let (mut cap, mut cj, mut cjsw, mut w) = (None, None, 0.0, 10e-6);
        let (mut short, mut narrow, mut del) = (None, None, 0.0);
        let (mut di, mut thick) = (None, None);
        let (mut tc1, mut tc2, mut tnom) = (0.0, 0.0, None);
        for (k, v) in &m.params {
            let v = *v;
            match k.as_str() {
                "cap" if v >= 0.0 => cap = Some(v),
                "cj" | "cox" if v >= 0.0 => cj = Some(v),
                "cjsw" | "capsw" if v >= 0.0 => cjsw = v,
                "defw" | "w" if v > 0.0 => w = v,
                "di" if v > 0.0 => di = Some(v),
                "thick" if v > 0.0 => thick = Some(v),
                "short" => short = Some(v),
                "narrow" => narrow = Some(v),
                "del" => del = v,
                "tc1" => tc1 = v,
                "tc2" => tc2 = v,
                "tnom" => match kelvin(v) {
                    Some(t) => tnom = Some(t),
                    None => return refuse("tnom must be above absolute zero".into()),
                },
                "cap" | "cj" | "cox" | "cjsw" | "capsw" => {
                    return refuse(format!("{k} must not be negative"))
                }
                "defw" | "w" | "di" | "thick" => return refuse(format!("{k} must be positive")),
                // ngspice reads DEFL but sizes the capacitor as if its
                // length were 0.
                "defl" | "l" => {
                    return refuse(format!("{k} is not supported (give each capacitor its l=)"))
                }
                _ => {
                    return refuse(format!(
                        "parameter {k:?} is not supported (CAP, CJ, CJSW, DEFW, SHORT, NARROW, \
                         DEL, DI, THICK, TC1, TC2, TNOM)"
                    ))
                }
            }
        }
        let film = thick.map_or(0.0, |t| di.map_or(EPS_SIO2, |di| di * EPS_0) / t);
        Ok(CapacitorModel {
            cap,
            cj: cj.unwrap_or(film),
            cjsw,
            w,
            short: short.unwrap_or(2.0 * del),
            narrow: narrow.unwrap_or(2.0 * del),
            tc1,
            tc2,
            tnom,
        })
    }
}

/// Check a `.model ... C(...)` card.
pub fn check_model(name: &str, m: &Model) -> Result<(), DeviceError> {
    CapacitorModel::from_model(name, m).map(|_| ())
}

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    let refuse = |why: String| Err(DeviceError::at(e.line, format!("{}: {why}", e.name)));
    let model = match b.model(e) {
        Some((name, m)) if m.kind != "c" => {
            return refuse(format!("model {name} is not a capacitor (C) model"))
        }
        Some((name, m)) => Some(CapacitorModel::from_model(name, m)?),
        None => None,
    };
    let mut x = Extras::new(e, e.card.values.len());
    let m = x.multiplier()?;
    let farads = match (e.card.values.first(), model) {
        (Some(c), None) => *c,
        (None, None) => return refuse("it has no capacitance and no model".into()),
        (given, Some(p)) => {
            let temps = b.temperatures(&mut x, p.tnom)?;
            let tc1 = x.take("tc1").unwrap_or(p.tc1);
            let tc2 = x.take("tc2").unwrap_or(p.tc2);
            let (l, w) = (x.take_positive("l")?, x.take_positive("w")?);
            // A given capacitance, or else the model's, is used as it is:
            // the size doesn't matter.
            let c = if let Some(c) = given.copied().or(p.cap) {
                c
            } else if p.cj == 0.0 && p.cjsw == 0.0 {
                return refuse("neither it nor its model gives a capacitance (CAP or CJ)".into());
            } else {
                let Some(l) = l else {
                    return refuse("l is required, to size it by its model".into());
                };
                let (l, w) = (l - p.short, w.unwrap_or(p.w) - p.narrow);
                if !(l > 0.0 && w > 0.0) {
                    return refuse(format!(
                        "nothing is left of its size after the model's short and narrow \
                         ({l:e} m by {w:e} m)"
                    ));
                }
                p.cj * l * w + p.cjsw * 2.0 * (l + w)
            };
            let factor = temps.quadratic(tc1, tc2);
            if factor.is_nan() || factor <= 0.0 {
                return refuse(format!(
                    "its temperature coefficients take its capacitance to zero or past it \
                     (by a factor of {factor:e})"
                ));
            }
            c * factor
        }
    };
    x.finish()?;
    Ok(Box::new(Capacitor {
        a: b.node(&e.card.nodes[0]),
        b: b.node(&e.card.nodes[1]),
        farads: m * farads,
        ic: e.card.ic.first().copied(),
    }))
}

impl Device for Capacitor {
    fn dc_linear(&self, _dc: &Dc, _out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        Ok(())
    }

    fn nonlinear(&self) -> Option<&dyn Nonlinear> {
        None
    }

    fn load_ac(&self, sys: &mut System, ac: &Ac) {
        ac::susceptance(sys, ac.n, self.a, self.b, ac.omega * self.farads);
    }

    fn noise(&self, _: &Ac) -> Option<Vec<NoiseSource>> {
        Some(Vec::new())
    }

    fn breakpoints(&self, _tran: &Tran) -> Result<Vec<f64>, DeviceError> {
        Ok(Vec::new())
    }

    fn tran_linear(
        &self,
        step: &Step,
        hist: &[History],
        out: &mut Vec<Lin>,
    ) -> Result<(), DeviceError> {
        let (g, i0) = step.companion(self.farads, &hist[0]);
        out.push(Lin::G {
            a: self.a,
            b: self.b,
            g,
        });
        out.push(Lin::I {
            from: self.a,
            to: self.b,
            amps: i0,
        });
        Ok(())
    }

    fn reactive(&self) -> Option<&dyn Reactive> {
        Some(self)
    }
}

impl Reactive for Capacitor {
    fn states(&self) -> &'static [Quantity] {
        &[Quantity::Voltage]
    }

    fn state(&self, _j: usize, x: &[f64]) -> f64 {
        voltage(x, self.a, self.b)
    }

    fn uic_init(&self, x: &[f64], hist: &mut [History]) {
        hist[0] = History {
            y: self.ic.unwrap_or_else(|| self.state(0, x)),
            ..History::default()
        };
    }

    fn tran_accept(&self, x: &[f64], step: &Step, hist: &mut [History]) {
        let (g, i0) = step.companion(self.farads, &hist[0]);
        let y = self.state(0, x);
        // The companion's current: g v + i0.
        hist[0] = History {
            y,
            dy: g * y + i0,
            ..hist[0]
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::bench;

    #[test]
    fn ac_rc_divider() {
        // V1 = 1 at node 0 (branch 2), R = 1k from 0 to 1, C = 1u from 1 to 0.
        let b = bench("V1 in 0 AC 1\nR1 in out 1k\nC1 out 0 1u");
        let n = b.n;
        assert_eq!(n, 3);
        let mut s = System::new(2 * n);
        let x_op = vec![0.0; n];
        let ac = Ac {
            n,
            omega: 1e3,
            x_op: &x_op,
            eval_op: &[],
        };
        for d in &b.devices {
            d.load_ac(&mut s, &ac);
        }
        let x = spice_mna::solve(&s).unwrap().x;
        // 1 / (1 + jwRC) = 1 / (1 + j).
        assert!(
            (x[1] - 0.5).abs() < 1e-15 && (x[1 + n] + 0.5).abs() < 1e-15,
            "{x:?}"
        );
    }

    /// The capacitance of `C1` in `body`.
    fn farads(body: &str) -> Result<f64, String> {
        let n = spice_netlist::parse(&format!("t\n{body}\n.end\n")).unwrap();
        let node = |name: &str| (name == "a").then_some(0);
        let b = crate::Build::new(&n, &node);
        let c = super::build(&n.elements[0], &b).map_err(|e| e.to_string())?;
        let mut sys = System::new(2);
        c.load_ac(
            &mut sys,
            &Ac {
                n: 1,
                omega: 1.0,
                x_op: &[0.0],
                eval_op: &[],
            },
        );
        Ok(sys.matrix().get(1, 0))
    }

    #[test]
    fn sized_by_its_model() {
        for (body, want) in [
            ("C1 a 0 cm L=20u W=20u\n.model cm C(CJ=1m CJSW=1n)", 480e-15),
            (
                "C1 a 0 cm L=12u W=6u M=2\n.model cm C(CJ=1m SHORT=2u NARROW=1u)",
                100e-15,
            ),
            (
                "C1 a 0 cm L=12u W=6u\n.model cm C(CJ=1m DEL=1u NARROW=1u)",
                50e-15,
            ),
            ("C1 a 0 cm L=5u\n.model cm C(CJ=1m)", 50e-15),
            ("C1 a 0 cm L=5u\n.model cm C(CAP=3p CJ=1m)", 3e-12),
            (
                "C1 a 0 cm L=10u\n.model cm C(THICK=10n DI=2)",
                2.0 * EPS_0 * 1e-2,
            ),
            ("C1 a 0 cm L=10u\n.model cm C(THICK=10n)", EPS_SIO2 * 1e-2),
            (
                "C1 a 0 1p cm temp=127\n.model cm C(TC1=1m TC2=10u)",
                1.2e-12,
            ),
            ("C1 a 0 1p m=3", 3e-12),
        ] {
            let got = farads(body).unwrap();
            assert!((got - want).abs() < 1e-9 * want, "{body}: {got:e}");
        }
        for (body, want) in [
            ("C1 a 0 cm\n.model cm C(CJ=1m)", "l is required"),
            ("C1 a 0 cm L=1u\n.model cm C(TC1=1m)", "gives a capacitance"),
            ("C1 a 0 cm L=1u\n.model cm C(CJ=1m SHORT=1u)", "is left"),
            ("C1 a 0 cm\n.model cm C(CJ=1m DEFL=1u)", "defl is not"),
            ("C1 a 0 rm\n.model rm R(RSH=1)", "not a capacitor"),
            ("C1 a 0 1p L=1u", "parameter l is not supported"),
        ] {
            let e = farads(body).unwrap_err();
            assert!(e.contains(want), "{body}: {e}");
        }
    }
}
