//! `Uxxx n1 n2 nref model L=length [N=lumps]` with `.model name URC(K= FMAX=
//! RPERL= CPERL=)`: a uniform distributed RC line.
//!
//! Supported input: the line's two ends, the node its capacitance goes to, a
//! model name, the length `L` (m, required, positive) and the number of
//! lumps `N` (a whole number up to [`MAX_LUMPS`]). The model takes `K` (the
//! ratio between neighbouring lumps, default 1.5, more than 1), `FMAX` (the
//! highest frequency of interest, Hz, default 1e9), `RPERL` (ohms per metre,
//! default 1000) and `CPERL` (F per metre, default 1e-12), all positive.
//! `ISPERL` and `RSPERL`, which make the capacitance a string of diodes, are
//! refused.
//!
//! As in SPICE3, the line is a ladder of resistors and capacitors that
//! grow by `K` from each end to the middle, where the line's slowest part
//! is. Without `N`, there are enough lumps for `FMAX`, and at least 3. The
//! ladder's `2 N - 1` inner nodes are internal, not reported.
//!
//! - DC: the resistance `RPERL L` from end to end.
//! - AC and transient: the ladder's resistors and capacitors. Each
//!   capacitor's voltage is a state variable.
//! - Noise: the ladder's resistors', at the circuit's temperature.

use crate::device::{voltage, Extras};
use crate::{
    ac, noise, Ac, Bind, Build, Dc, Device, DeviceError, History, Lin, Node, NoiseSource,
    Nonlinear, Quantity, Reactive, Step, Tran, Unknowns,
};
use spice_mna::System;
use spice_netlist::{Element, Model};
use std::f64::consts::PI;

/// The most lumps a line may have: with any `K` worth using, far fewer cover
/// any frequency.
pub const MAX_LUMPS: usize = 100;

static VOLTAGES: [Quantity; 2 * MAX_LUMPS - 1] = [Quantity::Voltage; 2 * MAX_LUMPS - 1];

/// `.model <name> URC(...)`, with SPICE3's defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
struct UrcModel {
    k: f64,
    fmax: f64,
    rperl: f64,
    cperl: f64,
}

impl UrcModel {
    fn from_model(name: &str, m: &Model) -> Result<UrcModel, DeviceError> {
        let refuse = |why: String| Err(DeviceError::at(m.line, format!("URC model {name}: {why}")));
        let mut p = UrcModel {
            k: 1.5,
            fmax: 1e9,
            rperl: 1e3,
            cperl: 1e-12,
        };
        for (key, v) in &m.params {
            let slot = match key.as_str() {
                "k" if *v <= 1.0 => return refuse("k must be more than 1".into()),
                "k" => &mut p.k,
                "fmax" => &mut p.fmax,
                "rperl" => &mut p.rperl,
                "cperl" => &mut p.cperl,
                _ => {
                    return refuse(format!(
                        "parameter {key:?} is not supported (K, FMAX, RPERL, CPERL)"
                    ))
                }
            };
            if !(*v > 0.0 && v.is_finite()) {
                return refuse(format!("{key} must be positive"));
            }
            *slot = *v;
        }
        Ok(p)
    }

    /// How many lumps a line of length `l` needs for `fmax`.
    fn lumps(&self, l: f64) -> f64 {
        let w = self.fmax * (l * self.rperl) * (l * self.cperl) * 2.0 * PI;
        if w < 35.0 {
            return 3.0;
        }
        let ratio = (self.k - 1.0) / self.k;
        ((w * ratio * ratio).ln() / self.k.ln()).max(3.0).floor()
    }
}

/// Check a `.model ... URC(...)` card.
pub fn check_model(name: &str, m: &Model) -> Result<(), DeviceError> {
    UrcModel::from_model(name, m).map(|_| ())
}

pub struct Urc {
    name: String,
    ends: [Node; 2],
    reference: Node,
    /// The resistors along the line, S: one more than its inner nodes.
    siemens: Vec<f64>,
    /// The capacitor at each inner node, F.
    farads: Vec<f64>,
    /// The inner nodes from the first end to the second, set in `bind`.
    inner: Vec<Node>,
    /// Thermal voltage at the circuit's temperature, V.
    vt: f64,
}

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    let refuse = |why: String| Err(DeviceError::at(e.line, format!("{}: {why}", e.name)));
    let (name, m) = b
        .model(e)
        .ok_or_else(|| DeviceError::at(e.line, format!("{}: no model", e.name)))?;
    if m.kind != "urc" {
        return refuse(format!("model {name} is not a URC model"));
    }
    let model = UrcModel::from_model(name, m)?;
    let mut x = Extras::new(e, 0);
    let Some(l) = x.take_positive("l")? else {
        return refuse("l is required".into());
    };
    let lumps = x.take_positive("n")?.unwrap_or_else(|| model.lumps(l));
    x.finish()?;
    if lumps.fract() != 0.0 || !(1.0..=MAX_LUMPS as f64).contains(&lumps) {
        return refuse(format!(
            "the number of lumps must be a whole number from 1 to {MAX_LUMPS}, not {lumps}"
        ));
    }
    let n = lumps as usize;
    let k = model.k;
    // The first lump, so that the whole ladder has the line's resistance
    // and capacitance.
    let r1 = l * model.rperl * (k - 1.0) / (2.0 * k.powi(n as i32) - 2.0);
    let c1 = l * model.cperl * (k - 1.0) / (k.powi(n as i32 - 1) * (k + 1.0) - 2.0);
    // How far resistor or capacitor `i` of `count` is from its end.
    let depth = |i: usize, count: usize| i.min(count - 1 - i) as i32;
    let node = |i: usize| b.node(&e.card.nodes[i]);
    Ok(Box::new(Urc {
        name: e.name.clone(),
        ends: [node(0), node(1)],
        reference: node(2),
        siemens: (0..2 * n)
            .map(|i| 1.0 / (r1 * k.powi(depth(i, 2 * n))))
            .collect(),
        farads: (0..2 * n - 1)
            .map(|i| c1 * k.powi(depth(i, 2 * n - 1)))
            .collect(),
        inner: Vec::new(),
        vt: b.thermal_voltage(),
    }))
}

impl Urc {
    /// Every resistor: its two nodes and conductance.
    fn resistors(&self) -> impl Iterator<Item = (Node, Node, f64)> + '_ {
        let from = std::iter::once(&self.ends[0]).chain(&self.inner);
        let to = self.inner.iter().chain(std::iter::once(&self.ends[1]));
        from.zip(to)
            .zip(&self.siemens)
            .map(|((a, b), g)| (*a, *b, *g))
    }

    fn resistor_stamps(&self, out: &mut Vec<Lin>) {
        out.extend(self.resistors().map(|(a, b, g)| Lin::G { a, b, g }));
    }
}

impl Device for Urc {
    fn unknowns(&self) -> Unknowns {
        Unknowns {
            internal: (1..=self.farads.len())
                .map(|i| format!("inner node {i} of {}", self.name))
                .collect(),
            ..Unknowns::default()
        }
    }

    fn bind(&mut self, b: &Bind) -> Result<(), DeviceError> {
        self.inner = b.internal.iter().copied().map(Some).collect();
        Ok(())
    }

    fn dc_linear(&self, _dc: &Dc, out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        self.resistor_stamps(out);
        Ok(())
    }

    fn nonlinear(&self) -> Option<&dyn Nonlinear> {
        None
    }

    fn load_ac(&self, sys: &mut System, a: &Ac) {
        for (p, q, g) in self.resistors() {
            ac::conductance(sys, a.n, p, q, g);
        }
        for (p, c) in self.inner.iter().zip(&self.farads) {
            ac::susceptance(sys, a.n, *p, self.reference, a.omega * c);
        }
    }

    fn noise(&self, _: &Ac) -> Option<Vec<NoiseSource>> {
        Some(
            self.resistors()
                .map(|(a, b, g)| noise::thermal(a, b, g, self.vt))
                .collect(),
        )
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
        self.resistor_stamps(out);
        for ((p, c), h) in self.inner.iter().zip(&self.farads).zip(hist) {
            let (g, amps) = step.companion(*c, h);
            let (a, b) = (*p, self.reference);
            out.push(Lin::G { a, b, g });
            out.push(Lin::I {
                from: a,
                to: b,
                amps,
            });
        }
        Ok(())
    }

    fn reactive(&self) -> Option<&dyn Reactive> {
        Some(self)
    }
}

impl Reactive for Urc {
    fn states(&self) -> &'static [Quantity] {
        &VOLTAGES[..self.farads.len()]
    }

    fn state(&self, j: usize, x: &[f64]) -> f64 {
        voltage(x, self.inner[j], self.reference)
    }

    fn tran_accept(&self, x: &[f64], step: &Step, hist: &mut [History]) {
        for (j, (c, h)) in self.farads.iter().zip(hist).enumerate() {
            let y = self.state(j, x);
            let (g, amps) = step.companion(*c, h);
            *h = History {
                y,
                dy: g * y + amps,
                ..*h
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::bench;
    use crate::DcMode;

    #[test]
    fn the_ladder_has_the_lines_totals() {
        for (params, n) in [("", 3), (" N=1", 1), (" N=2", 2), (" N=7", 7)] {
            let b = bench(&format!(
                "U1 a b 0 um L=1m{params}\n.model um URC(K=2 RPERL=10k CPERL=1n)"
            ));
            // Two terminals and 2 N - 1 inner nodes.
            assert_eq!(b.n, 2 + 2 * n - 1);
            let mut lin = Vec::new();
            b.devices[0]
                .dc_linear(&Dc { mode: DcMode::Op }, &mut lin)
                .unwrap();
            let ohms: f64 = lin
                .iter()
                .map(|l| match l {
                    Lin::G { g, .. } => 1.0 / g,
                    other => panic!("{other:?}"),
                })
                .sum();
            assert!((ohms - 10.0).abs() < 1e-12, "{ohms}");
            // The current into the capacitors when every node moves
            // together at 1 V/s: the whole capacitance, 1 pF.
            let states = b.devices[0].reactive().unwrap().states().len();
            let step = Step {
                tran: Tran {
                    tstep: 1.0,
                    tstop: 1.0,
                },
                t: 1.0,
                h: 1.0,
                method: crate::Method::BackwardEuler,
            };
            let mut lin = Vec::new();
            b.devices[0]
                .tran_linear(&step, &vec![History::default(); states], &mut lin)
                .unwrap();
            let farads: f64 = lin
                .iter()
                .map(|l| match l {
                    Lin::G { b: None, g, .. } => *g,
                    _ => 0.0,
                })
                .sum();
            assert!((farads - 1e-12).abs() < 1e-24, "{farads:e}");
        }
    }

    #[test]
    fn lumps_grow_with_the_frequency() {
        let m = |fmax: f64| UrcModel {
            k: 2.0,
            fmax,
            rperl: 1e3,
            cperl: 1e-9,
        };
        assert_eq!(m(1e5).lumps(1.0), 3.0);
        // w = 2 pi 1e9 1e3 1e-9 = 6283, log2(w / 4) = 10.6.
        assert_eq!(m(1e9).lumps(1.0), 10.0);
    }

    #[test]
    fn invalid_lines_are_refused() {
        for (u, model, want) in [
            ("L=1u N=2.5", "", "whole number from 1 to 100"),
            ("L=1u N=101", "", "whole number from 1 to 100"),
            ("N=3", "", "l is required"),
            ("L=1u", "K=1", "k must be more than 1"),
            ("L=1u", "CPERL=0", "cperl must be positive"),
            ("L=1u", "ISPERL=1f", "\"isperl\" is not supported"),
        ] {
            let n = spice_netlist::parse(&format!(
                "t\nU1 a b 0 um {u}\n.model um URC({model})\n.end\n"
            ))
            .unwrap();
            let node = |_: &str| None;
            match build(&n.elements[0], &Build::new(&n, &node)) {
                Ok(_) => panic!("{u} {model}"),
                Err(e) => assert!(e.to_string().contains(want), "{e}"),
            }
        }
    }
}
