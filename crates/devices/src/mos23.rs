//! ngspice's level 2 and 3 MOSFETs, apart from their channel equations
//! ([`crate::mos2`], [`crate::mos3`]): the model card, the bulk junctions,
//! the resistances and the capacitances. [`crate::mosfet`] stamps them.
//!
//! These follow level 1, with a few differences that are ngspice's:
//!
//! - `TOX` is 1e-7 by default, so the gate always has its capacitance. It is
//!   that of the effective channel, and so is the bulk overlap's (and at
//!   level 3 the other two overlaps').
//! - `MJSW` is 0.33 by default.
//! - `JS` (A/m²) times `AD` and `AS` gives the bulk junctions' saturation
//!   currents, unless either area is 0: then both are `IS`.
//! - `RSH` (ohms per square) times `NRD` and `NRS` (1 by default) gives the
//!   drain and source resistances, where `RD` and `RS` don't.
//! - Well below zero, level 3's junctions approach `-IS` as a cubic in `1 /
//!   v`, and level 2's are at it.

use crate::device::Depletion;
use crate::mos2::{Mos2, Mos2Model};
use crate::mos3::{Mos3, Mos3Model};
use crate::mos_process::{Channel, Process};
use crate::mosfet::{
    limit, meyer_split, BulkCharge, Intrinsic, Layout, MosEval, Parts, Polarity, MAX_EXP_ARG,
};
use crate::params::Params;
use crate::temperature::{kelvin, Temps};
use crate::DeviceError;
use spice_netlist::Model;

/// A `.model` card of level 2 or 3.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Card {
    /// The temperature the parameters were given at, K; `None` for
    /// `.options tnom`.
    pub tnom: Option<f64>,
    equations: Equations<Mos2Model, Mos3Model>,
    polarity: Polarity,
    is: f64,
    js: f64,
    rd: f64,
    rs: f64,
    rsh: f64,
    /// Overlap capacitances to source, drain (F/m of width) and bulk (F/m of
    /// length).
    overlap: [f64; 3],
    cbd: Option<f64>,
    cbs: Option<f64>,
    cj: f64,
    cjsw: f64,
    mj: f64,
    mjsw: f64,
    pb: f64,
    fc: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Equations<A, B> {
    Two(A),
    Three(B),
}

impl Card {
    /// Read a card of `level` 2 or 3. `default_tnom` (K) is the temperature
    /// its parameters are for if it doesn't say.
    pub fn read(
        m: &Model,
        polarity: Polarity,
        level: u8,
        default_tnom: f64,
    ) -> Result<Card, DeviceError> {
        let what = if level == 2 {
            "MOSFET level 2"
        } else {
            "MOSFET level 3"
        };
        let mut p = Params::new(m, what);
        p.given("level")?;
        let tnom = match p.given("tnom")? {
            Some(c) => match kelvin(c) {
                Some(t) => Some(t),
                None => return Err(p.error("tnom must be above absolute zero".into())),
            },
            None => None,
        };
        let at = tnom.unwrap_or(default_tnom);
        let equations = if level == 2 {
            Equations::Two(Mos2Model::read(&mut p, polarity, at)?)
        } else {
            Equations::Three(Mos3Model::read(&mut p, polarity, at)?)
        };
        let card = Card {
            tnom,
            equations,
            polarity,
            is: p.positive("is")?.unwrap_or(1e-14),
            js: p.non_negative("js")?.unwrap_or(0.0),
            rd: p.non_negative("rd")?.unwrap_or(0.0),
            rs: p.non_negative("rs")?.unwrap_or(0.0),
            rsh: p.non_negative("rsh")?.unwrap_or(0.0),
            overlap: [
                p.non_negative("cgso")?.unwrap_or(0.0),
                p.non_negative("cgdo")?.unwrap_or(0.0),
                p.non_negative("cgbo")?.unwrap_or(0.0),
            ],
            cbd: p.non_negative("cbd")?,
            cbs: p.non_negative("cbs")?,
            cj: p.non_negative("cj")?.unwrap_or(0.0),
            cjsw: p.non_negative("cjsw")?.unwrap_or(0.0),
            mj: p.fraction("mj")?.unwrap_or(0.5),
            mjsw: p.fraction("mjsw")?.unwrap_or(0.33),
            pb: p.positive("pb")?.unwrap_or(0.8),
            fc: p.fraction("fc")?.unwrap_or(0.5),
        };
        // ngspice takes RD=0 as given: no resistance, whatever RSH says.
        let given = |key: &str| m.params.iter().any(|(k, _)| k == key);
        p.finish()?;
        Ok(Card {
            rd: if given("rd") { card.rd } else { f64::NAN },
            rs: if given("rs") { card.rs } else { f64::NAN },
            ..card
        })
    }

    fn process(&self) -> &Process {
        match &self.equations {
            Equations::Two(m) => &m.process,
            Equations::Three(m) => &m.process,
        }
    }

    /// The transistor with this layout, at `temps`; `Err` says why it can't
    /// be made.
    pub fn at(&self, x: &Layout, temps: &Temps, gmin: f64) -> Result<Parts, String> {
        let (l, w) = match &self.equations {
            Equations::Two(m) => m.size(x.l, x.w),
            Equations::Three(m) => m.size(x.l, x.w),
        };
        if !(l > 0.0 && w > 0.0) {
            return Err(format!(
                "the model leaves no channel: {l:e} m long and {w:e} m wide"
            ));
        }
        temps.positive("PHI", temps.potential(self.process().phi))?;
        let pb = temps.positive("PB", temps.potential(self.pb))?;
        let m = x.m;
        let part = |c: f64, grading: f64| {
            temps.depletion(
                "the bulk junction",
                Depletion {
                    cj: c * m,
                    vj: self.pb,
                    m: grading,
                    fc: self.fc,
                },
            )
        };
        let bulk = |given: Option<f64>, area: f64, perimeter: f64| {
            Ok::<_, String>(BulkCharge([
                part(given.unwrap_or(self.cj * area), self.mj)?,
                part(self.cjsw * perimeter, self.mjsw)?,
            ]))
        };
        let growth = temps.positive("the growth of IS", temps.band_gap_saturation())?;
        let saturation = |area: f64| {
            let i = if self.js == 0.0 || x.ad == 0.0 || x.as_ == 0.0 {
                self.is
            } else {
                self.js * area
            };
            i * growth * m
        };
        let resistance = |given: f64, squares: f64| {
            let r = if given.is_nan() {
                self.rsh * squares
            } else {
                given
            };
            r / m
        };
        let (channel, wide) = match &self.equations {
            Equations::Two(c) => (Equations::Two(c.channel(x.l, x.w, m, temps, pb)), x.w),
            Equations::Three(c) => (Equations::Three(c.channel(x.l, x.w, m, temps)), w),
        };
        let [cgso, cgdo, cgbo] = self.overlap;
        Ok(Parts {
            vt: temps.vt(),
            rd: resistance(self.rd, x.nrd),
            rs: resistance(self.rs, x.nrs),
            cox: self.process().cox * w * l * m,
            overlap: [cgso * wide * m, cgdo * wide * m, cgbo * l * m],
            qbs: bulk(self.cbs, x.as_, x.ps)?,
            qbd: bulk(self.cbd, x.ad, x.pd)?,
            model: Box::new(Mos23 {
                polarity: self.polarity,
                channel,
                source: saturation(x.as_),
                drain: saturation(x.ad),
                vt: temps.vt(),
                gmin,
            }),
        })
    }
}

/// The intrinsic device of one instance.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Mos23 {
    polarity: Polarity,
    channel: Equations<Mos2, Mos3>,
    /// The bulk junctions' saturation currents, A.
    source: f64,
    drain: f64,
    vt: f64,
    gmin: f64,
}

impl Mos23 {
    /// The channel in the mode's own frame (`vds >= 0`).
    fn channel(&self, v: [f64; 3]) -> Channel {
        match &self.channel {
            Equations::Two(c) => c.eval(v),
            Equations::Three(c) => c.eval(v),
        }
    }

    /// A bulk junction's current and conductance at `v`, for a saturation
    /// current `is`.
    fn junction(&self, is: f64, v: f64) -> (f64, f64) {
        let (i, g) = if v > -3.0 * self.vt {
            let e = (v / self.vt).min(MAX_EXP_ARG).exp();
            (is * (e - 1.0), is * e / self.vt)
        } else if let Equations::Two(_) = self.channel {
            (-is, 0.0)
        } else {
            let arg = (3.0 * self.vt / (v * std::f64::consts::E)).powi(3);
            (-is * (1.0 + arg), is * 3.0 * arg / v)
        };
        (i + self.gmin * v, g + self.gmin)
    }
}

/// Bias `[vgs, vds, vbs]` in the frame of its mode, where the drain is the
/// end with the higher voltage.
fn in_mode([vgs, vds, vbs]: [f64; 3]) -> [f64; 3] {
    if vds >= 0.0 {
        [vgs, vds, vbs]
    } else {
        [vgs - vds, -vds, vbs - vds]
    }
}

impl Intrinsic for Mos23 {
    fn polarity(&self) -> Polarity {
        self.polarity
    }

    fn eval(&self, v: [f64; 3]) -> MosEval {
        let [_, vds, vbs] = v;
        let c = self.channel(in_mode(v));
        let (cbs, gbs) = self.junction(self.source, vbs);
        let (cbd, gbd) = self.junction(self.drain, vbs - vds);
        MosEval {
            mode: if vds >= 0.0 { 1.0 } else { -1.0 },
            cdrain: c.i,
            gm: c.g[0],
            gds: c.g[1],
            gmbs: c.g[2],
            von: c.von,
            cbs,
            gbs,
            cbd,
            gbd,
        }
    }

    fn limit(&self, new: [f64; 3], old: [f64; 3]) -> ([f64; 3], bool) {
        let vcrit = |is: f64| self.vt * (self.vt / (std::f64::consts::SQRT_2 * is)).ln();
        let von = self.channel(in_mode(old)).von;
        let vcrit = [vcrit(self.source), vcrit(self.drain)];
        limit(new, old, von, self.vt, vcrit)
    }

    fn meyer(&self, v: [f64; 3], cox: f64) -> [(f64, [f64; 3]); 3] {
        let [vgx, vdx, vbx] = in_mode(v);
        let c = self.channel([vgx, vdx, vbx]);
        let phi = match &self.channel {
            Equations::Two(c) => c.phi,
            Equations::Three(c) => c.phi,
        };
        let normal = v[1] >= 0.0;
        // From the split's derivatives with respect to vgst, vds and vdsat to
        // those with respect to vgs, vds and vbs.
        let [at_source, at_drain, at_bulk] =
            meyer_split(vgx - c.von, vdx, c.vdsat, phi, cox).map(|(cap, [dg, dd, dsat])| {
                let along = |k: usize| dsat * c.dvdsat[k] - dg * c.dvon[k];
                let [g, d, b] = [dg + along(0), dd + along(1), along(2)];
                (
                    cap,
                    if normal {
                        [g, d, b]
                    } else {
                        [g, -g - d - b, b]
                    },
                )
            });
        if normal {
            [at_source, at_drain, at_bulk]
        } else {
            [at_drain, at_source, at_bulk]
        }
    }

    fn dc_start(&self) -> [f64; 3] {
        let vto = match &self.channel {
            Equations::Two(c) => c.vto(),
            Equations::Three(c) => c.vto(),
        };
        [vto, 0.0, -1.0]
    }
}
