//! `Jxxx d g s model [area] [ic=vds[,vgs]]` with `.model name NJF(...)` or `PJF(...)`: a
//! junction field-effect transistor, ngspice's level 1 JFET (the Shichman
//! and Hodges model with the Sydney University doping-tail extension) or,
//! with `LEVEL=2`, its level 2 (Parker-Skellern; see `jfet2.rs`, which
//! also gives its parameters). What follows is about level 1.
//!
//! Supported input: three nodes, a model name, the area factor (as a value
//! or `area=`, default 1, positive), which scales `BETA`, `IS`, `CGS`, `CGD`
//! and the conductances of `RD` and `RS`, `m=` (the number of copies in
//! parallel, which scales the same things), `off` (see DC), `ic=`, the
//! voltages a transient run with `uic` starts from (unused otherwise, as in
//! SPICE), and `temp=` or `dtemp=` (the transistor's temperature, °C, or its
//! difference from the circuit's). No other values, parameters or flags.
//!
//! The model takes, with ngspice's defaults:
//!
//! | parameter      | meaning                               | default |
//! |----------------|---------------------------------------|---------|
//! | `VTO` (`VT0`)  | threshold (pinch-off) voltage, V      | -2      |
//! | `BETA`         | transconductance parameter, A/V²      | 1e-4    |
//! | `LAMBDA`       | channel-length modulation, 1/V        | 0       |
//! | `B`            | doping-tail parameter                 | 1       |
//! | `PB`           | gate junction potential, V            | 1       |
//! | `IS`           | gate junction saturation current, A   | 1e-14   |
//! | `RD`, `RS`     | drain and source resistance, ohms     | 0       |
//! | `CGS`, `CGD`   | zero-bias gate junction capacitances, F | 0     |
//! | `FC`           | where they turn linear, relative to `PB` | 0.5  |
//! | `TNOM`         | the parameters' temperature, °C       | `.options tnom` |
//! | `EG`           | band gap for `IS`, eV                 | 1.11    |
//! | `XTI`          | temperature exponent of `IS`          | 0       |
//! | `TCV`          | fall of `VTO` with temperature, V/K   | 0       |
//! | `VTOTC`        | rise of `VTO`, V/K, instead of `TCV`  | not set |
//! | `BEX`          | temperature exponent of `BETA`        | 0       |
//! | `BETATCE`      | growth of `BETA`, %/K, instead of `BEX` | not set |
//!
//! `BETA` must not be negative, `IS` must be positive, `RD`, `RS`, `CGS` and
//! `CGD` must not be negative, `FC` must be from 0 to 0.95 (ngspice clamps it
//! there), and `PB` must differ from `VTO` (the doping tail divides by their
//! difference) and be positive if there is a gate capacitance. Any other
//! model parameter is refused; ngspice's level 1 JFET has no emission
//! coefficient `N`, so the gate junctions use `vt`.
//!
//! At temperature `T`, as ngspice's `jfettemp.c` has it, `IS` is multiplied
//! by `exp((T / TNOM - 1) EG / vt) (T / TNOM)^XTI`, `BETA` by `(T /
//! TNOM)^BEX` or, with `BETATCE` given, `1.01^(BETATCE (T - TNOM))`, and
//! `VTO` becomes `VTO - TCV (T - TNOM)` or, with `VTOTC` given, `VTO + VTOTC
//! (T - TNOM)`. The doping tail's `PB - VTO`, `RD` and `RS` don't change.
//! (ngspice documents `XTI`'s default as 3 but applies `XTI` only when it is
//! given.) A `PJF` is an `NJF` with every
//! voltage and current negated, as in ngspice: `VTO` is the same number for
//! both (negative for a depletion device).
//!
//! In terms of `vgs` and `vgd` (each multiplied by -1 for a `PJF`) across the
//! intrinsic device, between the internal drain and source nodes that `RD`
//! and `RS` add when they are not zero (not reported):
//!
//! - each gate junction carries `IS (exp(v / vt) - 1) + GMIN v`, replaced
//!   below `-3 vt` by ngspice's `-IS (1 + (3 vt / (e v))³) + GMIN v`;
//! - the channel, for `vds >= 0` with `vgst = vgs - VTO`, carries nothing in
//!   cutoff (`vgst <= 0`), and otherwise
//!   `BETA (1 + LAMBDA vds) vds (vds (Bf vds - B) + vgst (2 B + 3 Bf (vgst -
//!   vds)))` in the linear region (`vds <= vgst`) and
//!   `BETA (1 + LAMBDA vds) vgst² (B + Bf vgst)` in saturation, with
//!   `Bf = (1 - B) / (PB - VTO)`; for `vds < 0` the drain and source swap
//!   roles (ngspice's inverse mode);
//! - each gate junction holds the depletion charge
//!   ([`Depletion`]) of `CGS` or `CGD` with
//!   grading coefficient 1/2.
//!
//! - DC: Newton-Raphson on `vgs` and `vgd`, starting at -1 V each as ngspice
//!   does, or at 0 with `off` (which only chooses where the iteration
//!   starts), limited with `pnjlim` and then ngspice's `fetlim`
//!   ([`pnjlim`](crate::device::pnjlim), [`fetlim`]); `RD` and `RS` are linear conductances.
//! - AC: the small-signal conductances, transconductance and gate
//!   capacitances at the operating point.
//! - Noise: channel thermal noise, `4 k T (2/3) |gm|`, and thermal noise
//!   of `RD` and `RS`. No flicker noise (`KF`, `AF`).
//! - Transient: as at DC, at each time point, starting from the last
//!   accepted point, with the gate charges as state variables.

use crate::device::{at_terminal, pnjlim, voltage, Branch, Depletion, Extras};
use crate::jfet2::{Jfet2, Jfet2Model};
use crate::params::Params;
use crate::temperature::{kelvin, Temps};
use crate::{
    ac, noise, thermal_voltage, Ac, Bind, Build, Dc, Device, DeviceError, History, Lin, Node,
    NoiseSource, Nonlinear, Quantity, Reactive, Step, Tran, Unknowns, GMIN,
};
use spice_mna::System;
use spice_netlist::{Element, Model};

/// `.model <name> NJF(...)` or `PJF(...)`, with ngspice's defaults for
/// omitted values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JfetModel {
    /// +1 for `NJF`, -1 for `PJF`.
    pub polarity: f64,
    /// Threshold voltage, V. Default -2.
    pub vto: f64,
    /// Transconductance parameter, A/V². Default 1e-4. Not negative.
    pub beta: f64,
    /// Channel-length modulation, 1/V. Default 0.
    pub lambda: f64,
    /// Doping-tail parameter. Default 1.
    pub b: f64,
    /// Gate junction potential, V. Default 1. Not equal to `vto`.
    pub pb: f64,
    /// Gate junction saturation current, A. Default 1e-14. Positive.
    pub is: f64,
    /// Drain resistance, ohms. Default 0. Not negative.
    pub rd: f64,
    /// Source resistance, ohms. Default 0. Not negative.
    pub rs: f64,
    /// Zero-bias gate-source and gate-drain capacitances, F. Default 0. Not
    /// negative.
    pub cgs: f64,
    pub cgd: f64,
    /// Forward-bias depletion capacitance coefficient. Default 0.5.
    pub fc: f64,
    /// The doping tail's `pb - vto`, V, at the temperature the parameters
    /// were given at. Not zero.
    pub tail: f64,
    /// The temperature the parameters were given at, K; `None` for
    /// `.options tnom`.
    pub tnom: Option<f64>,
    /// Band gap for `is`, eV. Default 1.11. Not negative.
    pub eg: f64,
    /// Temperature exponent of `is`. Default 0.
    pub xti: f64,
    /// Rise of `vto` with temperature, V/K. Default 0.
    pub vtotc: f64,
    /// Temperature exponent of `beta`. Default 0.
    pub bex: f64,
    /// Growth of `beta` in %/K, which replaces `bex`.
    pub betatce: Option<f64>,
    /// Thermal voltage, V, at the temperature the parameters are for.
    pub vt: f64,
}

impl JfetModel {
    /// The model's parameters, each checked, with defaults for the rest.
    pub fn from_model(m: &Model) -> Result<JfetModel, DeviceError> {
        let polarity = match m.kind.as_str() {
            "njf" => 1.0,
            "pjf" => -1.0,
            other => {
                return Err(DeviceError::at(
                    m.line,
                    format!("type {} is not a JFET model", other.to_ascii_uppercase()),
                ))
            }
        };
        let mut j = JfetModel {
            polarity,
            vto: -2.0,
            beta: 1e-4,
            lambda: 0.0,
            b: 1.0,
            pb: 1.0,
            is: 1e-14,
            rd: 0.0,
            rs: 0.0,
            cgs: 0.0,
            cgd: 0.0,
            fc: 0.5,
            tail: 0.0,
            tnom: None,
            eg: 1.11,
            xti: 0.0,
            vtotc: 0.0,
            bex: 0.0,
            betatce: None,
            vt: thermal_voltage(),
        };
        let mut vtotc = None;
        let bad = |msg: String| Err(DeviceError::at(m.line, msg));
        for (p, v) in &m.params {
            let v = *v;
            match p.as_str() {
                // `level` has chosen this one.
                "level" => {}
                "vto" | "vt0" => j.vto = v,
                "lambda" => j.lambda = v,
                "b" => j.b = v,
                "pb" => j.pb = v,
                "is" if v > 0.0 => j.is = v,
                "beta" if v >= 0.0 => j.beta = v,
                "rd" if v >= 0.0 => j.rd = v,
                "rs" if v >= 0.0 => j.rs = v,
                "tnom" if kelvin(v).is_some() => j.tnom = kelvin(v),
                "eg" if v >= 0.0 => j.eg = v,
                "xti" => j.xti = v,
                "tcv" => j.vtotc = -v,
                "vtotc" => vtotc = Some(v),
                "bex" => j.bex = v,
                "betatce" => j.betatce = Some(v),
                "cgs" if v >= 0.0 => j.cgs = v,
                "cgd" if v >= 0.0 => j.cgd = v,
                "fc" if (0.0..=0.95).contains(&v) => j.fc = v,
                "is" => return bad("is must be positive".into()),
                "tnom" => return bad("tnom must be above absolute zero".into()),
                "beta" | "rd" | "rs" | "eg" | "cgs" | "cgd" => {
                    return bad(format!("{p} must not be negative"))
                }
                "fc" => return bad("fc must be from 0 to 0.95".into()),
                _ => {
                    return bad(format!(
                        "JFET model parameter {p:?} is not supported \
                         (VTO, BETA, LAMBDA, B, PB, IS, RD, RS, CGS, CGD, FC, \
                         TNOM, EG, XTI, TCV, VTOTC, BEX, BETATCE)"
                    ))
                }
            }
        }
        if j.pb == j.vto {
            return bad("pb must differ from vto (the doping tail divides by pb - vto)".into());
        }
        j.tail = j.pb - j.vto;
        j.vtotc = vtotc.unwrap_or(j.vtotc);
        if j.pb <= 0.0 && (j.cgs > 0.0 || j.cgd > 0.0) {
            return bad("pb must be positive for a gate capacitance".into());
        }
        Ok(j)
    }

    /// The model with its parameters at the device's temperature, or why
    /// they have no valid value there.
    pub fn at_temperature(&self, temps: &Temps) -> Result<JfetModel, String> {
        let growth = match self.betatce {
            Some(tce) => 1.01f64.powf(tce * temps.rise()),
            None => temps.ratio().powf(self.bex),
        };
        let gate = |cj| temps.depletion("the gate junction", self.depletion(cj));
        let (gs, gd) = (gate(self.cgs)?, gate(self.cgd)?);
        Ok(JfetModel {
            cgs: gs.cj,
            cgd: gd.cj,
            // Only a junction with a capacitance moves its potential.
            pb: if gs.cj > 0.0 { gs.vj } else { gd.vj },
            is: temps.positive("IS", self.is * temps.ln_saturation(self.eg, self.xti).exp())?,
            beta: self.beta * temps.positive("BETA's growth", growth)?,
            vto: self.vto + self.vtotc * temps.rise(),
            vt: temps.vt(),
            ..*self
        })
    }

    /// The depletion charge of a gate junction with zero-bias capacitance
    /// `cj`.
    fn depletion(&self, cj: f64) -> Depletion {
        Depletion {
            cj,
            vj: self.pb,
            m: 0.5,
            fc: self.fc,
        }
    }
}

/// Check a `.model ... NJF(...)` or `PJF(...)` card.
pub fn check_model(_name: &str, m: &Model) -> Result<(), DeviceError> {
    match level(m)? {
        1 => JfetModel::from_model(m).map(|_| ()),
        _ => Jfet2Card::read(m).map(|_| ()),
    }
}

/// The card's `LEVEL`, 1 by default: which equations it is for.
fn level(m: &Model) -> Result<u8, DeviceError> {
    match m.params.iter().find(|(k, _)| k == "level") {
        None => Ok(1),
        Some((_, 1.0)) => Ok(1),
        Some((_, 2.0)) => Ok(2),
        Some((_, v)) => Err(DeviceError::at(
            m.line,
            format!("JFET level {v} is not supported (only levels 1 and 2)"),
        )),
    }
}

/// A level 2 card: the model and its `TNOM`, K.
struct Jfet2Card {
    model: Jfet2Model,
    tnom: Option<f64>,
}

impl Jfet2Card {
    fn read(m: &Model) -> Result<Jfet2Card, DeviceError> {
        let mut p = Params::new(m, "JFET level 2");
        p.given("level")?;
        let tnom = match p.given("tnom")?.map(kelvin) {
            Some(None) => return Err(p.error("tnom must be above absolute zero".into())),
            t => t.flatten(),
        };
        let model = Jfet2Model::read(&mut p)?;
        p.finish()?;
        Ok(Jfet2Card { model, tnom })
    }
}

/// ngspice's FET gate voltage limiting (`DEVfetlim`): a new gate voltage
/// `vnew` is kept from jumping far across the threshold `vto` from the
/// previous evaluation point `vold`.
pub fn fetlim(vnew: f64, vold: f64, vto: f64) -> f64 {
    let vtsthi = (2.0 * (vold - vto)).abs() + 2.0;
    let vtstlo = (vold - vto).abs() + 1.0;
    let vtox = vto + 3.5;
    let delv = vnew - vold;
    if vold >= vto {
        if vold >= vtox {
            if delv <= 0.0 {
                // Going off.
                if vnew >= vtox {
                    if -delv > vtstlo {
                        return vold - vtstlo;
                    }
                    vnew
                } else {
                    vnew.max(vto + 2.0)
                }
            } else if delv >= vtsthi {
                // Staying on.
                vold + vtsthi
            } else {
                vnew
            }
        } else if delv <= 0.0 {
            // Middle region, decreasing.
            vnew.max(vto - 0.5)
        } else {
            // Middle region, increasing.
            vnew.min(vto + 4.0)
        }
    } else if delv <= 0.0 {
        // Off, going further off.
        if -delv > vtsthi {
            vold - vtsthi
        } else {
            vnew
        }
    } else {
        // Off, turning on.
        let vtemp = vto + 0.5;
        if vnew <= vtemp {
            if delv > vtstlo {
                vold + vtstlo
            } else {
                vnew
            }
        } else {
            vtemp
        }
    }
}

/// The intrinsic JFET of one instance, in the `NJF` frame (a `PJF`'s
/// voltages and currents are negated around it), with the area factor
/// applied.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Jfet {
    pub vto: f64,
    /// `BETA` times area.
    pub beta: f64,
    pub lambda: f64,
    pub b: f64,
    /// `(1 - B) / (PB - VTO)`.
    pub bfac: f64,
    /// `IS` times area.
    pub csat: f64,
    /// ngspice's `vcrit`, from `IS` without the area factor.
    pub vcrit: f64,
    /// Thermal voltage, V.
    pub vt: f64,
    /// The conductance across each gate junction, S: [`GMIN`] unless
    /// `.options gmin` changes it.
    pub gmin: f64,
}

/// The intrinsic JFET's currents and their derivatives at one point, in the
/// `NJF` frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JfetOp {
    /// Gate-source junction current, gate to source, A.
    pub cgs: f64,
    /// Its derivative with respect to `vgs`, S.
    pub ggs: f64,
    /// Gate-drain junction current, gate to drain, A.
    pub cgd: f64,
    /// Its derivative with respect to `vgd`, S.
    pub ggd: f64,
    /// Channel current, drain to source, A.
    pub cdrain: f64,
    /// Its derivative with respect to `vgs` at fixed `vds`, S.
    pub gm: f64,
    /// Its derivative with respect to `vds` at fixed `vgs`, S.
    pub gds: f64,
}

impl JfetOp {
    /// Current into each terminal from outside (gate, drain, source), in the
    /// `NJF` frame, each with its derivatives with respect to `vgs` and
    /// `vds`.
    fn terminals(&self) -> [(f64, [f64; 2]); 3] {
        let (ggs, ggd, gm, gds) = (self.ggs, self.ggd, self.gm, self.gds);
        [
            (self.cgs + self.cgd, [ggs + ggd, -ggd]),
            (self.cdrain - self.cgd, [gm - ggd, gds + ggd]),
            (-self.cdrain - self.cgs, [-gm - ggs, -gds]),
        ]
    }
}

impl Jfet {
    /// The instance's intrinsic device from its model and area factor.
    pub fn new(m: &JfetModel, area: f64) -> Jfet {
        let vt = m.vt;
        Jfet {
            vto: m.vto,
            beta: m.beta * area,
            lambda: m.lambda,
            b: m.b,
            bfac: (1.0 - m.b) / m.tail,
            csat: m.is * area,
            vcrit: vt * (vt / (std::f64::consts::SQRT_2 * m.is)).ln(),
            vt,
            gmin: GMIN,
        }
    }

    /// One gate junction's current and its derivative (with `gmin`) at
    /// junction voltage `v`, as ngspice evaluates it: exponential down to
    /// `-3 vt`, then approaching `-IS` as a cubic in `1 / v`.
    pub fn junction(&self, v: f64) -> (f64, f64) {
        let vt = self.vt;
        if v < -3.0 * vt {
            let arg = 3.0 * vt / (v * std::f64::consts::E);
            let arg = arg * arg * arg;
            (
                -self.csat * (1.0 + arg) + self.gmin * v,
                self.csat * 3.0 * arg / v + self.gmin,
            )
        } else {
            let ev = (v / vt).exp();
            (
                self.csat * (ev - 1.0) + self.gmin * v,
                self.csat * ev / vt + self.gmin,
            )
        }
    }

    /// The channel current (drain to source) and its derivatives with
    /// respect to `vgs` (at fixed `vds`) and `vds` (at fixed `vgs`), as
    /// ngspice-42's `JFETload` computes them.
    pub fn channel(&self, vgs: f64, vgd: f64) -> (f64, f64, f64) {
        let vds = vgs - vgd;
        let (beta, lambda, b) = (self.beta, self.lambda, self.b);
        if vds >= 0.0 {
            let vgst = vgs - self.vto;
            if vgst <= 0.0 {
                return (0.0, 0.0, 0.0);
            }
            let betap = beta * (1.0 + lambda * vds);
            if vgst >= vds {
                // Normal mode, linear region.
                let apart = 2.0 * b + 3.0 * self.bfac * (vgst - vds);
                let cpart = vds * (vds * (self.bfac * vds - b) + vgst * apart);
                let gm = betap * vds * (apart + 3.0 * self.bfac * vgst);
                let gds = betap * (vgst - vds) * apart + beta * lambda * cpart;
                (betap * cpart, gm, gds)
            } else {
                // Normal mode, saturation region.
                let bfac = vgst * self.bfac;
                let gm = betap * vgst * (2.0 * b + 3.0 * bfac);
                let cpart = vgst * vgst * (b + bfac);
                (betap * cpart, gm, lambda * beta * cpart)
            }
        } else {
            let vgdt = vgd - self.vto;
            if vgdt <= 0.0 {
                return (0.0, 0.0, 0.0);
            }
            let betap = beta * (1.0 - lambda * vds);
            if vgdt + vds >= 0.0 {
                // Inverse mode, linear region.
                let apart = 2.0 * b + 3.0 * self.bfac * (vgdt + vds);
                let cpart = vds * (-vds * (-self.bfac * vds - b) + vgdt * apart);
                let gm = betap * vds * (apart + 3.0 * self.bfac * vgdt);
                let gds = betap * (vgdt + vds) * apart - beta * lambda * cpart - gm;
                (betap * cpart, gm, gds)
            } else {
                // Inverse mode, saturation region.
                let bfac = vgdt * self.bfac;
                let gm = -betap * vgdt * (2.0 * b + 3.0 * bfac);
                let cpart = vgdt * vgdt * (b + bfac);
                (-betap * cpart, gm, lambda * beta * cpart - gm)
            }
        }
    }

    /// Every current and derivative at `vgs`, `vgd`.
    pub fn eval(&self, vgs: f64, vgd: f64) -> JfetOp {
        let (cgs, ggs) = self.junction(vgs);
        let (cgd, ggd) = self.junction(vgd);
        let (cdrain, gm, gds) = self.channel(vgs, vgd);
        JfetOp {
            cgs,
            ggs,
            cgd,
            ggd,
            cdrain,
            gm,
            gds,
        }
    }

    /// The next evaluation point for one gate junction voltage, from the
    /// Newton iterate's `vnew` and the previous point `vold`: ngspice's
    /// `pnjlim` (monotonic SPICE3 step, ngspice-42 floor), then `fetlim`. Returns whether it differs from `vnew`.
    pub fn limit(&self, vnew: f64, vold: f64) -> (f64, bool) {
        let (v, _) = pnjlim(vnew, vold, self.vt, self.vcrit);
        let v = fetlim(v, vold, self.vto);
        (v, v != vnew)
    }
}

/// The intrinsic device of one instance.
enum Fet {
    /// Level 1, with the gate-source and gate-drain depletion charges.
    One {
        fet: Jfet,
        qgs: Depletion,
        qgd: Depletion,
    },
    Two(Box<Jfet2>),
}

impl Fet {
    fn eval(&self, vgs: f64, vgd: f64) -> JfetOp {
        match self {
            Fet::One { fet, .. } => fet.eval(vgs, vgd),
            Fet::Two(fet) => fet.eval(vgs, vgd),
        }
    }

    /// See [`Jfet::limit`].
    fn limit(&self, vnew: f64, vold: f64) -> (f64, bool) {
        match self {
            Fet::One { fet, .. } => fet.limit(vnew, vold),
            Fet::Two(fet) => {
                let (v, _) = pnjlim(vnew, vold, fet.vt, fet.vcrit);
                let v = fetlim(v, vold, fet.vto());
                (v, v != vnew)
            }
        }
    }
}

/// The states of a level 2 transistor: the voltages `vgs` and `vgd`, the
/// charge the gate has taken in towards the source and the drain, and the
/// charge of `CDS`. The gate's charge is one function of both voltages, so
/// what part of it goes which way depends on the path: only the voltages
/// have an error control.
const V_GATE: usize = 0;
const Q_GATE: usize = 2;
const Q_DS: usize = 4;

/// A JFET instance: `RD` from `drain` to `dp`, `RS` from `source` to `sp`,
/// and the intrinsic device between `gate`, `dp` and `sp`.
pub struct JfetDevice {
    name: String,
    /// +1 for `NJF`, -1 for `PJF`.
    p: f64,
    drain: Node,
    gate: Node,
    source: Node,
    /// `drain` itself without `RD`; otherwise the internal node, set in
    /// `bind`.
    dp: Node,
    /// `source` itself without `RS`; otherwise the internal node.
    sp: Node,
    fet: Fet,
    /// Conductance of `RD` (times area), S; 0 for none.
    gdpr: f64,
    /// Conductance of `RS` (times area), S; 0 for none.
    gspr: f64,
    /// Thermal voltage at its temperature, V.
    vt: f64,
    /// Whether a DC solution starts with the gate junctions off.
    off: bool,
    /// `ic=`: vds, vgs, V, as many as are given.
    ic: Vec<f64>,
}

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    let mut x = Extras::new(e, 0);
    let (area, m, off) = (x.area()?, x.multiplier()?, x.flag("off"));
    let (mname, card) = b
        .model(e)
        .ok_or_else(|| DeviceError::at(e.line, format!("{}: no model", e.name)))?;
    if card.kind != "njf" && card.kind != "pjf" {
        return Err(DeviceError::at(
            e.line,
            format!(
                "{}: model {mname} is a {} model, not a JFET (NJF or PJF) model",
                e.name,
                card.kind.to_ascii_uppercase()
            ),
        ));
    }
    let area = area * m;
    let bad = |why: String| DeviceError::at(e.line, format!("{}: {why}", e.name));
    let (fet, rd, rs, vt);
    if level(card)? == 1 {
        let jm = JfetModel::from_model(card)?;
        let temps = b.temperatures(&mut x, jm.tnom)?;
        let jm = jm.at_temperature(&temps).map_err(bad)?;
        (rd, rs, vt) = (jm.rd, jm.rs, jm.vt);
        fet = Fet::One {
            fet: Jfet {
                gmin: b.gmin(),
                ..Jfet::new(&jm, area)
            },
            qgs: jm.depletion(jm.cgs * area),
            qgd: jm.depletion(jm.cgd * area),
        };
    } else {
        let Jfet2Card { model, tnom } = Jfet2Card::read(card)?;
        let temps = b.temperatures(&mut x, tnom)?;
        (rd, rs, vt) = (model.rd, model.rs, temps.vt());
        fet = Fet::Two(Box::new(model.at(area, &temps, b.gmin()).map_err(bad)?));
    }
    x.finish()?;
    let conductance = |r: f64| if r > 0.0 { area / r } else { 0.0 };
    let drain = b.node(&e.card.nodes[0]);
    let source = b.node(&e.card.nodes[2]);
    Ok(Box::new(JfetDevice {
        name: e.name.clone(),
        p: if card.kind == "njf" { 1.0 } else { -1.0 },
        drain,
        gate: b.node(&e.card.nodes[1]),
        source,
        dp: drain,
        sp: source,
        fet,
        gdpr: conductance(rd),
        gspr: conductance(rs),
        vt,
        off,
        ic: e.card.ic.clone(),
    }))
}

impl JfetDevice {
    /// `vgs` and `vgd` across the intrinsic device in solution `x`, in the
    /// `NJF` frame.
    fn vgs_vgd(&self, x: &[f64]) -> (f64, f64) {
        (
            self.p * voltage(x, self.gate, self.sp),
            self.p * voltage(x, self.gate, self.dp),
        )
    }

    /// The capacitances from the gate to the source and the drain, and from
    /// the drain to the source, at `vgs`, `vgd`.
    fn capacitances(&self, vgs: f64, vgd: f64) -> [f64; 3] {
        match &self.fet {
            Fet::One { qgs, qgd, .. } => [qgs.eval(vgs).1, qgd.eval(vgd).1, 0.0],
            Fet::Two(fet) => {
                let (_, cgs, cgd) = fet.charge(vgs, vgd);
                [cgs, cgd, fet.cds]
            }
        }
    }

    /// The state variables at `vgs`, `vgd` at the end of a step from `hist`
    /// (or, with an empty one, at the start).
    fn states_at(&self, vgs: f64, vgd: f64, hist: &[History]) -> [f64; 5] {
        match &self.fet {
            Fet::One { qgs, qgd, .. } => [qgs.eval(vgs).0, qgd.eval(vgd).0, 0.0, 0.0, 0.0],
            Fet::Two(fet) => {
                let (qgs, qgd) = if hist.is_empty() {
                    (0.0, 0.0)
                } else {
                    let [(qgs, _), (qgd, _)] = gate_split(fet, vgs, vgd, hist);
                    (qgs, qgd)
                };
                [vgs, vgd, qgs, qgd, fet.cds * (vgs - vgd)]
            }
        }
    }

    /// Hand the currents of the gate charges over `step`, at `vgs` and
    /// `vgd`, to `f`.
    fn charge_branches(
        &self,
        vgs: f64,
        vgd: f64,
        step: &Step,
        hist: &[History],
        mut f: impl FnMut(Branch),
    ) {
        let across = [(self.sp, vgs), (self.dp, vgd)];
        match &self.fet {
            Fet::One { qgs, qgd, .. } => {
                for (((node, v), d), h) in across.into_iter().zip([qgs, qgd]).zip(hist) {
                    let (q, cap) = d.eval(v);
                    let (a, c) = step.derivative(h);
                    f(Branch {
                        from: self.gate,
                        to: node,
                        sign: self.p,
                        amps: a * q + c,
                        controls: &[(self.gate, node, v, a * cap)],
                    });
                }
            }
            Fet::Two(fet) => {
                let split = gate_split(fet, vgs, vgd, hist);
                for (((node, _), (q, [cs, cd])), h) in
                    across.into_iter().zip(split).zip(&hist[Q_GATE..])
                {
                    let (a, c) = step.derivative(h);
                    f(Branch {
                        from: self.gate,
                        to: node,
                        sign: self.p,
                        amps: a * q + c,
                        controls: &[
                            (self.gate, self.sp, vgs, a * cs),
                            (self.gate, self.dp, vgd, a * cd),
                        ],
                    });
                }
                let (a, c) = step.derivative(&hist[Q_DS]);
                let vds = vgs - vgd;
                f(Branch {
                    from: self.dp,
                    to: self.sp,
                    sign: self.p,
                    amps: a * fet.cds * vds + c,
                    controls: &[(self.dp, self.sp, vds, a * fet.cds)],
                });
            }
        }
    }

    /// The intrinsic terminals, in the order of [`JfetOp::terminals`].
    fn terminal_nodes(&self) -> [Node; 3] {
        [self.gate, self.dp, self.sp]
    }

    /// The conductance stamps of `RD` and `RS`.
    fn resistor_lin(&self, out: &mut Vec<Lin>) {
        for (a, b, g) in [
            (self.drain, self.dp, self.gdpr),
            (self.source, self.sp, self.gspr),
        ] {
            if g > 0.0 {
                out.push(Lin::G { a, b, g });
            }
        }
    }

    /// Stamp the intrinsic device's small-signal conductances at `op` into
    /// the rows and columns that `map` gives for its terminals (the
    /// identity, or the imaginary half of an AC system).
    fn stamp_matrix(&self, sys: &mut System, op: &JfetOp, map: impl Fn(Node) -> Node) {
        let [g, d, s] = self.terminal_nodes();
        for (node, (_, [cgs_, cds])) in self.terminal_nodes().into_iter().zip(op.terminals()) {
            // vgs = p (v(g) - v(s)) and vds = p (v(d) - v(s)), and the
            // current leaving the node is p times the NJF-frame current, so
            // the polarity cancels in the matrix.
            sys.add_group(
                map(node),
                &[(map(g), cgs_), (map(d), cds), (map(s), -cgs_ - cds)],
            );
        }
    }
}

impl Device for JfetDevice {
    fn unknowns(&self) -> Unknowns {
        let mut u = Unknowns::default();
        if self.gdpr > 0.0 {
            u.internal.push(format!(
                "the internal drain node of {} (between RD and the channel)",
                self.name
            ));
        }
        if self.gspr > 0.0 {
            u.internal.push(format!(
                "the internal source node of {} (between RS and the channel)",
                self.name
            ));
        }
        u
    }

    fn bind(&mut self, b: &Bind) -> Result<(), DeviceError> {
        let mut internal = b.internal.iter();
        if self.gdpr > 0.0 {
            self.dp = internal.next().copied();
        }
        if self.gspr > 0.0 {
            self.sp = internal.next().copied();
        }
        Ok(())
    }

    fn dc_linear(&self, _dc: &Dc, out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        self.resistor_lin(out);
        Ok(())
    }

    fn nonlinear(&self) -> Option<&dyn Nonlinear> {
        Some(self)
    }

    fn load_ac(&self, sys: &mut System, ac: &Ac) {
        for (a, b, g) in [
            (self.drain, self.dp, self.gdpr),
            (self.source, self.sp, self.gspr),
        ] {
            if g > 0.0 {
                ac::conductance(sys, ac.n, a, b, g);
            }
        }
        let (vgs, vgd) = self.vgs_vgd(ac.x_op);
        let op = self.fet.eval(vgs, vgd);
        self.stamp_matrix(sys, &op, |k| k);
        self.stamp_matrix(sys, &op, |k| ac::im(ac.n, k));
        let ends = [
            (self.gate, self.sp),
            (self.gate, self.dp),
            (self.dp, self.sp),
        ];
        for ((from, to), cap) in ends.into_iter().zip(self.capacitances(vgs, vgd)) {
            if cap != 0.0 {
                ac::susceptance(sys, ac.n, from, to, ac.omega * cap);
            }
        }
    }

    fn noise(&self, ac: &Ac) -> Option<Vec<NoiseSource>> {
        let (vgs, vgd) = self.vgs_vgd(ac.x_op);
        let gm = self.fet.eval(vgs, vgd).gm;
        let mut out = vec![noise::thermal(self.dp, self.sp, 2.0 / 3.0 * gm, self.vt)];
        for (a, b, g) in [
            (self.drain, self.dp, self.gdpr),
            (self.source, self.sp, self.gspr),
        ] {
            if g > 0.0 {
                out.push(noise::thermal(a, b, g, self.vt));
            }
        }
        Some(out)
    }

    fn breakpoints(&self, _tran: &Tran) -> Result<Vec<f64>, DeviceError> {
        Ok(Vec::new())
    }

    fn tran_linear(&self, _: &Step, _: &[History], out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        self.resistor_lin(out);
        Ok(())
    }

    fn reactive(&self) -> Option<&dyn Reactive> {
        let caps = match &self.fet {
            Fet::One { qgs, qgd, .. } => [qgs.cj, qgd.cj, 0.0],
            Fet::Two(fet) => [fet.cgs, fet.cgd, fet.cds],
        };
        caps.iter()
            .any(|&c| c != 0.0)
            .then_some(self as &dyn Reactive)
    }

    fn uic_unknowns(&self, x: &mut [f64]) {
        at_terminal(x, self.dp, self.drain);
        at_terminal(x, self.sp, self.source);
    }
}

/// How a step from `hist` to `vgs` and `vgd` splits the change of the gate's
/// charge between the source and the drain, as ngspice does: each gets what
/// changing its own voltage takes, averaged over doing so before and after
/// the other's. For each, the charge since the start and its derivatives with
/// respect to `vgs` and `vgd`.
fn gate_split(fet: &Jfet2, vgs: f64, vgd: f64, hist: &[History]) -> [(f64, [f64; 2]); 2] {
    let (vgs1, vgd1) = (hist[V_GATE].y, hist[V_GATE + 1].y);
    let (q, cs, cd) = fet.charge(vgs, vgd);
    // With one of the voltages still where it was.
    let (q_s, _, cd_s) = fet.charge(vgs1, vgd);
    let (q_d, cs_d, _) = fet.charge(vgs, vgd1);
    let (q1, _, _) = fet.charge(vgs1, vgd1);
    [
        (
            hist[Q_GATE].y + 0.5 * (q - q_s + q_d - q1),
            [0.5 * (cs + cs_d), 0.5 * (cd - cd_s)],
        ),
        (
            hist[Q_GATE + 1].y + 0.5 * (q - q_d + q_s - q1),
            [0.5 * (cs - cs_d), 0.5 * (cd + cd_s)],
        ),
    ]
}

/// The states are the gate-source and gate-drain charges, or at level 2 those
/// from [`V_GATE`] to [`Q_DS`].
impl Reactive for JfetDevice {
    fn states(&self) -> &'static [Quantity] {
        use Quantity::{Charge, Untracked, Voltage};
        match &self.fet {
            Fet::One { .. } => &[Charge, Charge],
            Fet::Two(_) => &[Voltage, Voltage, Untracked, Untracked, Charge],
        }
    }

    fn state(&self, j: usize, x: &[f64]) -> f64 {
        let (vgs, vgd) = self.vgs_vgd(x);
        self.states_at(vgs, vgd, &[])[j]
    }

    /// From the voltages of [`Nonlinear::uic_start`], so that the charges
    /// start from `ic=`.
    fn uic_init(&self, x: &[f64], hist: &mut [History]) {
        let mut v = [0.0; 2];
        self.uic_start(x, &[], &mut v);
        for (y, h) in self.states_at(v[0], v[1], &[]).into_iter().zip(hist) {
            *h = History {
                y,
                ..History::default()
            };
        }
    }

    fn tran_accept(&self, x: &[f64], step: &Step, hist: &mut [History]) {
        let (vgs, vgd) = self.vgs_vgd(x);
        for (y, h) in self.states_at(vgs, vgd, hist).into_iter().zip(hist) {
            *h = step.advance(h, y);
        }
    }
}

impl Nonlinear for JfetDevice {
    /// `vgs` and `vgd`, in the `NJF` frame.
    fn eval_points(&self) -> usize {
        2
    }

    fn dc_start(&self, eval: &mut [f64]) {
        // ngspice's MODEINITJCT.
        eval.fill(if self.off { 0.0 } else { -1.0 });
    }

    fn eval_from(&self, x: &[f64], _hist: &[History], eval: &mut [f64]) {
        (eval[0], eval[1]) = self.vgs_vgd(x);
    }

    fn uic_start(&self, x: &[f64], hist: &[History], eval: &mut [f64]) {
        self.eval_from(x, hist, eval);
        // ic= gives vds and vgs as they are in the circuit; what it leaves
        // out comes from the initial solution.
        let mut vds = eval[0] - eval[1];
        if let Some(v) = self.ic.first() {
            vds = self.p * v;
        }
        if let Some(vgs) = self.ic.get(1) {
            eval[0] = self.p * vgs;
        }
        eval[1] = eval[0] - vds;
    }

    fn limit(&self, x: &[f64], eval: &mut [f64]) -> bool {
        let (vgs, vgd) = self.vgs_vgd(x);
        let (vgs, gs_limited) = self.fet.limit(vgs, eval[0]);
        let (vgd, gd_limited) = self.fet.limit(vgd, eval[1]);
        eval[0] = vgs;
        eval[1] = vgd;
        gs_limited || gd_limited
    }

    fn load(&self, sys: &mut System, eval: &[f64]) {
        let (vgs, vgd) = (eval[0], eval[1]);
        let vds = vgs - vgd;
        let op = self.fet.eval(vgs, vgd);
        self.stamp_matrix(sys, &op, |k| k);
        // The linearization's constant part: each terminal current at the
        // evaluation point less its tangent terms, back in the circuit's
        // frame, moved to the right-hand side.
        for (node, (i, [cgs_, cds])) in self.terminal_nodes().into_iter().zip(op.terminals()) {
            sys.add_rhs(node, -self.p * (i - cgs_ * vgs - cds * vds));
        }
    }

    fn currents(&self, x: &[f64], add: &mut dyn FnMut(Node, f64, f64)) {
        let v = |n: Node| n.map_or(0.0, |i| x[i]);
        let (vgs, vgd) = self.vgs_vgd(x);
        let op = self.fet.eval(vgs, vgd);
        let [g, d, s] = self.terminal_nodes();
        let (vg, vd, vs) = (v(g).abs(), v(d).abs(), v(s).abs());
        for (node, (i, [cgs_, cds])) in self.terminal_nodes().into_iter().zip(op.terminals()) {
            let rounding = cgs_.abs() * (vg + vs) + cds.abs() * (vd + vs);
            add(node, self.p * i, rounding);
        }
    }

    fn load_charges(&self, sys: &mut System, eval: &[f64], step: &Step, hist: &[History]) {
        self.charge_branches(eval[0], eval[1], step, hist, |b| b.stamp(sys));
    }

    fn charge_currents(
        &self,
        x: &[f64],
        step: &Step,
        hist: &[History],
        add: &mut dyn FnMut(Node, f64, f64),
    ) {
        let (vgs, vgd) = self.vgs_vgd(x);
        self.charge_branches(vgs, vgd, step, hist, |b| b.report(x, add));
        if let Fet::Two(fet) = &self.fet {
            // The gate's charge is the difference of terms that don't fall
            // with the capacitances below the threshold. Over a short step,
            // their rounding is more current than the voltages' accounts for.
            let (a, _) = step.derivative(&hist[Q_GATE]);
            let terms = (fet.cgs + fet.cgd) * (vgs.abs() + vgd.abs() + 2.0);
            for node in [self.gate, self.sp, self.dp] {
                add(node, 0.0, a.abs() * terms);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::bench;

    fn parse(body: &str) -> spice_netlist::Netlist {
        spice_netlist::parse(&format!("t\n{body}\n.end\n")).unwrap()
    }

    fn model(params: &str) -> JfetModel {
        JfetModel::from_model(&parse(&format!(".model jm NJF{params}")).models["jm"]).unwrap()
    }

    /// A device with a doping tail and channel-length modulation, so every
    /// term of the channel equations is exercised.
    fn fet() -> Jfet {
        Jfet::new(
            &model("(VTO=-2 BETA=1.3m LAMBDA=0.04 B=0.6 PB=0.8 IS=1e-13)"),
            1.5,
        )
    }

    /// Relative closeness, with an absolute floor for values near zero.
    fn close(a: f64, b: f64, rel: f64, abs: f64) -> bool {
        (a - b).abs() <= rel * a.abs().max(b.abs()) + abs
    }

    #[test]
    fn channel_derivatives_match_finite_differences_in_every_region() {
        let f = fet();
        let h = 1e-6;
        // (vgs, vds): normal linear, normal saturation, inverse linear,
        // inverse saturation, cutoff both ways, and points on each side of
        // the linear/saturation boundary.
        for (vgs, vds) in [
            (-1.0, 0.3),
            (-0.5, 5.0),
            (0.2, 1.0),
            (-1.0, -0.3),
            (-0.5, -4.0),
            (0.2, -1.5),
            (-3.0, 2.0),
            (-3.0, -2.0),
            (-1.0, 0.99),
            (-1.0, 1.01),
        ] {
            let vgd = vgs - vds;
            let (i, gm, gds) = f.channel(vgs, vgd);
            let fd_gm = (f.channel(vgs + h, vgd + h).0 - f.channel(vgs - h, vgd - h).0) / (2.0 * h);
            let fd_gds = (f.channel(vgs, vgd - h).0 - f.channel(vgs, vgd + h).0) / (2.0 * h);
            assert!(
                close(gm, fd_gm, 1e-6, 1e-12),
                "gm at ({vgs}, {vds}): {gm} vs {fd_gm}"
            );
            assert!(
                close(gds, fd_gds, 1e-6, 1e-12),
                "gds at ({vgs}, {vds}): {gds} vs {fd_gds}"
            );
            if vgs - f.vto <= 0.0 && vgd - f.vto <= 0.0 {
                assert_eq!((i, gm, gds), (0.0, 0.0, 0.0));
            }
        }
    }

    #[test]
    fn channel_is_continuous_and_antisymmetric() {
        let f = fet();
        // Across the linear/saturation boundary vds = vgst.
        let (a, b) = (
            f.channel(-1.0, -1.0 - 0.999_999),
            f.channel(-1.0, -2.000_001),
        );
        assert!(close(a.0, b.0, 1e-5, 0.0), "{a:?} {b:?}");
        // Swapping drain and source negates the current (with LAMBDA, the
        // inverse mode uses |vds| too).
        for (vgs, vgd) in [(-1.0, -1.4), (0.1, -3.0), (-0.5, -0.5)] {
            let fwd = f.channel(vgs, vgd).0;
            let rev = f.channel(vgd, vgs).0;
            assert!(close(fwd, -rev, 1e-14, 0.0), "{fwd} vs {rev}");
        }
        // Square law with B = 1 in saturation: BETA vgst² (1 + LAMBDA vds).
        let sq = Jfet::new(&model("(VTO=-2 BETA=1m LAMBDA=0.02)"), 1.0);
        let (i, ..) = sq.channel(-1.0, -6.0);
        assert!(close(i, 1e-3 * 1.0 * (1.0 + 0.02 * 5.0), 1e-15, 0.0), "{i}");
    }

    #[test]
    fn junction_matches_ngspice_and_its_derivative() {
        let f = fet();
        let vt = thermal_voltage();
        let h = 1e-7;
        for v in [
            -10.0,
            -1.0,
            -3.0 * vt - 1e-4,
            -3.0 * vt + 1e-4,
            -0.01,
            0.0,
            0.4,
            0.7,
        ] {
            let (_, g) = f.junction(v);
            let fd = (f.junction(v + h).0 - f.junction(v - h).0) / (2.0 * h);
            assert!(close(g, fd, 1e-6, 1e-20), "v={v}: {g} vs {fd}");
        }
        // Continuous at -3 vt, where the cubic takes over (ngspice's value
        // and slope match there: (3 vt / (e v))³ = -1/e³ at v = -3 vt).
        let v = -3.0 * vt;
        let (below, above) = (f.junction(v - 1e-12).0, f.junction(v + 1e-12).0);
        assert!(close(below, above, 1e-9, 0.0), "{below} vs {above}");
        // Deep reverse bias: -IS (times area) plus GMIN v.
        let (i, _) = f.junction(-10.0);
        assert!(close(i, -1.5e-13 - 10.0 * GMIN, 1e-4, 0.0), "{i}");
    }

    #[test]
    fn junction_limiting() {
        let vt = thermal_voltage();
        let vcrit = 0.6;
        // Small steps, and steps that stay below vcrit and above the floor.
        assert_eq!(pnjlim(0.5, 0.0, vt, vcrit), (0.5, false));
        assert_eq!(pnjlim(-0.5, -1.0, vt, vcrit), (-0.5, false));
        // A big forward step from forward bias: vold + vt ln(1 + dv / vt).
        let (v, l) = pnjlim(5.0, 0.7, vt, vcrit);
        assert!(l && (v - (0.7 + vt * (1.0 + 4.3 / vt).ln())).abs() < 1e-15);
        // A big forward step from reverse bias: vt ln(vnew / vt).
        let (v, l) = pnjlim(5.0, -1.0, vt, vcrit);
        assert!(l && (v - vt * (5.0 / vt).ln()).abs() < 1e-15);
        // Downward above vcrit by more than vt: to vcrit.
        assert_eq!(pnjlim(0.65, 2.0, vt, vcrit), (vcrit, true));
        // Reverse floors (ngspice-42's): -vold - 1 from forward bias,
        // 2 vold - 1 from reverse bias.
        assert_eq!(pnjlim(-10.0, 0.5, vt, vcrit), (-1.5, true));
        assert_eq!(pnjlim(-10.0, -1.0, vt, vcrit), (-3.0, true));
        // Monotonic: a step just over 2 vt from forward bias moves forward
        // (ngspice-42's form would send 0.70 + 2.01 vt to about 0.633).
        let (v, l) = pnjlim(0.70 + 2.01 * vt, 0.70, vt, 0.67);
        assert!(l && (v - (0.70 + vt * 3.01f64.ln())).abs() < 1e-12);
        assert!(v > 0.70 && v < 0.70 + 2.01 * vt, "{v}");
        for dv in [2.001, 2.5, 5.0, 50.0, 500.0] {
            let (v, _) = pnjlim(0.7 + dv * vt, 0.7, vt, 0.67);
            assert!(v > 0.7, "{dv}: {v}");
        }
        // vcrit below zero (IS = 0.1 gives about -0.044): a step from reverse
        // bias that ends in (vcrit, 0] is a reverse-bias step, not the log of
        // a non-positive voltage (NaN in ngspice and Xyce).
        let big = Jfet::new(&model("(IS=0.1)"), 1.0);
        assert!(big.vcrit < 0.0, "{}", big.vcrit);
        for vnew in [-0.01, 0.0] {
            assert_eq!(pnjlim(vnew, -1.0, vt, big.vcrit), (vnew, false));
            let (v, _) = big.limit(vnew, -1.0);
            assert!(v.is_finite(), "{vnew}: {v}");
        }
        // From forward bias it is still a downward step above vcrit, and
        // below vcrit the floor still applies.
        assert_eq!(pnjlim(-0.01, 0.5, vt, -0.044), (-0.044, true));
        assert_eq!(pnjlim(-5.0, -1.0, vt, -0.044), (-3.0, true));
    }

    #[test]
    fn gate_limiting_follows_ngspice() {
        let vto = -2.0;
        // Off and turning on past vto + 0.5: stops there.
        assert_eq!(fetlim(3.0, -4.0, vto), -1.5);
        // Off, a rise that stays below vto + 0.5: unchanged (it can't be
        // more than |vold - vto| + 1).
        assert_eq!(fetlim(-3.0, -4.0, vto), -3.0);
        assert_eq!(fetlim(-1.6, -6.0, vto), -1.6);
        // Off, falling by more than 2 |vold - vto| + 2.
        assert_eq!(fetlim(-20.0, -3.0, vto), -3.0 - 4.0);
        // Middle region: no lower than vto - 0.5, no higher than vto + 4.
        assert_eq!(fetlim(-10.0, -1.0, vto), -2.5);
        assert_eq!(fetlim(10.0, -1.0, vto), 2.0);
        // Fully on: falling below vto + 3.5 stops at vto + 2; a big rise is
        // cut to 2 |vold - vto| + 2.
        assert_eq!(fetlim(-5.0, 2.0, vto), 0.0);
        assert_eq!(fetlim(30.0, 2.0, vto), 2.0 + 10.0);
        assert_eq!(fetlim(2.5, 2.0, vto), 2.5);
    }

    #[test]
    fn model_parameters_are_checked() {
        let m = model(
            "(VT0=-1.5 BETA=2m LAMBDA=0.01 B=0.8 PB=0.9 IS=1f RD=10 RS=20 CGS=2p CGD=1p FC=0.6)",
        );
        assert_eq!(
            m,
            JfetModel {
                polarity: 1.0,
                vto: -1.5,
                beta: 2e-3,
                lambda: 0.01,
                b: 0.8,
                pb: 0.9,
                is: 1e-15,
                rd: 10.0,
                rs: 20.0,
                cgs: 2e-12,
                cgd: 1e-12,
                fc: 0.6,
                tail: 2.4,
                tnom: None,
                eg: 1.11,
                xti: 0.0,
                vtotc: 0.0,
                bex: 0.0,
                betatce: None,
                vt: thermal_voltage(),
            }
        );
        let p = JfetModel::from_model(&parse(".model pm PJF").models["pm"]).unwrap();
        assert_eq!((p.polarity, p.vto, p.beta, p.is), (-1.0, -2.0, 1e-4, 1e-14));
        for params in [
            "(CGS=-1p)",
            "(FC=0.96)",
            "(PB=-1 CGD=1p)",
            "(N=1.5)",
            "(IS=0)",
            "(BETA=-1m)",
            "(RD=-1)",
            "(RS=-1)",
            "(VTO=1 PB=1)",
        ] {
            let n = parse(&format!(".model jm NJF{params}"));
            let e = JfetModel::from_model(&n.models["jm"]).unwrap_err();
            assert!(
                matches!(e, DeviceError::Netlist { line: 2, .. }),
                "{params}: {e}"
            );
        }
    }

    #[test]
    fn extras_and_a_wrong_model_type_are_refused() {
        for body in [
            "J1 d g s dm\n.model dm D",
            "J1 d g s jm 0\n.model jm NJF",
            "J1 d g s jm 1 2\n.model jm NJF",
            "J1 d g s jm on\n.model jm NJF",
            "J1 d g s jm m=0\n.model jm NJF",
            "J1 d g s jm w=2\n.model jm NJF",
        ] {
            let n = spice_netlist::parse(&format!("t\n{body}\n.end\n"));
            let Ok(n) = n else { continue }; // the parser refused it itself
            let node = |_: &str| Some(0);
            let b = Build::new(&n, &node);
            let e = build(&n.elements[0], &b).err().expect(body);
            assert!(
                matches!(e, DeviceError::Netlist { line: 2, .. }),
                "{body}: {e}"
            );
        }
    }

    /// The stamped linearization's current at `x` leaving each node, from
    /// the system's matrix and right-hand side, against the exact currents,
    /// for both polarities and with and without RD and RS.
    #[test]
    fn stamp_is_tangent_to_the_exact_currents_for_both_polarities() {
        for kind in ["NJF", "PJF"] {
            for res in ["", " RD=15 RS=25"] {
                let b = bench(&format!(
                    "J1 d g s jm 2\n.model jm {kind}(VTO=-1.8 BETA=1m LAMBDA=0.03 B=0.7{res})"
                ));
                let d = &b.devices[0];
                let nl = d.nonlinear().unwrap();
                let p = if kind == "NJF" { 1.0 } else { -1.0 };
                // Node order: d, g, s, then internal nodes; every region.
                for (vd, vg, vs) in [
                    (5.0, -0.5, 0.0),
                    (0.3, 0.0, 0.0),
                    (-0.4, -0.2, 0.0),
                    (-5.0, -1.0, 0.0),
                    (3.0, -4.0, 0.0),
                    (0.1, 0.65, 0.0),
                ] {
                    let mut x = vec![0.0; b.n];
                    x[0] = p * vd;
                    x[1] = p * vg;
                    x[2] = p * vs;
                    // Put the internal nodes a little off their terminals.
                    for (k, xi) in x.iter_mut().enumerate().skip(3) {
                        *xi = p
                            * (if k == 3 && !res.is_empty() {
                                vd - 0.01
                            } else {
                                0.02
                            });
                    }
                    let mut eval = vec![0.0; 2];
                    nl.eval_from(&x, &[], &mut eval);
                    let mut sys = System::new(b.n);
                    nl.load(&mut sys, &eval);
                    let ax = sys.matrix().mul(&x);
                    let mut exact = vec![0.0; b.n];
                    nl.currents(&x, &mut |k, i, _| {
                        if let Some(k) = k {
                            exact[k] += i;
                        }
                    });
                    for k in 0..b.n {
                        let stamped = ax[k] - sys.rhs()[k];
                        assert!(
                            close(stamped, exact[k], 1e-9, 1e-18),
                            "{kind}{res} at {:?}, row {k}: {stamped} vs {}",
                            (vd, vg, vs),
                            exact[k]
                        );
                    }
                    // And the matrix is the Jacobian of the exact currents.
                    for col in 0..b.n {
                        let h = 1e-6;
                        let mut xp = x.clone();
                        let mut xm = x.clone();
                        xp[col] += h;
                        xm[col] -= h;
                        let cur = |x: &[f64]| {
                            let mut c = vec![0.0; b.n];
                            nl.currents(x, &mut |k, i, _| {
                                if let Some(k) = k {
                                    c[k] += i;
                                }
                            });
                            c
                        };
                        let (cp, cm) = (cur(&xp), cur(&xm));
                        let jac = sys.matrix();
                        for row in 0..b.n {
                            let fd = (cp[row] - cm[row]) / (2.0 * h);
                            let a = jac.get(row, col);
                            assert!(
                                close(a, fd, 1e-5, 1e-12),
                                "{kind}{res} at {:?}: d row {row} / d col {col}: {a} vs {fd}",
                                (vd, vg, vs)
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_pjf_mirrors_an_njf() {
        let n = bench("J1 d g s jm\n.model jm NJF(VTO=-2 BETA=1m)");
        let p = bench("J1 d g s jm\n.model jm PJF(VTO=-2 BETA=1m)");
        let x = [4.0, -1.0, 0.0];
        let xm = x.map(|v| -v);
        let cur = |b: &crate::testing::Bench, x: &[f64]| {
            let mut c = vec![0.0; 3];
            b.devices[0]
                .nonlinear()
                .unwrap()
                .currents(x, &mut |k, i, _| {
                    if let Some(k) = k {
                        c[k] += i;
                    }
                });
            c
        };
        let (cn, cp) = (cur(&n, &x), cur(&p, &xm));
        // Saturation: BETA vgst² = 1 mA into the drain, out of the source.
        assert!(close(cn[0], 1e-3, 1e-6, 0.0), "{cn:?}");
        for k in 0..3 {
            assert!(close(cn[k], -cp[k], 1e-15, 0.0), "{cn:?} vs {cp:?}");
        }
    }

    #[test]
    fn limiting_starts_at_minus_one_and_reports_changes() {
        let b = bench("J1 d g 0 jm\n.model jm NJF(VTO=-2 BETA=1m)");
        let nl = b.devices[0].nonlinear().unwrap();
        let mut eval = [0.0; 2];
        nl.dc_start(&mut eval);
        assert_eq!(eval, [-1.0, -1.0]);
        // A gate driven to 5 V forward from -1 V: limited.
        let x = [10.0, 5.0];
        assert!(nl.limit(&x, &mut eval));
        assert!(eval[0] < 1.0, "{eval:?}");
        // Once at the iterate, a small step is not limited.
        let mut eval = [-1.0, -11.0];
        assert!(!nl.limit(&[10.0, -1.0 + 1e-3], &mut eval));
        assert_eq!(eval, [-1.0 + 1e-3, -11.0 + 1e-3]);
    }

    #[test]
    fn uic_starts_from_ic_then_from_the_initial_solution() {
        // Terminals at vd = 3, vg = -1, vs = 0.5, internal nodes at their terminals.
        let start = |line: &str| {
            let b = crate::testing::bench(line);
            let mut x = vec![0.0; b.n];
            x[..3].copy_from_slice(&[3.0, -1.0, 0.5]);
            b.devices[0].uic_unknowns(&mut x);
            let nl = b.devices[0].nonlinear().unwrap();
            let mut eval = vec![0.0; nl.eval_points()];
            nl.uic_start(&x, &[], &mut eval);
            eval
        };
        let close = |a: Vec<f64>, b: &[f64]| {
            assert_eq!(a.len(), b.len());
            assert!(
                a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-12),
                "{a:?} {b:?}"
            );
        };
        close(
            start("J1 d g s jm\n.model jm NJF(RD=1 RS=1)"),
            &[-1.5, -4.0],
        );
        close(start("J1 d g s jm ic=5\n.model jm NJF"), &[-1.5, -6.5]);
        close(start("J1 d g s jm ic=5,-1\n.model jm NJF"), &[-1.0, -6.0]);
        close(start("J1 d g s jm ic=-5,1\n.model jm PJF"), &[-1.0, -6.0]);
    }

    #[test]
    fn temperature_scales_the_parameters() {
        let tnom = 323.15;
        let temps = Temps { t: 373.15, tnom };
        let ratio: f64 = 373.15 / 323.15;
        let m =
            model("(VTO=-2 BETA=1m IS=1e-14 B=0.7 TNOM=50 TCV=2m BEX=-1.5 EG=1.2 XTI=2 CGS=2p)");
        assert_eq!(m.tnom, Some(tnom));
        assert_eq!(m.at_temperature(&Temps { t: tnom, tnom }).unwrap().is, m.is);
        let p = m.at_temperature(&temps).unwrap();
        assert!((p.vto + 2.1).abs() < 1e-14, "{}", p.vto);
        let beta = 1e-3 * ratio.powf(-1.5);
        assert!((p.beta - beta).abs() < 1e-15, "{} {beta}", p.beta);
        let is = 1e-14 * temps.ln_saturation(1.2, 2.0).exp();
        assert!((p.is - is).abs() < 1e-12 * is);
        let gate = temps.depletion("", m.depletion(2e-12)).unwrap();
        assert_eq!((p.cgs, p.cgd, p.pb), (gate.cj, 0.0, gate.vj));
        // The doping tail keeps its nominal potentials.
        assert_eq!(Jfet::new(&p, 1.0).bfac, (1.0 - 0.7) / 3.0);
        // VTOTC and BETATCE replace TCV and BEX.
        let m = model("(VTO=-2 BETA=1m TCV=2m VTOTC=1m BEX=-1.5 BETATCE=-0.5)");
        let p = m.at_temperature(&temps).unwrap();
        assert!((p.vto + 1.95).abs() < 1e-14, "{}", p.vto);
        assert!((p.beta - 1e-3 * 1.01f64.powf(-25.0)).abs() < 1e-15);
    }

    #[test]
    fn gate_charges_stamp_their_derivatives_for_both_polarities() {
        for (kind, p) in [("NJF", 1.0), ("PJF", -1.0)] {
            let b = bench(&format!(
                "J1 d g s jm 2 m=3\n.model jm {kind}(CGS=4p CGD=1.5p PB=0.8 FC=0.4)"
            ));
            for x in [[5.0, -0.5, 0.0], [0.1, 0.6, 0.0], [-3.0, -1.0, 0.2]] {
                let x = x.map(|v| p * v);
                crate::testing::assert_charges_consistent(&*b.devices[0], &x);
            }
        }
    }

    #[test]
    fn level_2_stamps_its_derivatives_for_both_polarities() {
        for (kind, p) in [("NJF", 1.0), ("PJF", -1.0)] {
            let b = bench(&format!(
                "J1 d g s jm 2 m=3\n.model jm {kind}(LEVEL=2 VST=0.1 CGS=4p CGD=1.5p CDS=1p \
                 XC=0.1 ACGAM=0.05)"
            ));
            for x in [[5.0, -0.5, 0.0], [0.1, 0.6, 0.0], [-3.0, -1.0, 0.2]] {
                let x = x.map(|v| p * v);
                crate::testing::assert_charges_consistent(&*b.devices[0], &x);
            }
        }
    }

    #[test]
    fn a_level_without_a_model_is_refused() {
        let n = parse("J1 d g s jm\n.model jm NJF(LEVEL=3)");
        let e = check_model("jm", &n.models["jm"]).unwrap_err().to_string();
        assert!(e.contains("line 3: JFET level 3 is not supported"), "{e}");
    }

    #[test]
    fn off_starts_at_zero_bias() {
        let b = bench("J1 d g s jm off\n.model jm NJF");
        let mut eval = [1.0; 2];
        b.devices[0].nonlinear().unwrap().dc_start(&mut eval);
        assert_eq!(eval, [0.0; 2]);
    }

    #[test]
    fn uic_charges_start_from_ic() {
        let b = bench("J1 d g s jm ic=5,-1\n.model jm NJF(CGS=4p CGD=1.5p)");
        let mut hist = [History::default(); 2];
        let r = b.devices[0].reactive().unwrap();
        r.uic_init(&[0.0; 3], &mut hist);
        for (j, h) in hist.iter().enumerate() {
            assert_eq!(h.y, r.state(j, &[5.0, -1.0, 0.0]));
            assert!(h.y < -1e-12, "{:e}", h.y);
        }
    }
}
