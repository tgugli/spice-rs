//! `Mxxx d g s b model [L=..] [W=..] [ic=vds[,vgs[,vbs]]]` with `.model name
//! NMOS(...)` or `PMOS(...)`: a MOSFET, with ngspice's level 1
//! (Shichman-Hodges), 2 (Grove-Frohman) or 3 (semi-empirical) model.
//!
//! What follows is about level 1, and what the other levels share with it.
//! Their own parameters and equations are described in `mos23.rs`,
//! `mos2.rs` and `mos3.rs`; they also take the instance parameters `NRD` and
//! `NRS`. Level 8 or 49 is BSIM3v3.3, in a crate of its own (`spice-bsim3`)
//! that only a build with the feature `bsim3` has. Level 14 or 54 is BSIM4
//! 4.8.3, also in its own crate (`spice-bsim4`), which every build has.
//! `compact.rs` places both in the circuit.
//!
//! Supported input: four nodes (drain, gate, source, bulk), a model name,
//! the instance parameters `L` and `W` (channel length and width, m,
//! positive, each 100 µm by default as in ngspice), `AD`, `AS`, `PD` and `PS`
//! (drain and source junction areas, m², and perimeters, m, not negative,
//! default 0), `m=` (the number of copies in parallel), `off` (see DC),
//! `ic=`, the voltages a transient run with `uic` starts from (unused
//! otherwise, as in SPICE), and `temp` or `dtemp` (the transistor's
//! temperature, °C, or its difference from the circuit's). Any other instance parameter, value or flag is
//! refused.
//!
//! The model takes `LEVEL` (1 by default), `VTO` (zero-bias threshold voltage, V,
//! default 0; negative for an enhancement PMOS), `KP` (transconductance,
//! A/V², default 2e-5, positive), `GAMMA` (body effect, √V, default 0, not
//! negative), `PHI` (surface potential, V, default 0.6, positive), `LAMBDA`
//! (channel-length modulation, 1/V, default 0, not negative), `RD` and `RS`
//! (drain and source resistance, ohms, default 0, not negative), `IS`
//! (bulk junction saturation current, A, default 1e-14, positive), `TNOM` (the
//! parameters' temperature, °C, default `.options tnom`), and for
//! the capacitances, none of them negative:
//!
//! | parameter | meaning | default |
//! |---|---|---|
//! | `TOX` | gate oxide thickness, m; 0 for no gate oxide capacitance | 0 |
//! | `UO` (`U0`) | surface mobility, cm²/(V s) | 600 |
//! | `CGSO`, `CGDO` | gate-source and gate-drain overlap capacitance, F per m of width | 0 |
//! | `CGBO` | gate-bulk overlap capacitance, F per m of length | 0 |
//! | `CBD`, `CBS` | zero-bias bulk junction capacitances, F | from `CJ` |
//! | `CJ` | the same, F/m² of junction area | 0 |
//! | `CJSW` | zero-bias junction sidewall capacitance, F per m of perimeter | 0 |
//! | `MJ`, `MJSW` | their grading coefficients, below 1 | 0.5 |
//! | `PB` | bulk junction potential, V, positive | 0.8 |
//! | `FC` | where the junction capacitances turn linear, relative to `PB`, below 1 | 0.5 |
//!
//! With `TOX` but no `KP`, `KP` is `UO` times the oxide capacitance, as in
//! ngspice. Any other model parameter is refused.
//!
//! At temperature `T`, as ngspice's `mos1temp.c` has it: `KP` is divided by
//! `(T / TNOM)^1.5`, `PHI` falls as the intrinsic carrier density rises
//! ([`Temps::potential`]), `IS` follows silicon's band gap
//! ([`Temps::band_gap_saturation`]), and `VTO` moves with `PHI` and the band
//! gap `Eg`: with `s` 1 for an NMOS and -1 for a PMOS, `VTO(T) = VTO + s
//! GAMMA (sqrt(PHI(T)) - sqrt(PHI)) + s (PHI(T) - PHI) / 2 + (Eg(TNOM) -
//! Eg(T)) / 2`. (ngspice doesn't give the last term the sign `s`; this
//! follows it.) `PB` follows the same law as `PHI`, and the
//! junction capacitances [`Temps::depletion`]. `RD` and `RS` don't change.
//!
//! The equations are ngspice-42's `mos1load.c`, in a frame where a PMOS's
//! voltages and currents are negated so that it behaves as an NMOS:
//!
//! - The drain and source swap roles when `vds < 0` ("inverse mode"); the
//!   channel current is then computed from `vgd`, `vbd` and `-vds`.
//! - Threshold: `von = VTO - GAMMA sqrt(PHI) + GAMMA sarg`, with `sarg =
//!   sqrt(PHI - vbs)` for `vbs <= 0` and, as ngspice does, its tangent
//!   `sqrt(PHI) - vbs / (2 sqrt(PHI))` (not below 0) for forward body bias.
//! - Cutoff (`vgs <= von`): no current. Saturation (`vgs - von <= vds`):
//!   `id = beta/2 (vgs - von)² (1 + LAMBDA vds)`. Linear: `id = beta vds
//!   (vgs - von - vds/2) (1 + LAMBDA vds)`. `beta = KP W / L`.
//! - Bulk-drain and bulk-source junctions: `IS (exp(v / vt) - 1) + GMIN v`,
//!   and, below `-3 vt`, `GMIN v - IS` as ngspice has it. They carry
//!   current into the reported terminal currents, as in ngspice.
//! - `RD` and `RS` each add an internal node, not reported, between the
//!   terminal and the channel.
//! - Bulk junction charges: the depletion charge
//!   ([`Depletion`]) of the bottom (`CBD`, or `CJ AD`) and of the
//!   sidewall (`CJSW PD`), and the same at the source.
//! - Gate capacitances: Meyer's, which split the oxide capacitance `COX W L`
//!   between source, drain and bulk by the bias ([`Mos1::meyer`]), plus the
//!   overlaps. They don't derive from a charge: each one's charge moves over
//!   a time step by the voltage's change times the average of the
//!   capacitance at the step's two ends, as in ngspice.
//!
//! Small-signal parameters are ngspice's, including its approximation for
//! the body transconductance under forward body bias (`GAMMA / (2 sarg)`
//! times `gm`, which is not the derivative of the tangent `sarg`).
//!
//! - DC: Newton-Raphson on `vgs`, `vds` and `vbs`, starting where ngspice
//!   does (`vgs = VTO`, `vds = 0`, `vbs = -1`; all 0 with `off`, which only
//!   chooses where the iteration starts) and limited as ngspice does:
//!   `fetlim` on `vgs` (or `vgd` in inverse mode), `limvds` on `vds`, and
//!   and the crate's shared `pnjlim` (see [`crate::device::pnjlim`]) on
//!   the forward bulk junction.
//! - AC: the conductances, transconductances and capacitances at the
//!   operating point, and `RD`, `RS`.
//! - Noise: channel thermal noise, `4 k T (2/3) |gm|`, and thermal noise
//!   of `RD` and `RS`. No flicker noise (`KF`, `AF`).
//! - Transient: as at DC, at each time point. The bulk junction charges and
//!   the gate's three voltages are state variables.

use crate::compact::{CompactDevice, Instance};
use crate::device::{at_terminal, pnjlim, voltage, Branch, Depletion, Extras};
use crate::temperature::{kelvin, Temps};
use crate::{
    ac, mos23, noise, Ac, Bind, Build, Dc, Device, DeviceError, History, Lin, Node, NoiseSource,
    Nonlinear, Quantity, Reactive, Step, Tran, Unknowns, GMIN, T_NOMINAL,
};
pub use spice_compact::Polarity;
use spice_compact::{Card, Fingers, Geometry};
use spice_mna::System;
use spice_netlist::{Element, Model};

/// ngspice's default channel length and width, m (`CKTdefaultMosL` and
/// `CKTdefaultMosW`).
pub const DEFAULT_L: f64 = 100e-6;
pub const DEFAULT_W: f64 = 100e-6;
/// ngspice's cap on the argument of the junctions' `exp` (`MAX_EXP_ARG`).
pub(crate) const MAX_EXP_ARG: f64 = 709.0;
/// The permittivity of silicon dioxide, F/m, with ngspice's constants.
const EPS_OX: f64 = 3.9 * 8.854214871e-12;
/// The smallest saturation voltage Meyer's capacitances are split with, V
/// (ngspice's `MAGIC_VDS`).
const MEYER_VDSAT_MIN: f64 = 0.025;

/// `.model <name> NMOS(...)` or `PMOS(...)`, with ngspice's level 1
/// defaults for omitted values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MosModel {
    pub polarity: Polarity,
    /// Zero-bias threshold voltage, V. Default 0.
    pub vto: f64,
    /// Transconductance parameter, A/V². Default 2e-5. Positive.
    pub kp: f64,
    /// Body-effect coefficient, √V. Default 0. Not negative.
    pub gamma: f64,
    /// Surface potential, V. Default 0.6. Positive.
    pub phi: f64,
    /// Channel-length modulation, 1/V. Default 0. Not negative.
    pub lambda: f64,
    /// Drain resistance, ohms. Default 0. Not negative.
    pub rd: f64,
    /// Source resistance, ohms. Default 0. Not negative.
    pub rs: f64,
    /// Bulk junction saturation current, A. Default 1e-14. Positive.
    pub is: f64,
    /// Gate oxide capacitance, F/m²: 0 without `TOX`.
    pub cox: f64,
    /// Gate-source and gate-drain overlap capacitances, F/m of width, and
    /// gate-bulk, F/m of length.
    pub cgso: f64,
    pub cgdo: f64,
    pub cgbo: f64,
    /// Zero-bias bulk junction capacitances, F, if given for the whole
    /// junction.
    pub cbd: Option<f64>,
    pub cbs: Option<f64>,
    /// Zero-bias bulk junction capacitance, F/m², and its sidewall's, F/m.
    pub cj: f64,
    pub cjsw: f64,
    /// Their grading coefficients.
    pub mj: f64,
    pub mjsw: f64,
    /// Bulk junction potential, V.
    pub pb: f64,
    /// Forward-bias depletion capacitance coefficient.
    pub fc: f64,
    /// The temperature the parameters were given at, K; `None` for
    /// `.options tnom`.
    pub tnom: Option<f64>,
    /// Thermal voltage, V, at the temperature the parameters are for.
    pub vt: f64,
}

impl MosModel {
    /// The model's parameters, each checked, with defaults for the rest.
    pub fn from_model(m: &Model) -> Result<MosModel, DeviceError> {
        let polarity = polarity(m)?;
        let mut p = MosModel {
            polarity,
            vto: 0.0,
            kp: 2e-5,
            gamma: 0.0,
            phi: 0.6,
            lambda: 0.0,
            rd: 0.0,
            rs: 0.0,
            is: 1e-14,
            cox: 0.0,
            cgso: 0.0,
            cgdo: 0.0,
            cgbo: 0.0,
            cbd: None,
            cbs: None,
            cj: 0.0,
            cjsw: 0.0,
            mj: 0.5,
            mjsw: 0.5,
            pb: 0.8,
            fc: 0.5,
            tnom: None,
            vt: crate::thermal_voltage(),
        };
        let (mut kp, mut uo) = (None, 600.0);
        let bad = |msg: String| Err(DeviceError::at(m.line, msg));
        for (k, v) in &m.params {
            let v = *v;
            match k.as_str() {
                // `level` has chosen this one.
                "level" => {}
                "vto" if v.is_finite() => p.vto = v,
                "kp" if v > 0.0 => kp = Some(v),
                "gamma" if v >= 0.0 => p.gamma = v,
                "phi" if v > 0.0 => p.phi = v,
                "lambda" if v >= 0.0 => p.lambda = v,
                "rd" if v >= 0.0 => p.rd = v,
                "rs" if v >= 0.0 => p.rs = v,
                "is" if v > 0.0 => p.is = v,
                "tnom" if kelvin(v).is_some() => p.tnom = kelvin(v),
                "tnom" => return bad("tnom must be above absolute zero".into()),
                "pb" if v > 0.0 => p.pb = v,
                "uo" | "u0" if v > 0.0 => uo = v,
                "tox" if v > 0.0 => p.cox = EPS_OX / v,
                "tox" if v == 0.0 => p.cox = 0.0,
                "cgso" if v >= 0.0 => p.cgso = v,
                "cgdo" if v >= 0.0 => p.cgdo = v,
                "cgbo" if v >= 0.0 => p.cgbo = v,
                "cbd" if v >= 0.0 => p.cbd = Some(v),
                "cbs" if v >= 0.0 => p.cbs = Some(v),
                "cj" if v >= 0.0 => p.cj = v,
                "cjsw" if v >= 0.0 => p.cjsw = v,
                "mj" if (0.0..1.0).contains(&v) => p.mj = v,
                "mjsw" if (0.0..1.0).contains(&v) => p.mjsw = v,
                "fc" if (0.0..1.0).contains(&v) => p.fc = v,
                "vto" => return bad("vto must be finite".into()),
                "kp" | "phi" | "is" | "pb" | "uo" | "u0" => {
                    return bad(format!("{k} must be positive"))
                }
                "gamma" | "lambda" | "rd" | "rs" | "tox" | "cgso" | "cgdo" | "cgbo" | "cbd"
                | "cbs" | "cj" | "cjsw" => return bad(format!("{k} must not be negative")),
                "mj" | "mjsw" | "fc" => return bad(format!("{k} must be at least 0 and below 1")),
                _ => {
                    return bad(format!(
                        "MOSFET model parameter {k:?} is not supported \
                         (LEVEL=1, VTO, KP, GAMMA, PHI, LAMBDA, RD, RS, IS, TOX, UO, CGSO, \
                         CGDO, CGBO, CBD, CBS, CJ, CJSW, MJ, MJSW, PB, FC, \
                         TNOM)"
                    ))
                }
            }
        }
        if let Some(kp) = kp {
            p.kp = kp;
        } else if p.cox > 0.0 {
            p.kp = uo * 1e-4 * p.cox;
        }
        Ok(p)
    }

    /// The model with its parameters at the device's temperature, or why
    /// they have no valid value there.
    pub fn at_temperature(&self, temps: &Temps) -> Result<MosModel, String> {
        let phi = temps.positive("PHI", temps.potential(self.phi))?;
        let sign = self.polarity.sign();
        let mut pb = self.pb;
        let mut at_t = |cj: f64, m: f64| {
            let d = temps.depletion("the bulk junction", self.depletion(cj, m))?;
            if d.cj > 0.0 {
                pb = d.vj;
            }
            Ok::<f64, String>(d.cj)
        };
        let cbd = self.cbd.map(|c| at_t(c, self.mj)).transpose()?;
        let cbs = self.cbs.map(|c| at_t(c, self.mj)).transpose()?;
        let (cj, cjsw) = (at_t(self.cj, self.mj)?, at_t(self.cjsw, self.mjsw)?);
        Ok(MosModel {
            kp: temps.positive("KP", self.kp / temps.ratio().powf(1.5))?,
            phi,
            vto: self.vto
                + sign * self.gamma * (phi.sqrt() - self.phi.sqrt())
                + sign * 0.5 * (phi - self.phi)
                + 0.5 * temps.band_gap_narrowing(),
            is: temps.positive("IS", self.is * temps.band_gap_saturation())?,
            vt: temps.vt(),
            cbd,
            cbs,
            cj,
            cjsw,
            pb,
            ..*self
        })
    }

    /// The depletion charge of a bulk junction, or part of one, with
    /// zero-bias capacitance `cj` and grading coefficient `m`.
    fn depletion(&self, cj: f64, m: f64) -> Depletion {
        Depletion {
            cj,
            vj: self.pb,
            m,
            fc: self.fc,
        }
    }

    /// The bottom and sidewall depletion charges of a bulk junction with
    /// area `area` and perimeter `perimeter`, whose bottom capacitance
    /// `given` overrides; `m` in parallel.
    pub(crate) fn bulk_junction(
        &self,
        given: Option<f64>,
        area: f64,
        perimeter: f64,
        m: f64,
    ) -> BulkCharge {
        let part = |cj: f64, grading: f64| self.depletion(cj * m, grading);
        BulkCharge([
            part(given.unwrap_or(self.cj * area), self.mj),
            part(self.cjsw * perimeter, self.mjsw),
        ])
    }
}

/// A bulk junction's depletion charges: its bottom's and its sidewall's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct BulkCharge(pub(crate) [Depletion; 2]);

impl BulkCharge {
    pub(crate) fn is_zero(&self) -> bool {
        self.0.iter().all(|d| d.cj == 0.0)
    }

    /// The charge and capacitance at junction voltage `v`.
    pub(crate) fn eval(&self, v: f64) -> (f64, f64) {
        let [(q0, c0), (q1, c1)] = self.0.map(|d| d.eval(v));
        (q0 + q1, c0 + c1)
    }
}

/// Check a `.model ... NMOS(...)` or `PMOS(...)` card.
pub fn check_model(_name: &str, m: &Model) -> Result<(), DeviceError> {
    let polarity = polarity(m)?;
    match level(m)? {
        1 => MosModel::from_model(m).map(|_| ()),
        level @ (8 | 14) => compact_card(m, level, polarity).map(|_| ()),
        level => mos23::Card::read(m, polarity, level, T_NOMINAL).map(|_| ()),
    }
}

/// The channel type a card is for.
fn polarity(m: &Model) -> Result<Polarity, DeviceError> {
    match m.kind.as_str() {
        "nmos" => Ok(Polarity::N),
        "pmos" => Ok(Polarity::P),
        other => Err(DeviceError::at(
            m.line,
            format!(
                "{} is not a MOSFET model type (NMOS, PMOS)",
                other.to_ascii_uppercase()
            ),
        )),
    }
}

/// The card's `LEVEL`, 1 by default: which equations it is for.
fn level(m: &Model) -> Result<u8, DeviceError> {
    match m.params.iter().find(|(k, _)| k == "level") {
        None => Ok(1),
        Some((_, 1.0)) => Ok(1),
        Some((_, 2.0)) => Ok(2),
        Some((_, 3.0)) => Ok(3),
        Some((_, 8.0 | 49.0)) => Ok(8),
        Some((_, 14.0 | 54.0)) => Ok(14),
        Some((_, v)) => Err(DeviceError::at(
            m.line,
            format!(
                "MOSFET level {v} is not supported (only levels 1, 2, 3, 8 or 49, and 14 or 54)"
            ),
        )),
    }
}

/// The intrinsic device (channel and bulk junctions) of one instance,
/// evaluated in the NMOS frame: every voltage it takes and current it
/// returns is the real one times [`Polarity::sign`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mos1 {
    pub polarity: Polarity,
    /// `KP W / L`, A/V².
    pub beta: f64,
    /// `sign VTO`, V: the threshold at zero body bias, in the NMOS frame.
    pub vto: f64,
    pub gamma: f64,
    pub phi: f64,
    pub lambda: f64,
    /// Bulk junction saturation current, A.
    pub is: f64,
    /// Thermal voltage, V.
    pub vt: f64,
    /// The conductance across each bulk junction, S: [`GMIN`] unless
    /// `.options gmin` changes it.
    pub gmin: f64,
}

/// The channel and junctions evaluated at one bias point, in the NMOS frame
/// (ngspice's names).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MosEval {
    /// 1 in normal mode (`vds >= 0`), -1 in inverse mode.
    pub mode: f64,
    /// The channel current, A, in the direction of the mode: from drain to
    /// source in normal mode, from source to drain in inverse mode.
    pub cdrain: f64,
    /// Its derivatives with respect to the gate, drain and bulk voltages
    /// relative to the mode's source (`vgs`, `vds`, `vbs` in normal mode;
    /// `vgd`, `-vds`, `vbd` in inverse mode), S.
    pub gm: f64,
    pub gds: f64,
    pub gmbs: f64,
    /// Threshold voltage at this body bias, V.
    pub von: f64,
    /// Bulk-source junction current (bulk to source) and conductance.
    pub cbs: f64,
    pub gbs: f64,
    /// Bulk-drain junction current (bulk to drain) and conductance.
    pub cbd: f64,
    pub gbd: f64,
}

impl Mos1 {
    pub fn new(m: &MosModel, l: f64, w: f64) -> Mos1 {
        Mos1 {
            polarity: m.polarity,
            beta: m.kp * w / l,
            vto: m.polarity.sign() * m.vto,
            gamma: m.gamma,
            phi: m.phi,
            lambda: m.lambda,
            is: m.is,
            vt: m.vt,
            gmin: GMIN,
        }
    }

    /// `pnjlim`'s critical voltage for the bulk junctions (ngspice's
    /// `MOS1sourceVcrit` and `MOS1drainVcrit`, equal without `JS`).
    pub fn vcrit(&self) -> f64 {
        self.vt * (self.vt / (std::f64::consts::SQRT_2 * self.is)).ln()
    }

    /// A bulk junction's current and conductance at voltage `v` (bulk side
    /// positive), as ngspice evaluates them.
    pub fn junction(&self, v: f64) -> (f64, f64) {
        if v <= -3.0 * self.vt {
            (self.gmin * v - self.is, self.gmin)
        } else {
            let e = (v / self.vt).min(MAX_EXP_ARG).exp();
            (
                self.is * (e - 1.0) + self.gmin * v,
                self.is * e / self.vt + self.gmin,
            )
        }
    }

    /// The channel's `sarg` (the square root in the body effect) at bulk
    /// voltage `vbx` relative to the mode's source.
    fn sarg(&self, vbx: f64) -> f64 {
        if vbx <= 0.0 {
            (self.phi - vbx).sqrt()
        } else {
            let s = self.phi.sqrt();
            (s - vbx / (s + s)).max(0.0)
        }
    }

    /// The threshold voltage in a bias with drain-source voltage `vds`
    /// and bulk-source voltage `vbs` (it depends on the mode's own bulk
    /// voltage).
    pub fn von(&self, vds: f64, vbs: f64) -> f64 {
        let vbx = if vds >= 0.0 { vbs } else { vbs - vds };
        self.vto + self.gamma * (self.sarg(vbx) - self.phi.sqrt())
    }

    /// Half of Meyer's gate-source, gate-drain and gate-bulk capacitances at
    /// bias `[vgs, vds, vbs]`, for a total gate oxide capacitance `cox`, as
    /// ngspice's `DEVqmeyer` has them; and each one's derivatives with
    /// respect to `vgs`, `vds` and `vbs`.
    ///
    /// With `vgst` the gate voltage above threshold: below `-PHI`
    /// (accumulation) all of `cox` is to the bulk, and it falls linearly to
    /// none at threshold; from `-PHI / 2` the source's rises linearly to 2/3
    /// of `cox`. Below the saturation voltage, the drain takes a share, which
    /// makes both 1/2 at `vds = 0`.
    pub fn meyer(&self, v: [f64; 3], cox: f64) -> [(f64, [f64; 3]); 3] {
        let [vgs, vds, vbs] = v;
        let normal = vds >= 0.0;
        let (vgx, vdx, vbx) = if normal {
            (vgs, vds, vbs)
        } else {
            (vgs - vds, -vds, vbs - vds)
        };
        let vgst = vgx - self.von(vds, vbs);
        let sarg = self.sarg(vbx);
        // How much the threshold falls per volt of body bias.
        let body = if sarg <= 0.0 {
            0.0
        } else {
            self.gamma / (2.0 * if vbx <= 0.0 { sarg } else { self.phi.sqrt() })
        };
        // Level 1 saturates at vdsat = vgst. From the split's derivatives
        // with respect to vgst, vdx and vdsat to vgs, vds and vbs:
        let [at_source, at_drain, at_bulk] =
            meyer_split(vgst, vdx, vgst, self.phi, cox).map(|(c, [dg, dd, dsat])| {
                let dg = dg + dsat;
                if normal {
                    (c, [dg, dd, dg * body])
                } else {
                    (c, [dg, -dg * (1.0 + body) - dd, dg * body])
                }
            });
        if normal {
            [at_source, at_drain, at_bulk]
        } else {
            [at_drain, at_source, at_bulk]
        }
    }

    /// Everything at bias `[vgs, vds, vbs]`.
    pub fn eval(&self, v: [f64; 3]) -> MosEval {
        let [vgs, vds, vbs] = v;
        let (vbd, vgd) = (vbs - vds, vgs - vds);
        let (cbs, gbs) = self.junction(vbs);
        let (cbd, gbd) = self.junction(vbd);
        let (mode, vgx, vdx, vbx) = if vds >= 0.0 {
            (1.0, vgs, vds, vbs)
        } else {
            (-1.0, vgd, -vds, vbd)
        };
        let sarg = self.sarg(vbx);
        let von = self.vto + self.gamma * (sarg - self.phi.sqrt());
        let vgst = vgx - von;
        let arg = if sarg <= 0.0 {
            0.0
        } else {
            self.gamma / (sarg + sarg)
        };
        let (cdrain, gm, gds) = if vgst <= 0.0 {
            (0.0, 0.0, 0.0)
        } else {
            let betap = self.beta * (1.0 + self.lambda * vdx);
            if vgst <= vdx {
                (
                    betap * vgst * vgst * 0.5,
                    betap * vgst,
                    self.lambda * self.beta * vgst * vgst * 0.5,
                )
            } else {
                (
                    betap * vdx * (vgst - 0.5 * vdx),
                    betap * vdx,
                    betap * (vgst - vdx) + self.lambda * self.beta * vdx * (vgst - 0.5 * vdx),
                )
            }
        };
        MosEval {
            mode,
            cdrain,
            gm,
            gds,
            gmbs: gm * arg,
            von,
            cbs,
            gbs,
            cbd,
            gbd,
        }
    }

    /// ngspice's step limiting from the previous bias `old` to the new
    /// `new` (both `[vgs, vds, vbs]`): `fetlim` on `vgs` (`vgd` in inverse
    /// mode) against the threshold at `old`, `limvds` on `vds`, then
    /// `pnjlim` on the bulk junction at the source (drain in inverse mode).
    /// Returns the bias to evaluate at, and whether any limiting applied.
    pub fn limit(&self, new: [f64; 3], old: [f64; 3]) -> ([f64; 3], bool) {
        let von = self.von(old[1], old[2]);
        limit(new, old, von, self.vt, [self.vcrit(); 2])
    }

    /// The starting bias for a DC operating point, ngspice's MODEINITJCT
    /// guess: `vgs = VTO`, `vds = 0`, `vbs = -1`.
    pub fn dc_start(&self) -> [f64; 3] {
        [self.vto, 0.0, -1.0]
    }
}

/// ngspice's step limiting of a MOSFET's `[vgs, vds, vbs]` from `old` to
/// `new`, for the threshold `von` at `old` and the bulk junctions' critical
/// voltages `vcrit` at the source and the drain: see [`Mos1::limit`].
pub(crate) fn limit(
    new: [f64; 3],
    old: [f64; 3],
    von: f64,
    vt: f64,
    vcrit: [f64; 2],
) -> ([f64; 3], bool) {
    let [mut vgs, mut vds, mut vbs] = new;
    let [vgs0, vds0, vbs0] = old;
    let mut vgd = vgs - vds;
    let (l1, l2);
    if vds0 >= 0.0 {
        (vgs, l1) = fetlim(vgs, vgs0, von);
        (vds, l2) = limvds(vgs - vgd, vds0);
    } else {
        (vgd, l1) = fetlim(vgd, vgs0 - vds0, von);
        let (minus_vds, l) = limvds(-(vgs - vgd), -vds0);
        (vds, l2) = (-minus_vds, l);
        vgs = vgd + vds;
    }
    let l3;
    if vds >= 0.0 {
        (vbs, l3) = pnjlim(vbs, vbs0, vt, vcrit[0]);
    } else {
        let vbd;
        (vbd, l3) = pnjlim(vbs - vds, vbs0 - vds0, vt, vcrit[1]);
        vbs = vbd + vds;
    }
    ([vgs, vds, vbs], l1 || l2 || l3)
}

/// The intrinsic device (channel and bulk junctions) of one instance, for
/// any level. Every bias is `[vgs, vds, vbs]`, in the NMOS frame (see
/// [`Mos1`]).
pub(crate) trait Intrinsic {
    fn polarity(&self) -> Polarity;

    /// The channel and junctions at bias `v`.
    fn eval(&self, v: [f64; 3]) -> MosEval;

    /// See [`Mos1::limit`].
    fn limit(&self, new: [f64; 3], old: [f64; 3]) -> ([f64; 3], bool);

    /// See [`Mos1::meyer`].
    fn meyer(&self, v: [f64; 3], cox: f64) -> [(f64, [f64; 3]); 3];

    /// Where the DC iteration starts.
    fn dc_start(&self) -> [f64; 3];
}

impl Intrinsic for Mos1 {
    fn polarity(&self) -> Polarity {
        self.polarity
    }

    fn eval(&self, v: [f64; 3]) -> MosEval {
        Mos1::eval(self, v)
    }

    fn limit(&self, new: [f64; 3], old: [f64; 3]) -> ([f64; 3], bool) {
        Mos1::limit(self, new, old)
    }

    fn meyer(&self, v: [f64; 3], cox: f64) -> [(f64, [f64; 3]); 3] {
        Mos1::meyer(self, v, cox)
    }

    fn dc_start(&self) -> [f64; 3] {
        Mos1::dc_start(self)
    }
}

/// An instance's own dimensions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Layout {
    /// Channel length and width, m.
    pub l: f64,
    pub w: f64,
    /// Drain and source junction areas, m², and perimeters, m.
    pub ad: f64,
    pub as_: f64,
    pub pd: f64,
    pub ps: f64,
    /// The drain's and source's lengths in squares.
    pub nrd: f64,
    pub nrs: f64,
    /// The number of copies in parallel.
    pub m: f64,
}

/// What a level's equations and an instance's dimensions come to.
pub(crate) struct Parts {
    pub model: Box<dyn Intrinsic>,
    /// Drain and source resistance, ohms.
    pub rd: f64,
    pub rs: f64,
    /// Thermal voltage at its temperature, V.
    pub vt: f64,
    /// Gate oxide capacitance, F.
    pub cox: f64,
    /// Overlap capacitances from the gate to source, drain and bulk, F.
    pub overlap: [f64; 3],
    /// The bulk-source and bulk-drain depletion charges.
    pub qbs: BulkCharge,
    pub qbd: BulkCharge,
}

impl MosModel {
    /// The level 1 transistor with this layout, at `temps`; `Err` says why
    /// the model doesn't hold there.
    fn at(&self, x: &Layout, temps: &Temps, gmin: f64) -> Result<Parts, String> {
        let p = self.at_temperature(temps)?;
        let Layout { l, w, m, .. } = *x;
        Ok(Parts {
            // `m` in parallel are one transistor `m` times as wide, with `m`
            // times the bulk junctions.
            model: Box::new(Mos1 {
                gmin,
                is: p.is * m,
                ..Mos1::new(&p, l, w * m)
            }),
            vt: p.vt,
            rd: p.rd / m,
            rs: p.rs / m,
            cox: p.cox * w * l * m,
            overlap: [p.cgso * w * m, p.cgdo * w * m, p.cgbo * l * m],
            qbs: p.bulk_junction(p.cbs, x.as_, x.ps, m),
            qbd: p.bulk_junction(p.cbd, x.ad, x.pd, m),
        })
    }
}

/// Half of Meyer's capacitances from the gate to the source, drain and bulk
/// (ngspice's `DEVqmeyer`), in the mode's own frame (`vds >= 0`), for a gate
/// voltage `vgst` above threshold, a saturation voltage `vdsat` and a total
/// gate oxide capacitance `cox`; and each one's derivatives with respect to
/// `vgst`, `vds` and `vdsat`. It holds for any channel equations.
pub(crate) fn meyer_split(
    vgst: f64,
    vds: f64,
    vdsat: f64,
    phi: f64,
    cox: f64,
) -> [(f64, [f64; 3]); 3] {
    // The capacitance to the bulk, and to the channel at saturation, each
    // with its derivative with respect to vgst.
    let bulk = if vgst <= -phi {
        (cox / 2.0, 0.0)
    } else if vgst <= 0.0 {
        (-vgst * cox / (2.0 * phi), -cox / (2.0 * phi))
    } else {
        (0.0, 0.0)
    };
    let channel = if vgst <= -phi / 2.0 {
        (0.0, 0.0)
    } else if vgst <= 0.0 {
        (vgst * cox / (1.5 * phi) + cox / 3.0, cox / (1.5 * phi))
    } else {
        (cox / 3.0, 0.0)
    };
    // The shares of that at the source and drain, each with its derivatives
    // with respect to vds and vdsat.
    let (sat, dsat) = if vdsat > MEYER_VDSAT_MIN {
        (vdsat, 1.0)
    } else {
        (MEYER_VDSAT_MIN, 0.0)
    };
    let (source, drain) = if vds >= sat {
        ((1.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    } else {
        let (d, rest) = (2.0 * sat - vds, sat - vds);
        let (d2, d3) = (d * d, d * d * d);
        (
            (
                1.0 - rest * rest / d2,
                2.0 * rest * sat / d3,
                -2.0 * rest * vds / d3 * dsat,
            ),
            (
                1.0 - sat * sat / d2,
                -2.0 * sat * sat / d3,
                2.0 * sat * vds / d3 * dsat,
            ),
        )
    };
    let of_channel = |(share, dd, ds): (f64, f64, f64)| {
        (
            channel.0 * share,
            [channel.1 * share, channel.0 * dd, channel.0 * ds],
        )
    };
    [
        of_channel(source),
        of_channel(drain),
        (bulk.0, [bulk.1, 0.0, 0.0]),
    ]
}

/// ngspice's `DEVfetlim`: limit a gate voltage's step from `vold` to `vnew`
/// around the threshold `vto`. Returns the limited voltage and whether it
/// was changed.
pub fn fetlim(vnew: f64, vold: f64, vto: f64) -> (f64, bool) {
    let vtsthi = (2.0 * (vold - vto)).abs() + 2.0;
    let vtstlo = (vold - vto).abs() + 1.0;
    let vtox = vto + 3.5;
    let delv = vnew - vold;
    let limited = if vold >= vto {
        if vold >= vtox {
            if delv <= 0.0 {
                // Going off.
                if vnew >= vtox {
                    (-delv > vtstlo).then_some(vold - vtstlo)
                } else {
                    (vnew < vto + 2.0).then_some(vto + 2.0)
                }
            } else {
                // Staying on.
                (delv >= vtsthi).then_some(vold + vtsthi)
            }
        } else if delv <= 0.0 {
            // Middle region, decreasing.
            (vnew < vto - 0.5).then_some(vto - 0.5)
        } else {
            // Middle region, increasing.
            (vnew > vto + 4.0).then_some(vto + 4.0)
        }
    } else if delv <= 0.0 {
        // Off, going further off.
        (-delv > vtsthi).then_some(vold - vtsthi)
    } else {
        // Off, turning on.
        let vtemp = vto + 0.5;
        if vnew <= vtemp {
            (delv > vtstlo).then_some(vold + vtstlo)
        } else {
            Some(vtemp)
        }
    };
    match limited {
        Some(v) => (v, true),
        None => (vnew, false),
    }
}

/// ngspice's `DEVlimvds`: limit a drain-source voltage's step from `vold`
/// to `vnew`. Returns the limited voltage and whether it was changed.
pub fn limvds(vnew: f64, vold: f64) -> (f64, bool) {
    let limited = if vold >= 3.5 {
        if vnew > vold {
            (vnew > 3.0 * vold + 2.0).then_some(3.0 * vold + 2.0)
        } else {
            (vnew < 2.0).then_some(2.0)
        }
    } else if vnew > vold {
        (vnew > 4.0).then_some(4.0)
    } else {
        (vnew < -0.5).then_some(-0.5)
    };
    match limited {
        Some(v) => (v, true),
        None => (vnew, false),
    }
}

/// A MOSFET instance: optional `RD` from `d` to `dp` and `RS` from `s` to
/// `sp`, and the intrinsic device between `dp`, `g`, `sp` and `b`.
pub struct MosDevice {
    name: String,
    d: Node,
    g: Node,
    s: Node,
    b: Node,
    /// `d` itself without `RD`; otherwise the internal node, set in `bind`.
    dp: Node,
    /// `s` itself without `RS`; otherwise the internal node.
    sp: Node,
    parts: Parts,
    /// Whether a DC solution starts with the transistor off.
    off: bool,
    /// `ic=`: vds, vgs, vbs, V, as many as are given.
    ic: Vec<f64>,
}

/// The states: the voltages from the gate to source, drain and bulk; half of
/// Meyer's capacitance along each at the last time point; the charge each
/// has moved since the start; and the bulk-source and bulk-drain charges.
const V_GATE: usize = 0;
const HALF_CAP: usize = 3;
const Q_GATE: usize = 6;
const Q_BULK: usize = 9;

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    let (mname, m) = b
        .model(e)
        .ok_or_else(|| DeviceError::at(e.line, format!("{}: no model", e.name)))?;
    if m.kind != "nmos" && m.kind != "pmos" {
        return Err(DeviceError::at(
            e.line,
            format!(
                "{}: model {mname} is a {} model, not a MOSFET (NMOS, PMOS) model",
                e.name,
                m.kind.to_ascii_uppercase()
            ),
        ));
    }
    let (polarity, level) = (polarity(m)?, level(m)?);
    if matches!(level, 8 | 14) {
        return build_compact(e, b, m, level, polarity);
    }
    let mut x = Extras::new(e, 0);
    let l = x.take_positive("l")?.unwrap_or(DEFAULT_L);
    let w = x.take_positive("w")?.unwrap_or(DEFAULT_W);
    let mut size = |key: &str| Ok(x.take_non_negative(key)?.unwrap_or(0.0));
    let (ad, as_, pd, ps) = (size("ad")?, size("as")?, size("pd")?, size("ps")?);
    // Level 1 has no RSH to use these with, so there they are refused.
    let mut squares = |key: &str| match level {
        1 => Ok(1.0),
        _ => Ok(x.take_non_negative(key)?.unwrap_or(1.0)),
    };
    let (nrd, nrs) = (squares("nrd")?, squares("nrs")?);
    let (mult, off) = (x.multiplier()?, x.flag("off"));
    let layout = Layout {
        l,
        w,
        ad,
        as_,
        pd,
        ps,
        nrd,
        nrs,
        m: mult,
    };
    let parts = if level == 1 {
        let p = MosModel::from_model(m)?;
        let temps = b.temperatures(&mut x, p.tnom)?;
        p.at(&layout, &temps, b.gmin())
    } else {
        let p = mos23::Card::read(m, polarity, level, b.tnom())?;
        let temps = b.temperatures(&mut x, p.tnom)?;
        p.at(&layout, &temps, b.gmin())
    };
    x.finish()?;
    let parts = parts.map_err(|why| DeviceError::at(e.line, format!("{}: {why}", e.name)))?;
    let node = |i: usize| b.node(&e.card.nodes[i]);
    let (d, s) = (node(0), node(2));
    Ok(Box::new(MosDevice {
        name: e.name.clone(),
        d,
        g: node(1),
        s,
        b: node(3),
        dp: d,
        sp: s,
        parts,
        off,
        ic: e.card.ic.clone(),
    }))
}

/// Read the card of a model from a crate of its own (BSIM3, BSIM4), and its
/// `TNOM`, K.
fn compact_card(
    m: &Model,
    level: u8,
    polarity: Polarity,
) -> Result<(Box<dyn Card>, Option<f64>), DeviceError> {
    let card: Box<dyn Card> = match level {
        8 => bsim3(m, polarity)?,
        _ => Box::new(spice_bsim4::Bsim4Model::read(m, polarity)?),
    };
    match card.tnom().map(kelvin) {
        Some(None) => Err(DeviceError::at(m.line, "tnom must be above absolute zero")),
        tnom => Ok((card, tnom.flatten())),
    }
}

#[cfg(feature = "bsim3")]
fn bsim3(m: &Model, polarity: Polarity) -> Result<Box<dyn Card>, DeviceError> {
    Ok(Box::new(spice_bsim3::Bsim3Model::read(m, polarity)?))
}

#[cfg(not(feature = "bsim3"))]
fn bsim3(m: &Model, _: Polarity) -> Result<Box<dyn Card>, DeviceError> {
    Err(DeviceError::at(
        m.line,
        "MOSFET level 8 or 49, the BSIM3 model, isn't in this build of spice-rs: it comes under \
         UC Berkeley's own terms (crates/bsim3/LICENSE), so it has to be asked for with `cargo \
         build --features bsim3`",
    ))
}

/// Build a transistor of such a model.
fn build_compact(
    e: &Element,
    b: &Build,
    card: &Model,
    level: u8,
    polarity: Polarity,
) -> Result<Box<dyn Device>, DeviceError> {
    let (card, tnom) = compact_card(card, level, polarity)?;
    let mut x = Extras::new(e, 0);
    let l = x.take_positive("l")?.unwrap_or(5e-6);
    let w = x.take_positive("w")?.unwrap_or(5e-6);
    let mut size = |key: &str| x.take_non_negative(key);
    let (ad, as_, pd, ps) = (size("ad")?, size("as")?, size("pd")?, size("ps")?);
    let [rd, rs] = card.series(size("nrd")?, size("nrs")?);
    let mut fingers = Fingers::default();
    if card.has_fingers() {
        // Effects that spice-bsim4 doesn't have, which 0 turns off.
        for key in [
            "sa", "sb", "sd", "sca", "scb", "scc", "sc", "rgatemod", "rbodymod", "rgeomod",
            "trnqsmod", "acnqsmod",
        ] {
            if let Some(v) = x.take(key).filter(|&v| v != 0.0) {
                return Err(DeviceError::at(
                    e.line,
                    format!("{}: {key}={v} is not supported (only 0)", e.name),
                ));
            }
        }
        let mut whole = |key: &str, range: std::ops::RangeInclusive<f64>| match x.take(key) {
            Some(v) if v.fract() != 0.0 || !range.contains(&v) => Err(DeviceError::at(
                e.line,
                format!(
                    "{}: {key} must be a whole number from {} to {}, not {v}",
                    e.name,
                    range.start(),
                    range.end()
                ),
            )),
            v => Ok(v),
        };
        fingers = Fingers {
            nf: whole("nf", 1.0..=1e6)?.unwrap_or(1.0),
            min: whole("min", 0.0..=1.0)? == Some(1.0),
            geomod: whole("geomod", 0.0..=10.0)?.map(|v| v as u8),
        };
    }
    let geometry = Geometry {
        l,
        w,
        ad,
        as_,
        pd,
        ps,
        fingers,
        delvto: x.take("delvto").unwrap_or(0.0),
        mulu0: x.take_positive("mulu0")?.unwrap_or(1.0),
        m: x.multiplier()?,
    };
    let off = x.flag("off");
    let temps = b.temperatures(&mut x, tnom)?;
    x.finish()?;
    let model = card
        .at(&geometry, temps.t, temps.tnom, b.gmin())
        .map_err(|why| DeviceError::at(e.line, format!("{}: {why}", e.name)))?;
    Ok(Box::new(CompactDevice::new(Instance {
        name: e.name.clone(),
        nodes: std::array::from_fn(|i| b.node(&e.card.nodes[i])),
        polarity,
        model,
        rd: rd / geometry.m,
        rs: rs / geometry.m,
        off,
        ic: e.card.ic.clone(),
    })))
}

impl MosDevice {
    fn sign(&self) -> f64 {
        self.parts.model.polarity().sign()
    }

    /// `[vgs, vds, vbs]` in solution `x`, in the NMOS frame.
    fn bias(&self, x: &[f64]) -> [f64; 3] {
        let s = self.sign();
        [
            s * voltage(x, self.g, self.sp),
            s * voltage(x, self.dp, self.sp),
            s * voltage(x, self.b, self.sp),
        ]
    }

    fn has_gate_capacitance(&self) -> bool {
        self.parts.cox != 0.0 || self.parts.overlap.iter().any(|&c| c != 0.0)
    }

    /// The voltages from the gate to source, drain and bulk at bias `v`.
    fn gate_voltages(v: [f64; 3]) -> [f64; 3] {
        let [vgs, vds, vbs] = v;
        [vgs, vgs - vds, vgs - vbs]
    }

    /// The bulk junctions' charges at bias `v`: for source then drain, the
    /// node, the junction voltage, the charge and the capacitance.
    fn bulk_charges(&self, v: [f64; 3]) -> [(Node, f64, f64, f64); 2] {
        let [_, vds, vbs] = v;
        [
            (self.sp, vbs, &self.parts.qbs),
            (self.dp, vbs - vds, &self.parts.qbd),
        ]
        .map(|(node, v, charge)| {
            let (q, c) = charge.eval(v);
            (node, v, q, c)
        })
    }

    /// The charge each gate capacitance has moved by the end of a step from
    /// history `hist` to bias `v`, and its derivatives with respect to `vgs`,
    /// `vds` and `vbs`.
    fn gate_charges(&self, v: [f64; 3], hist: &[History]) -> [(f64, [f64; 3]); 3] {
        // Each voltage's own derivatives.
        const ALONG: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [1.0, -1.0, 0.0], [1.0, 0.0, -1.0]];
        let half = self.parts.model.meyer(v, self.parts.cox);
        let volts = Self::gate_voltages(v);
        std::array::from_fn(|k| {
            let (h, dh) = half[k];
            let cap = h + hist[HALF_CAP + k].y + self.parts.overlap[k];
            let dv = volts[k] - hist[V_GATE + k].y;
            (
                hist[Q_GATE + k].y + dv * cap,
                std::array::from_fn(|j| ALONG[k][j] * cap + dv * dh[j]),
            )
        })
    }

    /// Hand the currents of every charge over `step`, at bias `v`, to `f`.
    fn charge_branches(
        &self,
        v: [f64; 3],
        step: &Step,
        hist: &[History],
        f: &mut dyn FnMut(&Branch),
    ) {
        let sign = self.sign();
        let (g, dp, sp, b) = (self.g, self.dp, self.sp, self.b);
        if self.has_gate_capacitance() {
            for (k, (q, dq)) in self.gate_charges(v, hist).into_iter().enumerate() {
                let (a, c) = step.derivative(&hist[Q_GATE + k]);
                f(&Branch {
                    from: g,
                    to: [sp, dp, b][k],
                    sign,
                    amps: a * q + c,
                    controls: &[
                        (g, sp, v[0], a * dq[0]),
                        (dp, sp, v[1], a * dq[1]),
                        (b, sp, v[2], a * dq[2]),
                    ],
                });
            }
        }
        for ((node, v, q, cap), h) in self.bulk_charges(v).into_iter().zip(&hist[Q_BULK..]) {
            let (a, c) = step.derivative(h);
            f(&Branch {
                from: b,
                to: node,
                sign,
                amps: a * q + c,
                controls: &[(b, node, v, a * cap)],
            });
        }
    }

    /// The `RD` and `RS` stamps, if any.
    fn series_lin(&self, out: &mut Vec<Lin>) {
        if self.parts.rd > 0.0 {
            out.push(Lin::G {
                a: self.d,
                b: self.dp,
                g: 1.0 / self.parts.rd,
            });
        }
        if self.parts.rs > 0.0 {
            out.push(Lin::G {
                a: self.s,
                b: self.sp,
                g: 1.0 / self.parts.rs,
            });
        }
    }

    /// The intrinsic device's Jacobian at `e`, as ngspice stamps it: the
    /// rows of the bulk, drain and source (the gate draws no current).
    fn jacobian(&self, e: &MosEval) -> [(Node, [(Node, f64); 4]); 3] {
        let (xnrm, xrev) = if e.mode > 0.0 { (1.0, 0.0) } else { (0.0, 1.0) };
        let (g, dp, sp, b) = (self.g, self.dp, self.sp, self.b);
        let gmm = e.gm + e.gmbs;
        [
            (
                b,
                [(b, e.gbd + e.gbs), (dp, -e.gbd), (sp, -e.gbs), (g, 0.0)],
            ),
            (
                dp,
                [
                    (dp, e.gds + e.gbd + xrev * gmm),
                    (g, (xnrm - xrev) * e.gm),
                    (b, -e.gbd + (xnrm - xrev) * e.gmbs),
                    (sp, -e.gds - xnrm * gmm),
                ],
            ),
            (
                sp,
                [
                    (sp, e.gds + e.gbs + xnrm * gmm),
                    (g, -(xnrm - xrev) * e.gm),
                    (b, -e.gbs - (xnrm - xrev) * e.gmbs),
                    (dp, -e.gds - xrev * gmm),
                ],
            ),
        ]
    }

    /// The currents leaving the drain, source and bulk (in that order) into
    /// the intrinsic device at `e`, real polarity.
    fn terminal_currents(&self, e: &MosEval) -> [f64; 3] {
        let s = self.sign();
        let ch = e.mode * e.cdrain;
        [s * (ch - e.cbd), s * (-ch - e.cbs), s * (e.cbs + e.cbd)]
    }
}

impl Device for MosDevice {
    fn unknowns(&self) -> Unknowns {
        let mut u = Unknowns::default();
        if self.parts.rd > 0.0 {
            u.internal.push(format!(
                "the internal drain node of {} (between RD and the channel)",
                self.name
            ));
        }
        if self.parts.rs > 0.0 {
            u.internal.push(format!(
                "the internal source node of {} (between RS and the channel)",
                self.name
            ));
        }
        u
    }

    fn bind(&mut self, b: &Bind) -> Result<(), DeviceError> {
        let mut internal = b.internal.iter().copied();
        if self.parts.rd > 0.0 {
            self.dp = internal.next();
        }
        if self.parts.rs > 0.0 {
            self.sp = internal.next();
        }
        Ok(())
    }

    fn dc_linear(&self, _dc: &Dc, out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        self.series_lin(out);
        Ok(())
    }

    fn nonlinear(&self) -> Option<&dyn Nonlinear> {
        Some(self)
    }

    fn load_ac(&self, sys: &mut System, a: &Ac) {
        if self.parts.rd > 0.0 {
            ac::conductance(sys, a.n, self.d, self.dp, 1.0 / self.parts.rd);
        }
        if self.parts.rs > 0.0 {
            ac::conductance(sys, a.n, self.s, self.sp, 1.0 / self.parts.rs);
        }
        let v = self.bias(a.x_op);
        if self.has_gate_capacitance() {
            let half = self.parts.model.meyer(v, self.parts.cox);
            for (k, node) in [self.sp, self.dp, self.b].into_iter().enumerate() {
                let cap = 2.0 * half[k].0 + self.parts.overlap[k];
                ac::susceptance(sys, a.n, self.g, node, a.omega * cap);
            }
        }
        for (node, _, _, cap) in self.bulk_charges(v) {
            if cap != 0.0 {
                ac::susceptance(sys, a.n, self.b, node, a.omega * cap);
            }
        }
        let e = self.parts.model.eval(v);
        for (row, terms) in self.jacobian(&e) {
            sys.add_group(row, &terms);
            sys.add_group(ac::im(a.n, row), &terms.map(|(c, v)| (ac::im(a.n, c), v)));
        }
    }

    fn noise(&self, ac: &Ac) -> Option<Vec<NoiseSource>> {
        let e = self.parts.model.eval(self.bias(ac.x_op));
        let mut out = vec![noise::thermal(
            self.dp,
            self.sp,
            2.0 / 3.0 * e.gm,
            self.parts.vt,
        )];
        for (a, b, r) in [
            (self.d, self.dp, self.parts.rd),
            (self.s, self.sp, self.parts.rs),
        ] {
            if r > 0.0 {
                out.push(noise::thermal(a, b, 1.0 / r, self.parts.vt));
            }
        }
        Some(out)
    }

    fn tran_linear(&self, _: &Step, _: &[History], out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        self.series_lin(out);
        Ok(())
    }

    fn breakpoints(&self, _tran: &Tran) -> Result<Vec<f64>, DeviceError> {
        Ok(Vec::new())
    }

    fn reactive(&self) -> Option<&dyn Reactive> {
        (self.has_gate_capacitance() || !self.parts.qbs.is_zero() || !self.parts.qbd.is_zero())
            .then_some(self as &dyn Reactive)
    }

    fn uic_unknowns(&self, x: &mut [f64]) {
        at_terminal(x, self.dp, self.d);
        at_terminal(x, self.sp, self.s);
    }
}

impl MosDevice {
    /// State variable `j` at bias `v`.
    fn state_at(&self, j: usize, v: [f64; 3]) -> f64 {
        match j {
            // Without gate capacitances these hold nothing.
            V_GATE..HALF_CAP if self.has_gate_capacitance() => Self::gate_voltages(v)[j],
            Q_BULK.. => self.bulk_charges(v)[j - Q_BULK].2,
            _ => 0.0,
        }
    }

    /// Start the history from rest at bias `v`.
    fn history_at(&self, v: [f64; 3], hist: &mut [History]) {
        for (j, h) in hist.iter_mut().enumerate() {
            *h = History {
                y: self.state_at(j, v),
                ..History::default()
            };
        }
        let half = self.parts.model.meyer(v, self.parts.cox);
        for (h, (c, _)) in hist[HALF_CAP..Q_GATE].iter_mut().zip(half) {
            h.y = c;
        }
    }
}

impl Reactive for MosDevice {
    fn states(&self) -> &'static [Quantity] {
        use Quantity::{Charge, Untracked, Voltage};
        &[
            Voltage, Voltage, Voltage, // V_GATE
            Untracked, Untracked, Untracked, // HALF_CAP
            Untracked, Untracked, Untracked, // Q_GATE
            Charge, Charge, // Q_BULK
        ]
    }

    fn state(&self, j: usize, x: &[f64]) -> f64 {
        self.state_at(j, self.bias(x))
    }

    fn tran_init(&self, x_op: &[f64], hist: &mut [History]) {
        self.history_at(self.bias(x_op), hist);
    }

    /// From the voltages of [`Nonlinear::uic_start`], so that the charges
    /// start from `ic=`.
    fn uic_init(&self, x: &[f64], hist: &mut [History]) {
        let mut v = [0.0; 3];
        self.uic_start(x, &[], &mut v);
        self.history_at(v, hist);
    }

    fn tran_accept(&self, x: &[f64], step: &Step, hist: &mut [History]) {
        let v = self.bias(x);
        if self.has_gate_capacitance() {
            let charges = self.gate_charges(v, hist);
            let half = self.parts.model.meyer(v, self.parts.cox);
            let volts = Self::gate_voltages(v);
            for k in 0..3 {
                hist[Q_GATE + k] = step.advance(&hist[Q_GATE + k], charges[k].0);
                hist[HALF_CAP + k].y = half[k].0;
                hist[V_GATE + k].y = volts[k];
            }
        }
        for ((_, _, q, _), h) in self.bulk_charges(v).into_iter().zip(&mut hist[Q_BULK..]) {
            *h = step.advance(h, q);
        }
    }
}

impl Nonlinear for MosDevice {
    fn eval_points(&self) -> usize {
        3
    }

    fn dc_start(&self, eval: &mut [f64]) {
        if self.off {
            eval.fill(0.0);
        } else {
            eval.copy_from_slice(&self.parts.model.dc_start());
        }
    }

    fn eval_from(&self, x: &[f64], _hist: &[History], eval: &mut [f64]) {
        eval.copy_from_slice(&self.bias(x));
    }

    fn uic_start(&self, x: &[f64], hist: &[History], eval: &mut [f64]) {
        self.eval_from(x, hist, eval);
        // ic= gives vds, vgs and vbs as they are in the circuit; what it
        // leaves out comes from the initial solution.
        for (v, k) in self.ic.iter().zip([1, 0, 2]) {
            eval[k] = self.sign() * v;
        }
    }

    fn limit(&self, x: &[f64], eval: &mut [f64]) -> bool {
        let old = [eval[0], eval[1], eval[2]];
        let (next, limited) = self.parts.model.limit(self.bias(x), old);
        eval.copy_from_slice(&next);
        limited
    }

    fn load(&self, sys: &mut System, eval: &[f64]) {
        let v = [eval[0], eval[1], eval[2]];
        let [vgs, vds, vbs] = v;
        let (vgd, vbd) = (vgs - vds, vbs - vds);
        let e = self.parts.model.eval(v);
        for (row, terms) in self.jacobian(&e) {
            sys.add_group(row, &terms);
        }
        // ngspice's equivalent currents (`ceqbs`, `ceqbd`, `cdreq`).
        let s = self.sign();
        let ceqbs = s * (e.cbs - e.gbs * vbs);
        let ceqbd = s * (e.cbd - e.gbd * vbd);
        let cdreq = if e.mode > 0.0 {
            s * (e.cdrain - e.gds * vds - e.gm * vgs - e.gmbs * vbs)
        } else {
            -s * (e.cdrain + e.gds * vds - e.gm * vgd - e.gmbs * vbd)
        };
        sys.add_rhs(self.b, -(ceqbs + ceqbd));
        sys.add_rhs(self.dp, ceqbd - cdreq);
        sys.add_rhs(self.sp, cdreq + ceqbs);
    }

    fn currents(&self, x: &[f64], add: &mut dyn FnMut(Node, f64, f64)) {
        let v = |n: Node| n.map_or(0.0, |i| x[i]).abs();
        let e = self.parts.model.eval(self.bias(x));
        let g = e.gm + e.gds + e.gmbs + e.gbd + e.gbs;
        let rounding = g * (v(self.dp) + v(self.g) + v(self.sp) + v(self.b));
        let [id, is, ib] = self.terminal_currents(&e);
        add(self.dp, id, rounding);
        add(self.sp, is, rounding);
        add(self.b, ib, rounding);
    }

    fn load_charges(&self, sys: &mut System, eval: &[f64], step: &Step, hist: &[History]) {
        let v = [eval[0], eval[1], eval[2]];
        self.charge_branches(v, step, hist, &mut |b| b.stamp(sys));
    }

    fn charge_currents(
        &self,
        x: &[f64],
        step: &Step,
        hist: &[History],
        add: &mut dyn FnMut(Node, f64, f64),
    ) {
        self.charge_branches(self.bias(x), step, hist, &mut |b| b.report(x, add));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::bench;

    fn model(kind: &str, params: &str) -> MosModel {
        let n = spice_netlist::parse(&format!("t\n.model mm {kind}({params})\n.end\n")).unwrap();
        MosModel::from_model(&n.models["mm"]).unwrap()
    }

    fn nmos() -> Mos1 {
        Mos1::new(
            &model("NMOS", "VTO=0.7 KP=110u GAMMA=0.4 PHI=0.65 LAMBDA=0.04"),
            2e-6,
            10e-6,
        )
    }

    #[test]
    fn defaults_are_ngspices() {
        let m = model("NMOS", "");
        assert_eq!(
            m,
            MosModel {
                polarity: Polarity::N,
                vto: 0.0,
                kp: 2e-5,
                gamma: 0.0,
                phi: 0.6,
                lambda: 0.0,
                rd: 0.0,
                rs: 0.0,
                is: 1e-14,
                cox: 0.0,
                cgso: 0.0,
                cgdo: 0.0,
                cgbo: 0.0,
                cbd: None,
                cbs: None,
                cj: 0.0,
                cjsw: 0.0,
                mj: 0.5,
                mjsw: 0.5,
                pb: 0.8,
                fc: 0.5,
                tnom: None,
                vt: crate::thermal_voltage(),
            }
        );
        // TOX alone sets KP from the default mobility, 600 cm²/(V s).
        let m = model("NMOS", "TOX=20n");
        assert!((m.kp / (0.06 * 3.9 * 8.854214871e-12 / 20e-9) - 1.0).abs() < 1e-14);
        assert_eq!(model("NMOS", "TOX=20n KP=30u UO=100").kp, 30e-6);
        let m = model("NMOS", "");
        assert_eq!(model("PMOS", "LEVEL=1 VTO=-1").polarity, Polarity::P);
        let d = Mos1::new(&m, DEFAULT_L, DEFAULT_W);
        assert_eq!(d.beta, 2e-5);
    }

    #[test]
    fn regions_by_hand() {
        let m = nmos();
        let beta = 110e-6 * 5.0;
        // Zero body bias: von = VTO.
        assert_eq!(m.von(1.0, 0.0), 0.7);
        // Cutoff.
        let e = m.eval([0.5, 2.0, 0.0]);
        assert_eq!((e.cdrain, e.gm, e.gds, e.gmbs), (0.0, 0.0, 0.0, 0.0));
        // Saturation: vgst = 1.3 <= vds = 2.
        let e = m.eval([2.0, 2.0, 0.0]);
        let want = beta / 2.0 * 1.3 * 1.3 * (1.0 + 0.04 * 2.0);
        assert!((e.cdrain - want).abs() < 1e-15 * want, "{e:?}");
        // Linear: vgst = 1.3 > vds = 0.5.
        let e = m.eval([2.0, 0.5, 0.0]);
        let want = beta * 0.5 * (1.3 - 0.25) * (1.0 + 0.04 * 0.5);
        assert!((e.cdrain - want).abs() < 1e-15 * want, "{e:?}");
        // Body effect raises the threshold.
        let von = m.von(1.0, -2.0);
        let want = 0.7 + 0.4 * ((0.65_f64 + 2.0).sqrt() - 0.65_f64.sqrt());
        assert!((von - want).abs() < 1e-15, "{von}");
        assert!(m.eval([2.0, 2.0, -2.0]).cdrain < m.eval([2.0, 2.0, 0.0]).cdrain);
    }

    /// The terminal currents `[id, is, ib]` (leaving each node into the
    /// device) at bias `v`, from the eval.
    fn terminal(m: &Mos1, v: [f64; 3]) -> [f64; 3] {
        let e = m.eval(v);
        let ch = e.mode * e.cdrain;
        [ch - e.cbd, -ch - e.cbs, e.cbs + e.cbd]
    }

    #[test]
    fn swapping_drain_and_source_mirrors_the_device() {
        // Exchanging the drain and source terminals exchanges their
        // currents: (vgs, vds, vbs) -> (vgd, -vds, vbd).
        let m = nmos();
        for v in [[2.0, 0.3, -1.0], [3.0, 2.5, -0.5], [1.5, 4.0, 0.0]] {
            let [vgs, vds, vbs] = v;
            let a = terminal(&m, v);
            let b = terminal(&m, [vgs - vds, -vds, vbs - vds]);
            for (x, y) in [(a[0], b[1]), (a[1], b[0]), (a[2], b[2])] {
                assert!(
                    (x - y).abs() <= 1e-15 * x.abs().max(1e-12),
                    "{v:?}: {a:?} {b:?}"
                );
            }
        }
    }

    /// A bench with one MOSFET on nodes d, g, s, b (indices 0..4).
    fn device(model: &str, rd_rs: bool) -> crate::testing::Bench {
        let extra = if rd_rs { " RD=10 RS=5" } else { "" };
        bench(&format!(
            "M1 d g s b mm L=2u W=10u\n.model mm {model}(VTO={} KP=110u GAMMA=0.4 \
             PHI=0.65 LAMBDA=0.04{extra})",
            if model == "NMOS" { "0.7" } else { "-0.7" }
        ))
    }

    /// Node currents leaving each unknown into the device's nonlinear part,
    /// from `currents`.
    fn node_currents(d: &dyn Nonlinear, x: &[f64]) -> Vec<f64> {
        let mut f = vec![0.0; x.len()];
        d.currents(x, &mut |k, i, _| {
            if let Some(k) = k {
                f[k] += i;
            }
        });
        f
    }

    /// Every operating region in both polarities and both modes, with
    /// reverse body bias (where ngspice's gmbs is the exact derivative).
    fn biases(sign: f64) -> Vec<[f64; 4]> {
        // [vd, vg, vs, vb] for an NMOS; negated for a PMOS.
        let n = [
            [2.0, 0.3, 0.0, 0.0],   // cutoff
            [0.4, 2.0, 0.0, -0.5],  // linear
            [3.0, 2.0, 0.0, -1.0],  // saturation, body effect
            [0.0, 2.0, 0.4, -0.5],  // linear, inverse mode
            [0.0, 2.5, 3.0, -1.0],  // saturation, inverse mode
            [1.0, 3.0, 0.2, -0.05], // junctions in the exponential region
        ];
        n.iter().map(|v| v.map(|x| sign * x)).collect()
    }

    #[test]
    fn stamp_is_the_tangent_of_the_currents() {
        for (kind, sign) in [("NMOS", 1.0), ("PMOS", -1.0)] {
            let b = device(kind, false);
            let d = b.devices[0].nonlinear().unwrap();
            for v in biases(sign) {
                let x = v.to_vec();
                let mut eval = [0.0; 3];
                d.eval_from(&x, &[], &mut eval);
                let mut sys = System::new(b.n);
                d.load(&mut sys, &eval);
                let a = sys.matrix();
                let f = node_currents(d, &x);
                // Exact at the evaluation point: A x - b = currents.
                let ax = a.mul(&x);
                for k in 0..b.n {
                    let lin = ax[k] - sys.rhs()[k];
                    assert!(
                        (lin - f[k]).abs() <= 1e-15 + 1e-12 * f[k].abs(),
                        "{kind} {v:?} row {k}: {lin:e} vs {:e}",
                        f[k]
                    );
                }
                // Tangent: each column is the derivative of the currents.
                for j in 0..b.n {
                    let h = 1e-6;
                    let (mut xp, mut xm) = (x.clone(), x.clone());
                    xp[j] += h;
                    xm[j] -= h;
                    let (fp, fm) = (node_currents(d, &xp), node_currents(d, &xm));
                    for k in 0..b.n {
                        let fd = (fp[k] - fm[k]) / (2.0 * h);
                        let g = a.get(k, j);
                        assert!(
                            (g - fd).abs() <= 1e-6 * g.abs().max(1e-6) + 1e-12,
                            "{kind} {v:?} d f[{k}] / d x[{j}]: {g:e} vs {fd:e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn pmos_is_the_negated_nmos() {
        let (n, p) = (device("NMOS", false), device("PMOS", false));
        let (dn, dp) = (
            n.devices[0].nonlinear().unwrap(),
            p.devices[0].nonlinear().unwrap(),
        );
        for v in biases(1.0) {
            let fneg = node_currents(dp, &v.map(|x| -x));
            for (a, b) in node_currents(dn, &v).iter().zip(&fneg) {
                assert!((a + b).abs() <= 1e-18 + 1e-15 * a.abs(), "{v:?}");
            }
        }
    }

    #[test]
    fn series_resistances_add_internal_nodes() {
        let b = device("NMOS", true);
        assert_eq!(b.n, 6);
        let d = &b.devices[0];
        assert_eq!(d.unknowns().internal.len(), 2);
        let mut lin = Vec::new();
        d.dc_linear(
            &Dc {
                mode: crate::DcMode::Op,
            },
            &mut lin,
        )
        .unwrap();
        assert_eq!(
            lin,
            vec![
                Lin::G {
                    a: Some(0),
                    b: Some(4),
                    g: 0.1
                },
                Lin::G {
                    a: Some(2),
                    b: Some(5),
                    g: 0.2
                },
            ]
        );
        // The channel sits between the internal nodes: currents only there
        // and at the bulk.
        let x = [5.0, 2.0, 0.0, -1.0, 3.0, 0.1];
        let f = node_currents(d.nonlinear().unwrap(), &x);
        assert_eq!((f[0], f[1], f[2]), (0.0, 0.0, 0.0));
        assert!(f[4] > 0.0 && f[5] < 0.0);
    }

    #[test]
    fn junctions_follow_ngspice() {
        let m = nmos();
        let vt = m.vt;
        // Below -3 vt: linear, GMIN v - IS.
        assert_eq!(m.junction(-1.0), (-1e-12 - 1e-14, GMIN));
        // Above: exponential with GMIN, and g is its derivative.
        for v in [-0.05, 0.0, 0.3, 0.6] {
            let (_, g) = m.junction(v);
            let h = 1e-7;
            let fd = (m.junction(v + h).0 - m.junction(v - h).0) / (2.0 * h);
            assert!((g - fd).abs() <= 1e-6 * g, "{v}: {g:e} vs {fd:e}");
        }
        assert_eq!(m.junction(0.0).0, 0.0);
        assert!((m.junction(0.0).1 - (1e-14 / vt + GMIN)).abs() < 1e-24);
    }

    #[test]
    fn fetlim_cases() {
        let vto = 1.0;
        // Off, small step up stays; large step up stops at vto + 0.5.
        assert_eq!(fetlim(0.8, 0.5, vto), (0.8, false));
        assert_eq!(fetlim(5.0, 0.5, vto), (1.5, true));
        // Off, rising but staying below vto + 0.5: unchanged (vold + vtstlo
        // is vto + 1, above it).
        assert_eq!(fetlim(1.4, -3.0, vto), (1.4, false));
        // Off, going down by more than vtsthi = |2 (vold - vto)| + 2.
        assert_eq!(fetlim(-10.0, 0.0, vto), (-4.0, true));
        // Middle region: up to vto + 4, down to vto - 0.5.
        assert_eq!(fetlim(10.0, 2.0, vto), (5.0, true));
        assert_eq!(fetlim(-3.0, 2.0, vto), (0.5, true));
        assert_eq!(fetlim(1.8, 2.0, vto), (1.8, false));
        // Strongly on (above vto + 3.5): up by at most vtsthi; going off,
        // not below vto + 2.
        assert_eq!(fetlim(20.0, 5.0, vto), (15.0, true));
        assert_eq!(fetlim(5.0, 10.0, vto), (5.0, false));
        assert_eq!(fetlim(0.0, 10.0, vto), (3.0, true));
        assert_eq!(fetlim(4.0, 10.0, vto), (4.0, false));
    }

    #[test]
    fn limvds_cases() {
        // Below 3.5 V: up to 4 V, down to -0.5 V.
        assert_eq!(limvds(10.0, 1.0), (4.0, true));
        assert_eq!(limvds(-3.0, 1.0), (-0.5, true));
        assert_eq!(limvds(3.0, 1.0), (3.0, false));
        // From 3.5 V up: up to 3 vold + 2, and a fall below 3.5 V stops at 2.
        assert_eq!(limvds(100.0, 5.0), (17.0, true));
        assert_eq!(limvds(0.0, 5.0), (2.0, true));
        assert_eq!(limvds(4.0, 5.0), (4.0, false));
    }

    #[test]
    fn pnjlim_cases() {
        let m = nmos();
        let (vt, vcrit) = (m.vt, m.vcrit());
        assert!((0.6..0.8).contains(&vcrit), "{vcrit}");
        // The shared limiter, with the bulk junctions' vt and vcrit.
        // Forward, from a forward junction: logarithmic.
        let (v, l) = pnjlim(5.0, 0.7, vt, vcrit);
        assert!(l && (v - (0.7 + vt * (1.0 + (5.0 - 0.7) / vt).ln())).abs() < 1e-15);
        // Forward, from reverse: vt ln(vnew / vt).
        let (v, l) = pnjlim(5.0, -1.0, vt, vcrit);
        assert!(l && (v - vt * (5.0 / vt).ln()).abs() < 1e-15);
        // Large reverse steps: to 2 vold - 1 from reverse, -vold - 1 from
        // forward.
        assert_eq!(pnjlim(-20.0, -1.0, vt, vcrit), (-3.0, true));
        assert_eq!(pnjlim(-20.0, 0.5, vt, vcrit), (-1.5, true));
        assert_eq!(pnjlim(-2.0, -1.0, vt, vcrit), (-2.0, false));
        assert_eq!(pnjlim(0.3, 0.0, vt, vcrit), (0.3, false));
        // An IS so large that vcrit is negative: no log of a non-positive
        // voltage; a step ending at or below 0 only gets the reverse clamp.
        let big = Mos1::new(&model("NMOS", "IS=0.1"), 1e-6, 1e-6);
        let vcrit = big.vcrit();
        assert!(vcrit < 0.0);
        for (vnew, vold, want) in [
            (-0.01, -1.0, (-0.01, false)),
            (0.0, -1.0, (0.0, false)),
            (-0.01, -0.001, (-0.01, false)),
            (vcrit / 2.0, -10.0, (vcrit / 2.0, false)),
        ] {
            assert_eq!(pnjlim(vnew, vold, vt, vcrit), want, "{vnew} from {vold}");
        }
        let (v, l) = big.limit([1.0, 1.0, -0.01], [1.0, 1.0, -1.0]);
        assert!(v.iter().all(|x| x.is_finite()) && !l, "{v:?}");
    }

    #[test]
    fn limiting_follows_the_mode() {
        let m = nmos();
        // Normal mode: fetlim on vgs (off at 0 V, vto 0.7: up to 1.2 V),
        // limvds on vds (up to 4 V), pnjlim on vbs (down to 2 vold - 1).
        let (v, l) = m.limit([5.0, 10.0, -20.0], [0.0, 0.0, 0.0]);
        assert!(l);
        assert_eq!(v, [1.2, 4.0, -1.0]);
        // Inverse mode: fetlim on vgd (from 1 V, up to vto + 4),
        // -limvds(-vds), pnjlim on vbd (from 0, down to -1).
        let (v, l) = m.limit([0.0, -10.0, -20.0], [0.0, -1.0, -1.0]);
        assert!(l);
        let [vgs, vds, vbs] = v;
        assert_eq!(vds, -4.0);
        assert!((vgs - vds - 4.7).abs() < 1e-15, "{v:?}");
        assert!((vbs - vds + 1.0).abs() < 1e-15, "{v:?}");
        // The threshold fetlim uses is the old bias's, body effect included.
        let von = m.von(0.0, -1.0);
        assert!(von > 0.8);
        assert_eq!(m.limit([5.0, 0.0, -1.0], [0.0, 0.0, -1.0]).0[0], von + 0.5);
        // A small step is unchanged.
        let old = [2.0, 1.0, -1.0];
        assert_eq!(
            m.limit([2.01, 1.02, -1.01], old),
            ([2.01, 1.02, -1.01], false)
        );
        // The DC start is ngspice's.
        assert_eq!(m.dc_start(), [0.7, 0.0, -1.0]);
        let p = Mos1::new(&model("PMOS", "VTO=-0.8"), 1e-6, 1e-6);
        assert_eq!(p.dc_start(), [0.8, 0.0, -1.0]);
    }

    fn build_err(body: &str) -> DeviceError {
        let n = spice_netlist::parse(&format!("t\n{body}\n.end\n")).unwrap();
        let node = |_: &str| Some(0);
        let b = Build::new(&n, &node);
        match crate::registry::check_model("mm", &n.models["mm"]) {
            Err(e) => e,
            Ok(()) => build(&n.elements[0], &b).err().expect(body),
        }
    }

    #[test]
    fn unsupported_input_is_refused_with_its_line() {
        for (body, line, text) in [
            ("M1 d g s b mm NRD=1\n.model mm NMOS", 2, "parameter nrd"),
            ("M1 d g s b mm AD=-1p\n.model mm NMOS", 2, "ad must not"),
            ("M1 d g s b mm m=0\n.model mm NMOS", 2, "m must be positive"),
            ("M1 d g s b mm L=0\n.model mm NMOS", 2, "l must be positive"),
            (
                "M1 d g s b mm W=-1u\n.model mm NMOS",
                2,
                "w must be positive",
            ),
            ("M1 d g s b mm\n.model mm D", 2, "not a MOSFET"),
            ("M1 d g s b mm\n.model mm NMOS(LEVEL=6)", 3, "level 6"),
            (
                "M1 d g s b mm nf=1.5\n.model mm NMOS(LEVEL=14)",
                2,
                "nf must be a whole number",
            ),
            (
                "M1 d g s b mm geomod=11\n.model mm NMOS(LEVEL=54)",
                2,
                "geomod must be",
            ),
            (
                "M1 d g s b mm sa=1u rgatemod=0\n.model mm NMOS(LEVEL=54)",
                2,
                "sa=0.000001 is not",
            ),
            (
                "M1 d g s b mm\n.model mm NMOS(LEVEL=54 RGATEMOD=1)",
                3,
                "rgatemod=1",
            ),
            ("M1 d g s b mm\n.model mm NMOS(NSUB=1e16)", 3, "\"nsub\""),
            (
                "M1 d g s b mm\n.model mm PMOS(CGSO=-1p)",
                3,
                "cgso must not",
            ),
            ("M1 d g s b mm\n.model mm PMOS(MJ=1)", 3, "mj must be"),
            (
                "M1 d g s b mm\n.model mm NMOS(KP=0)",
                3,
                "kp must be positive",
            ),
            (
                "M1 d g s b mm\n.model mm NMOS(PHI=0)",
                3,
                "phi must be positive",
            ),
            (
                "M1 d g s b mm\n.model mm NMOS(GAMMA=-1)",
                3,
                "gamma must not",
            ),
            ("M1 d g s b mm\n.model mm NMOS(RD=-1)", 3, "rd must not"),
        ] {
            let e = build_err(body);
            match &e {
                DeviceError::Netlist { line: l, message } => {
                    assert_eq!(*l, line, "{body}: {e}");
                    assert!(message.contains(text), "{body}: {e}");
                }
                other => panic!("{body}: {other}"),
            }
        }
    }

    #[test]
    fn uic_starts_from_ic_then_from_the_initial_solution() {
        // Terminals at vd = 3, vg = 2, vs = 0.5, bulk grounded, internal nodes at their terminals.
        let start = |line: &str| {
            let b = crate::testing::bench(line);
            let mut x = vec![0.0; b.n];
            x[..3].copy_from_slice(&[3.0, 2.0, 0.5]);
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
            start("M1 d g s 0 nm\n.model nm NMOS(RD=1 RS=1)"),
            &[1.5, 2.5, -0.5],
        );
        close(
            start("M1 d g s 0 nm ic=5\n.model nm NMOS"),
            &[1.5, 5.0, -0.5],
        );
        close(
            start("M1 d g s 0 nm ic=5,1,-2\n.model nm NMOS"),
            &[1.0, 5.0, -2.0],
        );
        close(
            start("M1 d g s 0 nm ic=-5,-1,2\n.model nm PMOS"),
            &[1.0, 5.0, -2.0],
        );
    }

    #[test]
    fn temperature_scales_the_parameters() {
        let tnom = 300.15;
        let temps = Temps { t: 373.15, tnom };
        let shift = temps.band_gap_narrowing() / 2.0;
        assert!((0.005..0.02).contains(&shift), "{shift}");
        for (kind, s) in [("NMOS", 1.0), ("PMOS", -1.0)] {
            let m = model(kind, &format!("VTO={} KP=100u GAMMA=0.4 PHI=0.7", s * 0.7));
            assert_eq!(m.at_temperature(&Temps { t: tnom, tnom }), Ok(m));
            let p = m.at_temperature(&temps).unwrap();
            let kp = 1e-4 * (tnom / 373.15f64).powf(1.5);
            assert!((p.kp - kp).abs() < 1e-12 * kp, "{}", p.kp);
            assert_eq!(p.phi, temps.potential(0.7));
            // Hotter, the magnitude of the threshold falls: PHI does, and
            // the gap term adds the same amount to either polarity's VTO.
            let dphi = p.phi - 0.7;
            assert!(dphi < 0.0);
            let from_phi = 0.4 * (p.phi.sqrt() - 0.7f64.sqrt()) + dphi / 2.0;
            assert!((s * p.vto - 0.7 - from_phi - s * shift).abs() < 1e-14);
            assert!(p.is > 1e2 * m.is && p.vt == temps.vt());
        }
        // PHI falls to zero before this.
        let m = model("NMOS", "PHI=0.3");
        let e = m.at_temperature(&Temps { t: 600.0, tnom }).unwrap_err();
        assert!(e.starts_with("PHI is "), "{e}");
    }

    #[test]
    fn meyer_capacitances_by_region_with_their_derivatives() {
        let m = nmos();
        let halves = |v| m.meyer(v, 6.0).map(|(c, _)| c);
        let close = |got: [f64; 3], want: [f64; 3]| {
            for (a, b) in got.iter().zip(want) {
                assert!((a - b).abs() < 1e-12, "{got:?} vs {want:?}");
            }
        };
        // Accumulation: all to the bulk. Saturation: 2/3 to the source.
        // At vds = 0: half each to source and drain. (These are halves.)
        close(halves([-2.0, 1.0, 0.0]), [0.0, 0.0, 3.0]);
        close(halves([2.0, 3.0, 0.0]), [2.0, 0.0, 0.0]);
        close(halves([2.0, 0.0, 0.0]), [1.5, 1.5, 0.0]);
        // Swapping source and drain swaps their capacitances.
        let [a, b, c] = halves([2.0, 0.6, -0.5]);
        close(halves([1.4, -0.6, -1.1]), [b, a, c]);
        for v in [
            [2.0, 0.6, -0.5],
            [2.0, 0.6, 0.2],
            [2.0, 3.0, -0.5],
            [0.6, 0.01, -0.2],
            [0.6, 1.0, 0.0],
            [0.3, 1.0, 0.0],
            [0.72, 0.01, 0.0],
            [-1.0, 1.0, 0.0],
            [1.4, -0.6, -1.1],
            [0.5, -0.01, -0.3],
        ] {
            let at = m.meyer(v, 6.0);
            for j in 0..3 {
                let h = 1e-7;
                let (mut up, mut down) = (v, v);
                up[j] += h;
                down[j] -= h;
                let (up, down) = (m.meyer(up, 6.0), m.meyer(down, 6.0));
                for k in 0..3 {
                    let fd = (up[k].0 - down[k].0) / (2.0 * h);
                    let d = at[k].1[j];
                    assert!(
                        (d - fd).abs() < 1e-5 * (1.0 + d.abs()),
                        "{v:?} {k} {j}: {d} {fd}"
                    );
                }
            }
        }
    }

    #[test]
    fn bulk_junction_capacitances() {
        let m = model("NMOS", "CJ=1m CJSW=2n MJ=0.5 MJSW=0.3 CBS=7p");
        let (_, c) = m.bulk_junction(m.cbd, 3e-12, 4e-6, 2.0).eval(0.0);
        assert!((c - 2.0 * (3e-15 + 8e-15)).abs() < 1e-27, "{c:e}");
        // CBS replaces the bottom's, not the sidewall's.
        let (_, c) = m.bulk_junction(m.cbs, 3e-12, 4e-6, 1.0).eval(0.0);
        assert!((c - (7e-12 + 8e-15)).abs() < 1e-24, "{c:e}");
    }

    #[test]
    fn charges_stamp_their_derivatives_and_rest_at_a_steady_state() {
        for (kind, sign) in [("NMOS", 1.0), ("PMOS", -1.0)] {
            let b = bench(&format!(
                "M1 d g s b mm L=2u W=10u AD=5p AS=6p PD=8u PS=9u m=2\n.model mm {kind}(VTO={} \
                 KP=110u GAMMA=0.4 PHI=0.65 LAMBDA=0.04 TOX=20n CGSO=0.3n CGDO=0.2n CGBO=0.1n \
                 CJ=0.4m CJSW=0.3n MJSW=0.33)",
                0.7 * sign
            ));
            for v in biases(sign) {
                crate::testing::assert_charges_consistent(&*b.devices[0], &v);
            }
        }
    }

    #[test]
    fn other_levels_stamp_their_derivatives_too() {
        for (kind, sign) in [("NMOS", 1.0), ("PMOS", -1.0)] {
            for level in [2, 3] {
                let b = bench(&format!(
                    "M1 d g s b mm L=2u W=10u AD=5p AS=6p PD=8u PS=9u NRD=2 m=2\n\
                     .model mm {kind}(LEVEL={level} VTO={} KP=110u GAMMA=0.4 PHI=0.65 TOX=20n \
                     LD=0.1u CGSO=0.3n CGDO=0.2n CGBO=0.1n CJ=0.4m CJSW=0.3n)",
                    0.7 * sign
                ));
                for v in biases(sign) {
                    crate::testing::assert_charges_consistent(&*b.devices[0], &v);
                }
            }
        }
    }

    #[test]
    fn levels_2_and_3_refuse_what_they_do_not_have() {
        for (body, line, text) in [
            (
                "M1 d g s b mm L=1u\n.model mm NMOS(LEVEL=2 THETA=0.1)",
                3,
                "\"theta\"",
            ),
            (
                "M1 d g s b mm L=1u\n.model mm NMOS(LEVEL=3 LAMBDA=0.1)",
                3,
                "\"lambda\"",
            ),
            (
                "M1 d g s b mm L=1u\n.model mm NMOS(LEVEL=3 VTO=1 VT0=1)",
                3,
                "same parameter",
            ),
            (
                "M1 d g s b mm L=1u\n.model mm NMOS(LEVEL=2 KF=1)",
                3,
                "\"kf\"",
            ),
            (
                "M1 d g s b mm L=1u\n.model mm NMOS(LEVEL=2 LD=0.5u)",
                2,
                "no channel",
            ),
            (
                "M1 d g s b mm W=1u\n.model mm NMOS(LEVEL=3 WD=0.6u)",
                2,
                "no channel",
            ),
        ] {
            match build_err(body) {
                DeviceError::Netlist { line: l, message } => {
                    assert_eq!(l, line, "{body}: {message}");
                    assert!(message.contains(text), "{body}: {message}");
                }
                other => panic!("{body}: {other}"),
            }
        }
    }

    #[test]
    fn off_starts_at_zero_bias() {
        let b = bench("M1 d g s b mm off\n.model mm NMOS(VTO=1)");
        let mut eval = [1.0; 3];
        b.devices[0].nonlinear().unwrap().dc_start(&mut eval);
        assert_eq!(eval, [0.0; 3]);
    }

    #[test]
    fn uic_charges_start_from_ic() {
        let b =
            bench("M1 d g s 0 nm ic=5,2,-1\n.model nm NMOS(TOX=20n CBD=1p CBS=2p CGSO=1n VTO=1)");
        let r = b.devices[0].reactive().unwrap();
        let (mut uic, mut op) = ([History::default(); 11], [History::default(); 11]);
        r.uic_init(&[0.0; 3], &mut uic);
        // The same voltages with the bulk grounded.
        r.tran_init(&[6.0, 3.0, 1.0], &mut op);
        assert_eq!(uic, op);
        assert!(uic[HALF_CAP].y > 0.0 && uic[Q_BULK].y < 0.0, "{uic:?}");
    }

    /// A build without BSIM3 says how to get it; one with it reads the card.
    #[test]
    fn bsim3_needs_its_feature() {
        let n = spice_netlist::parse("t\n.model mm NMOS(LEVEL=8 TOX=4n)\n.end\n").unwrap();
        let read = check_model("mm", &n.models["mm"]);
        if cfg!(feature = "bsim3") {
            assert_eq!(read, Ok(()));
        } else {
            let e = read.unwrap_err().to_string();
            assert!(
                e.contains("line 2") && e.contains("--features bsim3"),
                "{e}"
            );
        }
    }
}
