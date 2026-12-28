//! `Dxxx anode cathode model [area] [area=..] [m=..] [off] [ic=vd]` with
//! `.model name D(...)`: a junction diode.
//!
//! Supported input: two nodes, a model name, the area factor (as a value or
//! `area=`), `m=` (the number of copies in parallel), `off` (see DC),
//! `ic=`, the junction voltage a transient run with `uic` starts from
//! (unused otherwise, as in SPICE; ngspice 47 reads a diode's `ic=` but then
//! overwrites it with the `.ic` node voltages, so it has no effect there), and
//! `temp=` or `dtemp=` (the diode's temperature, °C, or its difference from
//! the circuit's). The model takes, with ngspice's defaults:
//!
//! | parameter | meaning | default | allowed |
//! |---|---|---|---|
//! | `IS` | saturation current, A | 1e-14 | > 0 |
//! | `N` | emission coefficient | 1 | > 0 |
//! | `RS` | series resistance, ohms | 0 | >= 0 |
//! | `CJO` (`CJ0`, `CJ`) | zero-bias junction capacitance, F | 0 | >= 0 |
//! | `VJ` (`PB`) | junction potential, V | 1 | > 0 |
//! | `M` (`MJ`) | grading coefficient (used as given, as in ngspice-47; ngspice-42 cuts it to 0.9) | 0.5 | in [0, 1) |
//! | `FC` | where the depletion capacitance turns linear, relative to `VJ` | 0.5 | in [0, 1) |
//! | `TT` | transit time, s | 0 | >= 0 |
//! | `BV` | reverse breakdown voltage, V | none | > 0 |
//! | `IBV` (`IB`) | current at `BV`, A | 1e-3 | > 0 |
//! | `NBV` (`NZ`) | breakdown emission coefficient | `N` | > 0 |
//! | `IKF` (`IK`) | forward high-injection knee current, A | infinite | >= 0, 0 = infinite |
//! | `IKR` | reverse high-injection knee current, A | infinite | >= 0, 0 = infinite |
//! | `ISR` | recombination saturation current, A | 0 | >= 0 |
//! | `NR` | recombination emission coefficient | 2 | > 0 |
//! | `TNOM` (`TREF`) | the parameters' temperature, °C | `.options tnom` | above absolute zero |
//! | `EG` | activation energy, eV | 1.11 | >= 0 |
//! | `XTI` | temperature exponent of `IS` and `ISR` | 3 | any |
//! | `TRS1` (`TRS`), `TRS2` | coefficients of `RS`, 1/K, 1/K² | 0 | any |
//!
//! Any other model parameter is refused. The area factor multiplies `IS`,
//! `CJO`, `IKF`, `IKR` and `ISR` and divides `RS`; `IBV` is the current of
//! one copy whatever its area, as in ngspice. `m=3` is three diodes in
//! parallel (`GMIN` stays one per device).
//!
//! At temperature `T`, as ngspice has it, `IS` is multiplied by
//! `exp((T / TNOM - 1) EG / (N vt)) (T / TNOM)^(XTI / N)`, `ISR` by the same
//! with `NR` for `N`, and `RS` by `1 + TRS1 (T - TNOM) + TRS2 (T - TNOM)²`;
//! `VJ` follows [`Temps::potential`] and `CJO` [`Temps::depletion`]. `BV`
//! and `IBV` hold at every temperature, and the other parameters don't
//! change.
//!
//! The junction, with thermal voltage `vt` (from ngspice-42's CODATA 2014
//! constants) and junction voltage `v`, is ngspice's `dioload.c` ([`Diode::eval`]):
//!
//! - forward and down to `-3 N vt`: `i = IS (exp(v / (N vt)) - 1)`, plus the
//!   recombination current `ISR (exp(v / (NR vt)) - 1) ((1 - v / VJ)^2 +
//!   0.005)^(M / 2)`;
//! - below that, `-IS (1 + (3 N vt / (e v))^3)`, plus the recombination
//!   current's value at `-3 N vt`;
//! - beyond breakdown, `-IS exp(-(v + VB) / (NBV vt))`, with `VB` found so
//!   that the current at `-BV` is `IBV` (`VB = BV` when `IBV` is too small
//!   for that);
//! - high injection then divides a forward current by `1 + sqrt(i / IKF)`,
//!   and one below `-3 N vt` by `1 + sqrt(-i / IKR)`;
//! - ngspice's default `GMIN` is across all of it, part of the reported
//!   currents.
//!
//! Its charge is `TT i` plus the depletion charge
//! ([`Depletion`](crate::device::Depletion)). A series resistance adds an
//! internal node between it and the junction, which is not reported.
//!
//! - DC: Newton-Raphson on the junction, starting at `vcrit`, or at 0 with
//!   `off`, and limited with SPICE's `pnjlim`, mirrored around breakdown
//!   ([`Diode::limit`]); the series resistance is a linear conductance.
//!   `off` only chooses where the iteration starts, and so which solution
//!   a circuit with several settles in.
//! - AC: the junction's small-signal conductance and capacitance at the
//!   operating point, and the series resistance. The conductance is the
//!   exact derivative of the current; ngspice's differs where the
//!   recombination current matters (its derivative of the last factor
//!   above has a mistake).
//! - Noise: shot noise of the junction current, `2 q |i|`, and thermal
//!   noise of `RS`. No flicker noise (`KF`, `AF`).
//! - Transient: as at DC, at each time point, starting from the last
//!   accepted point, with the junction's charge as a state variable.

use crate::device::{voltage, Branch, Depletion, Extras};
use crate::limiting::pnjlim;
use crate::recent::{Recent, Tangent};
use crate::series::{self, Lead};
use crate::temperature::{kelvin, Temps};
use crate::SETTLED;
use crate::{
    ac, noise, thermal_voltage, Ac, Bind, Build, Dc, Device, DeviceError, History, Lin, Node,
    NoiseSource, Nonlinear, Quantity, Reactive, Step, Tran, Unknowns, GMIN,
};
use spice_mna::{Block, System};
use spice_netlist::{Element, Model};

/// The junction of a diode, scaled for its area and multiplier: its current
/// as a function of its voltage `v` from anode to cathode (see the module
/// documentation). A series resistance `RS` is a separate resistor, stamped
/// by the caller.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Diode {
    /// Saturation current, A (positive).
    pub is: f64,
    /// Emission coefficient (positive).
    pub n: f64,
    /// Thermal voltage, V ([`thermal_voltage`] at 27 °C).
    pub vt: f64,
    /// The conductance across the junction, S: [`GMIN`] unless `.options
    /// gmin` changes it.
    pub gmin: f64,
    pub recombination: Option<Recombination>,
    pub breakdown: Option<Breakdown>,
    /// Forward high-injection knee current, A; 0 for none.
    pub ikf: f64,
    /// Reverse high-injection knee current, A; 0 for none.
    pub ikr: f64,
}

/// The recombination current `isr (exp(v / (nr vt)) - 1) ((1 - v / vj)^2 +
/// 0.005)^(m / 2)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Recombination {
    pub isr: f64,
    /// `NR vt`, V.
    pub vtr: f64,
    pub vj: f64,
    pub m: f64,
}

impl Recombination {
    /// The current and its derivative at `v`.
    fn eval(&self, v: f64) -> (f64, f64) {
        let vtr = self.vtr;
        let (i, g) = (
            self.isr * (v / vtr).exp_m1(),
            self.isr * (v / vtr).exp() / vtr,
        );
        let u = 1.0 - v / self.vj;
        let t = u * u + 0.005;
        let f = t.powf(self.m / 2.0);
        let df = -self.m * u / (self.vj * t) * f;
        (i * f, g * f + i * df)
    }
}

/// Reverse breakdown: `-is exp(-(v + vb) / vtb)` for `v < -vb`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Breakdown {
    /// Where the breakdown exponential reaches `-is`, V (see
    /// [`Breakdown::matched`]).
    pub vb: f64,
    /// `NBV vt`, V.
    pub vtb: f64,
}

impl Breakdown {
    /// The breakdown of a junction with saturation current `is` that
    /// carries `ibv` at `-bv`, at thermal voltage `vt`, as ngspice matches the two regions: it solves
    /// `ibv = is (exp((bv - vb) / vtb) - 1 + vb / vt)` for `vb`, and takes
    /// `vb = bv` when `ibv` is below `is bv / vt`.
    pub fn matched(bv: f64, ibv: f64, nbv: f64, is: f64, vt: f64) -> Breakdown {
        let vtb = nbv * vt;
        let mut vb = bv;
        if ibv >= is * bv / vt {
            vb = bv - vtb * (1.0 + ibv / is).ln();
            for _ in 0..25 {
                let next = bv - vtb * (ibv / is + 1.0 - vb / vt).ln();
                let done = (next - vb).abs() <= 1e-15 * bv;
                vb = next;
                if done {
                    break;
                }
            }
        }
        Breakdown { vb, vtb }
    }
}

impl Diode {
    /// An ideal junction: no recombination, breakdown or high injection.
    pub fn new(is: f64, n: f64) -> Diode {
        Diode {
            is,
            n,
            vt: thermal_voltage(),
            recombination: None,
            breakdown: None,
            ikf: 0.0,
            ikr: 0.0,
            gmin: GMIN,
        }
    }

    /// `N vt`, V.
    pub fn vte(&self) -> f64 {
        self.n * self.vt
    }

    /// The voltage above which the junction current's curvature makes an
    /// undamped Newton step overshoot (SPICE's `vcrit`): `vte ln(vte / (sqrt
    /// 2 IS))`. Also the starting junction voltage for a DC operating point,
    /// as in SPICE.
    pub fn vcrit(&self) -> f64 {
        let vte = self.vte();
        vte * (vte / (std::f64::consts::SQRT_2 * self.is)).ln()
    }

    /// Junction current and its derivative (the small-signal conductance),
    /// both including `gmin`, at junction voltage `v`. Either is infinite
    /// if `exp` overflows; callers keep `v` bounded with [`Diode::limit`].
    pub fn eval(&self, v: f64) -> (f64, f64) {
        let vte = self.vte();
        // ngspice leaves currents this small out of high injection.
        const KNEE_FLOOR: f64 = 1e-18;
        let (i, g) = if v >= -3.0 * vte {
            let arg = v / vte;
            let (mut i, mut g) = (self.is * arg.exp_m1(), self.is * arg.exp() / vte);
            if let Some(r) = &self.recombination {
                let (ir, gr) = r.eval(v);
                i += ir;
                g += gr;
            }
            if self.ikf > 0.0 && i > KNEE_FLOOR {
                knee(i, g, self.ikf)
            } else {
                (i, g)
            }
        } else {
            let (mut i, g) = match self.breakdown {
                Some(b) if v < -b.vb => {
                    let e = (-(b.vb + v) / b.vtb).exp();
                    (-self.is * e, self.is * e / b.vtb)
                }
                _ => {
                    let arg = (3.0 * vte / (v * std::f64::consts::E)).powi(3);
                    (-self.is * (1.0 + arg), self.is * 3.0 * arg / v)
                }
            };
            if let Some(r) = &self.recombination {
                i += r.eval(-3.0 * vte).0;
            }
            if self.ikr > 0.0 && i < -KNEE_FLOOR {
                let (i, g) = knee(-i, g, self.ikr);
                (-i, g)
            } else {
                (i, g)
            }
        };
        (i + self.gmin * v, g + self.gmin)
    }

    /// Junction voltage limiting: the shared `pnjlim` ([`pnjlim`]) with
    /// `N vt` and [`Diode::vcrit`]; near and beyond breakdown, on the
    /// voltage past it instead, with `NBV vt`. Returns the voltage to
    /// evaluate the junction at, and whether it was limited (an iteration
    /// that limits has not converged).
    pub fn limit(&self, vnew: f64, vold: f64) -> (f64, bool) {
        match self.breakdown {
            Some(b) if vnew < (10.0 * b.vtb - b.vb).min(0.0) => {
                let (past, limited) = pnjlim(-(vnew + b.vb), -(vold + b.vb), b.vtb, self.vcrit());
                if limited {
                    (-(past + b.vb), true)
                } else {
                    (vnew, false)
                }
            }
            _ => pnjlim(vnew, vold, self.vte(), self.vcrit()),
        }
    }

    /// Stamp the junction from `anode` to `cathode`, linearized at junction
    /// voltage `v`: a conductance `g` in parallel with a current source of
    /// `i - g v`, so the stamped current is exact at `v` and tangent there.
    pub fn stamp(&self, sys: &mut System, anode: Option<usize>, cathode: Option<usize>, v: f64) {
        stamp(sys, anode, cathode, v, self.eval(v));
    }
}

/// See [`Diode::stamp`], where the junction gives `(i, g)` at `v`.
fn stamp(
    sys: &mut System,
    anode: Option<usize>,
    cathode: Option<usize>,
    v: f64,
    (i, g): (f64, f64),
) {
    sys.conductance(anode, cathode, g);
    sys.current(anode, cathode, i - g * v);
}

/// High injection on a current `i > 0` with derivative `g` and knee current
/// `ik`: `i / (1 + sqrt(i / ik))` and its derivative.
fn knee(i: f64, g: f64, ik: f64) -> (f64, f64) {
    let s = (i / ik).sqrt();
    (i / (1.0 + s), g * (1.0 + 0.5 * s) / ((1.0 + s) * (1.0 + s)))
}

/// `.model <name> D(...)`, with ngspice's defaults for omitted values (see
/// the module documentation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiodeModel {
    /// Saturation current, A.
    pub is: f64,
    /// Emission coefficient.
    pub n: f64,
    /// Series resistance, ohms; 0 for none.
    pub rs: f64,
    /// Zero-bias junction capacitance, F.
    pub cjo: f64,
    /// Junction potential, V.
    pub vj: f64,
    /// Grading coefficient.
    pub m: f64,
    /// Forward-bias depletion capacitance coefficient.
    pub fc: f64,
    /// Transit time, s.
    pub tt: f64,
    /// Breakdown voltage, V, if the diode breaks down.
    pub bv: Option<f64>,
    /// Current at the breakdown voltage, A.
    pub ibv: f64,
    /// Breakdown emission coefficient; `n` if `None`.
    pub nbv: Option<f64>,
    /// High-injection knee currents, A; 0 for none.
    pub ikf: f64,
    pub ikr: f64,
    /// Recombination saturation current, A; 0 for none.
    pub isr: f64,
    /// Recombination emission coefficient.
    pub nr: f64,
    /// The parameters' temperature, K; `None` for `.options tnom`.
    pub tnom: Option<f64>,
    /// Activation energy, eV. Default 1.11. Non-negative.
    pub eg: f64,
    /// Saturation current temperature exponent. Default 3.
    pub xti: f64,
    /// Temperature coefficients of `RS`, 1/K and 1/K². Default 0.
    pub trs1: f64,
    pub trs2: f64,
}

impl Default for DiodeModel {
    fn default() -> DiodeModel {
        DiodeModel {
            is: 1e-14,
            n: 1.0,
            rs: 0.0,
            cjo: 0.0,
            vj: 1.0,
            m: 0.5,
            fc: 0.5,
            tt: 0.0,
            bv: None,
            ibv: 1e-3,
            nbv: None,
            ikf: 0.0,
            ikr: 0.0,
            isr: 0.0,
            nr: 2.0,
            tnom: None,
            eg: 1.11,
            xti: 3.0,
            trs1: 0.0,
            trs2: 0.0,
        }
    }
}

impl DiodeModel {
    /// The model's parameters, each checked, with defaults for the rest.
    pub fn from_model(m: &Model) -> Result<DiodeModel, DeviceError> {
        let mut d = DiodeModel::default();
        let bad = |msg: String| Err(DeviceError::at(m.line, msg));
        for (p, v) in &m.params {
            let v = *v;
            match p.as_str() {
                "is" if v > 0.0 => d.is = v,
                "n" if v > 0.0 => d.n = v,
                "vj" | "pb" if v > 0.0 => d.vj = v,
                "bv" if v > 0.0 => d.bv = Some(v),
                "ibv" | "ib" if v > 0.0 => d.ibv = v,
                "nbv" | "nz" if v > 0.0 => d.nbv = Some(v),
                "nr" if v > 0.0 => d.nr = v,
                "rs" if v >= 0.0 => d.rs = v,
                "tnom" | "tref" if kelvin(v).is_some() => d.tnom = kelvin(v),
                "eg" if v >= 0.0 => d.eg = v,
                "xti" => d.xti = v,
                "trs" | "trs1" => d.trs1 = v,
                "trs2" => d.trs2 = v,
                "cjo" | "cj0" | "cj" if v >= 0.0 => d.cjo = v,
                "tt" if v >= 0.0 => d.tt = v,
                "ikf" | "ik" if v >= 0.0 => d.ikf = v,
                "ikr" if v >= 0.0 => d.ikr = v,
                "isr" if v >= 0.0 => d.isr = v,
                "m" | "mj" if (0.0..1.0).contains(&v) => d.m = v,
                "fc" if (0.0..1.0).contains(&v) => d.fc = v,
                "is" | "n" | "vj" | "pb" | "bv" | "ibv" | "ib" | "nbv" | "nz" | "nr" => {
                    return bad(format!("{p} must be positive"))
                }
                "tnom" | "tref" => return bad(format!("{p} must be above absolute zero")),
                "rs" | "eg" | "cjo" | "cj0" | "cj" | "tt" | "ikf" | "ik" | "ikr" | "isr" => {
                    return bad(format!("{p} must not be negative"))
                }
                "m" | "mj" | "fc" => return bad(format!("{p} must be at least 0 and below 1")),
                _ => {
                    return bad(format!(
                        "diode model parameter {p:?} is not supported (IS, N, RS, CJO, VJ, M, \
                         FC, TT, BV, IBV, NBV, IKF, IKR, ISR, NR, TNOM, EG, XTI, \
                         TRS1, TRS2)"
                    ))
                }
            }
        }
        Ok(d)
    }

    /// The model with its parameters at the device's temperature, or why
    /// they have no valid value there.
    pub fn at_temperature(&self, temps: &Temps) -> Result<DiodeModel, String> {
        let growth = |n: f64| (temps.ln_saturation(self.eg, self.xti) / n).exp();
        let isr = self.isr * growth(self.nr);
        // The potential of a junction that uses it nowhere may be anything.
        let vj = if self.cjo > 0.0 || self.isr > 0.0 {
            temps.positive("VJ", temps.potential(self.vj))?
        } else {
            self.vj
        };
        Ok(DiodeModel {
            is: temps.positive("IS", self.is * growth(self.n))?,
            rs: temps.resistance("RS", self.rs, self.trs1, self.trs2)?,
            isr: if self.isr > 0.0 {
                temps.positive("ISR", isr)?
            } else {
                0.0
            },
            vj,
            cjo: temps.depletion("the junction", self.depletion(1.0))?.cj,
            ..*self
        })
    }

    /// The junction of `m` parallel diodes of this model with area factor
    /// `area`, at thermal voltage `vt`.
    pub fn junction(&self, area: f64, m: f64, vt: f64) -> Diode {
        let scale = area * m;
        let is = self.is * scale;
        Diode {
            is,
            n: self.n,
            vt,
            recombination: (self.isr > 0.0).then_some(Recombination {
                isr: self.isr * scale,
                vtr: self.nr * vt,
                vj: self.vj,
                m: self.m,
            }),
            breakdown: self
                .bv
                .map(|bv| Breakdown::matched(bv, self.ibv * m, self.nbv.unwrap_or(self.n), is, vt)),
            ikf: self.ikf * scale,
            ikr: self.ikr * scale,
            gmin: GMIN,
        }
    }

    /// The depletion charge of junctions of total area factor `scale`.
    pub fn depletion(&self, scale: f64) -> Depletion {
        Depletion::new(self.cjo * scale, self.vj, self.m, self.fc)
    }
}

/// Check a `.model ... D(...)` card.
pub fn check_model(_name: &str, m: &Model) -> Result<(), DeviceError> {
    DiodeModel::from_model(m).map(|_| ())
}

/// A diode instance: an optional series resistance from `anode` to
/// `junction`, then the junction from `junction` to `cathode`.
pub struct DiodeDevice {
    /// The anode's, to the junction.
    leads: [Lead; 1],
    cathode: Node,
    /// The junction's own.
    ends: [Node; 2],
    model: Diode,
    depletion: Depletion,
    recent: Recent<Junction, 1>,
    /// Transit time, s.
    tt: f64,
    /// Whether a DC solution starts with the junction off.
    off: bool,
    /// `ic=`, V.
    ic: Option<f64>,
}

/// What the junction gives at one voltage: its current and conductance, and the
/// charge and capacitance if they were asked for.
#[derive(Clone, Copy)]
struct Junction {
    current: (f64, f64),
    charge: Option<(f64, f64)>,
}

impl Tangent<1> for Junction {
    fn follow(&self, [from]: [f64; 1], [to]: [f64; 1]) -> Option<Junction> {
        let along = |(y, dy): (f64, f64)| (y + dy * (to - from), dy);
        Some(Junction {
            current: along(self.current),
            charge: self.charge.map(along),
        })
    }
}

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    let mut x = Extras::new(e, 0);
    let (area, m, off) = (x.area()?, x.multiplier()?, x.flag("off"));
    let (mname, model) = b
        .model(e)
        .ok_or_else(|| DeviceError::at(e.line, format!("{}: no model", e.name)))?;
    if model.kind != "d" {
        return Err(DeviceError::at(
            e.line,
            format!(
                "{}: model {mname} is a {} model, not a diode (D) model",
                e.name,
                model.kind.to_ascii_uppercase()
            ),
        ));
    }
    let p = DiodeModel::from_model(model)?;
    let temps = b.temperatures(&mut x, p.tnom)?;
    x.finish()?;
    let p = p
        .at_temperature(&temps)
        .map_err(|why| DeviceError::at(e.line, format!("{}: {why}", e.name)))?;
    Ok(Box::new(DiodeDevice {
        leads: [Lead::new(
            b.node(&e.card.nodes[0]),
            if p.rs > 0.0 { area * m / p.rs } else { 0.0 },
            format!(
                "the internal node of {} (between its series resistance and junction)",
                e.name
            ),
        )],
        cathode: b.node(&e.card.nodes[1]),
        ends: [None; 2],
        model: Diode {
            gmin: b.gmin(),
            ..p.junction(area, m, temps.vt())
        },
        depletion: p.depletion(area * m),
        recent: Recent::default(),
        tt: p.tt,
        off,
        ic: e.card.ic.first().copied(),
    }))
}

impl DiodeDevice {
    /// The junction's own, behind the series resistance.
    fn anode(&self) -> Node {
        self.leads[0].inner()
    }

    /// The junction voltage in solution `x`.
    fn vj(&self, x: &[f64]) -> f64 {
        voltage(x, self.anode(), self.cathode)
    }

    /// The junction at voltage `v`, with its charge if that is `needed`.
    fn at(&self, v: f64, needed: bool) -> Junction {
        let eval = |[v]: [f64; 1]| {
            let (i, g) = self.model.eval(v);
            let charge = needed.then(|| {
                let (q, c) = self.depletion.eval(v);
                if self.tt == 0.0 {
                    (q, c)
                } else {
                    (q + self.tt * i, c + self.tt * g)
                }
            });
            Junction {
                current: (i, g),
                charge,
            }
        };
        let enough = |j: &Junction| !needed || j.charge.is_some();
        self.recent.at([v], enough, eval, |j| *j)
    }

    /// The junction's charge and capacitance at junction voltage `v`.
    fn charge(&self, v: f64) -> (f64, f64) {
        self.at(v, true).charge.expect("it was asked for")
    }

    fn stores_charge(&self) -> bool {
        self.tt != 0.0 || self.depletion.cj != 0.0
    }

    /// The current of the junction's charge over `step`, at junction voltage
    /// `v`.
    fn charge_branch(
        &self,
        v: f64,
        step: &Step,
        hist: &[History],
    ) -> Branch<impl Iterator<Item = (Node, Node, f64, f64)> + Clone> {
        let (q, cap) = self.charge(v);
        let (a, c) = step.derivative(&hist[0]);
        Branch {
            from: self.anode(),
            to: self.cathode,
            sign: 1.0,
            amps: a * q + c,
            controls: std::iter::once((self.anode(), self.cathode, v, a * cap)),
        }
    }
}

impl Device for DiodeDevice {
    fn unknowns(&self) -> Unknowns {
        series::unknowns(&self.leads)
    }

    fn bind(&mut self, b: &Bind) -> Result<(), DeviceError> {
        series::bind(&mut self.leads, b.internal);
        self.ends = [self.anode(), self.cathode];
        Ok(())
    }

    fn dc_linear(&self, _dc: &Dc, out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        series::linear(&self.leads, out);
        Ok(())
    }

    fn nonlinear(&self) -> Option<&dyn Nonlinear> {
        Some(self)
    }

    fn load_ac(&self, sys: &mut System, ac: &Ac) {
        let v = self.vj(ac.x_op);
        series::load_ac(&self.leads, sys, ac);
        ac::conductance(sys, ac.n, self.anode(), self.cathode, self.model.eval(v).1);
        let cap = self.charge(v).1;
        if cap != 0.0 {
            ac::susceptance(sys, ac.n, self.anode(), self.cathode, ac.omega * cap);
        }
    }

    fn noise(&self, ac: &Ac) -> Option<Vec<NoiseSource>> {
        let (i, _) = self.model.eval(self.vj(ac.x_op));
        let mut out = vec![noise::shot(self.anode(), self.cathode, i)];
        out.extend(series::noise(&self.leads, self.model.vt));
        Some(out)
    }

    fn steady(&self) -> bool {
        true
    }

    fn tran_linear(&self, _: &Step, _: &[History], out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        series::linear(&self.leads, out);
        Ok(())
    }

    fn breakpoints(&self, _tran: &Tran) -> Result<Vec<f64>, DeviceError> {
        Ok(Vec::new())
    }

    fn reactive(&self) -> Option<&dyn Reactive> {
        self.stores_charge().then_some(self as &dyn Reactive)
    }

    fn uic_unknowns(&self, x: &mut [f64]) {
        series::at_terminals(&self.leads, x);
    }
}

impl Nonlinear for DiodeDevice {
    fn eval_points(&self) -> usize {
        1
    }

    fn dc_start(&self, eval: &mut [f64]) {
        eval[0] = if self.off { 0.0 } else { self.model.vcrit() };
    }

    fn eval_from(&self, x: &[f64], _hist: &[History], eval: &mut [f64]) {
        eval[0] = self.vj(x);
    }

    fn uic_start(&self, x: &[f64], hist: &[History], eval: &mut [f64]) {
        self.eval_from(x, hist, eval);
        if let Some(vd) = self.ic {
            eval[0] = vd;
        }
    }

    fn limit(&self, x: &[f64], eval: &mut [f64]) -> bool {
        let (next, limited) = self.model.limit(self.vj(x), eval[0]);
        eval[0] = next;
        limited
    }

    fn settled(&self, at: &[f64], now: &[f64]) -> bool {
        (at[0] - now[0]).abs() <= SETTLED
    }

    fn allow_tangents(&self, volts: f64) {
        self.recent.allow(volts);
    }

    fn moves(&self, x: &[f64], eval: &mut [f64]) -> bool {
        let moves = !self.settled(eval, &[self.vj(x)]);
        if moves {
            self.limit(x, eval);
        }
        moves
    }

    fn ends(&self) -> Option<&[Node]> {
        Some(&self.ends)
    }

    fn load_block(&self, eval: &[f64], charges: Option<(&Step, &[History])>, block: &mut Block) {
        let v = eval[0];
        let junction = self.at(v, self.stores_charge());
        let (mut i, mut g) = junction.current;
        if let (Some((step, hist)), Some((q, cap))) = (charges, junction.charge) {
            let (a, c) = step.derivative(&hist[0]);
            i += a * q + c;
            g += a * cap;
        }
        block.current((0, 1), 1.0, i, std::iter::once((0, 1, v, g)));
    }

    fn load(&self, sys: &mut System, eval: &[f64]) {
        let (v, anode) = (eval[0], self.anode());
        let (i, g) = self.at(v, self.stores_charge()).current;
        stamp(sys, anode, self.cathode, v, (i, g));
    }

    fn currents(&self, x: &[f64], add: &mut dyn FnMut(Node, f64, f64)) {
        let v = |n: Node| n.map_or(0.0, |i| x[i]);
        let (i, g) = self.at(self.vj(x), self.stores_charge()).current;
        let rounding = g * (v(self.anode()).abs() + v(self.cathode).abs());
        add(self.anode(), i, rounding);
        add(self.cathode, -i, rounding);
    }

    fn load_charges(&self, sys: &mut System, eval: &[f64], step: &Step, hist: &[History]) {
        self.charge_branch(eval[0], step, hist).stamp(sys);
    }

    fn charge_currents(
        &self,
        x: &[f64],
        step: &Step,
        hist: &[History],
        add: &mut dyn FnMut(Node, f64, f64),
    ) {
        self.charge_branch(self.vj(x), step, hist).report(x, add);
    }
}

/// The state is the junction's charge.
impl Reactive for DiodeDevice {
    fn states(&self) -> &'static [Quantity] {
        &[Quantity::Charge]
    }

    fn state(&self, _j: usize, x: &[f64]) -> f64 {
        self.charge(self.vj(x)).0
    }

    /// From the voltages of [`Nonlinear::uic_start`], so that the charges
    /// start from `ic=`.
    fn uic_init(&self, x: &[f64], hist: &mut [History]) {
        let mut v = [0.0];
        self.uic_start(x, &[], &mut v);
        hist[0] = History {
            y: self.charge(v[0]).0,
            ..History::default()
        };
    }

    fn tran_accept(&self, x: &[f64], step: &Step, hist: &mut [History]) {
        hist[0] = step.advance(&hist[0], self.state(0, x));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BOLTZMANN, CHARGE};

    #[test]
    fn diode_conductance_is_the_derivative() {
        let d = Diode::new(1e-14, 1.5);
        // -3 N vt is about -0.116 V here: both sides of it are covered.
        for v in [-5.0, -0.5, -0.2, -0.1, 0.0, 0.3, 0.6, 0.9] {
            let (_, g) = d.eval(v);
            let dv = 1e-6;
            let fd = (d.eval(v + dv).0 - d.eval(v - dv).0) / (2.0 * dv);
            assert!((g - fd).abs() <= 1e-6 * g, "v={v}: {g} vs {fd}");
        }
        // Reverse bias, without GMIN, to see the junction's own part.
        let junction = |v: f64| {
            let (i, g) = d.eval(v);
            (i - GMIN * v, g - GMIN)
        };
        for v in [-0.5, -0.2, -0.13] {
            let (_, g) = junction(v);
            // -5 V is checked against the closed form below instead: there
            // the slope is too small for a finite difference to resolve.
            // A wide step: the current hardly changes, so rounding dominates
            // a narrow one, and the truncation error is O((dv / v)^2).
            let dv = 1e-4;
            let fd = (junction(v + dv).0 - junction(v - dv).0) / (2.0 * dv);
            assert!((g - fd).abs() <= 1e-5 * g, "v={v}: {g} vs {fd}");
        }
        // The two formulas meet at -3 N vt in value and slope.
        let vb = -3.0 * d.vte();
        let (below, above) = (junction(vb * (1.0 + 1e-12)), junction(vb * (1.0 - 1e-12)));
        assert!(
            (below.0 - above.0).abs() <= 1e-10 * above.0.abs(),
            "{below:?} {above:?}"
        );
        assert!(
            (below.1 - above.1).abs() <= 1e-10 * above.1,
            "{below:?} {above:?}"
        );
        // ngspice's reverse formula, with gmin as part of the model.
        let (i, g) = d.eval(-5.0);
        let arg = (3.0 * d.vte() / (-5.0 * std::f64::consts::E)).powi(3);
        assert!((i - (-1e-14 * (1.0 + arg) - 5.0 * GMIN)).abs() < 1e-27);
        assert!((g - (1e-14 * 3.0 * arg / -5.0 + GMIN)).abs() < 1e-24);
        // It approaches -IS deep in reverse bias, and is not the exponential.
        assert!((i + 5.0 * GMIN + 1e-14).abs() < 1e-20);
        let (i, _) = junction(-0.2);
        let shockley = 1e-14 * (-0.2 / d.vte()).exp_m1();
        assert!(
            (i - shockley).abs() > 1e-4 * shockley.abs(),
            "{i} {shockley}"
        );
    }

    #[test]
    fn junction_limiting() {
        let d = Diode::new(1e-14, 1.0);
        let (vte, vcrit) = (d.vte(), d.vcrit());
        assert!((0.7..0.8).contains(&vcrit), "{vcrit}");
        // Below vcrit, or a small step: unchanged.
        assert_eq!(d.limit(0.5, 0.0), (0.5, false));
        assert_eq!(d.limit(-0.5, 0.7), (-0.5, false));
        // A big reverse step from forward bias: no lower than -vold - 1.
        assert_eq!(d.limit(-50.0, 0.7), (-1.7, true));
        assert_eq!(d.limit(vcrit + vte, vcrit), (vcrit + vte, false));
        // A big forward step from a forward-biased junction: logarithmic.
        let (v, limited) = d.limit(100.0, 0.8);
        assert!(limited);
        assert!((v - (0.8 + vte * (1.0 + 99.2 / vte).ln())).abs() < 1e-15);
        assert!(v < 1.1);
        // From reverse bias: vte ln(vnew / vte).
        let (v, limited) = d.limit(100.0, -1.0);
        assert!(limited && (v - vte * (100.0 / vte).ln()).abs() < 1e-15);
        // An IS so large that vcrit is negative: no log of a non-positive
        // voltage, at 0 or below.
        let big = Diode::new(0.1, 1.0);
        assert!(big.vcrit() < 0.0);
        for vnew in [-0.01, 0.0] {
            let (v, limited) = big.limit(vnew, -0.1);
            assert!(v.is_finite() && v == vnew && !limited, "{vnew}: {v}");
        }
    }

    fn parse(body: &str) -> spice_netlist::Netlist {
        spice_netlist::parse(&format!("t\n{body}\n.end\n")).unwrap()
    }

    #[test]
    fn model_parameters_are_checked() {
        let m = |p: &str| parse(&format!(".model dm D{p}")).models["dm"].clone();
        assert_eq!(
            DiodeModel::from_model(&m("(IS=2.52n RS=0.568 N=1.752)")).unwrap(),
            DiodeModel {
                is: 2.52e-9,
                n: 1.752,
                rs: 0.568,
                ..DiodeModel::default()
            }
        );
        assert_eq!(
            DiodeModel::from_model(&m(
                "(CJ0=2p PB=0.7 MJ=0.4 FC=0.6 TT=5n BV=6 IB=2m NZ=1.5 IK=0.1 IKR=0.2 ISR=1n NR=3)"
            ))
            .unwrap(),
            DiodeModel {
                cjo: 2e-12,
                vj: 0.7,
                m: 0.4,
                fc: 0.6,
                tt: 5e-9,
                bv: Some(6.0),
                ibv: 2e-3,
                nbv: Some(1.5),
                ikf: 0.1,
                ikr: 0.2,
                isr: 1e-9,
                nr: 3.0,
                ..DiodeModel::default()
            }
        );
        for p in [
            "(JSW=1p)",
            "(IS=0)",
            "(N=-1)",
            "(RS=-1)",
            "(CJO=-1p)",
            "(VJ=0)",
            "(M=1)",
            "(FC=1)",
            "(TT=-1)",
            "(BV=0)",
            "(IKF=-1)",
            "(EG=-1)",
            "(TNOM=-274)",
        ] {
            let e = DiodeModel::from_model(&m(p)).unwrap_err();
            assert!(
                matches!(e, DeviceError::Netlist { line: 2, .. }),
                "{p}: {e}"
            );
        }
    }

    #[test]
    fn bad_extras_and_a_wrong_model_type_are_refused() {
        for body in [
            "D1 a 0 dm 0\n.model dm D",
            "D1 a 0 qm\n.model qm NPN",
            "D1 a 0 dm on\n.model dm D",
            "D1 a 0 dm pj=1\n.model dm D",
        ] {
            let n = parse(body);
            let node = |_: &str| Some(0);
            let b = Build::new(&n, &node);
            let e = build(&n.elements[0], &b).err().expect(body);
            assert!(
                matches!(e, DeviceError::Netlist { line: 2, .. }),
                "{body}: {e}"
            );
        }
    }

    #[test]
    fn uic_starts_from_ic_then_from_the_initial_solution() {
        // Terminals at va = 0.4, vk = 0.1, internal nodes at their terminals.
        let start = |line: &str| {
            let b = crate::testing::bench(line);
            let mut x = vec![0.0; b.n];
            x[..3].copy_from_slice(&[0.4, 0.1, 9.0]);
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
        close(start("D1 a k dm\nR1 z 0 1\n.model dm D(RS=1)"), &[0.3]);
        close(start("D1 a k dm ic=0.6\nR1 z 0 1\n.model dm D"), &[0.6]);
    }

    #[test]
    fn temperature_scales_is_and_rs() {
        let m = parse(".model dm D(IS=1e-14 N=1.5 RS=10 EG=0.69 XTI=2 TNOM=50 TRS=1m TRS2=10u)");
        let nominal = DiodeModel::from_model(&m.models["dm"]).unwrap();
        let tnom = nominal.tnom.unwrap();
        assert_eq!(tnom, 323.15);
        assert_eq!(
            nominal.at_temperature(&Temps { t: tnom, tnom }),
            Ok(nominal)
        );
        let t = 373.15;
        let p = nominal.at_temperature(&Temps { t, tnom }).unwrap();
        let vt = |t: f64| BOLTZMANN * t / CHARGE;
        let want = 1e-14
            * (0.69 / 1.5 * (1.0 / vt(tnom) - 1.0 / vt(t))).exp()
            * (t / tnom).powf(2.0 / 1.5);
        assert!((p.is - want).abs() < 1e-12 * want, "{} vs {want}", p.is);
        assert!((p.rs - 10.75).abs() < 1e-12, "{}", p.rs);
        // Where RS would be negative, or IS vanishes, there is no model.
        for t in [Temps { t: 1.0, tnom }, Temps { t: 1e-3, tnom }] {
            assert!(nominal.at_temperature(&t).is_err());
        }
    }
    /// A junction with every effect on.
    fn full() -> DiodeModel {
        DiodeModel {
            is: 1e-13,
            n: 1.1,
            isr: 1e-10,
            nr: 2.2,
            vj: 0.8,
            m: 0.4,
            bv: Some(5.0),
            ibv: 1e-3,
            nbv: Some(1.3),
            ikf: 1e-3,
            ikr: 1e-4,
            cjo: 3e-12,
            tt: 2e-9,
            ..DiodeModel::default()
        }
    }

    #[test]
    fn every_region_has_the_derivative_as_its_conductance() {
        let d = full().junction(1.5, 2.0, thermal_voltage());
        // Forward (below and above the knee), across zero, reverse, and
        // breakdown (below and above its knee).
        for v in [0.9, 0.7, 0.4, 0.1, 0.0, -0.05, -5.0, -5.1, -5.3] {
            let g = d.eval(v).1;
            let h = 1e-6;
            let fd = (d.eval(v + h).0 - d.eval(v - h).0) / (2.0 * h);
            assert!((g - fd).abs() <= 2e-6 * g, "v={v}: {g:e} vs {fd:e}");
        }
        // The current is continuous where the formulas change (with IKR,
        // which ngspice switches on at -3 N vt, it steps there).
        let d = DiodeModel { ikr: 0.0, ..full() }.junction(1.5, 2.0, thermal_voltage());
        let b = d.breakdown.unwrap();
        for v in [-3.0 * d.vte(), -b.vb] {
            let (lo, hi) = (d.eval(v - 1e-12).0, d.eval(v + 1e-12).0);
            assert!((lo - hi).abs() < 1e-6 * hi.abs(), "v={v}: {lo:e} {hi:e}");
        }
    }

    #[test]
    fn breakdown_carries_ibv_at_bv() {
        let d = DiodeModel {
            bv: Some(5.1),
            ibv: 5e-3,
            ..DiodeModel::default()
        }
        .junction(1.0, 1.0, thermal_voltage());
        // ngspice's matching condition leaves IS (vb / vt - 1), about 1e-12.
        let (i, _) = d.eval(-5.1);
        assert!((i + 5e-3).abs() < 1e-10, "{i:e}");
        // IBV below IS BV / vt: the breakdown starts at BV itself.
        assert_eq!(
            Breakdown::matched(5.0, 1e-15, 1.0, 1e-14, thermal_voltage()).vb,
            5.0
        );
    }

    #[test]
    fn high_injection_and_recombination_limits() {
        let vt = thermal_voltage();
        // Far above IKF the current goes as sqrt(IS IKF) exp(v / 2 vt).
        let hi = DiodeModel {
            ikf: 1e-6,
            ..DiodeModel::default()
        }
        .junction(1.0, 1.0, thermal_voltage());
        let want = (1e-14f64 * 1e-6).sqrt() * (0.9 / (2.0 * vt)).exp();
        let got = hi.eval(0.9).0;
        assert!((got / want - 1.0).abs() < 1e-2, "{got:e} vs {want:e}");
        // ISR adds its own exponential, times ((1 - v)^2 + 0.005)^(1/4).
        let rec = DiodeModel {
            isr: 1e-11,
            ..DiodeModel::default()
        }
        .junction(1.0, 1.0, thermal_voltage());
        let extra = rec.eval(0.3).0 - Diode::new(1e-14, 1.0).eval(0.3).0;
        let want = 1e-11 * (0.3 / (2.0 * vt)).exp_m1() * (0.49f64 + 0.005).powf(0.25);
        assert!((extra / want - 1.0).abs() < 1e-12, "{extra:e} vs {want:e}");
    }

    #[test]
    fn limiting_mirrors_around_breakdown() {
        let d = full().junction(1.0, 1.0, thermal_voltage());
        let b = d.breakdown.unwrap();
        // A step far past breakdown comes back to just past it, as a forward
        // one does above vcrit.
        let (v, limited) = d.limit(-50.0, -(b.vb + 0.8));
        assert!(limited && v < -(b.vb + 0.8) && v > -b.vb - 1.5, "{v}");
        let (v, limited) = d.limit(-50.0, 0.0);
        assert!(limited && v < -b.vb && v > -b.vb - 1.5, "{v}");
        // A small step, and one in ordinary reverse bias, are left alone.
        assert_eq!(d.limit(-5.0, -5.01), (-5.0, false));
        assert_eq!(d.limit(-2.0, -1.0), (-2.0, false));
    }

    #[test]
    fn off_and_the_multiplier() {
        let b = crate::testing::bench(
            "D1 a 0 dm off\nD2 a 0 dm 2 m=3\nD3 a 0 dm area=6\n.model dm D(RS=6 CJO=1p TT=1n)",
        );
        let start = |i: usize| {
            let mut eval = [f64::NAN];
            b.devices[i].nonlinear().unwrap().dc_start(&mut eval);
            eval[0]
        };
        assert_eq!(start(0), 0.0);
        assert!(start(1) > 0.6);
        // Without breakdown, area and m scale everything alike.
        let x = [0.7, 0.65, 0.65, 0.65];
        let of = |i: usize| {
            let d = &b.devices[i];
            let mut i_j = Vec::new();
            d.nonlinear()
                .unwrap()
                .currents(&x, &mut |_, i, _| i_j.push(i));
            let mut lin = Vec::new();
            d.dc_linear(
                &Dc {
                    mode: crate::DcMode::Op,
                },
                &mut lin,
            )
            .unwrap();
            let Lin::G { g, .. } = lin[0] else { panic!() };
            (i_j[0], d.reactive().unwrap().state(0, &x), g)
        };
        assert_eq!(of(1), of(2));
        let (one, six) = (of(0), of(1));
        for (a, b) in [(one.0, six.0), (one.1, six.1), (one.2, six.2)] {
            // (GMIN is per device, not per copy.)
            assert!((6.0 * a - b).abs() < 1e-8 * b, "{a:e} {b:e}");
        }
    }

    #[test]
    fn the_charge_stamps_its_derivative() {
        let b =
            crate::testing::bench("D1 a k dm 2\n.model dm D(RS=6 CJO=3p TT=2n BV=5 IKF=1m ISR=1n)");
        for x in [[0.7, 0.0, 0.68], [-3.0, 0.1, -3.0], [-5.2, 0.0, -5.0]] {
            crate::testing::assert_charges_consistent(&*b.devices[0], &x);
        }
    }

    #[test]
    fn uic_charge_starts_from_ic() {
        let b = crate::testing::bench("D1 a k dm ic=-3\nR1 z 0 1\n.model dm D(CJO=2p)");
        let mut hist = [History::default()];
        let r = b.devices[0].reactive().unwrap();
        r.uic_init(&[0.0; 3], &mut hist);
        assert_eq!(hist[0].y, r.state(0, &[-3.0, 0.0, 0.0]));
        assert!(hist[0].y < -3e-12, "{:e}", hist[0].y);
    }
}
