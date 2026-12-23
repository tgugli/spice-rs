//! `Qxxx c b e [s] model [ic=vbe[,vce]]` with `.model name NPN(...)` or `PNP(...)`: a
//! bipolar junction transistor, ngspice's Gummel-Poon model without charge
//! storage.
//!
//! Supported input: collector, base and emitter nodes, an optional substrate
//! node, a model name, `ic=`, the voltages a transient run with `uic` starts
//! from (unused otherwise, as in SPICE), and `temp=` or `dtemp=` (the
//! transistor's temperature, °C, or its difference from the circuit's); no
//! area, other parameters or flags (`off`). The model takes, with
//! ngspice-42's defaults:
//!
//! | parameter | meaning | default | allowed |
//! |---|---|---|---|
//! | `IS` | transport saturation current, A | 1e-16 | > 0 |
//! | `BF` | ideal forward beta | 100 | > 0 |
//! | `BR` | ideal reverse beta | 1 | > 0 |
//! | `NF` | forward emission coefficient | 1 | > 0 |
//! | `NR` | reverse emission coefficient | 1 | > 0 |
//! | `VAF` (`VA`) | forward Early voltage, V | infinite | >= 0, 0 = infinite |
//! | `VAR` (`VB`) | reverse Early voltage, V | infinite | >= 0, 0 = infinite |
//! | `IKF` (`IK`) | forward high-injection knee current, A | infinite | >= 0, 0 = infinite |
//! | `IKR` | reverse high-injection knee current, A | infinite | >= 0, 0 = infinite |
//! | `ISE` (`C2`) | B-E leakage saturation current, A | 0 | >= 0 |
//! | `NE` | B-E leakage emission coefficient | 1.5 | > 0 |
//! | `ISC` (`C4`) | B-C leakage saturation current, A | 0 | >= 0 |
//! | `NC` | B-C leakage emission coefficient | 2 | > 0 |
//! | `RB` | base resistance, ohms | 0 | >= 0 |
//! | `RC` | collector resistance, ohms | 0 | >= 0 |
//! | `RE` | emitter resistance, ohms | 0 | >= 0 |
//! | `TNOM` (`TREF`) | the parameters' temperature, °C | `.options tnom` | above absolute zero |
//! | `EG` | energy gap for `IS`, eV | 1.11 | >= 0 |
//! | `XTI` | temperature exponent of `IS` | 3 | any |
//! | `XTB` | temperature exponent of `BF` and `BR` | 0 | any |
//! | `TRB1` (`TRB`), `TRB2` | coefficients of `RB`, 1/K, 1/K² | 0 | 0 only |
//! | `TRC1` (`TRC`), `TRC2` | coefficients of `RC`, 1/K, 1/K² | 0 | any |
//! | `TRE1` (`TRE`), `TRE2` | coefficients of `RE`, 1/K, 1/K² | 0 | any |
//!
//! As in ngspice, an `ISE` or `ISC` above 1e-4 is a multiple of `IS`, not a
//! current. Any other model parameter is refused, including the charge
//! parameters (`CJE`, `CJC`, `TF`, `TR` and the rest) and `RBM`/`IRB`.
//!
//! At temperature `T`, as ngspice's `bjttemp.c` has it (`TLEV=0`), with
//! `f = (T / TNOM - 1) EG / vt + XTI ln(T / TNOM)` and `b = (T /
//! TNOM)^XTB`: `IS` is multiplied by `exp(f)`, `BF` and `BR` by `b`, `ISE`
//! by `exp(f / NE) / b`, `ISC` by `exp(f / NC) / b`, and each resistance by
//! `1 + TR1 (T - TNOM) + TR2 (T - TNOM)²`. `RB` stays
//! constant: with `TRB1` or `TRB2`, ngspice's base resistance depends on the
//! bias, since `RBM` defaults to `RB` at `TNOM` and doesn't follow them. That
//! needs the `RBM` model, so a nonzero `TRB1` or `TRB2` is refused.
//!
//! The model is ngspice-42's `bjtload.c`, written for an NPN with
//! `vbe` and `vbc` the internal junction voltages; a PNP is the same with
//! every voltage and current negated. With `vt` the thermal voltage:
//!
//! - junctions: `ibe1 = IS (exp(vbe / (NF vt)) - 1)`, `ibc1 = IS (exp(vbc /
//!   (NR vt)) - 1)`, and the leakage `ibe2 = ISE (exp(vbe / (NE vt)) - 1) +
//!   GMIN vbe`, `ibc2 = ISC (exp(vbc / (NC vt)) - 1) + GMIN vbc`, each using
//!   ngspice's reverse formula `-I (1 + (3 n vt / (e v))^3)` below `-3 n vt`;
//! - base charge: `q1 = 1 / (1 - vbc / VAF - vbe / VAR)` (Early effect),
//!   `q2 = ibe1 / IKF + ibc1 / IKR` and `qb = q1 (1 + sqrt(1 + 4 q2)) / 2`
//!   (high injection);
//! - currents: collector `ic = (ibe1 - ibc1) / qb - ibc1 / BR - ibc2`, base
//!   `ib = ibe1 / BF + ibe2 + ibc1 / BR + ibc2`, emitter `-(ic + ib)`.
//!
//! `RC`, `RB` and `RE` each add an internal node between the terminal and
//! the transistor (not reported). ngspice's default `GMIN` is across each
//! junction, and also across the substrate junction (from the substrate
//! node, ground if not given, to the internal collector of an NPN or
//! internal base of a PNP, ngspice's default vertical and lateral layouts).
//! ngspice leaves the substrate GMIN out of AC, so a substrate node
//! connected to nothing else makes its AC matrix singular; this keeps it,
//! so that circuit solves (a 1e-12 S difference anywhere else).
//!
//! - DC: Newton-Raphson on `vbe` and `vbc`, starting at `vbe = vcrit`,
//!   `vbc = 0`, each limited with the shared
//!   [`pnjlim`](crate::device::pnjlim) (SPICE3's step, ngspice-42's reverse
//!   floor), using the plain thermal voltage as ngspice's BJT does.
//! - AC: the small-signal conductances at the operating point. No junction
//!   or diffusion capacitance yet.
//! - Noise: shot noise of the collector and base currents, `2 q |i|`,
//!   each to the emitter, and thermal noise of `RC`, `RB` and `RE`. No
//!   flicker noise (`KF`, `AF`).
//! - Transient: as at DC, at each time point, starting from the last
//!   accepted point. No charge storage yet.

use crate::device::{at_terminal, pnjlim, voltage, Extras};
use crate::temperature::{kelvin, Temps};
use crate::{
    ac, noise, thermal_voltage, Ac, Bind, Build, Dc, Device, DeviceError, History, Lin, Node,
    NoiseSource, Nonlinear, Reactive, Step, Tran, Unknowns, GMIN,
};
use spice_mna::System;
use spice_netlist::{Element, Model};

/// NPN or PNP.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Polarity {
    Npn,
    Pnp,
}

impl Polarity {
    /// +1 for NPN, -1 for PNP: ngspice's `BJTtype`.
    pub fn sign(self) -> f64 {
        match self {
            Polarity::Npn => 1.0,
            Polarity::Pnp => -1.0,
        }
    }
}

/// `.model <name> NPN(...)` or `PNP(...)`, with ngspice's defaults for
/// omitted values. Infinite `VAF`, `VAR`, `IKF` and `IKR` are stored as
/// zero inverses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BjtModel {
    pub polarity: Polarity,
    /// Transport saturation current, A.
    pub is: f64,
    pub bf: f64,
    pub br: f64,
    pub nf: f64,
    pub nr: f64,
    /// `1 / VAF`, 1/V; 0 for no forward Early effect.
    pub inv_vaf: f64,
    /// `1 / VAR`, 1/V; 0 for no reverse Early effect.
    pub inv_var: f64,
    /// `1 / IKF`, 1/A; 0 for no forward high injection.
    pub inv_ikf: f64,
    /// `1 / IKR`, 1/A; 0 for no reverse high injection.
    pub inv_ikr: f64,
    /// B-E leakage saturation current, A.
    pub ise: f64,
    pub ne: f64,
    /// B-C leakage saturation current, A.
    pub isc: f64,
    pub nc: f64,
    /// Base, collector and emitter resistances, ohms; 0 for none.
    pub rb: f64,
    pub rc: f64,
    pub re: f64,
    /// The conductance across each junction, S: [`GMIN`] unless `.options
    /// gmin` changes it.
    pub gmin: f64,
    /// Thermal voltage, V, at the temperature the parameters are for.
    pub vt: f64,
    /// The temperature the parameters were given at, K; `None` for
    /// `.options tnom`.
    pub tnom: Option<f64>,
    /// Energy gap for `is`, eV.
    pub eg: f64,
    /// Temperature exponents of `is`, and of `bf` and `br`.
    pub xti: f64,
    pub xtb: f64,
    /// First and second order temperature coefficients of `rc` and `re`,
    /// 1/K and 1/K².
    pub trc: [f64; 2],
    pub tre: [f64; 2],
}

/// The inverse of a value where 0 means infinite.
fn inverse_or_zero(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        1.0 / v
    }
}

impl BjtModel {
    /// The model's parameters, each checked, with defaults for the rest.
    pub fn from_model(m: &Model) -> Result<BjtModel, DeviceError> {
        let polarity = match m.kind.as_str() {
            "npn" => Polarity::Npn,
            "pnp" => Polarity::Pnp,
            other => {
                return Err(DeviceError::at(
                    m.line,
                    format!("type {other:?} is not a BJT model (NPN, PNP)"),
                ))
            }
        };
        let (mut is, mut bf, mut br, mut nf, mut nr) = (1e-16, 100.0, 1.0, 1.0, 1.0);
        let (mut vaf, mut var, mut ikf, mut ikr) = (0.0, 0.0, 0.0, 0.0);
        let (mut ise, mut ne, mut isc, mut nc) = (0.0, 1.5, 0.0, 2.0);
        let (mut rb, mut rc, mut re) = (0.0, 0.0, 0.0);
        let (mut tnom, mut eg, mut xti, mut xtb) = (None, 1.11, 3.0, 0.0);
        let (mut trc, mut tre) = ([0.0; 2], [0.0; 2]);
        let bad = |msg: String| Err(DeviceError::at(m.line, msg));
        for (p, v) in &m.params {
            let v = *v;
            // The temperature parameters that can have either sign.
            let signed = match p.as_str() {
                "tnom" | "tref" => {
                    tnom = kelvin(v);
                    if tnom.is_none() {
                        return bad(format!("{p} must be above absolute zero"));
                    }
                    continue;
                }
                "xti" => Some(&mut xti),
                "xtb" => Some(&mut xtb),
                "trb" | "trb1" | "trb2" if v == 0.0 => continue,
                "trb" | "trb1" | "trb2" => {
                    return bad(format!(
                        "{p} is not supported (ngspice's base resistance then depends on \
                         the bias, which needs its RBM model)"
                    ))
                }
                "trc" | "trc1" => Some(&mut trc[0]),
                "trc2" => Some(&mut trc[1]),
                "tre" | "tre1" => Some(&mut tre[0]),
                "tre2" => Some(&mut tre[1]),
                _ => None,
            };
            if let Some(slot) = signed {
                *slot = v;
                continue;
            }
            let (slot, positive) = match p.as_str() {
                "is" => (&mut is, true),
                "bf" => (&mut bf, true),
                "br" => (&mut br, true),
                "nf" => (&mut nf, true),
                "nr" => (&mut nr, true),
                "ne" => (&mut ne, true),
                "nc" => (&mut nc, true),
                "vaf" | "va" => (&mut vaf, false),
                "var" | "vb" => (&mut var, false),
                "ikf" | "ik" => (&mut ikf, false),
                "ikr" => (&mut ikr, false),
                "ise" | "c2" => (&mut ise, false),
                "isc" | "c4" => (&mut isc, false),
                "rb" => (&mut rb, false),
                "rc" => (&mut rc, false),
                "re" => (&mut re, false),
                "eg" => (&mut eg, false),
                _ => {
                    return bad(format!(
                        "BJT model parameter {p:?} is not supported (IS, BF, BR, NF, NR, \
                         VAF, VAR, IKF, IKR, ISE, NE, ISC, NC, RB, RC, RE, TNOM, EG, XTI, \
                         XTB, TRC1, TRC2, TRE1, TRE2)"
                    ))
                }
            };
            if !v.is_finite() || (positive && v <= 0.0) {
                return bad(format!("{p} must be positive"));
            }
            if v < 0.0 {
                return bad(format!("{p} must not be negative"));
            }
            *slot = v;
        }
        // ngspice: a leakage current above 1e-4 is a multiple of IS.
        if ise > 1e-4 {
            ise *= is;
        }
        if isc > 1e-4 {
            isc *= is;
        }
        Ok(BjtModel {
            polarity,
            is,
            bf,
            br,
            nf,
            nr,
            inv_vaf: inverse_or_zero(vaf),
            inv_var: inverse_or_zero(var),
            inv_ikf: inverse_or_zero(ikf),
            inv_ikr: inverse_or_zero(ikr),
            ise,
            ne,
            isc,
            nc,
            rb,
            rc,
            re,
            gmin: GMIN,
            vt: thermal_voltage(),
            tnom,
            eg,
            xti,
            xtb,
            trc,
            tre,
        })
    }

    /// The model with its parameters at the device's temperature, or why
    /// they have no valid value there.
    pub fn at_temperature(&self, temps: &Temps) -> Result<BjtModel, String> {
        let f = temps.ln_saturation(self.eg, self.xti);
        let beta = temps.ratio().powf(self.xtb);
        let leakage = |name: &str, i: f64, n: f64| {
            let at_t = i * (f / n).exp() / beta;
            if i == 0.0 {
                Ok(0.0)
            } else {
                temps.positive(name, at_t)
            }
        };
        Ok(BjtModel {
            is: temps.positive("IS", self.is * f.exp())?,
            bf: temps.positive("BF", self.bf * beta)?,
            br: temps.positive("BR", self.br * beta)?,
            ise: leakage("ISE", self.ise, self.ne)?,
            isc: leakage("ISC", self.isc, self.nc)?,
            rc: temps.resistance("RC", self.rc, self.trc[0], self.trc[1])?,
            re: temps.resistance("RE", self.re, self.tre[0], self.tre[1])?,
            vt: temps.vt(),
            ..*self
        })
    }

    /// The junction voltage above which `pnjlim` limits: `vt ln(vt / (sqrt
    /// 2 IS))`, with the plain thermal voltage as in ngspice. Also the
    /// starting `vbe` for a DC operating point.
    pub fn vcrit(&self) -> f64 {
        let vt = self.vt;
        vt * (vt / (std::f64::consts::SQRT_2 * self.is)).ln()
    }

    /// The transistor's currents and conductances at junction voltages
    /// `vbe`, `vbc` (NPN-normalized: for a PNP, the negated voltages), as
    /// ngspice's `bjtload.c` computes them without charge.
    pub fn eval(&self, vbe: f64, vbc: f64) -> OpPoint {
        let vt = self.vt;
        let (cbe, gbe) = junction(self.is, self.nf * vt, vbe);
        let (cbc, gbc) = junction(self.is, self.nr * vt, vbc);
        let (mut cben, mut gben) = if self.ise == 0.0 {
            (0.0, 0.0)
        } else {
            junction(self.ise, self.ne * vt, vbe)
        };
        cben += self.gmin * vbe;
        gben += self.gmin;
        let (mut cbcn, mut gbcn) = if self.isc == 0.0 {
            (0.0, 0.0)
        } else {
            junction(self.isc, self.nc * vt, vbc)
        };
        cbcn += self.gmin * vbc;
        gbcn += self.gmin;

        let q1 = 1.0 / (1.0 - self.inv_vaf * vbc - self.inv_var * vbe);
        let (qb, dqbdve, dqbdvc) = if self.inv_ikf == 0.0 && self.inv_ikr == 0.0 {
            (q1, q1 * q1 * self.inv_var, q1 * q1 * self.inv_vaf)
        } else {
            let q2 = self.inv_ikf * cbe + self.inv_ikr * cbc;
            let arg = (1.0 + 4.0 * q2).max(0.0);
            let sqarg = if arg != 0.0 { arg.sqrt() } else { 1.0 };
            let qb = q1 * (1.0 + sqarg) / 2.0;
            (
                qb,
                q1 * (qb * self.inv_var + self.inv_ikf * gbe / sqarg),
                q1 * (qb * self.inv_vaf + self.inv_ikr * gbc / sqarg),
            )
        };

        let transport = (cbe - cbc) / qb;
        let go = (gbc + (cbe - cbc) * dqbdvc / qb) / qb;
        OpPoint {
            transport,
            ibe: cbe / self.bf + cben,
            ibc: cbc / self.br + cbcn,
            gpi: gbe / self.bf + gben,
            gmu: gbc / self.br + gbcn,
            go,
            gm: (gbe - (cbe - cbc) * dqbdve / qb) / qb - go,
        }
    }
}

/// A junction's current and conductance at voltage `v`, with emission
/// voltage `vte = n vt`: `is (exp(v / vte) - 1)` down to `-3 vte`, and
/// ngspice's `-is (1 + (3 vte / (e v))^3)` below, which meets it there in
/// value and slope. Either is infinite if `exp` overflows; callers keep `v`
/// bounded with [`pnjlim`](crate::device::pnjlim).
pub fn junction(is: f64, vte: f64, v: f64) -> (f64, f64) {
    if v >= -3.0 * vte {
        let e = (v / vte).exp();
        (is * (e - 1.0), is * e / vte)
    } else {
        let arg = (3.0 * vte / (v * std::f64::consts::E)).powi(3);
        (-is * (1.0 + arg), is * 3.0 * arg / v)
    }
}

/// A transistor's currents and small-signal conductances at one pair of
/// junction voltages (NPN-normalized).
///
/// The currents are three branches: `transport` from the collector to the
/// emitter, `ibe` from the base to the emitter and `ibc` from the base to
/// the collector, so the collector current is `transport - ibc` and the
/// base current `ibe + ibc`. With `vbe` and `vbc` as the variables,
/// `d transport = (gm + go) dvbe - go dvbc`, `d ibe = gpi dvbe` and `d ibc =
/// gmu dvbc`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OpPoint {
    pub transport: f64,
    pub ibe: f64,
    pub ibc: f64,
    pub gpi: f64,
    pub gmu: f64,
    pub gm: f64,
    pub go: f64,
}

impl OpPoint {
    /// The collector current, into the collector (ngspice's `cc`).
    pub fn ic(&self) -> f64 {
        self.transport - self.ibc
    }

    /// The base current, into the base (ngspice's `cb`).
    pub fn ib(&self) -> f64 {
        self.ibe + self.ibc
    }

    /// The Jacobian of the currents into the collector, base and emitter
    /// (rows) with respect to the collector, base and emitter voltages
    /// (columns): the same for either polarity.
    pub fn jacobian(&self) -> [[f64; 3]; 3] {
        let OpPoint {
            gpi, gmu, gm, go, ..
        } = *self;
        [
            [gmu + go, -gmu + gm, -gm - go],
            [-gmu, gpi + gmu, -gpi],
            [-go, -gpi - gm, gpi + gm + go],
        ]
    }
}

/// Check a `.model ... NPN(...)` or `PNP(...)` card.
pub fn check_model(_name: &str, m: &Model) -> Result<(), DeviceError> {
    BjtModel::from_model(m).map(|_| ())
}

/// A BJT instance: series resistances from the collector, base and emitter
/// terminals to the internal nodes `ci`, `bi`, `ei` (the terminals
/// themselves when there is no resistance), and the transistor between the
/// internal nodes.
pub struct BjtDevice {
    name: String,
    c: Node,
    b: Node,
    e: Node,
    /// The substrate node; ground if not given.
    s: Node,
    ci: Node,
    bi: Node,
    ei: Node,
    model: BjtModel,
    vcrit: f64,
    /// `ic=`: vbe, vce, V, as many as are given.
    ic: Vec<f64>,
}

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    let (mname, m) = b
        .model(e)
        .ok_or_else(|| DeviceError::at(e.line, format!("{}: no model", e.name)))?;
    if m.kind != "npn" && m.kind != "pnp" {
        return Err(DeviceError::at(
            e.line,
            format!(
                "{}: model {mname} is a {} model, not a BJT (NPN, PNP) model",
                e.name,
                m.kind.to_ascii_uppercase()
            ),
        ));
    }
    let nominal = BjtModel::from_model(m)?;
    let mut x = Extras::new(e, 0);
    let temps = b.temperatures(&mut x, nominal.tnom)?;
    x.finish()?;
    let model = BjtModel {
        gmin: b.gmin(),
        ..nominal
            .at_temperature(&temps)
            .map_err(|why| DeviceError::at(e.line, format!("{}: {why}", e.name)))?
    };
    let nodes = &e.card.nodes;
    let (c, base, em) = (b.node(&nodes[0]), b.node(&nodes[1]), b.node(&nodes[2]));
    Ok(Box::new(BjtDevice {
        name: e.name.clone(),
        c,
        b: base,
        e: em,
        s: nodes.get(3).and_then(|n| b.node(n)),
        ci: c,
        bi: base,
        ei: em,
        vcrit: model.vcrit(),
        model,
        ic: e.card.ic.clone(),
    }))
}

impl BjtDevice {
    fn sign(&self) -> f64 {
        self.model.polarity.sign()
    }

    /// `(vbe, vbc)` across the internal junctions in solution `x`,
    /// NPN-normalized.
    fn junctions(&self, x: &[f64]) -> (f64, f64) {
        let t = self.sign();
        (
            t * voltage(x, self.bi, self.ei),
            t * voltage(x, self.bi, self.ci),
        )
    }

    /// The node the substrate junction connects to: the internal collector
    /// of a vertical (NPN) device, the internal base of a lateral (PNP)
    /// one, as ngspice lays them out by default.
    fn substrate_contact(&self) -> Node {
        match self.model.polarity {
            Polarity::Npn => self.ci,
            Polarity::Pnp => self.bi,
        }
    }

    /// The series resistances, as (terminal, internal node, conductance).
    fn resistances(&self) -> impl Iterator<Item = (Node, Node, f64)> + '_ {
        [
            (self.c, self.ci, self.model.rc),
            (self.b, self.bi, self.model.rb),
            (self.e, self.ei, self.model.re),
        ]
        .into_iter()
        .filter(|&(_, _, r)| r > 0.0)
        .map(|(a, b, r)| (a, b, 1.0 / r))
    }

    /// The linear stamps at DC and in transient: the series resistances
    /// and the substrate junction's GMIN.
    fn linear(&self, out: &mut Vec<Lin>) {
        for (a, b, g) in self.resistances() {
            out.push(Lin::G { a, b, g });
        }
        out.push(Lin::G {
            a: self.s,
            b: self.substrate_contact(),
            g: self.model.gmin,
        });
    }

    fn internal(&self) -> [Node; 3] {
        [self.ci, self.bi, self.ei]
    }
}

impl Device for BjtDevice {
    fn unknowns(&self) -> Unknowns {
        let mut u = Unknowns::default();
        // ngspice's order: collector, base, emitter.
        for (r, which, between) in [
            (self.model.rc, "collector", "collector resistance"),
            (self.model.rb, "base", "base resistance"),
            (self.model.re, "emitter", "emitter resistance"),
        ] {
            if r > 0.0 {
                u.internal.push(format!(
                    "the internal {which} node of {} (between its {between} and the transistor)",
                    self.name
                ));
            }
        }
        u
    }

    fn bind(&mut self, b: &Bind) -> Result<(), DeviceError> {
        let mut next = b.internal.iter().copied();
        if self.model.rc > 0.0 {
            self.ci = next.next();
        }
        if self.model.rb > 0.0 {
            self.bi = next.next();
        }
        if self.model.re > 0.0 {
            self.ei = next.next();
        }
        Ok(())
    }

    fn dc_linear(&self, _dc: &Dc, out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        self.linear(out);
        Ok(())
    }

    fn nonlinear(&self) -> Option<&dyn Nonlinear> {
        Some(self)
    }

    fn load_ac(&self, sys: &mut System, ac: &Ac) {
        for (a, b, g) in self.resistances() {
            ac::conductance(sys, ac.n, a, b, g);
        }
        // The substrate GMIN too, which ngspice's bjtacld.c leaves out:
        // without it a substrate node connected to nothing else has an empty
        // row, and ngspice-42 stops with a singular matrix. 1e-12 S changes
        // nothing measurable where the node is connected.
        ac::conductance(sys, ac.n, self.s, self.substrate_contact(), self.model.gmin);
        let (vbe, vbc) = self.junctions(ac.x_op);
        let jac = self.model.eval(vbe, vbc).jacobian();
        let nodes = self.internal();
        for (row, coeffs) in nodes.iter().zip(jac) {
            let terms: [(Node, f64); 3] = [
                (nodes[0], coeffs[0]),
                (nodes[1], coeffs[1]),
                (nodes[2], coeffs[2]),
            ];
            sys.add_group(*row, &terms);
            sys.add_group(
                ac::im(ac.n, *row),
                &terms.map(|(n, g)| (ac::im(ac.n, n), g)),
            );
        }
    }

    fn noise(&self, ac: &Ac) -> Option<Vec<NoiseSource>> {
        let (vbe, vbc) = self.junctions(ac.x_op);
        let op = self.model.eval(vbe, vbc);
        let mut out: Vec<NoiseSource> = self
            .resistances()
            .map(|(a, b, g)| noise::thermal(a, b, g, self.model.vt))
            .collect();
        out.push(noise::shot(self.ci, self.ei, op.ic()));
        out.push(noise::shot(self.bi, self.ei, op.ib()));
        Some(out)
    }

    fn tran_linear(&self, _: &Step, _: &[History], out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        self.linear(out);
        Ok(())
    }

    fn breakpoints(&self, _tran: &Tran) -> Result<Vec<f64>, DeviceError> {
        Ok(Vec::new())
    }

    fn reactive(&self) -> Option<&dyn Reactive> {
        None
    }

    fn uic_unknowns(&self, x: &mut [f64]) {
        at_terminal(x, self.ci, self.c);
        at_terminal(x, self.bi, self.b);
        at_terminal(x, self.ei, self.e);
    }
}

impl Nonlinear for BjtDevice {
    fn eval_points(&self) -> usize {
        2
    }

    fn dc_start(&self, eval: &mut [f64]) {
        eval[0] = self.vcrit;
        eval[1] = 0.0;
    }

    fn eval_from(&self, x: &[f64], _hist: &[History], eval: &mut [f64]) {
        let (vbe, vbc) = self.junctions(x);
        eval[0] = vbe;
        eval[1] = vbc;
    }

    fn uic_start(&self, x: &[f64], hist: &[History], eval: &mut [f64]) {
        self.eval_from(x, hist, eval);
        // ic= gives vbe and vce as they are in the circuit; what it leaves
        // out comes from the initial solution.
        let t = self.sign();
        let mut vce = eval[0] - eval[1];
        if let Some(vbe) = self.ic.first() {
            eval[0] = t * vbe;
        }
        if let Some(v) = self.ic.get(1) {
            vce = t * v;
        }
        eval[1] = eval[0] - vce;
    }

    fn limit(&self, x: &[f64], eval: &mut [f64]) -> bool {
        let vt = self.model.vt;
        let (vbe, vbc) = self.junctions(x);
        let (vbe, limited_be) = pnjlim(vbe, eval[0], vt, self.vcrit);
        let (vbc, limited_bc) = pnjlim(vbc, eval[1], vt, self.vcrit);
        eval[0] = vbe;
        eval[1] = vbc;
        limited_be || limited_bc
    }

    fn load(&self, sys: &mut System, eval: &[f64]) {
        let (vbe, vbc) = (eval[0], eval[1]);
        let op = self.model.eval(vbe, vbc);
        let OpPoint {
            gpi, gmu, gm, go, ..
        } = op;
        let (cc, cb) = (op.ic(), op.ib());
        let t = self.sign();
        // ngspice's equivalent currents, so the stamped currents are exact
        // at (vbe, vbc) and tangent there.
        let ceqbe = t * (cc + cb - vbe * (gm + go + gpi) + vbc * go);
        let ceqbc = t * (-cc + vbe * (gm + go) - vbc * (gmu + go));
        let nodes = self.internal();
        for (row, coeffs) in nodes.iter().zip(op.jacobian()) {
            sys.add_group(
                *row,
                &[
                    (nodes[0], coeffs[0]),
                    (nodes[1], coeffs[1]),
                    (nodes[2], coeffs[2]),
                ],
            );
        }
        sys.add_rhs(self.ci, ceqbc);
        sys.add_rhs(self.bi, -ceqbe - ceqbc);
        sys.add_rhs(self.ei, ceqbe);
    }

    fn currents(&self, x: &[f64], add: &mut dyn FnMut(Node, f64, f64)) {
        let (vbe, vbc) = self.junctions(x);
        let op = self.model.eval(vbe, vbc);
        let t = self.sign();
        let nodes = self.internal();
        let v = |n: Node| n.map_or(0.0, |i| x[i]).abs();
        let rounding = op
            .jacobian()
            .map(|row| row.iter().zip(nodes).map(|(g, n)| g.abs() * v(n)).sum());
        let [rc, rb, re] = rounding;
        // Each branch's current, leaving the node it flows out of into the
        // transistor, so each part is on the residual's scale.
        add(self.ci, t * op.transport, rc);
        add(self.ei, -t * op.transport, re);
        add(self.bi, t * op.ibe, rb);
        add(self.ei, -t * op.ibe, 0.0);
        add(self.bi, t * op.ibc, 0.0);
        add(self.ci, -t * op.ibc, 0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::bench;

    fn parse(body: &str) -> spice_netlist::Netlist {
        spice_netlist::parse(&format!("t\n{body}\n.end\n")).unwrap()
    }

    fn model(params: &str) -> BjtModel {
        let n = parse(&format!(".model qm NPN({params})"));
        BjtModel::from_model(&n.models["qm"]).unwrap()
    }

    /// A model with every effect on: Early both ways, high injection both
    /// ways and leakage at both junctions.
    fn full() -> BjtModel {
        model(
            "IS=1e-15 BF=150 BR=3 NF=1.02 NR=1.05 VAF=60 VAR=8 IKF=20m IKR=2m \
             ISE=5e-14 NE=1.6 ISC=1e-13 NC=1.9",
        )
    }

    /// Every conductance is the derivative of its current, in every region:
    /// forward active, saturation, reverse active and cutoff, and both sides
    /// of the reverse formula's switch.
    #[test]
    fn conductances_are_the_derivatives() {
        for m in [model(""), full(), model("VAF=50 IKF=1m")] {
            for (vbe, vbc) in [
                (0.7, -3.0),
                (0.8, 0.6),
                (-2.0, 0.65),
                (-1.0, -5.0),
                (0.0, 0.0),
                (0.75, -0.08),
                (0.75, -0.2),
                (-0.05, 0.3),
            ] {
                let op = m.eval(vbe, vbc);
                let d = 1e-7;
                let dbe = |f: fn(&OpPoint) -> f64| {
                    (f(&m.eval(vbe + d, vbc)) - f(&m.eval(vbe - d, vbc))) / (2.0 * d)
                };
                let dbc = |f: fn(&OpPoint) -> f64| {
                    (f(&m.eval(vbe, vbc + d)) - f(&m.eval(vbe, vbc - d))) / (2.0 * d)
                };
                let close = |got: f64, want: f64, what: &str| {
                    // Relative to the largest conductance in play, with an
                    // absolute floor for the finite difference's rounding.
                    let scale = op.gpi + op.gmu + op.gm.abs() + op.go.abs();
                    assert!(
                        (got - want).abs() <= 1e-6 * scale + 1e-15,
                        "{m:?} vbe={vbe} vbc={vbc} {what}: {got:e} vs {want:e}"
                    );
                };
                close(op.gm + op.go, dbe(|o| o.transport), "d transport / d vbe");
                close(-op.go, dbc(|o| o.transport), "d transport / d vbc");
                close(op.gpi, dbe(|o| o.ibe), "gpi");
                close(0.0, dbc(|o| o.ibe), "d ibe / d vbc");
                close(op.gmu, dbc(|o| o.ibc), "gmu");
                close(0.0, dbe(|o| o.ibc), "d ibc / d vbe");
            }
        }
    }

    #[test]
    fn forward_active_matches_the_closed_form() {
        // No Early effect or high injection: with ibc1 the B-C junction's
        // (reverse) current, ic = IS (exp(vbe / vt) - 1) - ibc1 - ibc1 / BR
        // - GMIN vbc and ib = IS (exp(vbe / vt) - 1) / BF + GMIN vbe + ibc1
        // / BR + GMIN vbc.
        let m = model("BF=100 BR=2");
        let vt = thermal_voltage();
        let (vbe, vbc) = (0.65, -5.0);
        let op = m.eval(vbe, vbc);
        let e = (vbe / vt).exp();
        let rev = junction(1e-16, vt, vbc).0;
        let ic = 1e-16 * (e - 1.0) - rev - rev / 2.0 - GMIN * vbc;
        let ib = 1e-16 * (e - 1.0) / 100.0 + GMIN * vbe + rev / 2.0 + GMIN * vbc;
        assert!((op.ic() - ic).abs() <= 1e-14 * ic, "{} vs {ic}", op.ic());
        assert!((op.ib() - ib).abs() <= 1e-14 * ib, "{} vs {ib}", op.ib());
        assert!((op.ic() / op.ib() / 100.0 - 1.0).abs() < 1e-3);
    }

    #[test]
    fn early_effect_and_high_injection() {
        let vt = thermal_voltage();
        // Early: with vbc = -VAF/2, qb = 1 / (1 + 1/2), so ic grows by 1.5.
        let plain = model("");
        let early = model("VAF=20");
        let (vbe, vbc) = (0.6, -10.0);
        let ratio = early.eval(vbe, vbc).transport / plain.eval(vbe, vbc).transport;
        assert!((ratio - 1.5).abs() < 1e-12, "{ratio}");
        // The output conductance is the transport current over VAF - vbc
        // (the B-C junction's own conductance is negligible here).
        let op = early.eval(vbe, vbc);
        assert!((op.go - op.transport / (20.0 - vbc)).abs() < 1e-9 * op.go);
        // High injection: far above IKF, ic -> sqrt(IS IKF) exp(vbe / 2vt).
        let hi = model("IKF=1m");
        let vbe = 0.95;
        let ic = hi.eval(vbe, -5.0).ic();
        let asymptote = (1e-16f64 * 1e-3).sqrt() * (vbe / (2.0 * vt)).exp();
        assert!((ic / asymptote - 1.0).abs() < 0.02, "{ic} vs {asymptote}");
        // Far below it, ic falls only by about ic / IKF (2.5e-5 here).
        let lo = hi.eval(0.5, -5.0).ic() / plain.eval(0.5, -5.0).ic();
        assert!((lo - 1.0).abs() < 1e-4, "{lo}");
        // Reverse high injection and the reverse Early effect act on the
        // reverse transport current the same way.
        let (vbe, vbc) = (-2.5, 1.0);
        let base = plain.eval(vbe, vbc).transport;
        assert!(base < -1e-3);
        let ratio = model("VAR=5").eval(vbe, vbc).transport / base;
        assert!((ratio - 1.5).abs() < 1e-12, "{ratio}");
        // qb = (1 + sqrt(1 + 4 ibc1 / IKR)) / 2, with ibc1 the B-C
        // junction's current (the forward one is negligible here).
        let ibc1 = junction(1e-16, vt, vbc).0;
        let qb = (1.0 + (1.0 + 4.0 * ibc1 / 1e-3).sqrt()) / 2.0;
        let ratio = model("IKR=1m").eval(vbe, vbc).transport / base;
        assert!((ratio * qb - 1.0).abs() < 1e-12, "{ratio} {qb}");
    }

    #[test]
    fn leakage_above_1e_4_is_a_multiple_of_is() {
        let m = model("IS=2e-16 ISE=1000 ISC=1e-13");
        assert_eq!(m.ise, 2e-13);
        assert_eq!(m.isc, 1e-13);
        // C2 and C4 are ngspice's aliases of ISE and ISC (the same model
        // field), so a SPICE2-style coefficient is scaled the same way:
        // ngspice-42 gives C2=50 with IS=1e-16 the base current of ISE=5e-15.
        let m = model("IS=1e-16 C2=50 C4=1e-14");
        assert_eq!((m.ise, m.isc), (50.0 * 1e-16, 1e-14));
    }

    #[test]
    fn model_parameters_are_checked() {
        let n = |p: &str| parse(&format!(".model qm PNP{p}")).models["qm"].clone();
        let m = BjtModel::from_model(&n("(IS=1f BF=50 VA=40 IK=10m C2=1e-14 RB=100)")).unwrap();
        assert_eq!(m.polarity, Polarity::Pnp);
        assert_eq!(
            (m.is, m.bf, m.inv_vaf, m.rb),
            (1e-15, 50.0, 1.0 / 40.0, 100.0)
        );
        assert_eq!((m.inv_ikf, m.ise), (1.0 / 10e-3, 1e-14));
        for p in [
            "(CJE=1p)",
            "(TF=1n)",
            "(RBM=10)",
            "(IS=0)",
            "(BF=-1)",
            "(NF=0)",
            "(VAF=-10)",
            "(RE=-1)",
            "(ISE=-1)",
        ] {
            let e = BjtModel::from_model(&n(p)).unwrap_err();
            assert!(
                matches!(e, DeviceError::Netlist { line: 2, .. }),
                "{p}: {e}"
            );
        }
    }

    #[test]
    fn area_flags_and_a_wrong_model_type_are_refused() {
        for body in [
            "Q1 c b 0 qm 2\n.model qm NPN",
            "Q1 c b 0 qm off\n.model qm NPN",
            "Q1 c b 0 qm vbe=0.6\n.model qm NPN",
            "Q1 c b 0 dm\n.model dm D",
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

    /// Solve `x` for the device's stamps at evaluation points from `x`
    /// itself, and check that the stamped currents equal `currents` there,
    /// for an NPN and a PNP with internal nodes.
    #[test]
    fn stamps_and_currents_agree_for_both_polarities() {
        for kind in ["NPN", "PNP"] {
            let b = bench(&format!(
                "Q1 c b e s qm\n.model qm {kind}(RB=50 RC=10 RE=2 VAF=40 IKF=5m ISE=1e-14)"
            ));
            assert_eq!(b.n, 7);
            let q = &b.devices[0];
            let nl = q.nonlinear().unwrap();
            let t = if kind == "NPN" { 1.0 } else { -1.0 };
            // c, b, e, s, then internal collector, base and emitter.
            let x = [3.0, 0.9, 0.1, -1.0, 2.9, 0.85, 0.15].map(|v| t * v);
            let mut eval = [0.0; 2];
            nl.eval_from(&x, &[], &mut eval);
            assert!((eval[0] - 0.7).abs() < 1e-12 && (eval[1] + 2.05).abs() < 1e-12);
            let mut sys = System::new(b.n);
            nl.load(&mut sys, &eval);
            let ax = sys.matrix().mul(&x);
            let stamped: Vec<f64> = (0..b.n).map(|i| ax[i] - sys.rhs()[i]).collect();
            let mut exact = vec![0.0; b.n];
            nl.currents(&x, &mut |k, i, _| {
                if let Some(k) = k {
                    exact[k] += i
                }
            });
            for i in 0..b.n {
                assert!(
                    (stamped[i] - exact[i]).abs() <= 1e-12 * exact[i].abs() + 1e-24,
                    "{kind} row {i}: {} vs {}",
                    stamped[i],
                    exact[i]
                );
            }
            // KCL inside the transistor, and the polarity of the currents:
            // an NPN in forward active draws current into its collector.
            assert!(exact.iter().sum::<f64>().abs() < 1e-18);
            assert!(t * exact[4] > 1e-5 && t * exact[5] > 0.0, "{exact:?}");
            // Linear stamps: three resistances and the substrate GMIN, to
            // the internal collector (NPN) or internal base (PNP).
            let mut lin = Vec::new();
            q.dc_linear(
                &Dc {
                    mode: crate::DcMode::Op,
                },
                &mut lin,
            )
            .unwrap();
            assert_eq!(lin.len(), 4);
            let contact = if kind == "NPN" { Some(4) } else { Some(5) };
            assert_eq!(
                lin[3],
                Lin::G {
                    a: Some(3),
                    b: contact,
                    g: GMIN
                }
            );
        }
    }

    /// The substrate GMIN is in the AC stamps too (ngspice's bjtacld.c
    /// leaves it out), so a substrate node connected only to its BJT still
    /// has a row and column in the AC matrix and the circuit solves (ngspice-42
    /// stops with a singular matrix there).
    #[test]
    fn ac_keeps_the_substrate_gmin() {
        for (kind, contact) in [("NPN", 0), ("PNP", 1)] {
            // c, b, e, s: the substrate contact is the collector of an NPN
            // and the base of a PNP.
            let b = bench(&format!("Q1 c b e s qm\n.model qm {kind}"));
            let n = b.n;
            let mut sys = System::new(2 * n);
            let x_op = vec![0.0; n];
            b.devices[0].load_ac(
                &mut sys,
                &Ac {
                    n,
                    omega: 1e3,
                    x_op: &x_op,
                    eval_op: &[],
                },
            );
            let m = sys.matrix();
            for half in [0, n] {
                let (s, c) = (3 + half, contact + half);
                assert_eq!(m.get(s, s), GMIN, "{kind}");
                assert_eq!(m.get(s, c), -GMIN, "{kind}");
                assert_eq!(m.get(c, s), -GMIN, "{kind}");
                let others: f64 = (0..2 * n)
                    .filter(|&j| j != s && j != c)
                    .map(|j| m.get(s, j).abs())
                    .sum();
                assert_eq!(others, 0.0, "{kind}");
            }
        }
    }

    #[test]
    fn limiting_starts_at_vcrit_and_holds_steps() {
        let b = bench("Q1 c b 0 qm\n.model qm NPN");
        let nl = b.devices[0].nonlinear().unwrap();
        let mut eval = [0.0; 2];
        nl.dc_start(&mut eval);
        assert_eq!(eval, [model("").vcrit(), 0.0]);
        // A wild iterate: vbe = 5 is followed logarithmically from vcrit,
        // with the plain thermal voltage, and vbc = -20 is held to -1; that
        // counts as limited.
        let (vt, vcrit) = (thermal_voltage(), model("").vcrit());
        let x = [25.0, 5.0];
        assert!(nl.limit(&x, &mut eval));
        let want = vcrit + vt * (1.0 + (5.0 - vcrit) / vt).ln();
        assert!((eval[0] - want).abs() < 1e-15, "{} vs {want}", eval[0]);
        assert_eq!(eval[1], -1.0);
        // A small step is not limited.
        let mut eval = [0.7, -1.0];
        assert!(!nl.limit(&[1.5, 0.7], &mut eval));
        assert_eq!(eval, [0.7, -0.8]);
    }

    #[test]
    fn uic_starts_from_ic_then_from_the_initial_solution() {
        // Terminals at vc = 3, vb = 1, ve = 0.5, internal nodes at their terminals.
        let start = |line: &str| {
            let b = crate::testing::bench(line);
            let mut x = vec![0.0; b.n];
            x[..3].copy_from_slice(&[3.0, 1.0, 0.5]);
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
            start("Q1 c b e qm\n.model qm NPN(RC=1 RB=1 RE=1)"),
            &[0.5, -2.0],
        );
        close(start("Q1 c b e qm ic=0.7\n.model qm NPN"), &[0.7, -1.8]);
        close(start("Q1 c b e qm ic=0.7,5\n.model qm NPN"), &[0.7, -4.3]);
        close(start("Q1 c b e qm ic=-0.7,-5\n.model qm PNP"), &[0.7, -4.3]);
    }

    #[test]
    fn temperature_scales_the_parameters() {
        let m = model(
            "IS=1e-15 BF=100 BR=2 NE=1.6 ISE=1e-14 ISC=1e-13 RB=100 RC=10 RE=1 TNOM=50 EG=1.2 \
             XTI=2.5 XTB=1.7 TRC1=2m TRC2=10u TRE1=-1m",
        );
        let tnom = m.tnom.unwrap();
        assert_eq!(tnom, 323.15);
        let same = m.at_temperature(&Temps { t: tnom, tnom }).unwrap();
        assert_eq!(
            (same.is, same.bf, same.ise, same.rc),
            (1e-15, 100.0, 1e-14, 10.0)
        );
        let temps = Temps { t: 373.15, tnom };
        let p = m.at_temperature(&temps).unwrap();
        let ratio: f64 = 373.15 / 323.15;
        let (vt, vtnom) = (temps.vt(), crate::temperature::thermal_voltage_at(tnom));
        let f = 1.2 * (1.0 / vtnom - 1.0 / vt) + 2.5 * ratio.ln();
        let b = ratio.powf(1.7);
        for (what, got, want) in [
            ("is", p.is, 1e-15 * f.exp()),
            ("bf", p.bf, 100.0 * b),
            ("br", p.br, 2.0 * b),
            ("ise", p.ise, 1e-14 * (f / 1.6).exp() / b),
            ("isc", p.isc, 1e-13 * (f / 2.0).exp() / b),
            ("rb", p.rb, 100.0),
            ("rc", p.rc, 11.25),
            ("re", p.re, 0.95),
            ("vt", p.vt, vt),
        ] {
            assert!((got - want).abs() < 1e-12 * want, "{what}: {got} vs {want}");
        }
        assert!(m.at_temperature(&Temps { t: 1e5, tnom }).is_err());
        for (p, name) in [
            ("TNOM=-300", "tnom"),
            ("TRB=1m", "trb"),
            ("TRB2=1u", "trb2"),
        ] {
            let n = parse(&format!(".model qm NPN(RB=100 {p})"));
            let e = BjtModel::from_model(&n.models["qm"])
                .unwrap_err()
                .to_string();
            assert!(e.starts_with(&format!("line 2: {name} ")), "{e}");
        }
        model("RB=100 TRB1=0 TRB2=0");
    }
}
