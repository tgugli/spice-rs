//! `Dxxx anode cathode model [ic=vd]` with `.model name D(IS= N= RS=)`: a junction
//! diode.
//!
//! Supported input: two nodes, a model name, `ic=`, the junction voltage a
//! transient run with `uic` starts from (unused otherwise, as in SPICE), and
//! `temp=` or `dtemp=` (the diode's temperature, °C, or its difference from
//! the circuit's); no area, other parameters or flags. The model takes `IS`
//! (saturation current, A, default 1e-14,
//! positive), `N` (emission coefficient, default 1, positive) and `RS`
//! (series resistance, ohms, default 0, not negative), and for its
//! temperature dependence `TNOM` (or `TREF`; the parameters' temperature,
//! °C, default `.options tnom`), `EG` (activation energy, eV, default 1.11,
//! not negative), `XTI` (exponent of `IS`, default 3) and `TRS1` (or `TRS`)
//! and `TRS2` (coefficients of `RS`, 1/K and 1/K², default 0); any other
//! model parameter is refused.
//!
//! At temperature `T`, as ngspice has it, `IS` is multiplied by
//! `exp((T / TNOM - 1) EG / (N vt)) (T / TNOM)^(XTI / N)` and `RS` by `1 +
//! TRS1 (T - TNOM) + TRS2 (T - TNOM)²`.
//!
//! The junction is `i = IS (exp(v / (N vt)) - 1) + GMIN v` down to
//! `-3 N vt`, and ngspice's reverse formula `-IS (1 + (3 N vt / (e v))^3) +
//! GMIN v` below it, with ngspice's default `GMIN` across it (part of the
//! reported currents). The thermal voltage uses ngspice-42's CODATA 2014
//! constants, so results match ngspice's references. A
//! series resistance adds an internal node between it and the junction,
//! which is not reported.
//!
//! - DC: Newton-Raphson on the junction, starting at `vcrit` and limited
//!   with SPICE's `pnjlim` ([`Diode::limit`]); the series resistance is a
//!   linear conductance.
//! - AC: the junction's small-signal conductance at the operating point,
//!   and the series resistance. No junction capacitance yet.
//! - Noise: shot noise of the junction current, `2 q |i|`, and thermal
//!   noise of `RS`. No flicker noise (`KF`, `AF`).
//! - Transient: as at DC, at each time point, starting from the last
//!   accepted point. No charge storage yet.

use crate::device::{at_terminal, pnjlim, voltage, Extras};
use crate::temperature::{kelvin, Temps};
use crate::{
    ac, noise, Ac, Bind, Build, Dc, Device, DeviceError, History, Lin, Node, NoiseSource,
    Nonlinear, Reactive, Step, Tran, Unknowns,
};
use spice_mna::System;
use spice_netlist::{Element, Model};

/// Boltzmann constant, J/K (CODATA 2014, as ngspice-42 uses, not the exact
/// 2019 SI value).
pub const BOLTZMANN: f64 = 1.380_648_52e-23;
/// Elementary charge, C (CODATA 2014, as ngspice-42 uses, not the exact 2019
/// SI value).
pub const CHARGE: f64 = 1.602_176_620_8e-19;
/// The default simulation temperature and `TNOM`, 27 °C, as in ngspice.
pub const T_NOMINAL: f64 = 300.15;
/// The conductance ngspice puts across every junction, S, unless `.options
/// gmin` changes it (see [`crate::Build::gmin`]). It is
/// part of the diode model: it is in the reported currents.
pub const GMIN: f64 = 1e-12;

/// Thermal voltage kT/q at [`T_NOMINAL`], V.
pub fn thermal_voltage() -> f64 {
    BOLTZMANN * T_NOMINAL / CHARGE
}

/// The junction of a diode: `i = IS (exp(v / (N vt)) - 1) + GMIN v` for `v >=
/// -3 N vt`, and `i = -IS (1 + (3 N vt / (e v))^3) + GMIN v` below (ngspice's
/// reverse formula, which meets the exponential's value there), with `v` the
/// voltage from anode to cathode across the junction. A series
/// resistance `RS` is a separate resistor, stamped by the caller.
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
}

impl Diode {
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
    /// both including `gmin`, at junction voltage `v`, as ngspice's
    /// `dioload.c` computes them without breakdown. Either is infinite if
    /// `exp` overflows; callers keep `v` bounded with [`Diode::limit`].
    pub fn eval(&self, v: f64) -> (f64, f64) {
        let vte = self.vte();
        let (i, g) = if v >= -3.0 * vte {
            let arg = v / vte;
            (self.is * arg.exp_m1(), self.is * arg.exp() / vte)
        } else {
            let arg = (3.0 * vte / (v * std::f64::consts::E)).powi(3);
            (-self.is * (1.0 + arg), self.is * 3.0 * arg / v)
        };
        (i + self.gmin * v, g + self.gmin)
    }

    /// Junction voltage limiting: the shared `pnjlim` ([`pnjlim`]) with
    /// `N vt` and [`Diode::vcrit`]. Returns the voltage to evaluate the
    /// junction at, and whether it was limited (an iteration that limits has
    /// not converged).
    pub fn limit(&self, vnew: f64, vold: f64) -> (f64, bool) {
        pnjlim(vnew, vold, self.vte(), self.vcrit())
    }

    /// Stamp the junction from `anode` to `cathode`, linearized at junction
    /// voltage `v`: a conductance `g` in parallel with a current source of
    /// `i - g v`, so the stamped current is exact at `v` and tangent there.
    pub fn stamp(&self, sys: &mut System, anode: Option<usize>, cathode: Option<usize>, v: f64) {
        let (i, g) = self.eval(v);
        sys.conductance(anode, cathode, g);
        sys.current(anode, cathode, i - g * v);
    }
}

/// `.model <name> D(...)`, with SPICE defaults for omitted values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiodeModel {
    /// Saturation current, A. Default 1e-14. Positive.
    pub is: f64,
    /// Emission coefficient. Default 1. Positive.
    pub n: f64,
    /// Series resistance, ohms. Default 0. Non-negative.
    pub rs: f64,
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

impl DiodeModel {
    /// The model's parameters, each checked, with defaults for the rest.
    pub fn from_model(m: &Model) -> Result<DiodeModel, DeviceError> {
        let mut d = DiodeModel {
            is: 1e-14,
            n: 1.0,
            rs: 0.0,
            tnom: None,
            eg: 1.11,
            xti: 3.0,
            trs1: 0.0,
            trs2: 0.0,
        };
        let bad = |msg: String| Err(DeviceError::at(m.line, msg));
        for (p, v) in &m.params {
            let v = *v;
            match p.as_str() {
                "is" if v > 0.0 => d.is = v,
                "n" if v > 0.0 => d.n = v,
                "rs" if v >= 0.0 => d.rs = v,
                "tnom" | "tref" if kelvin(v).is_some() => d.tnom = kelvin(v),
                "eg" if v >= 0.0 => d.eg = v,
                "xti" => d.xti = v,
                "trs" | "trs1" => d.trs1 = v,
                "trs2" => d.trs2 = v,
                "tnom" | "tref" => return bad(format!("{p} must be above absolute zero")),
                "is" | "n" => return bad(format!("{p} must be positive")),
                "rs" | "eg" => return bad(format!("{p} must not be negative")),
                _ => {
                    return bad(format!(
                        "diode model parameter {p:?} is not supported \
                         (IS, N, RS, TNOM, EG, XTI, TRS1, TRS2)"
                    ))
                }
            }
        }
        Ok(d)
    }

    /// The model with its parameters at the device's temperature, or why
    /// they have no valid value there.
    pub fn at_temperature(&self, temps: &Temps) -> Result<DiodeModel, String> {
        let growth = (temps.ln_saturation(self.eg, self.xti) / self.n).exp();
        Ok(DiodeModel {
            is: temps.positive("IS", self.is * growth)?,
            rs: temps.resistance("RS", self.rs, self.trs1, self.trs2)?,
            ..*self
        })
    }
}

/// Check a `.model ... D(...)` card.
pub fn check_model(_name: &str, m: &Model) -> Result<(), DeviceError> {
    DiodeModel::from_model(m).map(|_| ())
}

/// A diode instance: an optional series resistance from `anode` to
/// `junction`, then the junction from `junction` to `cathode`.
pub struct DiodeDevice {
    name: String,
    anode: Node,
    /// `anode` itself when there is no series resistance; otherwise the
    /// internal node, set in `bind`.
    junction: Node,
    cathode: Node,
    model: Diode,
    /// Series resistance, ohms; 0 for none.
    rs: f64,
    /// `ic=`, V.
    ic: Option<f64>,
}

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    let (mname, m) = b
        .model(e)
        .ok_or_else(|| DeviceError::at(e.line, format!("{}: no model", e.name)))?;
    if m.kind != "d" {
        return Err(DeviceError::at(
            e.line,
            format!(
                "{}: model {mname} is a {} model, not a diode (D) model",
                e.name,
                m.kind.to_ascii_uppercase()
            ),
        ));
    }
    let p = DiodeModel::from_model(m)?;
    let mut x = Extras::new(e, 0);
    let temps = b.temperatures(&mut x, p.tnom)?;
    x.finish()?;
    let p = p
        .at_temperature(&temps)
        .map_err(|why| DeviceError::at(e.line, format!("{}: {why}", e.name)))?;
    let anode = b.node(&e.card.nodes[0]);
    Ok(Box::new(DiodeDevice {
        name: e.name.clone(),
        anode,
        junction: anode,
        cathode: b.node(&e.card.nodes[1]),
        model: Diode {
            is: p.is,
            n: p.n,
            vt: temps.vt(),
            gmin: b.gmin(),
        },
        rs: p.rs,
        ic: e.card.ic.first().copied(),
    }))
}

impl DiodeDevice {
    /// The junction voltage in solution `x`.
    fn vj(&self, x: &[f64]) -> f64 {
        voltage(x, self.junction, self.cathode)
    }

    /// The series resistance's stamp, if there is one.
    fn rs_lin(&self, out: &mut Vec<Lin>) {
        if self.rs > 0.0 {
            out.push(Lin::G {
                a: self.anode,
                b: self.junction,
                g: 1.0 / self.rs,
            });
        }
    }
}

impl Device for DiodeDevice {
    fn unknowns(&self) -> Unknowns {
        let mut u = Unknowns::default();
        if self.rs > 0.0 {
            u.internal.push(format!(
                "the internal node of {} (between its series resistance and junction)",
                self.name
            ));
        }
        u
    }

    fn bind(&mut self, b: &Bind) -> Result<(), DeviceError> {
        if self.rs > 0.0 {
            self.junction = Some(b.internal[0]);
        }
        Ok(())
    }

    fn dc_linear(&self, _dc: &Dc, out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        self.rs_lin(out);
        Ok(())
    }

    fn nonlinear(&self) -> Option<&dyn Nonlinear> {
        Some(self)
    }

    fn load_ac(&self, sys: &mut System, ac: &Ac) {
        let gd = self.model.eval(self.vj(ac.x_op)).1;
        if self.rs > 0.0 {
            ac::conductance(sys, ac.n, self.anode, self.junction, 1.0 / self.rs);
        }
        ac::conductance(sys, ac.n, self.junction, self.cathode, gd);
    }

    fn noise(&self, ac: &Ac) -> Option<Vec<NoiseSource>> {
        let (i, _) = self.model.eval(self.vj(ac.x_op));
        let mut out = vec![noise::shot(self.junction, self.cathode, i)];
        if self.rs > 0.0 {
            out.push(noise::thermal(
                self.anode,
                self.junction,
                1.0 / self.rs,
                self.model.vt,
            ));
        }
        Some(out)
    }

    fn tran_linear(&self, _: &Step, _: &[History], out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        self.rs_lin(out);
        Ok(())
    }

    fn breakpoints(&self, _tran: &Tran) -> Result<Vec<f64>, DeviceError> {
        Ok(Vec::new())
    }

    fn reactive(&self) -> Option<&dyn Reactive> {
        None
    }

    fn uic_unknowns(&self, x: &mut [f64]) {
        at_terminal(x, self.junction, self.anode);
    }
}

impl Nonlinear for DiodeDevice {
    fn eval_points(&self) -> usize {
        1
    }

    fn dc_start(&self, eval: &mut [f64]) {
        eval[0] = self.model.vcrit();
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

    fn load(&self, sys: &mut System, eval: &[f64]) {
        self.model.stamp(sys, self.junction, self.cathode, eval[0]);
    }

    fn currents(&self, x: &[f64], add: &mut dyn FnMut(Node, f64, f64)) {
        let v = |n: Node| n.map_or(0.0, |i| x[i]);
        let (i, g) = self.model.eval(self.vj(x));
        let rounding = g * (v(self.junction).abs() + v(self.cathode).abs());
        add(self.junction, i, rounding);
        add(self.cathode, -i, rounding);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diode_conductance_is_the_derivative() {
        let d = Diode {
            is: 1e-14,
            n: 1.5,
            vt: thermal_voltage(),
            gmin: GMIN,
        };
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
    fn thermal_voltage_uses_ngspice_constants() {
        // ngspice-42: CONSTKoverQ * (27 + 273.15) with CODATA 2014 k and q.
        let vt = 1.380_648_52e-23 / 1.602_176_620_8e-19 * 300.15;
        assert_eq!(thermal_voltage(), BOLTZMANN * T_NOMINAL / CHARGE);
        assert!((thermal_voltage() - vt).abs() <= 1e-15 * vt);
    }

    #[test]
    fn junction_limiting() {
        let d = Diode {
            is: 1e-14,
            n: 1.0,
            vt: thermal_voltage(),
            gmin: GMIN,
        };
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
        let big = Diode {
            is: 0.1,
            n: 1.0,
            vt: thermal_voltage(),
            gmin: GMIN,
        };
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
                tnom: None,
                eg: 1.11,
                xti: 3.0,
                trs1: 0.0,
                trs2: 0.0,
            }
        );
        for p in [
            "(CJO=1p)",
            "(IS=0)",
            "(N=-1)",
            "(RS=-1)",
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
    fn area_and_a_wrong_model_type_are_refused() {
        for body in [
            "D1 a 0 dm 2\n.model dm D",
            "D1 a 0 qm\n.model qm NPN",
            "D1 a 0 dm off\n.model dm D",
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
}
