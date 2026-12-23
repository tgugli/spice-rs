//! ngspice's level 2 JFET, the Parker-Skellern model of a MESFET, without
//! its memory (`TAUG` and `TAUD`, and the high-frequency feedback `HF..`
//! that only matters with them).
//!
//! For `vds >= 0` (below it the drain and source swap roles), with `woo =
//! VBI - VTO`:
//!
//! - `vgst = vgs - VTO - (LFGAM - LFG1 vgs + LFG2 vgd) vgd`;
//! - `vgt = vst ln(1 + exp(vgst / vst))` with `vst = VST (1 + MVST vds)`: an
//!   exponential below the threshold, `vgst` above it;
//! - `vdp = vds P / Q (vgt / woo)^(P - Q)`, which gives the resistive region
//!   its own power law;
//! - `vdt` is `vdp`, levelling off at `vsat = vgt / (1 + vgt / (MXI vgt + XI
//!   woo))` over a knee of sharpness `Z`;
//! - the current is `BETA (1 + LAMBDA vds) (vgt^Q - (vgt - vdt)^Q)`, divided
//!   by `1 + DELTA P` for the power `P` it would dissipate.
//!
//! Each gate junction is a diode (`IS`, `N`) that breaks down in reverse
//! as `IBD exp(-v / VBD)`.
//!
//! The gate's charge is one function of `vgs` and `vgd` (Statz et al., IEEE
//! Trans. Electron Devices, 1987, with `XC` and `ACGAM`), whose derivatives
//! are the gate-source and gate-drain capacitances.

use crate::jfet::JfetOp;
use crate::temperature::Temps;
use crate::{DeviceError, BOLTZMANN, CHARGE};
use spice_compact::Params;

/// An exponential's argument is cut off below and continued in a straight
/// line above these.
const MIN_ARG: f64 = -10.0;
const MAX_ARG: f64 = 40.0;

/// A level 2 model's parameters, at `TNOM` and for an area of 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Jfet2Model {
    vto: f64,
    beta: f64,
    lambda: f64,
    lfgam: f64,
    lfg1: f64,
    lfg2: f64,
    vst: f64,
    mvst: f64,
    p: f64,
    q: f64,
    xi: f64,
    mxi: f64,
    z: f64,
    delta: f64,
    is: f64,
    n: f64,
    ibd: f64,
    vbd: f64,
    vbi: f64,
    fc: f64,
    cgs: f64,
    cgd: f64,
    cds: f64,
    xc: f64,
    acgam: f64,
    pub rd: f64,
    pub rs: f64,
}

impl Jfet2Model {
    pub fn read(p: &mut Params) -> Result<Jfet2Model, DeviceError> {
        let vto = match (p.given("vto")?, p.given("vt0")?) {
            (Some(_), Some(_)) => return Err(p.error("vto and vt0 are the same parameter".into())),
            (a, b) => a.or(b).unwrap_or(-2.0),
        };
        let vbi = match (p.positive("vbi")?, p.positive("pb")?) {
            (Some(_), Some(_)) => return Err(p.error("vbi and pb are the same parameter".into())),
            (a, b) => a.or(b).unwrap_or(1.0),
        };
        let new = Jfet2Model {
            vto,
            beta: p.non_negative("beta")?.unwrap_or(1e-4),
            lambda: p.given("lambda")?.unwrap_or(0.0),
            lfgam: p.given("lfgam")?.unwrap_or(0.0),
            lfg1: p.given("lfg1")?.unwrap_or(0.0),
            lfg2: p.given("lfg2")?.unwrap_or(0.0),
            vst: p.non_negative("vst")?.unwrap_or(0.0),
            mvst: p.non_negative("mvst")?.unwrap_or(0.0),
            p: p.positive("p")?.unwrap_or(2.0),
            q: p.positive("q")?.unwrap_or(2.0),
            xi: p.positive("xi")?.unwrap_or(1000.0),
            mxi: p.non_negative("mxi")?.unwrap_or(0.0),
            z: p.positive("z")?.unwrap_or(1.0),
            delta: p.non_negative("delta")?.unwrap_or(0.0),
            is: p.positive("is")?.unwrap_or(1e-14),
            n: p.positive("n")?.unwrap_or(1.0),
            ibd: p.non_negative("ibd")?.unwrap_or(0.0),
            vbd: p.positive("vbd")?.unwrap_or(1.0),
            vbi,
            fc: p.fraction("fc")?.unwrap_or(0.5).min(0.95),
            cgs: p.non_negative("cgs")?.unwrap_or(0.0),
            cgd: p.non_negative("cgd")?.unwrap_or(0.0),
            cds: p.non_negative("cds")?.unwrap_or(0.0),
            xc: p.fraction("xc")?.unwrap_or(0.0),
            acgam: p.given("acgam")?.unwrap_or(0.0),
            rd: p.non_negative("rd")?.unwrap_or(0.0),
            rs: p.non_negative("rs")?.unwrap_or(0.0),
        };
        // Zero is what they are without them, so a card may say so.
        for key in ["taug", "taud"] {
            if p.given(key)?.is_some_and(|v| v != 0.0) {
                return Err(p.error(format!(
                    "{key} is not supported (only 0: no memory of past bias or heating)"
                )));
            }
        }
        if vbi <= vto {
            return Err(p.error(format!("vbi ({vbi} V) must be above vto ({vto} V)")));
        }
        Ok(new)
    }

    /// The transistor of `area`, at `temps`; `Err` says why the model doesn't
    /// hold there.
    pub fn at(&self, area: f64, temps: &Temps, gmin: f64) -> Result<Jfet2, String> {
        let vbi = temps.positive("vbi", temps.potential(self.vbi))?;
        let woo = temps.positive("vbi - vto", vbi - self.vto)?;
        // The junction capacitances' change with temperature, for a grading
        // coefficient of 1/2.
        let growth = temps.capacitance_growth(self.vbi, 0.5);
        let xi_woo = self.xi * woo;
        let alpha = xi_woo / (self.xi + 1.0) / 2.0;
        let vt = temps.vt();
        // As in ngspice, for an area of 1.
        let is = temps.positive("is", self.is * temps.ln_saturation(1.11, 0.0).exp())?;
        Ok(Jfet2 {
            vt,
            vcrit: vt * (vt / (std::f64::consts::SQRT_2 * is)).ln(),
            m: *self,
            beta: self.beta * area,
            delta: self.delta / area,
            is: is * area,
            nvt: temps.t * BOLTZMANN / CHARGE * self.n,
            ibd: self.ibd * area,
            gmin,
            vbi,
            xi_woo,
            za: (1.0 + self.z).sqrt() / 2.0,
            alpha: alpha * alpha,
            d3: self.p / self.q / woo.powf(self.p - self.q),
            vmax: self.fc * vbi,
            cgs: self.cgs * area * growth,
            cgd: self.cgd * area * growth,
            cds: self.cds * area,
        })
    }
}

/// The intrinsic transistor of one instance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Jfet2 {
    m: Jfet2Model,
    beta: f64,
    delta: f64,
    is: f64,
    /// `N` times the thermal voltage, V.
    nvt: f64,
    ibd: f64,
    gmin: f64,
    vbi: f64,
    xi_woo: f64,
    za: f64,
    /// The square of the drain-source voltage over which the gate's charge
    /// moves from one end to the other, V².
    alpha: f64,
    d3: f64,
    /// Where the depletion charge is continued in a parabola, V.
    vmax: f64,
    pub cgs: f64,
    pub cgd: f64,
    pub cds: f64,
    /// Thermal voltage, V, and the gate junctions' critical voltage, for
    /// limiting them.
    pub vt: f64,
    pub vcrit: f64,
}

impl Jfet2 {
    pub fn vto(&self) -> f64 {
        self.m.vto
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

    /// A gate junction's current and conductance at `v`.
    pub fn junction(&self, v: f64) -> (f64, f64) {
        // `i0 (exp(v / vn) - 1)` within the arguments' limits.
        let diode = |i0: f64, vn: f64, v: f64| {
            let arg = v / vn;
            if arg <= MIN_ARG {
                (-i0, 0.0)
            } else if arg < MAX_ARG {
                let e = i0 * arg.exp();
                (e - i0, e / vn)
            } else {
                let e = i0 * MAX_ARG.exp();
                (e * (arg - MAX_ARG + 1.0) - i0, e / vn)
            }
        };
        let (i, g) = diode(self.is, self.nvt, v);
        let (ib, gb) = diode(self.ibd, self.m.vbd, -v);
        (i - ib + self.gmin * v, g + gb + self.gmin)
    }

    /// The drain current (into the drain) at `vgs` and `vgd`, and its
    /// derivatives with respect to `vgs` (at a constant `vds`) and `vds`.
    pub fn channel(&self, vgs: f64, vgd: f64) -> (f64, f64, f64) {
        if vgs < vgd {
            let (i, gm, gds) = self.forward(vgd, vgs);
            (-i, -gm, gds + gm)
        } else {
            self.forward(vgs, vgd)
        }
    }

    /// [`Jfet2::channel`] for `vgs >= vgd`.
    fn forward(&self, vgs: f64, vgd: f64) -> (f64, f64, f64) {
        let m = &self.m;
        let vds = vgs - vgd;
        let vgst = vgs - m.vto - (m.lfgam - m.lfg1 * vgs + m.lfg2 * vgd) * vgd;
        let vst = m.vst * (1.0 + m.mvst * vds);
        if vgst <= MIN_ARG * vst {
            return (0.0, 0.0, 0.0);
        }
        // Below the threshold; `on` is dvgt / dvgst.
        let limit = MAX_ARG * vst;
        let (vgt, on) = if vgst > limit {
            let e = MAX_ARG.exp();
            (e / (e + 1.0) * (vgst - limit) + limit, e / (e + 1.0))
        } else {
            let e = (vgst / vst).exp();
            (vst * (1.0 + e).ln(), e / (1.0 + e))
        };
        // The resistive region's power law.
        let dvdp = self.d3 * vgt.powf(m.p - m.q);
        let vdp = vds * dvdp;
        // Saturation.
        let factor = vgt / (m.mxi * vgt + self.xi_woo);
        let vsat = vgt / (1.0 + factor);
        let a = self.za * vdp + vsat / 2.0;
        let b = a - vsat;
        let knee = vsat * vsat * m.z / 4.0;
        let (ra, rb) = ((a * a + knee).sqrt(), (b * b + knee).sqrt());
        let vdt = ra - rb;
        let dvdt_dvdp = self.za * (a / ra - b / rb);
        let dvdt_dvgt =
            (vdt - vdp * dvdt_dvdp) * (1.0 + m.mxi * factor * factor) / (1.0 + factor) / vgt;
        // The current for BETA = 1 without LAMBDA.
        // (Below the threshold, rounding can make vdt the larger.)
        let rest = (vgt - vdt).max(0.0).powf(m.q - 1.0);
        let full = vgt.powf(m.q - 1.0);
        let mut i = vdt * rest + vgt * (full - rest);
        let mut gds = m.q * rest;
        let mut gm = m.q * (full - rest) + gds * dvdt_dvgt;
        gds *= dvdt_dvdp;
        gm += gds * (m.p - m.q) * vdp / vgt;
        gds *= dvdp;
        if vst != 0.0 {
            gds += gm * m.vst * m.mvst * (vgt - vgst * on) / vst;
        }
        gm *= on;
        // vgd changes against vds, and with it the threshold.
        let feedback = 2.0 * m.lfg2 * vgd - m.lfg1 * vgs + m.lfgam;
        gds += gm * feedback;
        gm *= 1.0 + m.lfg1 * vgd - feedback;
        // Channel length modulation and heating.
        let scale = self.beta * (1.0 + m.lambda * vds);
        gm *= scale;
        gds = self.beta * m.lambda * i + gds * scale;
        i *= scale;
        let hot = 1.0 + vds * i * self.delta;
        i /= hot;
        (i, gm / (hot * hot), gds / (hot * hot) - self.delta * i * i)
    }

    /// The gate's charge at `vgs` and `vgd`, C, and its derivatives with
    /// respect to each: the capacitances.
    pub fn charge(&self, vgs: f64, vgd: f64) -> (f64, f64, f64) {
        let (gamma, pb) = (self.m.acgam, self.vbi);
        let vds = vgs - vgd;
        let d1_xc = 1.0 - self.m.xc;
        let vert = (vds * vds + self.alpha).sqrt();
        let veff = 0.5 * (vgs + vgd + vert) + gamma * vds;
        let vnr = d1_xc * (veff - self.m.vto);
        let vnrt = (vnr * vnr + 0.04).sqrt();
        let vnew = veff + 0.5 * (vnrt - vnr);
        let (qrt, ext, par) = if vnew < self.vmax {
            ((1.0 - vnew / pb).sqrt(), 0.0, 1.0)
        } else {
            let vx = 0.5 * (vnew - self.vmax);
            let par = 1.0 + vx / (pb - self.vmax);
            let qrt = (1.0 - self.vmax / pb).sqrt();
            (qrt, vx * (1.0 + par) / qrt, par)
        };
        let c = 0.5 * self.cgs / qrt * (1.0 + self.m.xc + d1_xc * vnr / vnrt) * par;
        let cpm = vds / vert;
        let plus = 0.5 * (1.0 + cpm);
        let minus = plus - cpm;
        (
            self.cgs * (2.0 * pb * (1.0 - qrt) + ext) + self.cgd * (veff - vert),
            c * (plus + gamma) + self.cgd * (minus + gamma),
            c * (minus - gamma) + self.cgd * (plus - gamma),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::temperature::kelvin;

    /// Well below the threshold, where `vgt` and `vdt` are the same but for
    /// their rounding.
    #[test]
    fn a_transistor_far_below_threshold_has_a_current() {
        let card = "PJF(LEVEL=2 VTO=-1 BETA=1m LAMBDA=0.02 LFGAM=0.03 VST=0.05 MVST=0.1 P=1.8 \
                    Q=2.2 DELTA=0.4)";
        let netlist = format!("t\nJ1 d g s x\n.model x {card}\n.op\n.end\n");
        let netlist = spice_netlist::parse(&netlist).unwrap();
        let mut p = Params::new(&netlist.models["x"], "JFET");
        let m = Jfet2Model::read(&mut p).unwrap();
        let j = m.at(2.0, &Temps::default(), 1e-12).unwrap();
        for k in 0..2000 {
            let vgs = -3.0 + 0.001 * f64::from(k);
            for vds in [0.1, 0.8, 5.0] {
                let (i, gm, gds) = j.channel(vgs, vgs - vds);
                assert!(
                    i >= 0.0 && gm.is_finite() && gds.is_finite(),
                    "{vgs} {vds}: {i} {gm} {gds}"
                );
            }
        }
    }

    #[test]
    fn matches_ngspice() {
        let mut current: Option<(&str, Jfet2)> = None;
        let mut points = 0;
        let table = include_str!("../testdata/jfet2.txt");
        for line in table.lines().filter(|l| !l.starts_with('#')) {
            if let Some(model) = line.strip_prefix("model ") {
                let (celsius, card) = model.split_once(' ').unwrap();
                let netlist = format!("t\nJ1 d g s x\n.model x {card}\n.op\n.end\n");
                let netlist = spice_netlist::parse(&netlist).unwrap();
                let mut p = Params::new(&netlist.models["x"], "JFET");
                p.given("level").unwrap();
                let m = Jfet2Model::read(&mut p).unwrap();
                p.finish().unwrap();
                let temps = Temps {
                    t: kelvin(celsius.parse().unwrap()).unwrap(),
                    tnom: kelvin(27.0).unwrap(),
                };
                current = Some((model, m.at(2.0, &temps, 1e-12).unwrap()));
                continue;
            }
            let (model, j) = current.unwrap();
            let row: Vec<f64> = line.split(' ').map(|x| x.parse().unwrap()).collect();
            let (vgs, vgd) = (row[0], row[0] - row[1]);
            let (i, gm, gds) = j.channel(vgs, vgd);
            let ((igs, ggs), (igd, ggd)) = (j.junction(vgs), j.junction(vgd));
            let (_, cgs, cgd) = j.charge(vgs, vgd);
            let ours = [i - igd, gm, gds, igs + igd, ggs, ggd, cgs, cgd];
            for (k, (a, b)) in ours.iter().zip(&row[2..]).enumerate() {
                let scale = if k == 0 {
                    i.abs().max(b.abs())
                } else {
                    b.abs()
                };
                assert!(
                    (a - b).abs() <= 1e-8 * scale + 1e-22,
                    "{model} at {line}: number {k} is {a:e}"
                );
            }
            // The derivatives are the functions' own.
            let h = 1e-6;
            let slope = |f: &dyn Fn(f64) -> f64| (f(h) - f(-h)) / (2.0 * h);
            let (g, c) = (gm.abs() + gds.abs() + 1e-9, cgs + cgd + 1e-20);
            for (got, scale, want) in [
                (gm, g, slope(&|h| j.channel(vgs + h, vgd + h).0)),
                (gds, g, slope(&|h| j.channel(vgs, vgd - h).0)),
                (cgs, c, slope(&|h| j.charge(vgs + h, vgd).0)),
                (cgd, c, slope(&|h| j.charge(vgs, vgd + h).0)),
            ] {
                assert!(
                    (got - want).abs() <= 1e-3 * scale,
                    "{model} at {line}: {got:e} but the slope is {want:e}"
                );
            }
            points += 1;
        }
        assert_eq!(points, 5 * 25);
    }
}
