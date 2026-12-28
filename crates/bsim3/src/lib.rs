//! BSIM3v3.3, the Berkeley short-channel MOSFET model, as ngspice has it
//! (`LEVEL=8` or `49`, `VERSION=3.3`).
//!
//! The BSIM3 equations were developed by the UC Berkeley BSIM Research Group
//! (JianHui Huang, Min-Chie Jeng, Mansun Chan, Weidong Liu, Xuemei Xi and
//! others). Copyright 2004 Regents of the University of California. All
//! rights reserved. This crate is under their terms, in `LICENSE`, and not under
//! the licence of the rest of spice-rs.
//!
//! What this has: the threshold with body, short and narrow channel, lateral
//! doping and drain effects; one expression of the gate overdrive from
//! subthreshold to strong inversion; mobility degradation (`MOBMOD` 1 to 3);
//! velocity saturation; channel length modulation, DIBL and substrate
//! current effects on the output resistance; the substrate current; poly
//! depletion (`NGATE`); `RDSW` inside the channel equations; the charges of
//! `CAPMOD` 2 and 3 (the default) with the `XPART` partition; bias-dependent
//! overlaps and fringing; bulk junctions with their `IJTH` limit;
//! temperature; and the `L`, `W` and `P` size terms of every parameter that
//! has them (`BINUNIT`).
//!
//! What it doesn't, and refuses by name: `CAPMOD` 0 and 1, the
//! non-quasi-static model (`NQSMOD`, `ACNQSMOD`), the `ACM` area models,
//! other versions, and the `..._MAX` safe operating area limits. The noise
//! parameters are accepted, but `.noise` is refused.
//!
//! The names and the order of the steps in [`Bsim3::op`] and
//! [`Bsim3::charge`] are those of ngspice's `b3ld.c`; the derivatives come
//! with the values ([`Dual`]).

use spice_compact::{
    sized, smooth, Card, Compact, DeviceError, Dual, Evaluation, Geometry, Params, Polarity,
    Shrink, Terminals,
};
use spice_netlist::Model;
use std::f64::consts::PI;

/// The model's own constants, which differ a little from the rest of the
/// simulator's.
const EPS_OX: f64 = 3.453133e-11;
const EPS_SI: f64 = 1.03594e-10;
const CHARGE: f64 = 1.60219e-19;
const K_OVER_Q: f64 = 8.617087e-5;
/// Where an exponential is cut off, and its values there.
const EXP_THRESHOLD: f64 = 34.0;
const MAX_EXP: f64 = 5.834617425e14;
const MIN_EXP: f64 = 1.713908431e-15;
/// The widths, V, over which the charge equations turn from one region to
/// the next.
const DELTA_1: f64 = 0.02;
const DELTA_3: f64 = 0.02;
const DELTA_4: f64 = 0.02;

/// `1 + x`, bent to stay positive for `x` below -0.5.
fn above_zero(x: Dual) -> Dual {
    if x.v >= -0.5 {
        1.0 + x
    } else {
        (1.0 + 3.0 * x) / (3.0 + 8.0 * x)
    }
}

/// What a parameter's default can depend on.
struct Defaults {
    nmos: bool,
    mobmod: u8,
    /// `CF`'s, F/m.
    cf: f64,
    drout: f64,
}

sized! { c: Defaults;
    cdsc "cdsc" 2.4e-4;
    cdscb "cdscb" 0.0;
    cdscd "cdscd" 0.0;
    cit "cit" 0.0;
    nfactor "nfactor" 1.0;
    xj "xj" 0.15e-6;
    vsat "vsat" 8e4;
    at "at" 3.3e4;
    a0 "a0" 1.0;
    ags "ags" 0.0;
    a1 "a1" 0.0;
    a2 "a2" 1.0;
    keta "keta" -0.047;
    nsub "nsub" 6e16;
    npeak "nch" 1.7e17;
    ngate "ngate" 0.0;
    gamma1 "gamma1" 0.0;
    gamma2 "gamma2" 0.0;
    vbx "vbx" 0.0;
    vbm "vbm" -3.0;
    xt "xt" 1.55e-7;
    vfb "vfb" 0.0;
    k1 "k1" 0.0;
    kt1 "kt1" -0.11;
    kt1l "kt1l" 0.0;
    k2 "k2" 0.0;
    kt2 "kt2" 0.022;
    k3 "k3" 80.0;
    k3b "k3b" 0.0;
    w0 "w0" 2.5e-6;
    nlx "nlx" 1.74e-7;
    dvt0 "dvt0" 2.2;
    dvt1 "dvt1" 0.53;
    dvt2 "dvt2" -0.032;
    dvt0w "dvt0w" 0.0;
    dvt1w "dvt1w" 5.3e6;
    dvt2w "dvt2w" -0.032;
    drout "drout" 0.56;
    dsub "dsub" c.drout;
    vth0 "vth0" if c.nmos { 0.7 } else { -0.7 };
    ua "ua" 2.25e-9;
    ua1 "ua1" 4.31e-9;
    ub "ub" 5.87e-19;
    ub1 "ub1" -7.61e-18;
    uc "uc" if c.mobmod == 3 { -0.0465 } else { -0.0465e-9 };
    uc1 "uc1" if c.mobmod == 3 { -0.056 } else { -0.056e-9 };
    u0 "u0" if c.nmos { 0.067 } else { 0.025 };
    ute "ute" -1.5;
    voff "voff" -0.08;
    delta "delta" 0.01;
    rdsw "rdsw" 0.0;
    prwg "prwg" 0.0;
    prwb "prwb" 0.0;
    prt "prt" 0.0;
    eta0 "eta0" 0.08;
    etab "etab" -0.07;
    pclm "pclm" 1.3;
    pdibl1 "pdiblc1" 0.39;
    pdibl2 "pdiblc2" 0.0086;
    pdiblb "pdiblcb" 0.0;
    pscbe1 "pscbe1" 4.24e8;
    pscbe2 "pscbe2" 1e-5;
    pvag "pvag" 0.0;
    wr "wr" 1.0;
    dwg "dwg" 0.0;
    dwb "dwb" 0.0;
    b0 "b0" 0.0;
    b1 "b1" 0.0;
    alpha0 "alpha0" 0.0;
    alpha1 "alpha1" 0.0;
    beta0 "beta0" 30.0;
    // For the models this doesn't have: accepted, as they do nothing here.
    _elm "elm" 5.0;
    _vfbcv "vfbcv" -1.0;
    cgsl "cgsl" 0.0;
    cgdl "cgdl" 0.0;
    ckappa "ckappa" 0.6;
    cf "cf" c.cf;
    clc "clc" 0.1e-6;
    cle "cle" 0.6;
    acde "acde" 1.0;
    moin "moin" 15.0;
    noff "noff" 1.0;
    voffcv "voffcv" 0.0;
}

/// Which parameters the card gives, where that matters.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Given {
    k1: bool,
    k2: bool,
    vth0: bool,
    vfb: bool,
    gamma1: bool,
    gamma2: bool,
    vbx: bool,
    npeak: bool,
}

/// One part of a bulk junction's capacitance: at zero bias, its grading and
/// potential, and how the capacitance and the potential change with
/// temperature.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Junction {
    c: f64,
    m: f64,
    pb: f64,
    tc: f64,
    tpb: f64,
}

/// A `.model` card.
#[derive(Debug, Clone, PartialEq)]
pub struct Bsim3Model {
    polarity: Polarity,
    /// °C.
    tnom: Option<f64>,
    sized: Coefficients,
    given: Given,
    mobmod: u8,
    capmod: u8,
    /// `BINUNIT=1`: the size terms are per micrometre.
    micrometres: bool,
    /// `PARAMCHK=1`: move some parameters into their range.
    check: bool,
    tox: f64,
    toxm: f64,
    cgso: f64,
    cgdo: f64,
    cgbo: f64,
    xpart: f64,
    rsh: f64,
    js: f64,
    jsw: f64,
    nj: f64,
    xti: f64,
    ijth: f64,
    /// The bottom's, the sidewall's and the gate edge's capacitance.
    junctions: [Junction; 3],
    length: Shrink,
    length_cv: Shrink,
    width: Shrink,
    width_cv: Shrink,
    xl: f64,
    xw: f64,
}

impl Bsim3Model {
    pub fn read(m: &Model, polarity: Polarity) -> Result<Bsim3Model, DeviceError> {
        let mut p = Params::new(m, "BSIM3");
        p.given("level")?;
        if let Some(v) = p.given("version")? {
            if !(3.3..3.4).contains(&v) {
                return Err(p.error(format!("version {v} is not supported (only 3.3)")));
            }
        }
        let tnom = p.given("tnom")?;
        let mobmod = p.choice("mobmod", 1, &[1, 2, 3])?;
        let capmod = p.choice("capmod", 3, &[2, 3])?;
        let micrometres = p.choice("binunit", 1, &[0, 1, 2])? == 1;
        let check = p.choice("paramchk", 0, &[0, 1])? == 1;
        for key in ["nqsmod", "acnqsmod", "acm", "calcacm"] {
            p.choice(key, 0, &[0])?;
        }
        // Only `.noise`, which is refused, would use these; the last four
        // only choose between models.
        for key in [
            "noimod", "noia", "noib", "noic", "em", "ef", "af", "kf", "lintnoi", "lmin", "lmax",
            "wmin", "wmax",
        ] {
            p.given(key)?;
        }
        let tox = p.positive("tox")?.unwrap_or(150e-10);
        let cox = EPS_OX / tox;
        let given = Given {
            k1: p.has("k1"),
            k2: p.has("k2"),
            vth0: p.has("vth0") || p.has("vtho"),
            vfb: p.has("vfb"),
            gamma1: p.has("gamma1"),
            gamma2: p.has("gamma2"),
            vbx: p.has("vbx"),
            npeak: p.has("nch"),
        };
        let defaults = Defaults {
            nmos: polarity == Polarity::N,
            mobmod,
            cf: 2.0 * EPS_OX / PI * (1.0 + 0.4e-6 / tox).ln(),
            drout: p.given("drout")?.unwrap_or(0.56),
        };
        let mut sized = Coefficients::read(&mut p, &defaults)?;
        for (k, key) in ["vtho", "lvtho", "wvtho", "pvtho"].into_iter().enumerate() {
            if let Some(v) = p.given(key)? {
                sized.vth0[k] = v;
            }
        }
        // A doping in 1/m³ is taken as such.
        for c in &mut sized.npeak {
            if *c > 1e20 {
                *c *= 1e-6;
            }
        }
        for (k, c) in sized.ngate.iter_mut().enumerate() {
            if *c > if k == 0 { 1.000001e24 } else { 1e23 } {
                *c *= 1e-6;
            }
        }
        let mut get = |key: &'static str, default: f64| Ok(p.given(key)?.unwrap_or(default));
        let int = get("lint", 0.0)?;
        let length = Shrink {
            int,
            l: get("ll", 0.0)?,
            ln: get("lln", 1.0)?,
            w: get("lw", 0.0)?,
            wn: get("lwn", 1.0)?,
            wl: get("lwl", 0.0)?,
        };
        let length_cv = Shrink {
            int: get("dlc", int)?,
            l: get("llc", length.l)?,
            w: get("lwc", length.w)?,
            wl: get("lwlc", length.wl)?,
            ..length
        };
        let int = get("wint", 0.0)?;
        let width = Shrink {
            int,
            l: get("wl", 0.0)?,
            ln: get("wln", 1.0)?,
            w: get("ww", 0.0)?,
            wn: get("wwn", 1.0)?,
            wl: get("wwl", 0.0)?,
        };
        let width_cv = Shrink {
            int: get("dwc", int)?,
            l: get("wlc", width.l)?,
            w: get("wwc", width.w)?,
            wl: get("wwlc", width.wl)?,
            ..width
        };
        let (xl, xw) = (get("xl", 0.0)?, get("xw", 0.0)?);
        let xpart = get("xpart", 0.0)?;
        if xpart < 0.0 {
            // ngspice then has none of the channel's charges.
            return Err(p.error("a negative xpart is not supported".into()));
        }
        let bottom = Junction {
            c: get("cj", 5e-4)?,
            m: get("mj", 0.5)?,
            pb: get("pb", 1.0)?,
            tc: get("tcj", 0.0)?,
            tpb: get("tpb", 0.0)?,
        };
        let side = Junction {
            c: get("cjsw", 5e-10)?,
            m: get("mjsw", 0.33)?,
            pb: get("pbsw", 1.0)?,
            tc: get("tcjsw", 0.0)?,
            tpb: get("tpbsw", 0.0)?,
        };
        let gate_edge = Junction {
            c: get("cjswg", side.c)?,
            m: get("mjswg", side.m)?,
            pb: get("pbswg", side.pb)?,
            tc: get("tcjswg", 0.0)?,
            tpb: get("tpbswg", 0.0)?,
        };
        // An overlap comes from DLC where the card gives that, or else from
        // the junction's depth.
        let dlc = p.has("dlc").then_some(length_cv.int).filter(|&d| d > 0.0);
        let overlap = |low: f64| match dlc {
            Some(dlc) => dlc * cox - low,
            None => 0.6 * sized.xj[0] * cox,
        };
        let new = Bsim3Model {
            polarity,
            tnom,
            given,
            mobmod,
            capmod,
            micrometres,
            check,
            tox,
            toxm: p.positive("toxm")?.unwrap_or(tox),
            cgso: p.given("cgso")?.unwrap_or(overlap(sized.cgsl[0])),
            cgdo: p.given("cgdo")?.unwrap_or(overlap(sized.cgdl[0])),
            cgbo: p.given("cgbo")?.unwrap_or(2.0 * width_cv.int * cox),
            xpart,
            rsh: p.non_negative("rsh")?.unwrap_or(0.0),
            js: p.non_negative("js")?.unwrap_or(1e-4),
            jsw: p.non_negative("jsw")?.unwrap_or(0.0),
            nj: p.positive("nj")?.unwrap_or(1.0),
            xti: p.given("xti")?.unwrap_or(3.0),
            ijth: p.non_negative("ijth")?.unwrap_or(0.1),
            junctions: [bottom, side, gate_edge],
            length,
            length_cv,
            width,
            width_cv,
            xl,
            xw,
            sized,
        };
        for j in &new.junctions {
            if j.c < 0.0 || !(0.0..1.0).contains(&j.m) {
                return Err(p.error(
                    "a junction capacitance must not be negative, and its grading \
                     coefficient must be at least 0 and below 1"
                        .into(),
                ));
            }
        }
        p.finish()?;
        Ok(new)
    }

    /// The transistor of this geometry (ngspice's `b3temp.c`); see
    /// [`Card::at`].
    fn transistor(&self, g: &Geometry, t: f64, tnom: f64, gmin: f64) -> Result<Bsim3, String> {
        let sign = self.polarity.sign();
        let ratio = t / tnom;
        let vtm0 = K_OVER_Q * tnom;
        let vtm = K_OVER_Q * t;
        let gap = |t: f64| 1.16 - 7.02e-4 * t * t / (t + 1108.0);
        let eg0 = gap(tnom);
        let ni = 1.45e10
            * (tnom / 300.15)
            * (tnom / 300.15).sqrt()
            * (21.5565981 - eg0 / (2.0 * vtm0)).exp();
        let cox = EPS_OX / self.tox;
        let factor1 = (EPS_SI / EPS_OX * self.tox).sqrt();

        let leff = g.l + self.xl - 2.0 * self.length.at(g.l, g.w);
        let weff = g.w + self.xw - 2.0 * self.width.at(g.l, g.w);
        let leff_cv = g.l + self.xl - 2.0 * self.length_cv.at(g.l, g.w);
        let weff_cv = g.w + self.xw - 2.0 * self.width_cv.at(g.l, g.w);
        for (name, v) in [
            ("length", leff),
            ("width", weff),
            ("length for charges", leff_cv),
            ("width for charges", weff_cv),
        ] {
            if v.is_nan() || v <= 0.0 {
                return Err(format!("the effective channel {name} is {v:e} m"));
            }
        }
        let unit = if self.micrometres { 1e-6 } else { 1.0 };
        let mut s = self
            .sized
            .at([unit / leff, unit / weff, unit * unit / (leff * weff)]);

        let abulk_cv = 1.0 + (s.clc / leff_cv).powf(s.cle);
        let t0 = ratio - 1.0;
        s.ua += s.ua1 * t0;
        s.ub += s.ub1 * t0;
        s.uc += s.uc1 * t0;
        if s.u0 > 1.0 {
            // Given in cm²/(V s).
            s.u0 /= 1e4;
        }
        let u0 = s.u0 * ratio.powf(s.ute);
        let vsat = s.vsat - s.at * t0;
        let mut rds0 = (s.rdsw + s.prt * t0) / (weff * 1e6).powf(s.wr);
        for (ok, what) in [
            (s.nlx >= -leff, "nlx is below minus the channel length"),
            (s.npeak > 0.0, "nch isn't positive"),
            (s.nsub > 0.0, "nsub isn't positive"),
            ((0.0..=1e25).contains(&s.ngate), "ngate is out of range"),
            (s.xj > 0.0, "xj isn't positive"),
            (s.dvt1 >= 0.0, "dvt1 is negative"),
            (s.dvt1w >= 0.0, "dvt1w is negative"),
            (s.w0 != -weff, "w0 is minus the channel width"),
            (s.dsub >= 0.0, "dsub is negative"),
            (s.b1 != -weff, "b1 is minus the channel width"),
            (u0 > 0.0, "u0 isn't positive at this temperature"),
            (s.delta >= 0.0, "delta is negative"),
            (vsat > 0.0, "vsat isn't positive at this temperature"),
            (s.pclm > 0.0, "pclm isn't positive"),
            (s.drout >= 0.0, "drout is negative"),
            (s.clc >= 0.0, "clc is negative"),
        ] {
            if !ok {
                return Err(format!(
                    "the BSIM3 model doesn't hold for this size: {what}"
                ));
            }
        }
        let (mut cgso, mut cgdo, mut cgbo) = (self.cgso, self.cgdo, self.cgbo);
        if self.check {
            if s.a2 < 0.01 {
                s.a2 = 0.01;
            } else if s.a2 > 1.0 {
                (s.a2, s.a1) = (1.0, 0.0);
            }
            if s.rdsw < 0.0 || (rds0 > 0.0 && rds0 < 0.001) {
                rds0 = 0.0;
            }
            (cgso, cgdo, cgbo) = (cgso.max(0.0), cgdo.max(0.0), cgbo.max(0.0));
        }
        if rds0 < 0.0 {
            return Err(format!("RDSW comes to {rds0:e} ohms, which is negative"));
        }

        if !self.given.npeak && self.given.gamma1 {
            let t0 = s.gamma1 * cox;
            s.npeak = 3.021e22 * t0 * t0;
        }
        let phi = 2.0 * vtm0 * (s.npeak / ni).ln();
        if phi.is_nan() || phi <= 0.0 {
            return Err(format!(
                "nch ({:e} per cm³) gives no surface potential",
                s.npeak
            ));
        }
        let sqrt_phi = phi.sqrt();
        let doping = s.npeak * 1e6;
        let xdep0 = (2.0 * EPS_SI / (CHARGE * doping)).sqrt() * sqrt_phi;
        let vbi = vtm0 * (1e20 * s.npeak / (ni * ni)).ln();
        s.acde *= (s.npeak / 2e16).powf(-0.25);
        if self.given.k1 || self.given.k2 {
            if !self.given.k1 {
                s.k1 = 0.53;
            }
            if !self.given.k2 {
                s.k2 = -0.0186;
            }
        } else {
            if !self.given.vbx {
                s.vbx = phi - 7.7348e-4 * s.npeak * s.xt * s.xt;
            }
            s.vbx = -s.vbx.abs();
            s.vbm = -s.vbm.abs();
            if !self.given.gamma1 {
                s.gamma1 = 5.753e-12 * s.npeak.sqrt() / cox;
            }
            if !self.given.gamma2 {
                s.gamma2 = 5.753e-12 * s.nsub.sqrt() / cox;
            }
            let t0 = s.gamma1 - s.gamma2;
            let t1 = (phi - s.vbx).sqrt() - sqrt_phi;
            let t2 = (phi * (phi - s.vbm)).sqrt() - phi;
            s.k2 = t0 * t1 / (2.0 * t2 + s.vbm);
            s.k1 = s.gamma2 - 2.0 * s.k2 * (phi - s.vbm).sqrt();
        }
        let mut vbsc = -30.0;
        if s.k2 < 0.0 {
            let t0 = 0.5 * s.k1 / s.k2;
            vbsc = (0.9 * (phi - t0 * t0)).clamp(-30.0, -3.0);
        }
        let vbsc = vbsc.min(s.vbm);
        if !self.given.vfb {
            s.vfb = if self.given.vth0 {
                sign * s.vth0 - phi - s.k1 * sqrt_phi
            } else {
                -1.0
            };
        }
        if !self.given.vth0 {
            s.vth0 = sign * (s.vfb + phi + s.k1 * sqrt_phi);
        }
        let k1ox = s.k1 * self.tox / self.toxm;
        let k2ox = s.k2 * self.tox / self.toxm;

        let t1 = (EPS_SI / EPS_OX * self.tox * xdep0).sqrt();
        let twice = |t0: f64| t0 + 2.0 * t0 * t0;
        let theta0vb0 = twice((-0.5 * s.dsub * leff / t1).exp());
        let theta_rout = s.pdibl1 * twice((-0.5 * s.drout * leff / t1).exp()) + s.pdibl2;

        // The flat-band voltage of the charge equations, at zero bias.
        let v0 = vbi - phi;
        let lt = factor1 * xdep0.sqrt();
        let short = |arg: f64| {
            let t1 = if arg > -EXP_THRESHOLD {
                arg.exp()
            } else {
                MIN_EXP
            };
            t1 * (1.0 + 2.0 * t1)
        };
        let narrow = s.dvt0w * short(-0.5 * s.dvt1w * weff * leff / lt) * v0;
        let channel = s.dvt0 * short(-0.5 * s.dvt1 * leff / lt) * v0;
        let t4 = self.tox * phi / (weff + s.w0);
        let t5 = k1ox * ((1.0 + s.nlx / leff).sqrt() - 1.0) * sqrt_phi
            + (s.kt1 + s.kt1l / leff) * (ratio - 1.0);
        let vfbzb = sign * s.vth0 - narrow - channel + s.k3 * t4 + t5 - phi - s.k1 * sqrt_phi;

        // The bulk junctions.
        let growth = if t == tnom {
            1.0
        } else {
            ((eg0 / vtm0 - gap(t) / vtm + self.xti * ratio.ln()) / self.nj).exp()
        };
        let nvtm = vtm * self.nj;
        let [ad, as_, pd, ps] = [g.ad, g.as_, g.pd, g.ps].map(|size| size.unwrap_or(0.0));
        let diode = |area: f64, perimeter: f64| {
            let is = if area <= 0.0 && perimeter <= 0.0 {
                1e-14
            } else {
                (area * self.js + perimeter * self.jsw) * growth
            };
            let limit = (is > 0.0 && self.ijth > 0.0).then(|| {
                let v = nvtm * (self.ijth / is + 1.0).ln();
                (v, is * (v / nvtm).exp())
            });
            Diode { is, limit }
        };
        let rise = t - tnom;
        let part = |j: &Junction, size: f64| Part {
            c: (1.0 + j.tc * rise).max(0.0) * j.c * size,
            m: j.m,
            pb: (j.pb.max(0.1) - j.tpb * rise).max(0.01),
        };
        let [bottom, side, edge] = &self.junctions;
        let depletion = |area: f64, perimeter: f64| {
            [
                part(bottom, area),
                part(side, (perimeter - weff).max(0.0)),
                part(edge, perimeter.min(weff)),
            ]
        };

        let shift = sign * g.delvto;
        let vth0 = sign * s.vth0 + shift;
        Ok(Bsim3 {
            m: g.m,
            gmin,
            mobmod: self.mobmod,
            capmod: self.capmod,
            xpart: self.xpart,
            tox: self.tox,
            cox,
            factor1,
            vtm,
            temp_ratio: ratio - 1.0,
            leff,
            weff,
            leff_cv,
            weff_cv,
            abulk_cv,
            u0: u0 * g.mulu0,
            vsat,
            rds0,
            cgso: (cgso + s.cf) * weff_cv,
            cgdo: (cgdo + s.cf) * weff_cv,
            cgbo: cgbo * leff_cv,
            phi,
            sqrt_phi,
            xdep0,
            litl: (3.0 * s.xj * self.tox).sqrt(),
            vbi,
            cdep0: (CHARGE * EPS_SI * doping / 2.0 / phi).sqrt(),
            ldeb: (EPS_SI * vtm0 / (CHARGE * doping)).sqrt() / 3.0,
            vbsc,
            vth0,
            vfb: s.vfb + shift,
            vfbzb: vfbzb + shift,
            k1ox,
            k2ox,
            theta0vb0,
            theta_rout,
            nvtm,
            source: diode(as_, ps),
            drain: diode(ad, pd),
            source_caps: depletion(as_, ps),
            drain_caps: depletion(ad, pd),
            s,
        })
    }
}

/// A bulk junction's current.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Diode {
    is: f64,
    /// Where the exponential goes on as a straight line, V, and `is` times
    /// the exponential there, A.
    limit: Option<(f64, f64)>,
}

/// One part of a bulk junction's capacitance.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Part {
    c: f64,
    m: f64,
    pb: f64,
}

/// The transistor of one instance (the names are ngspice's).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Bsim3 {
    s: Sized,
    m: f64,
    gmin: f64,
    mobmod: u8,
    capmod: u8,
    xpart: f64,
    tox: f64,
    cox: f64,
    factor1: f64,
    vtm: f64,
    /// `T / TNOM - 1`.
    temp_ratio: f64,
    leff: f64,
    weff: f64,
    leff_cv: f64,
    weff_cv: f64,
    abulk_cv: f64,
    u0: f64,
    vsat: f64,
    rds0: f64,
    cgso: f64,
    cgdo: f64,
    cgbo: f64,
    phi: f64,
    sqrt_phi: f64,
    xdep0: f64,
    litl: f64,
    vbi: f64,
    cdep0: f64,
    ldeb: f64,
    vbsc: f64,
    /// In the NMOS frame, as are the next two.
    vth0: f64,
    vfb: f64,
    vfbzb: f64,
    k1ox: f64,
    k2ox: f64,
    theta0vb0: f64,
    theta_rout: f64,
    nvtm: f64,
    source: Diode,
    drain: Diode,
    source_caps: [Part; 3],
    drain_caps: [Part; 3],
}

/// The bias as the channel's equations see it, with what the current and the
/// charges have in common.
struct Op {
    vds: Dual,
    vbseff: Dual,
    phis: Dual,
    sqrt_phis: Dual,
    vth: Dual,
    n: Dual,
    vgs_eff: Dual,
    vgst: Dual,
}

/// The exponential of `x`, or its value at the lower limit below that.
fn exp_above(x: Dual) -> Dual {
    if x.v > -EXP_THRESHOLD {
        x.exp()
    } else {
        MIN_EXP.into()
    }
}

impl Bsim3 {
    /// `vds`, `vgs` and `vbs` of the mode at `v`, and whether it is the
    /// normal one, where the drain is the end with the higher voltage.
    fn mode(v: [f64; 3]) -> ([Dual; 3], bool) {
        let [vgs, vds, vbs] = std::array::from_fn(|k| Dual::var(v[k], k));
        if vds.v >= 0.0 {
            ([vgs, vds, vbs], true)
        } else {
            ([vgs - vds, -vds, vbs - vds], false)
        }
    }

    /// The threshold and the gate overdrive.
    fn op(&self, [vgs, vds, vbs]: [Dual; 3]) -> Op {
        let s = &self.s;
        let (phi, sqrt_phi, leff) = (self.phi, self.sqrt_phi, self.leff);
        let t0 = vbs - self.vbsc - 0.001;
        let mut vbseff = self.vbsc + smooth(t0, (-0.004 * self.vbsc).into());
        if vbseff.v < vbs.v {
            vbseff = vbseff.with_value(vbs.v);
        }
        let (phis, sqrt_phis);
        if vbseff.v > 0.0 {
            phis = phi * (phi / (phi + vbseff));
            sqrt_phis = phi * sqrt_phi / (phi + 0.5 * vbseff);
        } else {
            phis = phi - vbseff;
            sqrt_phis = phis.sqrt();
        }
        let xdep = self.xdep0 * sqrt_phis / sqrt_phi;

        // The threshold.
        let v0 = self.vbi - phi;
        let t3 = xdep.sqrt();
        let lt1 = self.factor1 * t3 * above_zero(s.dvt2 * vbseff);
        let ltw = self.factor1 * t3 * above_zero(s.dvt2w * vbseff);
        let short = |arg: Dual| {
            let t1 = exp_above(arg);
            t1 * (1.0 + 2.0 * t1)
        };
        let theta0 = short(-0.5 * s.dvt1 * leff / lt1);
        let delt_vth = s.dvt0 * theta0 * v0;
        let narrow = s.dvt0w * short(-0.5 * s.dvt1w * self.weff * leff / ltw) * v0;
        let t1 = self.k1ox * ((1.0 + s.nlx / leff).sqrt() - 1.0) * sqrt_phi
            + (s.kt1 + s.kt1l / leff + s.kt2 * vbseff) * self.temp_ratio;
        let tmp2 = self.tox * phi / (self.weff + s.w0);
        let mut t3 = s.eta0 + s.etab * vbseff;
        if t3.v < 1e-4 {
            t3 = (2e-4 - t3) / (3.0 - 2e4 * t3);
        }
        let dibl = t3 * self.theta0vb0 * vds;
        let vth = self.vth0 - s.k1 * sqrt_phi + self.k1ox * sqrt_phis
            - self.k2ox * vbseff
            - delt_vth
            - narrow
            + (s.k3 + s.k3b * vbseff) * tmp2
            + t1
            - dibl;

        // The subthreshold swing.
        let tmp2 = s.nfactor * EPS_SI / xdep;
        let tmp3 = s.cdsc + s.cdscb * vbseff + s.cdscd * vds;
        let n = above_zero((tmp2 + tmp3 * theta0 + s.cit) / self.cox);

        // The depletion of a polysilicon gate.
        let t0 = self.vfb + phi;
        let vgs_eff = if s.ngate > 1e18 && s.ngate < 1e25 && vgs.v > t0 {
            let t1 = 1e6 * CHARGE * EPS_SI * s.ngate / (self.cox * self.cox);
            let t4 = (1.0 + 2.0 * (vgs - t0) / t1).sqrt();
            let t2 = t1 * (t4 - 1.0);
            let t7 = 1.12 - 0.5 * t2 * t2 / t1 - 0.05;
            vgs - (1.12 - smooth(t7, 0.224.into()))
        } else {
            vgs
        };
        Op {
            vds,
            vbseff,
            phis,
            sqrt_phis,
            vth,
            n,
            vgs_eff,
            vgst: vgs_eff - vth,
        }
    }

    /// The bulk charge factor of the channel at `vgsteff`, and at 0.
    fn abulk(&self, o: &Op, vgsteff: Dual) -> [Dual; 2] {
        let (s, leff) = (&self.s, self.leff);
        let t1 = 0.5 * self.k1ox / o.sqrt_phis;
        let xdep = self.xdep0 * o.sqrt_phis / self.sqrt_phi;
        let t5 = leff / (leff + 2.0 * (s.xj * xdep).sqrt());
        let t2 = s.a0 * t5 + s.b0 / (self.weff + s.b1);
        let abulk0 = 1.0 + t1 * t2;
        let abulk = abulk0 - t1 * (s.ags * s.a0 * (t5 * t5 * t5)) * vgsteff;
        let t2 = s.keta * o.vbseff;
        let t0 = if t2.v >= -0.9 {
            1.0 / (1.0 + t2)
        } else {
            (17.0 + 20.0 * t2) / (0.8 + t2)
        };
        [abulk, abulk0].map(|a| {
            let a = if a.v < 0.1 {
                (0.2 - a) / (3.0 - 20.0 * a)
            } else {
                a
            };
            a * t0
        })
    }

    /// The channel's current from drain to source, and the substrate's from
    /// drain to bulk, for `m` = 1.
    fn channel(&self, o: &Op) -> [Dual; 2] {
        let s = &self.s;
        let (leff, vtm, cox) = (self.leff, self.vtm, self.cox);
        let (vds, vth, n) = (o.vds, o.vth, o.n);

        // One gate overdrive for every region.
        let t10 = 2.0 * n * vtm;
        let vgst_nvt = o.vgst / t10;
        let exp_arg = (2.0 * s.voff - o.vgst) / t10;
        let vgsteff = if vgst_nvt.v > EXP_THRESHOLD {
            o.vgst
        } else if exp_arg.v > EXP_THRESHOLD {
            vtm * self.cdep0 / cox * ((o.vgst - s.voff) / (n * vtm)).exp()
        } else {
            let t1 = t10 * vgst_nvt.exp().ln_1p();
            t1 / (1.0 + t10 * (cox / (vtm * self.cdep0)) * exp_arg.exp())
        };

        // The width, and the resistance of the ends.
        let t9 = o.sqrt_phis - self.sqrt_phi;
        let mut weff = self.weff - 2.0 * (s.dwg * vgsteff + s.dwb * t9);
        if weff.v < 2e-8 {
            weff = 2e-8 * (4e-8 - weff) / (6e-8 - 2.0 * weff);
        }
        let t0 = s.prwg * vgsteff + s.prwb * t9;
        let rds = self.rds0
            * if t0.v >= -0.9 {
                1.0 + t0
            } else {
                (0.8 + t0) / (17.0 + 20.0 * t0)
            };
        let [abulk, _] = self.abulk(o, vgsteff);

        // The mobility.
        let t5 = match self.mobmod {
            1 => {
                let t3 = (vgsteff + 2.0 * vth) / self.tox;
                t3 * (s.ua + s.uc * o.vbseff + s.ub * t3)
            }
            2 => {
                let t3 = vgsteff / self.tox;
                t3 * (s.ua + s.uc * o.vbseff + s.ub * t3)
            }
            _ => {
                let t3 = (vgsteff + 2.0 * vth) / self.tox;
                t3 * (s.ua + s.ub * t3) * (1.0 + s.uc * o.vbseff)
            }
        };
        let ueff = self.u0
            / if t5.v >= -0.8 {
                1.0 + t5
            } else {
                (0.6 + t5) / (7.0 + 10.0 * t5)
            };

        // The saturation voltage.
        let wv_cox_rds = weff * self.vsat * cox * rds;
        let esat_l = 2.0 * self.vsat / ueff * leff;
        let lambda: Dual = if s.a1 == 0.0 {
            s.a2.into()
        } else if s.a1 > 0.0 {
            let t0 = 1.0 - s.a2;
            1.0 - smooth(t0 - s.a1 * vgsteff - 0.0001, (0.0004 * t0).into())
        } else {
            smooth(s.a2 + s.a1 * vgsteff - 0.0001, (0.0004 * s.a2).into())
        };
        let vgst2vtm = vgsteff + 2.0 * vtm;
        let vdsat = if rds.v == 0.0 && lambda.v == 1.0 {
            esat_l * vgst2vtm / (abulk * esat_l + vgst2vtm)
        } else {
            let t9 = abulk * wv_cox_rds;
            let t0 = 2.0 * abulk * (t9 - 1.0 + 1.0 / lambda);
            let t1 = vgst2vtm * (2.0 / lambda - 1.0) + abulk * esat_l + 3.0 * vgst2vtm * t9;
            let t2 = vgst2vtm * (esat_l + 2.0 * vgst2vtm * wv_cox_rds);
            (t1 - (t1 * t1 - 2.0 * t0 * t2).sqrt()) / t0
        };
        let mut vdseff = vdsat - smooth(vdsat - vds - s.delta, 4.0 * s.delta * vdsat);
        if vds.v == 0.0 {
            // At zero vds the mode's voltages are the terminals'.
            vdseff = Dual {
                v: 0.0,
                d: [0.0, vdseff.d[1], 0.0],
            };
        }

        // The output resistance, as Early voltages.
        let tmp4 = 1.0 - 0.5 * abulk * vdsat / vgst2vtm;
        let vasat = (esat_l + vdsat + 2.0 * wv_cox_rds * vgsteff * tmp4)
            / (2.0 / lambda - 1.0 + wv_cox_rds * abulk);
        if vdseff.v > vds.v {
            vdseff = vdseff.with_value(vds.v);
        }
        let diff = vds - vdseff;
        let vaclm: Dual = if s.pclm > 0.0 && diff.v > 1e-10 {
            leff * (abulk + vgsteff / esat_l) * diff / (s.pclm * abulk * self.litl)
        } else {
            MAX_EXP.into()
        };
        let vadibl: Dual = if self.theta_rout > 0.0 {
            let t8 = abulk * vdsat;
            let va = (vgst2vtm - vgst2vtm * t8 / (vgst2vtm + t8)) / self.theta_rout;
            let t7 = s.pdiblb * o.vbseff;
            va * if t7.v >= -0.9 {
                1.0 / (1.0 + t7)
            } else {
                (17.0 + 20.0 * t7) / (0.8 + t7)
            }
        } else {
            MAX_EXP.into()
        };
        let t9 = s.pvag / esat_l * vgsteff;
        let t0 = if t9.v > -0.9 {
            1.0 + t9
        } else {
            (0.8 + t9) / (17.0 + 20.0 * t9)
        };
        let va = vasat + t0 * (vaclm * vadibl / (vaclm + vadibl));
        let vascbe: Dual = if s.pscbe2 <= 0.0 {
            MAX_EXP.into()
        } else if diff.v > s.pscbe1 * self.litl / EXP_THRESHOLD {
            leff * (s.pscbe1 * self.litl / diff).exp() / s.pscbe2
        } else {
            (MAX_EXP * leff / s.pscbe2).into()
        };

        // The current.
        let beta = ueff * cox * weff / leff;
        let fgche1 = vgsteff * (1.0 - 0.5 * abulk * vdseff / vgst2vtm);
        let gche = beta * fgche1 / (1.0 + vdseff / esat_l);
        let idl = gche * vdseff / (1.0 + gche * rds);
        let idsa = idl * (1.0 + diff / va);
        let ids = idsa * (1.0 + diff / vascbe);

        // The substrate current.
        let tmp = s.alpha0 + s.alpha1 * leff;
        let isub = if tmp <= 0.0 || s.beta0 <= 0.0 {
            0.0.into()
        } else if diff.v > s.beta0 / EXP_THRESHOLD {
            tmp / leff * diff * (-s.beta0 / diff).exp() * idsa
        } else {
            tmp / leff * MIN_EXP * diff * idsa
        };
        [ids, isub]
    }

    /// A bulk junction's current at `v`.
    fn diode(&self, d: &Diode, v: Dual) -> Dual {
        let i = match d.limit {
            _ if d.is <= 0.0 => 0.0.into(),
            Some((limit, at_limit)) if v.v >= limit => {
                at_limit - d.is + at_limit / self.nvtm * (v - limit)
            }
            _ => d.is * ((v / self.nvtm).exp() - 1.0),
        };
        i + self.gmin * v
    }

    /// The intrinsic charges of the gate, the bulk and the mode's source,
    /// for `m` = 1.
    fn intrinsic_charge(&self, o: &Op) -> [Dual; 3] {
        let s = &self.s;
        let (vtm, k1ox, vds) = (self.vtm, self.k1ox, o.vds);
        let vbseff_cv = if o.vbseff.v < 0.0 {
            o.vbseff
        } else {
            self.phi - o.phis
        };
        let cox_wl = self.cox * self.weff_cv * self.leff_cv;
        let t0 = vtm * s.noff * o.n;
        let vgst_nvt = (o.vgst - s.voffcv) / t0;
        let vgsteff = if vgst_nvt.v > EXP_THRESHOLD {
            o.vgst - s.voffcv
        } else if vgst_nvt.v < -EXP_THRESHOLD {
            t0 * f64::ln(1.0 + MIN_EXP)
        } else {
            t0 * vgst_nvt.exp().ln_1p()
        };
        // For DC's vgsteff-free factor, any overdrive will do.
        let [_, abulk0] = self.abulk(o, vgsteff);
        let abulk_cv = abulk0 * self.abulk_cv;

        // Accumulation, and the depletion charge under it.
        let vfb = self.vfbzb;
        let v3 = vfb - o.vgs_eff + vbseff_cv - DELTA_3;
        let vfbeff = vfb - smooth(v3, (4.0 * DELTA_3 * vfb.abs()).into());
        let depletion = |cox_wl: Dual| {
            let t0 = 0.5 * k1ox;
            let t3 = o.vgs_eff - vfbeff - vbseff_cv - vgsteff;
            let t1: Dual = if k1ox == 0.0 {
                0.0.into()
            } else if t3.v < 0.0 {
                t0 + t3 / k1ox
            } else {
                (t0 * t0 + t3).sqrt()
            };
            cox_wl * k1ox * (t1 - t0)
        };
        // What the drain leaves of vds, for an overdrive of `v`.
        let saturate = |v: Dual| {
            let vdsat = v / abulk_cv;
            let vdseff = vdsat - smooth(vdsat - vds - DELTA_4, 4.0 * DELTA_4 * vdsat);
            if vds.v == 0.0 {
                return Dual {
                    v: 0.0,
                    d: [0.0, vdseff.d[1], 0.0],
                };
            }
            vdseff
        };
        // The source's share of an inversion charge.
        let source = |cox_wl: Dual, v: Dual, t0: Dual| {
            let t1 = 12.0 * (v - 0.5 * t0 + 1e-20);
            if self.xpart > 0.5 {
                -(cox_wl * (0.5 * v + 0.25 * t0 - t0 * t0 / (2.0 * t1)))
            } else {
                let t1 = t1 / 12.0;
                let t3 = v * (2.0 * t0 * t0 / 3.0 + v * (v - 4.0 * t0 / 3.0))
                    - 2.0 * t0 * t0 * t0 / 15.0;
                -(0.5 * cox_wl / (t1 * t1) * t3)
            }
        };

        if self.capmod == 2 {
            let c: Dual = cox_wl.into();
            let qac0 = c * (vfbeff - vfb);
            let qsub0 = depletion(c);
            let vdseff = saturate(vgsteff);
            let t0 = abulk_cv * vdseff;
            let t3 = t0 * vdseff / (12.0 * (vgsteff - 0.5 * t0 + 1e-20));
            let qgate = c * (vgsteff - 0.5 * vdseff + t3);
            let qbulk = c * (1.0 - abulk_cv) * (0.5 * vdseff - t3);
            let qsrc = if self.xpart == 0.5 {
                -0.5 * (qgate + qbulk)
            } else {
                source(c, vgsteff, t0)
            };
            return [qgate + qac0 + qsub0, qbulk - qac0 - qsub0, qsrc];
        }

        // CAPMOD 3: charges have a thickness, in series with the oxide.
        let in_series = |thickness: Dual| {
            let c = EPS_SI / thickness;
            cox_wl * c / (self.cox + c)
        };
        let tox = 1e8 * self.tox;
        let tmp = (o.vgs_eff - vbseff_cv - vfb) / tox * s.acde;
        let factor: Dual = if tmp.v <= -EXP_THRESHOLD {
            MIN_EXP.into()
        } else if tmp.v < EXP_THRESHOLD {
            tmp.exp()
        } else {
            MAX_EXP.into()
        };
        let link = 1e-3 * self.tox;
        let v3 = self.ldeb - self.ldeb * factor - link;
        let c = in_series(self.ldeb - smooth(v3, (4.0 * link * self.ldeb).into()));
        let qac0 = c * (vfbeff - vfb);
        let qsub0 = depletion(c);

        // The surface potential's rise in strong inversion.
        let (denominator, t0) = if k1ox <= 0.0 {
            (0.25 * s.moin * vtm, 0.5 * self.sqrt_phi)
        } else {
            (s.moin * vtm * k1ox * k1ox, k1ox * self.sqrt_phi)
        };
        let delta_phi = vtm * ((2.0 * t0 + vgsteff) * vgsteff / denominator).ln_1p();
        let v = smooth(vgsteff - delta_phi - 0.001, 0.004 * vgsteff);

        let t3 = 4.0 * (o.vth - vfb - self.phi);
        let t0 = if t3.v >= 0.0 {
            (vgsteff + t3) / (2.0 * tox)
        } else {
            (vgsteff + 1e-20) / (2.0 * tox)
        };
        let c = in_series(1.9e-9 / (1.0 + t0.powf(0.7)));
        let vdseff = saturate(v);
        let t0 = abulk_cv * vdseff;
        let t2 = 12.0 * (v - 0.5 * t0 + 1e-20);
        let qgate = c * (v - t0 * (0.5 - t0 / t2));
        let qbulk = c * (1.0 - abulk_cv) * (0.5 * vdseff - t0 * vdseff / t2);
        let qsrc = if self.xpart == 0.5 {
            -0.5 * qgate
        } else {
            source(c, v, t0)
        };
        [qgate + qac0 + qsub0 - qbulk, qbulk - qac0 - qsub0, qsrc]
    }

    /// An overlap's charge at gate voltage `v` over that end, with its fixed
    /// part `c` and its bias-dependent part `low`.
    fn overlap(&self, c: f64, low: f64, v: Dual) -> Dual {
        let ckappa = self.s.ckappa;
        let t0 = v + DELTA_1;
        // The part of v below zero.
        let t2 = 0.5 * (t0 - (t0 * t0 + 4.0 * DELTA_1).sqrt());
        let t3 = self.weff_cv * low;
        let t4 = (1.0 - 4.0 * t2 / ckappa).sqrt();
        (c + t3) * v - t3 * (t2 + 0.5 * ckappa * (t4 - 1.0))
    }

    /// A bulk junction's charge at `v`.
    fn junction_charge(parts: &[Part; 3], v: Dual) -> Dual {
        let mut q = Dual::default();
        for p in parts.iter().filter(|p| p.c > 0.0) {
            q += if v.v < 0.0 {
                let arg = 1.0 - v / p.pb;
                p.pb * p.c / (1.0 - p.m) * (1.0 - arg.powf(1.0 - p.m))
            } else {
                p.c * v * (1.0 + 0.5 * p.m / p.pb * v)
            };
        }
        q
    }
}

impl Card for Bsim3Model {
    fn tnom(&self) -> Option<f64> {
        self.tnom
    }

    fn series(&self, nrd: Option<f64>, nrs: Option<f64>) -> [f64; 2] {
        [nrd, nrs].map(|squares| self.rsh * squares.unwrap_or(1.0))
    }

    fn at(&self, g: &Geometry, t: f64, tnom: f64, gmin: f64) -> Result<Box<dyn Compact>, String> {
        Ok(Box::new(self.transistor(g, t, tnom, gmin)?))
    }
}

impl Bsim3 {
    /// The static currents at `v`, whose mode is `o`, the `normal` one or the
    /// other.
    fn currents_at(&self, v: [f64; 3], o: &Op, normal: bool) -> Terminals {
        let [ids, isub] = self.channel(o);
        let [_, vds, vbs] = std::array::from_fn(|k| Dual::var(v[k], k));
        let ibs = self.diode(&self.source, vbs);
        let ibd = self.diode(&self.drain, vbs - vds);
        // The substrate current leaves the mode's drain.
        let id = if normal { ids + isub } else { -ids };
        [
            Dual::default(),
            (id - ibd) * self.m,
            (ibs + ibd - isub) * self.m,
        ]
    }

    /// The charges there.
    fn charges_at(&self, v: [f64; 3], o: &Op, normal: bool) -> Terminals {
        let [mut qg, mut qb, qs] = self.intrinsic_charge(o);
        let mut qd = if normal { -(qg + qb + qs) } else { qs };
        let [vgs, vds, vbs] = std::array::from_fn(|k| Dual::var(v[k], k));
        let to_source = self.overlap(self.cgso, self.s.cgsl, vgs);
        let to_drain = self.overlap(self.cgdo, self.s.cgdl, vgs - vds);
        let to_bulk = self.cgbo * (vgs - vbs);
        qg += to_source + to_drain + to_bulk;
        qd -= to_drain;
        qb -= to_bulk;
        let qbs = Bsim3::junction_charge(&self.source_caps, vbs);
        let qbd = Bsim3::junction_charge(&self.drain_caps, vbs - vds);
        [qg, qd - qbd, qb + qbs + qbd].map(|q| q * self.m)
    }
}

impl Compact for Bsim3 {
    fn evaluate(&self, v: [f64; 3], charges: bool) -> Evaluation {
        let (mode, normal) = Bsim3::mode(v);
        let o = self.op(mode);
        Evaluation {
            currents: self.currents_at(v, &o, normal),
            charges: charges.then(|| self.charges_at(v, &o, normal)),
            von: o.vth.v,
        }
    }

    fn dc_start(&self) -> [f64; 3] {
        [self.vth0 + 0.1, 0.1, 0.0]
    }
}
