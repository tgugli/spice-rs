// The notice of the ngspice file this is translated from (b4ld.c). This
// file is a changed version of it: a translation into Rust with parts left
// out, by the spice-rs project.
//
// /* ******************************************************************************
//    *  BSIM4 4.8.3 released on 05/19/2025                                        *
//    *  BSIM4 Model Equations                                                     *
//    ******************************************************************************
//
//    ******************************************************************************
//    *  Copyright (c) 2025 University of California                               *
//    *                                                                            *
//    *  Project Directors: Prof. Sayeef Salahuddin and Prof. Chenming Hu          *
//    *  Developers list: https://www.bsim.berkeley.edu/models/bsim4/auth_bsim4/   *
//    ******************************************************************************/
//
// /*
// Licensed under Educational Community License, Version 2.0 (the "License"); you may
// not use this file except in compliance with the License. You may obtain a copy of the license at
// http://opensource.org/licenses/ECL-2.0
// Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
// WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations
// under the License.
//
// BSIM4 model is supported by the members of Silicon Integration Initiative's Compact Model Coalition. A link to the most recent version of this
// standard can be found at: http://www.si2.org/cmc
// */
//! BSIM4, the Berkeley MOSFET model for channels below 100 nm, as ngspice has
//! it (`LEVEL=14` or `54`, `VERSION=4.8`: BSIM4 4.8.3).
//!
//! The BSIM4 equations were developed by the UC Berkeley BSIM Research Group
//! under Chenming Hu and Sayeef Salahuddin. Copyright (c) 2025 University of
//! California. This crate is a translation of theirs into Rust (parts of it
//! are left out, as listed below), under their licence, the Educational
//! Community License, Version 2.0, in `LICENSE`, and not under the licence of
//! the rest of spice-rs. BSIM4 is supported by the members of the Silicon
//! Integration Initiative's Compact Model Coalition
//! (<http://www.si2.org/cmc>). Its developers are listed at
//! <https://www.bsim.berkeley.edu/models/bsim4/auth_bsim4/>.
//!
//! What this has: the threshold with body, short and narrow channel, pocket
//! implant and drain effects; one expression of the gate overdrive for every
//! region; the mobility models `MOBMOD` 0 to 6; velocity saturation,
//! overshoot (`LAMBDA`) and the source end's limit (`VTL`); the output
//! resistance with its pocket implant terms; the substrate current; gate
//! induced leakage at both ends (`GIDLMOD` 0 and 1); tunnelling through the
//! gate (`IGCMOD` 0 to 2, `IGBMOD`); poly depletion; the charges of `CAPMOD` 1
//! and 2, with the thickness of the charge layer; junctions with their own
//! parameters for each end (`DIOMOD` 0 to 2) and trap-assisted tunnelling;
//! fingers and their diffusions (`NF`, `MIN`, `GEOMOD`, `PERMOD`);
//! temperature (`TEMPMOD` 0 to 3); and the size terms.
//!
//! What it doesn't, and refuses by name: `CAPMOD` 0, resistances outside the
//! channel that depend on the bias (`RDSMOD`), the gate and substrate
//! resistance networks (`RGATEMOD`, `RBODYMOD`), the non-quasi-static models
//! (`TRNQSMOD`, `ACNQSMOD`), gates that aren't silicon on oxide (`MTRLMOD`),
//! resistances from the layout (`RGEOMOD`), and the instance parameters of
//! stress (`SA`, `SB`, `SD`) and well proximity (`SC`, `WPEMOD`). The noise
//! parameters are accepted, but `.noise` is refused.
//!
//! Two results to know about. With `PARAMCHK=1`, a negative `CGSO`, `CGDO` or
//! `CGBO` counts as 0, as ngspice says it does (its first analysis still uses
//! the negative value). And with `IGCMOD` but no `PIGCD`, the equations give a
//! large gate current just below the threshold, here as in ngspice, so a
//! circuit with resistance can have two solutions there, and the two
//! simulators can find different ones.
//!
//! The names and the order of the steps are those of ngspice's `b4ld.c`; the
//! derivatives come with the values ([`Dual`]).

mod card;

pub use card::Bsim4Model;

use card::Sized;
use spice_compact::{root_rise, smooth, Compact, Dual, Evaluation, Terminals};

/// The model's own constants, which differ a little from the rest of the
/// simulator's.
const EPS_0: f64 = 8.85418e-12;
const EPS_SI: f64 = 1.03594e-10;
const CHARGE: f64 = 1.60219e-19;
/// (ngspice has another for the depletion of the gate.)
const CHARGE_POLY: f64 = 1.6021766208e-19;
const K_OVER_Q: f64 = 8.617087e-5;
/// Where an exponential is cut off, and its values there.
const EXP_THRESHOLD: f64 = 34.0;
const MAX_EXP: f64 = 5.834617425e14;
const MIN_EXP: f64 = 1.713908431e-15;
/// The same for the leakage at the ends of the gate.
const EXPL_THRESHOLD: f64 = 100.0;
const MAX_EXPL: f64 = 2.688117142e43;
const MIN_EXPL: f64 = 3.720075976e-44;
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

/// The current of a bulk junction.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Diode {
    /// `DIOMOD`: 0 for no limits, 1 for a forward one and no breakdown, 2 for
    /// limits both ways.
    mode: u8,
    is: f64,
    nvtm: f64,
    bv: f64,
    xjbv: f64,
    /// `xjbv` times the exponential of `-bv`.
    x_exp: f64,
    /// Where the current goes on as a straight line: the voltage, and the
    /// current and its slope there.
    forward: [f64; 3],
    reverse: [f64; 3],
    /// Trap-assisted tunnelling at the bottom, the sidewall and the gate's
    /// edge: its current, `n vt`, and `VTS`.
    traps: [(f64, f64, f64); 3],
}

impl Diode {
    /// `ijth` are the forward and the reverse current of the limits.
    fn new(
        mode: u8,
        is: f64,
        nvtm: f64,
        ijth: [f64; 2],
        xjbv: f64,
        bv: f64,
        traps: [(f64, f64, f64); 3],
    ) -> Diode {
        let mut x_exp = xjbv
            * if bv / nvtm > EXP_THRESHOLD {
                MIN_EXP
            } else {
                (-bv / nvtm).exp()
            };
        let (mut forward, mut reverse) = ([0.0; 3], [0.0; 3]);
        if mode == 1 {
            x_exp = 0.0;
        }
        if is > 0.0 && mode > 0 {
            let tb = 1.0 + ijth[0] / is - x_exp;
            let v = nvtm * (0.5 * (tb + (tb * tb + 4.0 * x_exp).sqrt())).ln();
            let e = (v / nvtm).exp();
            forward = [
                v,
                is * (e - x_exp / e + x_exp - 1.0),
                is * (e + x_exp / e) / nvtm,
            ];
        }
        if is > 0.0 && mode == 2 {
            // (Below the saturation current, ngspice takes ten times that.)
            let t2 = Some(ijth[1] / is).filter(|t| *t >= 1.0).unwrap_or(10.0);
            let v = -bv - nvtm * ((t2 - 1.0) / xjbv).ln();
            let t1 = xjbv * (-(bv + v) / nvtm).exp();
            reverse = [v, is * (1.0 + t1), -is * t1 / nvtm];
        }
        Diode {
            mode,
            is,
            nvtm,
            bv,
            xjbv,
            x_exp,
            forward,
            reverse,
            traps,
        }
    }

    /// The current at `v`, from the bulk.
    fn current(&self, v: Dual) -> Dual {
        let line = |[at, i, slope]: [f64; 3]| i + slope * (v - at);
        let n = self.nvtm;
        let above = |x: Dual| {
            if x.v < -EXP_THRESHOLD {
                MIN_EXP.into()
            } else {
                x.exp()
            }
        };
        let mut i = match self.mode {
            _ if self.is <= 0.0 => 0.0.into(),
            0 => {
                let t1 = self.xjbv * (-(self.bv + v) / n).exp();
                self.is * ((v / n).exp() + self.x_exp - t1 - 1.0)
            }
            _ if v.v > self.forward[0] => line(self.forward),
            1 => self.is * (above(v / n) - 1.0),
            _ if v.v < self.reverse[0] => (above(v / n) - 1.0) * line(self.reverse),
            _ => {
                let t2 = above(-(self.bv + v) / n);
                self.is * (above(v / n) + self.x_exp - 1.0 - self.xjbv * t2)
            }
        };
        for &(js, n, vts) in self.traps.iter().filter(|t| t.0 != 0.0) {
            let t0 = if vts - v.v < vts * 1e-3 {
                -v / n * 1e3
            } else {
                -v / n * vts / (vts - v)
            };
            i -= js * (bounded_exp(t0) - 1.0);
        }
        i
    }
}

/// One part of a bulk junction's capacitance: at zero bias, its grading and
/// its potential.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Part {
    c: f64,
    m: f64,
    pb: f64,
}

/// Tunnelling through the gate: the current's prefactor, and what is in front
/// of its exponent, for the channel, the ends and the bulk.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Tunnel {
    channel: (f64, f64),
    source: (f64, f64),
    drain: (f64, f64),
    bulk: (f64, f64),
}

/// The transistor of one instance (the names are ngspice's).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Bsim4 {
    s: Sized,
    m: f64,
    nf: f64,
    gmin: f64,
    mobmod: u8,
    capmod: u8,
    tempmod: u8,
    gidlmod: u8,
    igcmod: u8,
    igbmod: u8,
    cvchargemod: u8,
    xpart: f64,
    /// Whether the card gives `PIGCD` and a positive `LAMBDA`.
    pigcd: bool,
    lambda: bool,
    /// For the velocity limit at the source's end, if there is one.
    tfactor: Option<f64>,
    toxe: f64,
    toxp: f64,
    coxe: f64,
    coxp: f64,
    ados: f64,
    bdos: f64,
    pditsl: f64,
    gidlclamp: f64,
    factor1: f64,
    vtm: f64,
    vtm0: f64,
    /// `T / TNOM - 1`.
    temp_ratio: f64,
    leff: f64,
    weff: f64,
    leff_cv: f64,
    weff_cv: f64,
    weff_cj: f64,
    abulk_cv: f64,
    u0: f64,
    vsat: f64,
    rds0: f64,
    rdswmin: f64,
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
    vfbsd: f64,
    vtfbphi1: f64,
    vtfbphi2: f64,
    k1ox: f64,
    k2ox: f64,
    theta0vb0: f64,
    theta_rout: f64,
    mstar: f64,
    mstar_cv: f64,
    voffcbn: f64,
    voffcbn_cv: f64,
    vgsteff_vth: f64,
    dvtp2: f64,
    tunnel: Tunnel,
    source: Diode,
    drain: Diode,
    source_caps: [Part; 3],
    drain_caps: [Part; 3],
}

/// The bias as the channel's equations see it, with what the currents and the
/// charges have in common.
struct Op {
    vgs: Dual,
    vds: Dual,
    vbs: Dual,
    vbseff: Dual,
    sqrt_phis: Dual,
    xdep: Dual,
    vth: Dual,
    n: Dual,
    vgs_eff: Dual,
    vgst: Dual,
}

/// The channel's part of the currents of one finger.
struct Channel {
    /// From the drain to the source.
    ids: Dual,
    /// From the drain to the bulk, by impact ionization.
    isub: Dual,
    vgsteff: Dual,
    vdseff: Dual,
}

/// The exponential of `x`, a straight line above the threshold and constant
/// below minus that.
fn bounded_exp(x: Dual) -> Dual {
    if x.v > EXP_THRESHOLD {
        MAX_EXP * (1.0 + (x - EXP_THRESHOLD))
    } else if x.v < -EXP_THRESHOLD {
        MIN_EXP.into()
    } else {
        x.exp()
    }
}

/// The exponential of `x`, constant beyond the threshold either way.
fn clipped_exp(x: Dual) -> Dual {
    if x.v > EXP_THRESHOLD {
        MAX_EXP.into()
    } else {
        bounded_exp(x)
    }
}

/// `n ln(1 + exp(x / n))`: `x` where that is positive, and going to 0
/// exponentially below.
fn soft_plus(x: Dual, n: Dual) -> Dual {
    let r = x / n;
    if r.v > EXP_THRESHOLD {
        x
    } else if r.v < -EXP_THRESHOLD {
        n * f64::ln(1.0 + MIN_EXP)
    } else {
        n * r.exp().ln_1p()
    }
}

/// `1 / (2 cosh(x) - 2)`: how much a channel `x` characteristic lengths long
/// feels of its ends.
fn short_channel(x: Dual) -> Dual {
    if x.v < EXP_THRESHOLD {
        let e = x.exp();
        let t2 = e - 1.0;
        e / (t2 * t2 + 2.0 * e * MIN_EXP)
    } else {
        (1.0 / (MAX_EXP - 2.0)).into()
    }
}

/// A bulk charge factor, bent to stay positive.
fn at_least_a_tenth(a: Dual) -> Dual {
    if a.v < 0.1 {
        (0.2 - a) / (3.0 - 20.0 * a)
    } else {
        a
    }
}

/// `1 / (1 + x)`, bent to stay finite for `x` below -0.9.
fn body_factor(x: Dual) -> Dual {
    if x.v >= -0.9 {
        1.0 / (1.0 + x)
    } else {
        (17.0 + 20.0 * x) / (0.8 + x)
    }
}

/// `vds` where that is smaller than `vdsat`, and `vdsat` beyond, with the
/// corner rounded over `delta`.
fn saturate(vdsat: Dual, vds: Dual, delta: f64) -> Dual {
    let t1 = vdsat - vds - delta;
    let t2 = (t1 * t1 + 4.0 * delta * vdsat).sqrt();
    let v = if t1.v >= 0.0 {
        vdsat - 0.5 * (t1 + t2)
    } else {
        vdsat * (1.0 - 2.0 * delta / (t2 - t1))
    };
    if vds.v == 0.0 {
        // At zero vds the mode's voltages are the terminals'.
        return Dual {
            v: 0.0,
            d: [0.0, v.d[1], 0.0],
        };
    }
    v
}

impl Bsim4 {
    /// `vgs`, `vds` and `vbs` of the mode at `v`, and whether it is the
    /// normal one, where the drain is the end with the higher voltage.
    fn mode(v: [f64; 3]) -> ([Dual; 3], bool) {
        let [vgs, vds, vbs] = std::array::from_fn(|k| Dual::var(v[k], k));
        if vds.v >= 0.0 {
            ([vgs, vds, vbs], true)
        } else {
            ([vgs - vds, -vds, vbs - vds], false)
        }
    }

    /// The thermal voltage of the subthreshold and tunnelling terms that
    /// `TEMPMOD` 2 and 3 keep at `TNOM`.
    fn vt(&self) -> f64 {
        if self.tempmod < 2 {
            self.vtm
        } else {
            self.vtm0
        }
    }

    /// What the depletion of a polysilicon gate leaves of its voltage `vg`.
    fn poly_depletion(&self, vg: Dual) -> Dual {
        let ngate = self.s.ngate;
        let t0 = self.vfb + self.phi;
        if ngate > 1e18 && ngate < 1e25 && vg.v > t0 {
            let t1 = 1e6 * CHARGE_POLY * EPS_SI * ngate / (self.coxe * self.coxe);
            let t8 = vg - t0;
            let t2 = 2.0 * t8 / ((1.0 + 2.0 * t8 / t1).sqrt() + 1.0);
            let t7 = 1.12 - 0.5 * t2 * t2 / t1 - 0.05;
            vg - (1.12 - smooth(t7, 0.224.into()))
        } else {
            vg
        }
    }

    /// The threshold and the gate overdrive.
    fn op(&self, [vgs, vds, vbs]: [Dual; 3]) -> Op {
        let s = &self.s;
        let (phi, sqrt_phi, leff) = (self.phi, self.sqrt_phi, self.leff);
        // vbs, kept above vbsc and below the surface potential.
        let t0 = vbs - self.vbsc - 0.001;
        let t1 = (t0 * t0 - 0.004 * self.vbsc).sqrt();
        let v = if t0.v >= 0.0 {
            self.vbsc + 0.5 * (t0 + t1)
        } else {
            self.vbsc * (1.0 - 0.002 / (t1 - t0))
        };
        let t9 = 0.95 * phi;
        let vbseff = t9 - smooth(t9 - v - 0.001, (0.004 * t9).into());
        let sqrt_phis = (phi - vbseff).sqrt();
        let xdep = self.xdep0 * sqrt_phis / sqrt_phi;

        // The threshold.
        let v0 = self.vbi - phi;
        let t3 = xdep.sqrt();
        let lt1 = self.factor1 * t3 * above_zero(s.dvt2 * vbseff);
        let ltw = self.factor1 * t3 * above_zero(s.dvt2w * vbseff);
        let theta0 = short_channel(s.dvt1 * leff / lt1);
        let delt_vth = s.dvt0 * theta0 * v0;
        let narrow = s.dvt0w * short_channel(s.dvt1w * self.weff * leff / ltw) * v0;
        let t1 = self.k1ox * ((1.0 + s.lpe0 / leff).sqrt() - 1.0) * sqrt_phi
            + (s.kt1 + s.kt1l / leff + s.kt2 * vbseff) * self.temp_ratio;
        let mut t3 = s.eta0 + s.etab * vbseff;
        if t3.v < 1e-4 {
            t3 = (2e-4 - t3) / (3.0 - 2e4 * t3);
        }
        let dibl = t3 * self.theta0vb0 * vds;
        let mut vth = self.vth0 + (self.k1ox * sqrt_phis - s.k1 * sqrt_phi) * self.lpe_vb()
            - self.k2ox * vbseff
            - delt_vth
            - narrow
            + (s.k3 + s.k3b * vbseff) * self.vth_narrow()
            + t1
            - dibl;

        // The subthreshold swing.
        let tmp2 = s.nfactor * EPS_SI / xdep;
        let tmp3 = s.cdsc + s.cdscb * vbseff + s.cdscd * vds;
        let n = above_zero((tmp2 + tmp3 * theta0 + s.cit) / self.coxe);

        // The pocket implants' share of the drain's effect.
        if s.dvtp0 > 0.0 {
            let t2 = clipped_exp(-s.dvtp1 * vds);
            let t3 = leff + s.dvtp0 * (1.0 + t2);
            vth -= n * self.vt() * (leff / t3).ln();
        }
        if s.dvtp4 != 0.0 && self.dvtp2 != 0.0 {
            let t0 = bounded_exp(2.0 * s.dvtp4 * vds);
            vth -= self.dvtp2 * (t0 - 1.0) / (t0 + 1.0);
        }

        let vgs_eff = self.poly_depletion(vgs);
        Op {
            vgs,
            vds,
            vbs,
            vbseff,
            sqrt_phis,
            xdep,
            vth,
            n,
            vgs_eff,
            vgst: vgs_eff - vth,
        }
    }

    fn lpe_vb(&self) -> f64 {
        (1.0 + self.s.lpeb / self.leff).sqrt()
    }

    fn vth_narrow(&self) -> f64 {
        self.toxe * self.phi / (self.weff + self.s.w0)
    }

    /// One gate overdrive for every region.
    fn vgsteff(&self, o: &Op, mstar: f64, voffcbn: f64) -> Dual {
        let t0 = o.n * self.vtm;
        let t10 = soft_plus(mstar * o.vgst, t0);
        let t3 = self.coxe / self.cdep0 * clipped_exp((voffcbn - (1.0 - mstar) * o.vgst) / t0);
        t10 / (mstar + o.n * t3)
    }

    /// The bulk charge factor of the channel at `vgsteff` for its current, and
    /// at 0 for its charges.
    fn abulk(&self, o: &Op, vgsteff: Dual) -> [Dual; 2] {
        let (s, leff) = (&self.s, self.leff);
        let t1 =
            0.5 * self.k1ox * self.lpe_vb() / o.sqrt_phis + self.k2ox - s.k3b * self.vth_narrow();
        let t5 = leff / (leff + 2.0 * (s.xj * o.xdep).sqrt());
        let t2 = s.a0 * t5 + s.b0 / (self.weff + s.b1);
        let abulk0 = 1.0 + t1 * t2;
        let abulk = abulk0 - t1 * (s.ags * s.a0 * (t5 * t5 * t5)) * vgsteff;
        [
            at_least_a_tenth(abulk) * body_factor(s.keta * o.vbseff),
            at_least_a_tenth(abulk0) * body_factor(s.ketac * o.vbseff),
        ]
    }

    /// The capacitance of the gate per area where the charge layer is
    /// `(vgsteff + vtfbphi2) / 2 toxp` deep in inversion.
    fn cox_eff(&self, vgsteff: Dual) -> Dual {
        let t0 = (vgsteff + self.vtfbphi2) / (2e8 * self.toxp);
        let tcen = self.ados * 1.9e-9 / (1.0 + t0.powf(0.7 * self.bdos));
        EPS_SI * self.coxp / (EPS_SI + self.coxp * tcen)
    }

    /// The mobility's degradation: `U0` over the mobility, less 1.
    fn degradation(&self, o: &Op, vgsteff: Dual) -> Dual {
        let s = &self.s;
        let toxe = self.toxe;
        // Which of two thresholds the field at the gate is from.
        let vth = match self.mobmod {
            0..=2 => o.vth,
            _ => self.vtfbphi1.into(),
        };
        let field = match self.mobmod {
            0 | 1 => (vgsteff + 2.0 * o.vth) / toxe,
            3 => (vgsteff + self.vtfbphi1) * 1e-8 / toxe / 6.0,
            _ => (vgsteff + self.vtfbphi1) / toxe,
        };
        let phonons = match self.mobmod {
            0 | 4 => field * (s.ua + s.uc * o.vbseff + s.ub * field),
            1 | 5 => field * (s.ua + s.ub * field) * (1.0 + s.uc * o.vbseff),
            _ => field.powf(s.eu) * (s.ua + s.uc * o.vbseff),
        };
        let coulomb = if self.mobmod == 3 {
            s.ud / (0.5 + 0.5 * vgsteff / self.vgsteff_vth).powf(s.ucs)
        } else {
            let t10 = toxe / (vgsteff + 2.0 * (vth * vth + 0.0001).sqrt());
            s.ud * t10 * t10 * vth * vth
        };
        phonons + coulomb
    }

    /// The channel's currents, for one finger.
    fn channel(&self, o: &Op) -> Channel {
        let s = &self.s;
        let (leff, vtm) = (self.leff, self.vtm);
        let vds = o.vds;
        let vgsteff = self.vgsteff(o, self.mstar, self.voffcbn);

        // The width, and the resistance of the ends.
        let t9 = o.sqrt_phis - self.sqrt_phi;
        let mut weff = self.weff - 2.0 * (s.dwg * vgsteff + s.dwb * t9);
        if weff.v < 2e-8 {
            weff = 2e-8 * (4e-8 - weff) / (6e-8 - 2.0 * weff);
        }
        let t2 = 1.0 / (1.0 + s.prwg * vgsteff) + s.prwb * t9;
        let rds = self.rdswmin + self.rds0 * smooth(t2, 0.01.into());
        let [abulk, _] = self.abulk(o, vgsteff);

        let t5 = self.degradation(o, vgsteff);
        let ueff = self.u0
            / if t5.v >= -0.8 {
                1.0 + t5
            } else {
                (0.6 + t5) / (7.0 + 10.0 * t5)
            };

        // The saturation voltage.
        let wv_cox_rds = weff * self.vsat * self.coxe * rds;
        let mut esat = 2.0 * self.vsat / ueff;
        let mut esat_l = esat * leff;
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
        let mut vdseff = saturate(vdsat, vds, s.delta);
        if vdseff.v > vds.v {
            vdseff = vdseff.with_value(vds.v);
        }
        let diff = vds - vdseff;

        // Velocity overshoot.
        if self.lambda {
            let t6 = 1.0 + diff / (esat * self.litl);
            let t8 = 1.0 - 2.0 / (t6 * t6 + 1.0);
            esat_l = esat_l * (1.0 + s.lambda / (leff * ueff) * t8);
            esat = esat_l / leff;
        }

        // The current without what the drain does beyond saturation.
        let tmp4 = 1.0 - 0.5 * abulk * vdsat / vgst2vtm;
        let vasat = (esat_l + vdsat + 2.0 * wv_cox_rds * vgsteff * tmp4)
            / (2.0 / lambda - 1.0 + wv_cox_rds * abulk);
        let cox_wl = self.cox_eff(vgsteff) * weff / leff;
        let beta = ueff * cox_wl;
        let fgche1 = vgsteff * (1.0 - 0.5 * vdseff * abulk / vgst2vtm);
        let gche = beta * fgche1 / (1.0 + vdseff / esat_l);
        let idl = gche / (1.0 + gche * rds);

        // The output resistance, as Early voltages.
        let fp: Dual = if s.fprout <= 0.0 {
            1.0.into()
        } else {
            1.0 / (1.0 + s.fprout * leff.sqrt() / vgst2vtm)
        };
        let t9 = s.pvag / esat_l * vgsteff;
        let pvag = if t9.v > -0.9 {
            1.0 + t9
        } else {
            (0.8 + t9) / (17.0 + 20.0 * t9)
        };
        let far = || Dual::from(MAX_EXP);
        let (cclm, vaclm) = if s.pclm > MIN_EXP && diff.v > 1e-10 {
            let c = fp * pvag * (1.0 + rds * idl) * (leff + vdsat / esat) / (s.pclm * self.litl);
            (c, c * diff)
        } else {
            (far(), far())
        };
        let vadibl = if self.theta_rout > MIN_EXP {
            let t8 = abulk * vdsat;
            let va = (vgst2vtm - vgst2vtm * t8 / (vgst2vtm + t8)) / self.theta_rout;
            va * body_factor(s.pdiblb * o.vbseff) * pvag
        } else {
            far()
        };
        let vadits = if s.pdits > MIN_EXP {
            let t2 = 1.0 + self.pditsl * leff;
            (1.0 + t2 * clipped_exp(s.pditsd * vds)) / s.pdits * fp
        } else {
            far()
        };
        let vascbe = if s.pscbe2 > 0.0 && s.pscbe1 >= 0.0 {
            if diff.v > s.pscbe1 * self.litl / EXP_THRESHOLD {
                leff * (s.pscbe1 * self.litl / diff).exp() / s.pscbe2
            } else {
                (MAX_EXP * leff / s.pscbe2).into()
            }
        } else {
            far()
        };
        let idsa = idl
            * (1.0 + diff / vadibl)
            * (1.0 + diff / vadits)
            * (1.0 + ((vasat + vaclm) / vasat).ln() / cclm);

        // The substrate current.
        let tmp = s.alpha0 + s.alpha1 * leff;
        let isub = if tmp <= 0.0 || s.beta0 <= 0.0 {
            0.0.into()
        } else {
            let t2 = tmp / leff * diff;
            let t1 = if diff.v > s.beta0 / EXP_THRESHOLD {
                t2 * (-s.beta0 / diff).exp()
            } else {
                t2 * MIN_EXP
            };
            t1 * idsa * vdseff
        };

        let mut ids = idsa * (1.0 + diff / vascbe) * vdseff;
        // The carriers' velocity at the source's end is limited.
        if let Some(tfactor) = self.tfactor {
            let vs = ids / (leff * cox_wl * vgsteff);
            let t1 = vs / (s.vtl * tfactor);
            if t1.v > 0.0 {
                ids = ids * (1.0 + t1.powf(6.0)).powf(-1.0 / 6.0);
            }
        }
        Channel {
            ids,
            isub,
            vgsteff,
            vdseff,
        }
    }

    /// The flat-band voltage as accumulation leaves it: `vfbzb`, or the
    /// gate's voltage `vgb` over the bulk where that is lower.
    fn vfbeff(&self, vgb: Dual) -> Dual {
        let vfb = self.vfbzb;
        vfb - smooth(vfb - vgb - DELTA_3, (4.0 * DELTA_3 * vfb.abs()).into())
    }

    /// The currents through the gate from its ends' overlaps (source, drain)
    /// at the terminals' voltages, for one finger.
    fn edge_tunnelling(&self, vgs: Dual, vgd: Dual) -> [Dual; 2] {
        let s = &self.s;
        [
            (vgs, self.tunnel.source, [s.aigs, s.bigs, s.cigs]),
            (vgd, self.tunnel.drain, [s.aigd, s.bigd, s.cigd]),
        ]
        .map(|(v, tunnel, abc)| {
            let t0 = v - (self.vfbsd + s.vfbsdoff);
            let v_eff = (t0 * t0 + 1e-4).sqrt();
            tunnelling(tunnel, v * v_eff, abc, v_eff)
        })
    }

    /// The currents from the gate to the mode's source and drain through the
    /// channel, and to the bulk, for one finger.
    fn tunnelling(&self, o: &Op, c: &Channel) -> [Dual; 3] {
        let s = &self.s;
        let zero = Dual::default();
        if self.igcmod == 0 && self.igbmod == 0 {
            return [zero; 3];
        }
        // The voltage across the oxide in accumulation and in inversion.
        let vfbeff = self.vfbeff(o.vgs_eff - o.vbseff);
        let mut voxacc = self.vfbzb - vfbeff;
        if voxacc.v < 0.0 {
            voxacc = zero;
        }
        let t3 = o.vgs_eff - vfbeff - o.vbseff - c.vgsteff;
        let depletion = if self.k1ox == 0.0 {
            zero
        } else if t3.v < 0.0 {
            -t3
        } else {
            self.k1ox * root_rise(0.5 * self.k1ox, t3)
        };
        let voxdepinv = depletion + c.vgsteff;
        let vt = self.vt();

        let [mut igcs, mut igcd] = [zero; 2];
        if self.igcmod != 0 {
            let over = match self.igcmod {
                1 => o.vgs_eff - self.vth0,
                _ => o.vgs_eff - o.vth,
            };
            let vaux = soft_plus(over, (vt * s.nigc).into());
            let abc = [s.aigc, s.bigc, s.cigc];
            let igc = tunnelling(self.tunnel.channel, o.vgs * vaux, abc, voxdepinv);
            let pigcd = if self.pigcd {
                s.pigcd.into()
            } else {
                let t12 = c.vgsteff + 1e-20;
                -self.tunnel.channel.1 / t12 / t12 * (1.0 - 0.5 * c.vdseff / t12)
            };
            let t7 = -pigcd * c.vdseff;
            let t8 = t7 * t7 + 2e-4;
            let t9 = clipped_exp(t7);
            igcs = igc * (t9 - 1.0 + 1e-4 - t7) / t8;
            igcd = igc * (t7 * t9 - (t9 - 1.0 - 1e-4)) / t8;
        }
        let mut igb = zero;
        if self.igbmod != 0 {
            let vgb = o.vgs - o.vbs;
            let (a, b) = self.tunnel.bulk;
            let vaux = soft_plus(self.vfbzb - o.vgs_eff + o.vbseff, (vt * s.nigbacc).into());
            let abc = [s.aigbacc, s.bigbacc, s.cigbacc];
            igb += tunnelling((a, b), vgb * vaux, abc, voxacc);
            let vaux = soft_plus(voxdepinv - s.eigbinv, (vt * s.nigbinv).into());
            let abc = [s.aigbinv, s.bigbinv, s.cigbinv];
            igb += tunnelling((0.75610 * a, 1.31724 * b), vgb * vaux, abc, voxdepinv);
        }
        [igcs, igcd, igb]
    }

    /// The leakage that the gate induces from the drain and the source to the
    /// bulk, for one finger.
    fn gate_induced_leakage(&self, [vgs, vds, vbs]: [Dual; 3]) -> [Dual; 2] {
        let s = &self.s;
        let vbd = vbs - vds;
        let vgs_eff = self.poly_depletion(vgs);
        let vgd_eff = self.poly_depletion(vgs - vds);
        let end = |v: Dual, vb: Dual, vg: Dual, [a, b, c, e, r, k, f]: [f64; 7]| {
            let new = self.gidlmod != 0;
            let t1 = (v - if new { r } else { 1.0 } * vg - e) / (3.0 * self.toxe);
            if a <= 0.0 || b <= 0.0 || t1.v <= 0.0 {
                return Dual::default();
            }
            let t2 = b / t1;
            let i = a
                * self.weff_cj
                * t1
                * if t2.v < EXPL_THRESHOLD {
                    (-t2).exp()
                } else {
                    MIN_EXPL.into()
                };
            if !new {
                // The bulk's part.
                if c <= 0.0 || vb.v > 0.0 {
                    return Dual::default();
                }
                let t5 = -(vb * vb * vb);
                return i * t5 / (c + t5);
            }
            if c < 0.0 {
                return Dual::default();
            }
            let mut t4 = vb - f;
            if t4.v > self.gidlclamp {
                t4 = self.gidlclamp.into();
            }
            let t5 = k / t4;
            i * if t4.v != 0.0 && t5.v < EXPL_THRESHOLD {
                t5.exp()
            } else {
                MAX_EXPL.into()
            }
        };
        [
            end(
                vds,
                vbd,
                vgs_eff,
                [
                    s.agidl, s.bgidl, s.cgidl, s.egidl, s.rgidl, s.kgidl, s.fgidl,
                ],
            ),
            end(
                -vds,
                vbs,
                vgd_eff,
                [
                    s.agisl, s.bgisl, s.cgisl, s.egisl, s.rgisl, s.kgisl, s.fgisl,
                ],
            ),
        ]
    }

    /// The intrinsic charges of the gate, the bulk and the mode's source, for
    /// all fingers.
    fn intrinsic_charge(&self, o: &Op) -> [Dual; 3] {
        let s = &self.s;
        let (vtm, k1ox, vds) = (self.vtm, self.k1ox, o.vds);
        let cox_wl = self.coxe * self.weff_cv * self.leff_cv * self.nf;
        let vgsteff = if self.cvchargemod == 0 {
            soft_plus(o.vgst - s.voffcv, vtm * s.noff * o.n)
        } else {
            self.vgsteff(o, self.mstar_cv, self.voffcbn_cv)
        };
        let [_, abulk0] = self.abulk(o, vgsteff);
        let abulk_cv = abulk0 * self.abulk_cv;

        // Accumulation, and the depletion charge under it.
        let vfb = self.vfbzb;
        let vgb = o.vgs_eff - o.vbseff;
        let vfbeff = self.vfbeff(vgb);
        let accumulation = |cox_wl: Dual| {
            let t3 = vgb - vfbeff - vgsteff;
            // ngspice's `T1 - T0`.
            let t1: Dual = if k1ox == 0.0 {
                0.0.into()
            } else if t3.v < 0.0 {
                t3 / k1ox
            } else {
                root_rise(0.5 * k1ox, t3)
            };
            [cox_wl * (vfbeff - vfb), cox_wl * k1ox * t1]
        };
        // The source's share of an inversion charge.
        let source = |cox_wl: Dual, v: Dual, t0: Dual| {
            let t1 = v - 0.5 * t0 + 1e-20;
            if self.xpart > 0.5 {
                -(cox_wl * (0.5 * v + 0.25 * t0 - t0 * t0 / (24.0 * t1)))
            } else {
                let t3 = v * (2.0 * t0 * t0 / 3.0 + v * (v - 4.0 * t0 / 3.0))
                    - 2.0 * t0 * t0 * t0 / 15.0;
                -(0.5 * cox_wl / (t1 * t1) * t3)
            }
        };

        if self.capmod == 1 {
            let c: Dual = cox_wl.into();
            let [qac0, qsub0] = accumulation(c);
            let vdseff = saturate(vgsteff / abulk_cv, vds, DELTA_4);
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

        // CAPMOD 2: charges have a thickness, in series with the oxide.
        let tcen = self.ldeb * clipped_exp((vgb - vfb) / (1e8 * self.toxp) * s.acde);
        let link = 1e-3 * self.toxp;
        let tcen = self.ldeb - smooth(self.ldeb - tcen - link, (4.0 * link * self.ldeb).into());
        let ccen = EPS_SI / tcen;
        let [qac0, qsub0] =
            accumulation(cox_wl / self.coxe * (self.coxp * ccen / (self.coxp + ccen)));

        // The surface potential's rise in strong inversion.
        let (denominator, t0) = if k1ox <= 0.0 {
            (0.25 * s.moin * vtm, 0.5 * self.sqrt_phi)
        } else {
            (s.moin * vtm * k1ox * k1ox, k1ox * self.sqrt_phi)
        };
        let delta_phi = vtm * ((2.0 * t0 + vgsteff) * vgsteff / denominator).ln_1p();
        let v = smooth(vgsteff - delta_phi - 0.001, 0.004 * vgsteff);

        let c = cox_wl / self.coxe * self.cox_eff(vgsteff);
        let vdseff = saturate(v / abulk_cv, vds, DELTA_4);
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
    /// part `c` and its bias-dependent part `low`, for all fingers.
    fn overlap(&self, c: f64, low: f64, ckappa: f64, v: Dual) -> Dual {
        let t0 = v + DELTA_1;
        // The part of v below zero.
        let t2 = 0.5 * (t0 - (t0 * t0 + 4.0 * DELTA_1).sqrt());
        let t3 = self.weff_cv * low;
        let t4 = (1.0 - 4.0 * t2 / ckappa).sqrt();
        self.nf * ((c + t3) * v - t3 * (t2 + 0.5 * ckappa * (t4 - 1.0)))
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

/// A current through the gate: `prefactor * v2 * exp(b (aig + (aig cig - big)
/// vox - big cig vox²))`, where `vox` is the voltage across the oxide.
fn tunnelling((prefactor, b): (f64, f64), v2: Dual, [aig, big, cig]: [f64; 3], vox: Dual) -> Dual {
    let t5 = b * (aig + (aig * cig - big) * vox - big * cig * vox * vox);
    prefactor * v2 * clipped_exp(t5)
}

impl Bsim4 {
    /// The static currents at `v`, whose mode is `o`, the `normal` one or the
    /// other.
    fn currents_at(&self, v: [f64; 3], o: &Op, normal: bool) -> Terminals {
        let c = self.channel(o);
        let [vgs, vds, vbs] = std::array::from_fn(|k| Dual::var(v[k], k));
        let vbd = vbs - vds;
        let ibs = self.source.current(vbs) + self.gmin * vbs;
        let ibd = self.drain.current(vbd) + self.gmin * vbd;
        let [igidl, igisl] = self.gate_induced_leakage([vgs, vds, vbs]);
        // The substrate current leaves the mode's drain.
        let mut id = igidl + if normal { c.ids + c.isub } else { -c.ids };
        let mut ib = -(c.isub + igidl + igisl);
        let mut ig = Dual::default();
        let [igcs, igcd, igb] = self.tunnelling(o, &c);
        ig += igb;
        ib -= igb;
        if self.igcmod != 0 {
            let [igs, igd] = self.edge_tunnelling(vgs, vgs - vds);
            ig += igs + igd + igcs + igcd;
            id -= igd + if normal { igcd } else { igcs };
        }
        [ig * self.nf, id * self.nf - ibd, ib * self.nf + ibs + ibd].map(|i| i * self.m)
    }

    /// The charges there.
    fn charges_at(&self, v: [f64; 3], o: &Op, normal: bool) -> Terminals {
        let [mut qg, mut qb, qs] = self.intrinsic_charge(o);
        let mut qd = if normal { -(qg + qb + qs) } else { qs };
        let [vgs, vds, vbs] = std::array::from_fn(|k| Dual::var(v[k], k));
        let s = &self.s;
        let to_source = self.overlap(self.cgso, s.cgsl, s.ckappas, vgs);
        let to_drain = self.overlap(self.cgdo, s.cgdl, s.ckappad, vgs - vds);
        let to_bulk = self.cgbo * (vgs - vbs);
        qg += to_source + to_drain + to_bulk;
        qd -= to_drain;
        qb -= to_bulk;
        let qbs = Bsim4::junction_charge(&self.source_caps, vbs);
        let qbd = Bsim4::junction_charge(&self.drain_caps, vbs - vds);
        [qg, qd - qbd, qb + qbs + qbd].map(|q| q * self.m)
    }
}

impl Compact for Bsim4 {
    fn evaluate(&self, v: [f64; 3], charges: bool) -> Evaluation {
        let (mode, normal) = Bsim4::mode(v);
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
