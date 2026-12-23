//! The channel of ngspice's level 3 MOSFET, a semi-empirical model of short
//! channels.
//!
//! With `L = l - 2 LD + XL`, `W = w - 2 WD + XW`, and `vds >= 0`:
//!
//! - The threshold is `vth = VBI - ETA' vds + GAMMA Fs sqrt(PHI - vbs) + Fn
//!   (PHI - vbs)`. `ETA' = 8.15e-22 ETA / (Cox L³)` is the pull of the drain
//!   (DIBL), `Fs` the share of the bulk charge that a short channel's gate
//!   holds (Dang's trapezoid, with `XJ`), and `Fn` the narrow channel's
//!   extra (`DELTA`).
//! - The mobility falls by `1 + THETA (vgs - vth)`.
//! - The current is `KP W / L (vgs - vth - (1 + Fb) v / 2) v` with `v = min(vds,
//!   vdsat)` and the body effect linearised in `Fb`. With `VMAX`, carriers
//!   that approach that speed lower both `vdsat` and the current.
//! - Beyond `vdsat` the channel gets shorter (`KAPPA`), at most to half its
//!   length by extrapolation.
//! - With `NFS`, the current falls exponentially below `von`; without it, it
//!   is 0 there.
//!
//! The derivatives are ngspice's own (`mos3load.c`). With `VMAX` and
//! `NSUB`, they leave out how the field at the end of the channel depends on
//! `vdsat`, so in saturation `gm` and `gds` are not quite the slopes of the
//! current: the small-signal gain of an amplifier can differ by some 5% from
//! the slope of its DC transfer curve, as in ngspice.

use crate::mos_process::{Channel, Process, EPS_SI};
use crate::temperature::Temps;
use crate::{DeviceError, CHARGE};
use spice_compact::Params;
use spice_compact::Polarity;
use std::f64::consts::PI;

/// A level 3 model's channel parameters, at `TNOM`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Mos3Model {
    pub process: Process,
    /// Corrections to the channel's length and width, m.
    xl: f64,
    wd: f64,
    xw: f64,
    /// Shift of the threshold, V, real polarity.
    delvto: f64,
    eta: f64,
    theta: f64,
    kappa: f64,
}

impl Mos3Model {
    pub fn read(p: &mut Params, polarity: Polarity, tnom: f64) -> Result<Mos3Model, DeviceError> {
        // The intrinsic carrier density at TNOM, 1/cm³.
        let k = crate::BOLTZMANN / CHARGE;
        let gap = crate::temperature::band_gap(tnom);
        let growth = (0.5 * gap * (1.0 / 300.0 - 1.0 / tnom) / k).exp();
        let ni = 1.45e10 * (tnom / 300.0) * (tnom / 300.0).sqrt() * growth;
        let process = Process::read(p, polarity, tnom, ni)?;
        Ok(Mos3Model {
            process,
            xl: p.given("xl")?.unwrap_or(0.0),
            wd: p.given("wd")?.unwrap_or(0.0),
            xw: p.given("xw")?.unwrap_or(0.0),
            delvto: p.given("delvto")?.unwrap_or(0.0),
            eta: p.non_negative("eta")?.unwrap_or(0.0),
            theta: p.non_negative("theta")?.unwrap_or(0.0),
            kappa: p.non_negative("kappa")?.unwrap_or(0.2),
        })
    }

    /// The effective channel length and width of a drawn `l` and `w`, m.
    pub fn size(&self, l: f64, w: f64) -> (f64, f64) {
        (
            l - 2.0 * self.process.ld + self.xl,
            w - 2.0 * self.wd + self.xw,
        )
    }

    /// The channel of `m` transistors in parallel, of drawn size `l` by `w`
    /// with an effective size above zero.
    pub fn channel(&self, l: f64, w: f64, m: f64, temps: &Temps) -> Mos3 {
        let p = &self.process;
        let (l, w) = self.size(l, w);
        let slowdown = temps.ratio() * temps.ratio().sqrt();
        let phi = temps.potential(p.phi);
        Mos3 {
            l,
            vt: temps.vt(),
            beta: p.kp / slowdown * m * w / l,
            u0: p.u0 / slowdown * 1e-4,
            phi,
            vbi: p.vbi(temps, phi) + p.polarity.sign() * self.delvto,
            gamma: p.gamma,
            eta: self.eta * 8.15e-22 / (p.cox * l * l * l),
            narrow: p.delta * 0.5 * PI * EPS_SI / p.cox / w,
            states: (p.nfs != 0.0).then_some(CHARGE * p.nfs * 1e4 / p.cox),
            alpha: p.depletion,
            xj: p.xj,
            ld: p.ld,
            theta: self.theta,
            kappa: self.kappa,
            vmax: p.vmax,
        }
    }
}

/// The channel of one instance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Mos3 {
    l: f64,
    vt: f64,
    beta: f64,
    /// m²/(V s).
    u0: f64,
    pub phi: f64,
    vbi: f64,
    gamma: f64,
    /// Fall of the threshold per volt of `vds`.
    eta: f64,
    /// Rise of the threshold per volt of `PHI - vbs` in a narrow channel.
    narrow: f64,
    /// The fast surface states' capacitance over the oxide's, if any.
    states: Option<f64>,
    /// See [`Process::depletion`].
    alpha: f64,
    xj: f64,
    ld: f64,
    theta: f64,
    kappa: f64,
    vmax: f64,
}

impl Mos3 {
    /// The threshold without body bias, V, in the NMOS frame.
    pub fn vto(&self) -> f64 {
        self.vbi + self.gamma * self.phi.sqrt()
    }

    /// The channel at `vgs`, `vds >= 0` and `vbs`. The names and the order
    /// of the steps are those of ngspice's `mos3load.c`.
    pub fn eval(&self, [vgs, vds, vbs]: [f64; 3]) -> Channel {
        let l = self.l;
        // The square root of PHI - vbs, continued below 0 for a forward
        // bulk.
        let (phibs, sqphbs, dsqdvb) = if vbs <= 0.0 {
            let phibs = self.phi - vbs;
            let s = phibs.sqrt();
            (phibs, s, -0.5 / s)
        } else {
            let sqphis = self.phi.sqrt();
            let s = sqphis / (1.0 + vbs / (self.phi + self.phi));
            (s * s, s, -s * s / (2.0 * self.phi * sqphis))
        };
        // The short channel's share of the bulk charge.
        let (fshort, dfsdvb) = if self.xj != 0.0 && self.alpha != 0.0 {
            let (c0, c1, c2) = (0.0631353, 0.8013292, -0.01110777);
            let width = self.alpha.sqrt();
            let wps = width * sqphbs;
            let (xjonxl, djonxj, wponxj) = (self.xj / l, self.ld / self.xj, wps / self.xj);
            let arga = c0 + c1 * wponxj + c2 * wponxj * wponxj + djonxj;
            let argc = wponxj / (1.0 + wponxj);
            let argb = (1.0 - argc * argc).sqrt();
            let dwpdvb = width * dsqdvb;
            let dadvb = (c1 + 2.0 * c2 * wponxj) * dwpdvb / self.xj;
            let dbdvb = -argc * argc * (1.0 - argc) * dwpdvb / (argb * wps);
            (
                1.0 - xjonxl * (arga * argb - djonxj),
                -xjonxl * (dadvb * argb + arga * dbdvb),
            )
        } else {
            (1.0, 0.0)
        };
        // The body effect.
        let gammas = self.gamma * fshort;
        let fbodys = 0.25 * gammas / sqphbs;
        let fbody = fbodys + self.narrow;
        let onfbdy = 1.0 / (1.0 + fbody);
        let dfbdvb = -fbodys * dsqdvb / sqphbs + fbodys * dfsdvb / fshort;
        let qbonco = gammas * sqphbs + self.narrow * phibs;
        let dvtdvb = gammas * dsqdvb + self.gamma * dfsdvb * sqphbs - self.narrow;
        let vth = self.vbi - self.eta * vds + qbonco;
        let dvtdvd = -self.eta;

        // The turn-on voltage, where the exponential below meets the rest.
        let mut on = Channel {
            von: vth,
            dvon: [0.0, dvtdvd, dvtdvb],
            ..Channel::default()
        };
        let weak = self.states.map(|states| {
            let xn = 1.0 + states + qbonco / (2.0 * phibs);
            let dxndvb = dvtdvb / (2.0 * phibs) - qbonco * dsqdvb / (phibs * sqphbs);
            (xn, dxndvb)
        });
        match weak {
            Some((xn, dxndvb)) => {
                on.von += self.vt * xn;
                on.dvon[2] += self.vt * dxndvb;
            }
            None if vgs <= vth => return on,
            None => {}
        }
        let von = on.von;
        let vgsx = vgs.max(von);
        let vgst = vgsx - vth;

        // The mobility.
        let onfg = 1.0 + self.theta * vgst;
        let fgate = 1.0 / onfg;
        let us = self.u0 * fgate;
        let dfgdvg = -self.theta * fgate * fgate;
        let dfg = [dfgdvg, -dfgdvg * dvtdvd, -dfgdvg * dvtdvb];

        // The saturation voltage. onvdsc is 1 over the voltage at which
        // carriers at the full mobility would reach VMAX.
        let arga = vgst * onfbdy;
        let (vdsat, dvsdvg, dvsdvb, onvdsc);
        if self.vmax <= 0.0 {
            (vdsat, onvdsc) = (arga, 0.0);
            dvsdvg = onfbdy;
            dvsdvb = -dvsdvg * dvtdvb - vdsat * dfbdvb * onfbdy;
        } else {
            let vdsc = l * self.vmax / us;
            onvdsc = 1.0 / vdsc;
            let argb = (arga * arga + vdsc * vdsc).sqrt();
            vdsat = arga + vdsc - argb;
            let dvsdga = (1.0 - arga / argb) * onfbdy;
            dvsdvg = dvsdga - (1.0 - vdsc / argb) * vdsc * dfgdvg * onfg;
            dvsdvb = -dvsdvg * dvtdvb - arga * dvsdga * dfbdvb;
        }
        let dvsat = [dvsdvg, -dvsdvg * dvtdvd, dvsdvb];
        on.vdsat = vdsat;
        on.dvdsat = dvsat;

        // The factor of the exponential below von.
        let ondvt = weak.map_or(0.0, |(xn, _)| 1.0 / (xn * self.vt));
        let wfact = if vgs < von {
            ((vgs - von) * ondvt).exp()
        } else {
            1.0
        };
        let vdsx = vds.min(vdsat);
        if vdsx == 0.0 {
            on.g[1] = self.beta * fgate * vgst * wfact;
            return on;
        }

        // The current of the linear region, at vdsx.
        let cdnorm = (vgst - 0.5 * (1.0 + fbody) * vdsx) * vdsx;
        let gdnorm = if vds > vdsat {
            -dvtdvd * vdsx
        } else {
            vgst - (1.0 + fbody + dvtdvd) * vdsx
        };
        let gnorm = [vdsx, gdnorm, (-dvtdvb - 0.5 * dfbdvb * vdsx) * vdsx];
        let cd1 = self.beta * cdnorm;
        let beta = self.beta * fgate;
        let mut i = beta * cdnorm;
        let mut g: [f64; 3] = std::array::from_fn(|k| beta * gnorm[k] + dfg[k] * cd1);

        // Velocity saturation.
        let mut fdrain = 1.0;
        let mut dfd = [0.0; 3];
        if self.vmax > 0.0 {
            fdrain = 1.0 / (1.0 + vdsx * onvdsc);
            let fd2 = fdrain * fdrain;
            let arga = fd2 * vdsx * onvdsc * onfg;
            dfd = dfg.map(|d| -d * arga);
            if vds <= vdsat {
                dfd[1] -= fd2 * onvdsc;
            }
            g = std::array::from_fn(|k| fdrain * g[k] + dfd[k] * i);
            i *= fdrain;
        }

        // Channel length modulation: how much shorter the channel is, its
        // slope with vds at a given vdsat, and the rest of its derivatives.
        // (Without VMAX, ngspice starts it below vdsat, for a smooth curve.)
        let shorter = if self.alpha == 0.0 {
            // Without NSUB there is none, but at vdsat = 0 ngspice's formula
            // is still 0.
            None
        } else if self.vmax <= 0.0 {
            let ka = self.kappa * self.alpha;
            Some(if vds <= vdsat {
                let r = vds / vdsat;
                let full = (ka * vdsat / 8.0).sqrt();
                let slope = 4.0 * full * r * r * r / vdsat;
                (full * r.powi(4), slope, [0.0, -slope, 0.0])
            } else {
                let over = vds - vdsat + vdsat / 8.0;
                let delxl = (ka * over).sqrt();
                let slope = 0.5 * delxl / over;
                (delxl, slope, [0.0, -slope, 0.0])
            })
        } else if vds > vdsat {
            // From the field emax at the end of the channel.
            let gdsat = (i * (1.0 - fdrain) * onvdsc).max(1e-12);
            let gdoncd = gdsat / i;
            let gdonfd = gdsat / (1.0 - fdrain);
            let gdonfg = gdsat * onfg;
            let emax = self.kappa * i / (l * gdsat);
            let arga = 0.5 * emax * self.alpha;
            let argc = self.kappa * self.alpha;
            let argb = (arga * arga + argc * (vds - vdsat)).sqrt();
            let (slope, dldem) = if argb != 0.0 {
                (argc / (argb + argb), 0.5 * (arga / argb - 1.0) * self.alpha)
            } else {
                (0.0, 0.0)
            };
            let mut dl: [f64; 3] = std::array::from_fn(|k| {
                let dgdsat = gdoncd * g[k] - gdonfd * dfd[k] + gdonfg * dfg[k];
                dldem * (emax / i * g[k] - emax / gdsat * dgdsat)
            });
            dl[1] -= slope;
            Some((argb - arga, slope, dl))
        } else {
            None
        };
        // How the current depends on vdsat through the shortening.
        let mut gds0 = 0.0;
        if let Some((mut delxl, mut slope, mut dl)) = shorter {
            if delxl > 0.5 * l {
                // Punch-through.
                delxl = l - l * l / (4.0 * delxl);
                let k = 4.0 * (l - delxl) * (l - delxl) / (l * l);
                slope *= k;
                dl = dl.map(|d| d * k);
            }
            let xlfact = 1.0 / (1.0 - delxl / l);
            i *= xlfact;
            let diddl = i / (l - delxl);
            gds0 = diddl * dl[1];
            g = [
                g[0] * xlfact + diddl * dl[0] + gds0 * dvsat[0],
                g[1] * xlfact + diddl * slope + gds0 * dvsat[1],
                g[2] * xlfact + diddl * dl[2] + gds0 * dvsat[2],
            ];
        }

        if let (true, Some((xn, dxndvb))) = (vgs < von, weak) {
            i *= wfact;
            let (gms, gmw) = (g[0] * wfact, i * ondvt);
            g[0] = gmw;
            if vds > vdsat {
                g[0] += gds0 * dvsat[0] * wfact;
            }
            g[1] = g[1] * wfact + (gms - gmw) * on.dvon[1];
            g[2] = g[2] * wfact + (gms - gmw) * on.dvon[2] - gmw * (vgs - von) / xn * dxndvb;
        }
        Channel { i, g, ..on }
    }
}
