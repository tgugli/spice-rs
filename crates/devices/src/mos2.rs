//! The channel of ngspice's level 2 MOSFET, the Grove-Frohman analytical
//! model.
//!
//! With `L = l - 2 LD`, `W = w`, and `vds >= 0`:
//!
//! - The bulk charge is not linearised: the current is `KP W / L ((vgs - VBI'
//!   - eta v / 2) v - 2/3 gamma' ((PHI - vbs + v)^1.5 - (PHI - vbs)^1.5))` with
//!   `v = min(vds, vdsat)`. `gamma'` is `GAMMA` less the share of the bulk
//!   charge the junctions hold (`XJ`), and `eta` and `VBI'` include the
//!   narrow channel's extra (`DELTA`).
//! - The mobility falls as `(UCRIT Es / Cox / (vgs - von))^UEXP` above that
//!   field.
//! - `vdsat` is where the channel pinches off, or with `VMAX`, where the
//!   carriers reach it (Baum's theory, a quartic equation).
//! - The channel is shorter by `LAMBDA vds`, or beyond saturation by the
//!   depletion layer that `NSUB` gives (with `NEFF` when there is `VMAX`),
//!   down to a limit at punch-through.
//! - With `NFS`, the current falls exponentially below `von`; without it, it
//!   is 0 where `vdsat` without `VMAX` is. (With `VMAX` too, unlike in ngspice, whose current there
//!   grows from 0 at `von` to microamperes as the gate voltage falls, then
//!   jumps to 0.)
//!
//! The derivatives are ngspice's own (`mos2load.c`). They leave out some
//! terms: with `VMAX`, how `vdsat` and the shortening depend on the mobility
//! and the drain voltage's effect on `gamma'`. They are used for the
//! small-signal conductances, as in ngspice.

use crate::mos_process::{Channel, Process, EPS_SI};
use crate::mosfet::Polarity;
use crate::params::Params;
use crate::temperature::Temps;
use crate::{DeviceError, CHARGE};
use std::f64::consts::PI;

/// Below this drain-source voltage, V, the channel is a conductance.
const VDS_MIN: f64 = 1e-10;

/// A level 2 model's channel parameters, at `TNOM`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Mos2Model {
    pub process: Process,
    lambda: f64,
    /// Critical field for mobility degradation, V/cm, and its exponent.
    ucrit: f64,
    uexp: f64,
    /// Total channel charge coefficient.
    neff: f64,
}

impl Mos2Model {
    pub fn read(p: &mut Params, polarity: Polarity, tnom: f64) -> Result<Mos2Model, DeviceError> {
        Ok(Mos2Model {
            process: Process::read(p, polarity, tnom, 1.45e10)?,
            lambda: p.non_negative("lambda")?.unwrap_or(0.0),
            ucrit: p.positive("ucrit")?.unwrap_or(1e4),
            uexp: p.non_negative("uexp")?.unwrap_or(0.0),
            neff: p.positive("neff")?.unwrap_or(1.0),
        })
    }

    /// The effective channel length and width of a drawn `l` and `w`, m.
    pub fn size(&self, l: f64, w: f64) -> (f64, f64) {
        (l - 2.0 * self.process.ld, w)
    }

    /// The channel of `m` transistors in parallel, of drawn size `l` by `w`
    /// with an effective size above zero, between bulk junctions with the
    /// potential `pb` at that temperature.
    pub fn channel(&self, l: f64, w: f64, m: f64, temps: &Temps, pb: f64) -> Mos2 {
        let p = &self.process;
        let (l, w) = self.size(l, w);
        let slowdown = temps.ratio() * temps.ratio().sqrt();
        let phi = temps.potential(p.phi);
        let xd = p.depletion.sqrt();
        Mos2 {
            l,
            vt: temps.vt(),
            beta: p.kp / slowdown * m * w / l,
            // As in ngspice, the temperature slows the current down but not
            // the mobility that VMAX is compared with.
            u0: p.u0 * 1e-4,
            phi,
            vbi: p.vbi(temps, phi),
            gamma: p.gamma,
            narrow: 0.25 * p.delta * PI * EPS_SI / (p.cox * w),
            states: (p.nfs != 0.0).then_some(CHARGE * p.nfs * 1e4 / p.cox),
            xd,
            punch_through: xd * pb.sqrt(),
            xj: p.xj,
            lambda: self.lambda,
            vcrit: self.ucrit * 100.0 * EPS_SI / p.cox,
            uexp: self.uexp,
            vmax: p.vmax,
            xdv: xd / self.neff.sqrt(),
        }
    }
}

/// The channel of one instance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Mos2 {
    l: f64,
    vt: f64,
    beta: f64,
    /// m²/(V s).
    u0: f64,
    pub phi: f64,
    vbi: f64,
    gamma: f64,
    /// Rise of the threshold per volt of `PHI - vbs` in a narrow channel.
    narrow: f64,
    /// The fast surface states' capacitance over the oxide's, if any.
    states: Option<f64>,
    /// The depletion layer's width under 1 V, m; 0 without `NSUB`.
    xd: f64,
    /// The width of the bulk junctions' own depletion layer, m.
    punch_through: f64,
    xj: f64,
    lambda: f64,
    /// The gate voltage above `von` at which the mobility starts to fall, V.
    vcrit: f64,
    uexp: f64,
    vmax: f64,
    /// `xd / sqrt(NEFF)`.
    xdv: f64,
}

impl Mos2 {
    /// The threshold without body bias, V, in the NMOS frame.
    pub fn vto(&self) -> f64 {
        self.vbi + self.gamma * self.phi.sqrt()
    }

    /// The square root of `PHI - v`, continued below 0 for a forward bias,
    /// and its first two derivatives.
    fn root(&self, v: f64) -> [f64; 3] {
        if v <= 0.0 {
            let s = (self.phi - v).sqrt();
            let d = -0.5 / s;
            [s, d, 0.5 * d / (self.phi - v)]
        } else {
            let sphi = self.phi.sqrt();
            let s = sphi / (1.0 + 0.5 * v / self.phi);
            let k = s / (self.phi * sphi);
            let d = -0.5 * s * k;
            [s, d, -d * k]
        }
    }

    /// The channel at `vgs`, `vds >= 0` and `vbs`. The names and the order
    /// of the steps are those of ngspice's `mos2load.c`.
    pub fn eval(&self, [vgs, vds, vbs]: [f64; 3]) -> Channel {
        let l = self.l;
        let phib = self.phi - vbs;
        let [sarg, dsrgdb, d2sdb2] = self.root(vbs);
        let [barg, dbrgdb, d2bdb2] = self.root(vbs - vds);
        // The threshold, with the narrow channel's effect.
        let factor = self.narrow;
        let eta = 1.0 + factor;
        let vbin = self.vbi + factor * phib;
        // The short channel's effect on gamma, with its derivatives with
        // respect to vbs (twice) and vds.
        let (mut gamma, mut dgdvb, mut dgdvds, mut dgddb2) = (self.gamma, 0.0, 0.0, 0.0);
        if self.xj > 0.0 && self.xd > 0.0 {
            let (xd, xj) = (self.xd, self.xj);
            let (argxs, argxd) = (1.0 + 2.0 * xd * sarg / xj, 1.0 + 2.0 * xd * barg / xj);
            let (args, argd) = (argxs.sqrt(), argxd.sqrt());
            let share = 0.5 * xj / l * ((args - 1.0) + (argd - 1.0));
            gamma = self.gamma * (1.0 - share);
            let dbargs = 0.5 / l * xd * dsrgdb / args;
            let dbargd = 0.5 / l * xd * dbrgdb / argd;
            let second = |d2: f64, d: f64, argx: f64, arg: f64| {
                -xd * (d2 + d * d * xd / (xj * argx)) / (l * arg)
            };
            dgddb2 = -0.5
                * self.gamma
                * (second(d2sdb2, dsrgdb, argxs, args) + second(d2bdb2, dbrgdb, argxd, argd));
            dgdvb = -self.gamma * (dbargs + dbargd);
            dgdvds = self.gamma * dbargd;
        }
        let vth = vbin + gamma * sarg;
        let mut dodvbs = -factor + dgdvb * sarg + gamma * dsrgdb;
        let mut on = Channel {
            von: vth,
            dvon: [0.0, dgdvds * sarg, dodvbs],
            ..Channel::default()
        };
        // The turn-on voltage, where the exponential below meets the rest.
        let xn = self
            .states
            .map(|states| 1.0 + states - (gamma * dsrgdb + dgdvb * sarg) + factor);
        if let Some(xn) = xn {
            on.von += self.vt * xn;
        }
        let von = on.von;
        let vgst = vgs - von;

        let sarg3 = sarg * sarg * sarg;
        let mut body = barg * barg * barg - sarg3;
        let mut gdbdv = 2.0 * gamma * (barg * barg * dbrgdb - sarg * sarg * dsrgdb);
        let (mut dodvds, mut dxndvb, mut dxndvd) = (0.0, 0.0, 0.0);
        if xn.is_some() {
            dxndvb = 2.0 * dgdvb * dsrgdb + gamma * d2sdb2 + dgddb2 * sarg;
            dodvbs += self.vt * dxndvb;
            dxndvd = dgdvds * dsrgdb;
            dodvds = dgdvds * sarg + self.vt * dxndvd;
            on.dvon = [0.0, dodvds, dodvbs];
        }

        // The mobility.
        let (mut ufact, mut dudvgs, mut dudvbs) = (1.0, 0.0, 0.0);
        if vgst > self.vcrit {
            ufact = (self.vcrit / vgst).powf(self.uexp);
            dudvgs = -ufact * self.uexp / vgst;
            dudvbs = self.uexp * ufact * dodvbs / vgst;
        }
        let ueff = self.u0 * ufact;

        // The saturation voltage, after Grove and Frohman.
        let vgsx = if xn.is_some() { vgs.max(von) } else { vgs };
        let gammad = gamma / eta;
        let mut vdsat;
        let (mut dsdvgs, mut dsdvbs);
        if gammad > 0.0 {
            let gammd2 = gammad * gammad;
            let argv = (vgsx - vbin) / eta + phib;
            if argv <= 0.0 {
                (vdsat, dsdvgs, dsdvbs) = (0.0, 0.0, 0.0);
            } else {
                let arg1 = (1.0 + 4.0 * argv / gammd2).sqrt();
                vdsat = ((vgsx - vbin) / eta + gammd2 * (1.0 - arg1) / 2.0).max(0.0);
                dsdvgs = (1.0 - 1.0 / arg1) / eta;
                dsdvbs = (gammad * (1.0 - arg1) + 2.0 * argv / (gammad * arg1)) / eta * dgdvb
                    + 1.0 / arg1
                    + factor * dsdvgs;
            }
        } else {
            vdsat = ((vgsx - vbin) / eta).max(0.0);
            (dsdvgs, dsdvbs) = (1.0, 0.0);
        }
        // Off: this is at vth, or a little below it with a forward biased
        // bulk. (ngspice goes on, and where VMAX makes it find a negative
        // vdsat, its current rises again as the gate turns the transistor
        // off.)
        if xn.is_none() && vdsat <= 0.0 {
            return on;
        }
        if self.vmax > 0.0 {
            let v1 = (vgsx - vbin) / eta + phib;
            let xv = self.vmax * l / ueff;
            if let Some(x) = baum(gammad, v1, phib, xv, sarg3) {
                vdsat = x * x - phib;
            }
            if xn.is_none() && vdsat <= 0.0 {
                return on;
            }
        }

        // The effective length: xlamda vds is the fraction the channel
        // shrinks by.
        let mut xlamda = self.lambda;
        let mut dl = [0.0; 3];
        let [bsarg, dbsrdb, _] = self.root(vbs - vdsat);
        let bodys = bsarg * bsarg * bsarg - sarg3;
        let gdbdvs = 2.0 * gamma * (bsarg * bsarg * dbsrdb - sarg * sarg * dsrgdb);
        if vds != 0.0 {
            let from_doping = self.xd != 0.0 && xlamda <= 0.0;
            let mut dldsat = 0.0;
            if self.vmax <= 0.0 {
                if from_doping {
                    let argv = (vds - vdsat) / 4.0;
                    let sargv = (1.0 + argv * argv).sqrt();
                    xlamda = self.xd / (l * vds) * (argv + sargv).sqrt();
                    dldsat = vds * xlamda / (8.0 * sargv);
                }
            } else {
                let vqchan = (vgsx - vbin) / eta - vdsat - gamma * bsarg;
                let dqdsat = -1.0 + gamma * dbsrdb;
                let vl = self.vmax * l;
                let dfunds = vl * dqdsat - ueff * vqchan;
                let dfundg = (vl - ueff * vdsat) / eta;
                let dfundb = -vl * (1.0 + dqdsat - factor / eta)
                    + ueff * (gdbdvs - dgdvb * bodys / 1.5) / eta;
                dsdvgs = -dfundg / dfunds;
                dsdvbs = -dfundb / dfunds;
                if from_doping {
                    let xlv = self.vmax * self.xdv / (2.0 * ueff);
                    let xls = (xlv * xlv + (vds - vdsat).max(0.0)).sqrt();
                    dldsat = self.xdv / (2.0 * xls) / l;
                    xlamda = self.xdv / (l * vds) * (xls - xlv);
                }
            }
            if from_doping {
                dl = [dldsat * dsdvgs, -xlamda + dldsat, dldsat * dsdvbs];
            }
        }
        on.vdsat = vdsat;
        on.dvdsat = [dsdvgs, 0.0, dsdvbs];
        // ... at most to the junctions' own depletion layers.
        dl[1] = -xlamda - dl[1];
        let mut clfact = 1.0 - xlamda * vds;
        let xwb = if self.xd == 0.0 {
            0.25e-6
        } else {
            self.punch_through
        };
        if l * clfact < xwb {
            let deltal = xlamda * vds * l;
            let xleff = xwb / (1.0 + (deltal - (l - self.punch_through)) / xwb);
            clfact = xleff / l;
            let dfact = xleff * xleff / (xwb * xwb);
            dl = dl.map(|d| d * dfact);
        }
        let beta = self.beta * ufact / clfact;

        let expg = match xn {
            Some(xn) if vgs <= von => ((vgs - von) / (self.vt * xn)).exp(),
            _ => 1.0,
        };
        if vds <= VDS_MIN {
            if xn.is_some() || vgs > von {
                let v = if vgs > von { vgs } else { von };
                on.g[1] = beta * (v - vbin - gamma * sarg) * expg;
            }
            return on;
        }

        if let (Some(xn), true) = (xn, vgs <= von) {
            // Below von: the current there, times the exponential.
            if vdsat <= 0.0 {
                return on;
            }
            let vdson = vdsat.min(vds);
            let mut barg = barg;
            if vds > vdsat {
                barg = bsarg;
                body = bodys;
                gdbdv = gdbdvs;
            }
            let cdson = beta * ((von - vbin - eta * vdson * 0.5) * vdson - gamma * body / 1.5);
            let didvds = beta * (von - vbin - eta * vdson - gamma * barg);
            let mut gdson = -cdson * dl[1] / clfact - beta * dgdvds * body / 1.5;
            if vds < vdsat {
                gdson += didvds;
            }
            let mut gbson = -cdson * dl[2] / clfact
                + beta * (dodvbs * vdson + factor * vdson - dgdvb * body / 1.5 - gdbdv);
            if vds > vdsat {
                gbson += didvds * dsdvbs;
            }
            let i = cdson * expg;
            let gmw = i / (self.vt * xn);
            let mut gm = gmw;
            if vds > vdsat {
                gm += didvds * dsdvgs * expg;
            }
            let tmp = gmw * (vgs - von) / xn;
            return Channel {
                i,
                g: [
                    gm,
                    gdson * expg - gm * dodvds - tmp * dxndvd,
                    gbson * expg - gm * dodvbs - tmp * dxndvb,
                ],
                ..on
            };
        }
        let relative = |i: f64| {
            [
                i * (dudvgs / ufact - dl[0] / clfact),
                -i * dl[1] / clfact,
                i * (dudvbs / ufact - dl[2] / clfact),
            ]
        };
        let (i, g) = if vds <= vdsat {
            let i = beta * ((vgs - vbin - eta * vds / 2.0) * vds - gamma * body / 1.5);
            let [a, b, c] = relative(i);
            (
                i,
                [
                    a + beta * vds,
                    b + beta * (vgs - vbin - eta * vds - gamma * barg - dgdvds * body / 1.5),
                    c - beta * (gdbdv + dgdvb * body / 1.5 - factor * vds),
                ],
            )
        } else {
            let i = beta * ((vgs - vbin - eta * vdsat / 2.0) * vdsat - gamma * bodys / 1.5);
            let [a, b, c] = relative(i);
            // How much vdsat still matters to the current.
            let sat = beta * (vgs - vbin - eta * vdsat - gamma * bsarg);
            (
                i,
                [
                    a + beta * vdsat + sat * dsdvgs,
                    b - beta * dgdvds * bodys / 1.5,
                    c - beta * (gdbdvs + dgdvb * bodys / 1.5 - factor * vdsat) + sat * dsdvbs,
                ],
            )
        };
        Channel { i, g, ..on }
    }
}

/// With `gamma / eta`, √V, closer to 0 than this, two pairs of the quartic's
/// roots nearly cancel, which Ferrari's method can't resolve. (The
/// short-channel effect can make it negative.)
const SMALL_GAMMA: f64 = 1e-3;

/// [`baum`] by Newton's method, from the exact answer without any body
/// effect, where the quartic is quadratic in `x²`. `None` if that ends on
/// something that isn't a root, or on one with a negative `vdsat`.
fn baum_newton(gammad: f64, v1: f64, v2: f64, xv: f64, sarg3: f64) -> Option<f64> {
    let v = v1 - v2;
    let vdsat = 2.0 * v * xv / (v + xv + v.hypot(xv));
    let mut x = (v2 + vdsat).sqrt();
    if gammad != 0.0 {
        let (b1, c1) = (-2.0 * (v1 + xv), -2.0 * gammad * xv);
        let d1 = 2.0 * v1 * (v2 + xv) - v2 * v2 - 4.0 / 3.0 * gammad * sarg3;
        let a1 = gammad / 0.75;
        let poly = |x: f64| (((x + a1) * x + b1) * x + c1) * x + d1;
        for _ in 0..12 {
            let slope = ((4.0 * x + 3.0 * a1) * x + 2.0 * b1) * x + c1;
            x -= poly(x) / slope;
        }
        // (A NaN fails this too.)
        let is_root = poly(x).abs() < 1e-9 * (b1.abs() * x * x + d1.abs());
        if !is_root {
            return None;
        }
    }
    (x.is_finite() && x > 0.0 && x * x > v2).then_some(x)
}

/// The square root of `PHI - vbs + vdsat` when the carriers reach `VMAX`:
/// the smallest positive root of Baum's quartic, found with Ferrari's
/// method as ngspice does. `None` if there is none.
fn baum(gammad: f64, v1: f64, v2: f64, xv: f64, sarg3: f64) -> Option<f64> {
    if gammad.abs() < SMALL_GAMMA {
        return baum_newton(gammad, v1, v2, xv, sarg3);
    }
    let a1 = gammad / 0.75;
    let b1 = -2.0 * (v1 + xv);
    let c1 = -2.0 * gammad * xv;
    let d1 = 2.0 * v1 * (v2 + xv) - v2 * v2 - 4.0 / 3.0 * gammad * sarg3;
    // The resolvent cubic.
    let a = -b1;
    let b = a1 * c1 - 4.0 * d1;
    let c = -d1 * (a1 * a1 - 4.0 * b1) - c1 * c1;
    let r = -a * a / 3.0 + b;
    let s = 2.0 * a * a * a / 27.0 - a * b / 3.0 + c;
    let p = s * s / 4.0 + r * r * r / 27.0;
    let p2 = p.abs().sqrt();
    let y3 = if p < 0.0 {
        let ro = (s * s / 4.0 + p.abs()).sqrt().cbrt();
        let fi = (-2.0 * p2 / s).atan();
        2.0 * ro * (fi / 3.0).cos() - a / 3.0
    } else {
        // (ngspice takes the magnitude of both terms.)
        (-s / 2.0 + p2).abs().cbrt() + (-s / 2.0 - p2).abs().cbrt() - a / 3.0
    };
    let a3 = (a1 * a1 / 4.0 - b1 + y3).sqrt();
    let b3 = (y3 * y3 / 4.0 - d1).sqrt();
    let mut best: Option<f64> = None;
    for (sig1, sig2) in [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
        let a4 = a1 / 2.0 + sig1 * a3;
        let b4 = y3 / 2.0 + sig2 * b3;
        let delta = a4 * a4 / 4.0 - b4;
        if delta.is_nan() || delta < 0.0 {
            continue;
        }
        for x in [-a4 / 2.0 + delta.sqrt(), -a4 / 2.0 - delta.sqrt()] {
            let poly = (((x + a1) * x + b1) * x + c1) * x + d1;
            if x > 0.0 && poly.abs() <= 1e-6 && best.is_none_or(|b| x < b) {
                best = Some(x);
            }
        }
    }
    // Rounding can lose the root where xv is large: a very long channel. (With
    // vbs above PHI, there is often none that means anything.)
    best.or_else(|| baum_newton(gammad, v1, v2, xv, sarg3).filter(|_| v2 > 0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What Newton's method gives where Ferrari's finds nothing is a root with
    /// a positive `vdsat`, or it is refused.
    #[test]
    fn baum_newton_checks_its_root() {
        let (mut found, mut refused) = (0, 0);
        for k in 0..20_000 {
            let part = |n: u32| f64::from(k * n % 1009) / 1009.0;
            let (gammad, v2) = (0.1 + 1.4 * part(7), 0.02 + 3.5 * part(31));
            let (v1, xv) = (v2 + 5.0 * part(101), 10f64.powf(3.0 * part(401) - 1.5));
            let sarg3 = v2 * v2.sqrt();
            match baum_newton(gammad, v1, v2, xv, sarg3) {
                None => refused += 1,
                Some(x) => {
                    found += 1;
                    assert!(x * x > v2, "{gammad} {v1} {v2} {xv}: {x}");
                    let (a1, b1) = (gammad / 0.75, -2.0 * (v1 + xv));
                    let d1 = 2.0 * v1 * (v2 + xv) - v2 * v2 - 4.0 / 3.0 * gammad * sarg3;
                    let p = (((x + a1) * x + b1) * x - 2.0 * gammad * xv) * x + d1;
                    assert!(p.abs() < 1e-8 * (b1.abs() * x * x + d1.abs()));
                }
            }
        }
        assert!(found > 1000 && refused > 0, "{found} {refused}");
    }

    /// Without a body effect, `vdsat` with `VMAX` has a formula, and Baum's
    /// quartic has to agree with it, however small the body effect gets.
    #[test]
    fn baum_without_body_effect() {
        for k in 0..200 {
            let v = 0.01 * f64::from(k + 1);
            for (phib, xv) in [(0.7, 1.7), (2.2, 0.05), (0.7, 1e3)] {
                let want = v + xv - v.hypot(xv);
                let vdsat = |gammad: f64| {
                    let sarg3 = f64::powf(phib, 1.5);
                    let x = baum(gammad, v + phib, phib, xv, sarg3).unwrap();
                    x * x - phib
                };
                for gammad in [0.0, 1e-9, 1e-7, -1e-9, -1e-7] {
                    let got = vdsat(gammad);
                    assert!(
                        (got - want).abs() < 1e-9 + 5.0 * gammad.abs(),
                        "{v} {phib} {xv} {gammad}: {got}, not {want}"
                    );
                }
                // No step where the methods change.
                for gammad in [SMALL_GAMMA, -SMALL_GAMMA] {
                    let (a, b) = (vdsat(0.999_999 * gammad), vdsat(gammad));
                    assert!((a - b).abs() < 1e-7, "{v} {phib} {xv}: {a} {b}");
                }
            }
        }
    }
}
