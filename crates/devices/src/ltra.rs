//! `Oxxx a+ a- b+ b- model` with `.model name LTRA(R= L= G= C= LEN=)`: a
//! uniform lossy transmission line.
//!
//! Supported input: four nodes and a model name, no parameters or flags. The
//! model takes the series resistance `R` (ohms), series inductance `L` (H),
//! shunt conductance `G` (S) and shunt capacitance `C` (F), all per unit
//! length and 0 by default, and `LEN`, the length, required. As in ngspice,
//! the line must be one of RLC, RC, LC (lossless) or RG (no storage);
//! any other combination is refused. `REL`, `ABS`, `COMPACTREL` and
//! `COMPACTABS`, which only tune ngspice's step control and its thinning of
//! the past, are accepted and do nothing.
//!
//! Each port's current, into the line at its first node, is an unknown,
//! reported as `i(oxxx#i1)` and `i(oxxx#i2)`.
//!
//! - DC and AC: the exact equations of a uniform line (see `line.rs`). At
//!   DC a line without `G` is a resistance `R LEN` from port to port.
//! - Transient: the exact line equations in the time domain, following
//!   Roychowdhury and Pederson ("Efficient transient simulation of lossy
//!   interconnect", DAC 1991), as ngspice does. For an RLC line, with `T =
//!   LEN sqrt(L C)`, `Z0 = sqrt(L / C)`, `b = R / (2 L)` and `*` the
//!   convolution over all of the past:
//!
//!   `v1 + h1 * v1 - Z0 i1 = exp(-b T) (v2 + Z0 i2)(t - T) + Z0 h2 * i2 +
//!   h3 * v2`
//!
//!   and the same with the ports exchanged. `h1`, `h2` and `h3` are smooth
//!   kernels of `b` and `T` (`h2` and `h3` are 0 before `T`). An RC line has
//!   no delay, and its equation is `h1 * v1 - i1 = h2 * i2 + h3 * v2` with
//!   the diffusion kernels.
//!
//!   Signals are taken as straight lines between time points, which the
//!   transient analysis keeps accurate, and the convolutions with those are
//!   exact (`h1`, and all of an RC line's) or integrated numerically to far
//!   below that error (`h2` and `h3` of an RLC line). Every step goes over
//!   the whole past, so the cost grows with the square of the number of
//!   time points.

use crate::device::Extras;
use crate::line::Ports;
use crate::tline::needs_past;
use crate::{
    Ac, Bind, Build, Dc, Delayed, Device, DeviceError, History, Lin, NoiseSource, Nonlinear, Past,
    Reactive, Step, Tran, Unknowns,
};
use num_complex::Complex64;
use spice_mna::System;
use spice_netlist::{Element, Model};
use std::f64::consts::PI;

/// The line's parameters for its whole length.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Line {
    pub r: f64,
    pub l: f64,
    pub g: f64,
    pub c: f64,
}

impl Line {
    pub fn from_model(name: &str, m: &Model) -> Result<Line, DeviceError> {
        let refuse =
            |why: String| Err(DeviceError::at(m.line, format!("LTRA model {name}: {why}")));
        let mut p = Line {
            r: 0.0,
            l: 0.0,
            g: 0.0,
            c: 0.0,
        };
        let mut len = None;
        for (k, v) in &m.params {
            let v = *v;
            let slot = match k.as_str() {
                "r" => &mut p.r,
                "l" => &mut p.l,
                "g" => &mut p.g,
                "c" => &mut p.c,
                "len" if v > 0.0 && v.is_finite() => {
                    len = Some(v);
                    continue;
                }
                "len" => return refuse("len must be positive".into()),
                "rel" | "abs" | "compactrel" | "compactabs" => continue,
                _ => {
                    return refuse(format!(
                        "parameter {k:?} is not supported (R, L, G, C, LEN)"
                    ))
                }
            };
            if !(v >= 0.0 && v.is_finite()) {
                return refuse(format!("{k} must not be negative"));
            }
            *slot = v;
        }
        let Some(len) = len else {
            return refuse("len is required".into());
        };
        let has = [p.r, p.l, p.g, p.c].map(|v| v > 0.0);
        match has {
            [_, true, false, true] | [true, false, false, true] | [true, false, true, false] => {}
            _ => {
                return refuse(
                    "the line must be RLC, RC, LC or RG: other combinations of nonzero \
                     r, l, g and c are not supported"
                        .into(),
                )
            }
        }
        Ok(Line {
            r: p.r * len,
            l: p.l * len,
            g: p.g * len,
            c: p.c * len,
        })
    }

    /// A resistance of the size of the line's impedances, to put equations
    /// between currents in volts.
    fn scale(&self) -> f64 {
        if self.l > 0.0 {
            (self.l / self.c).sqrt()
        } else {
            self.r
        }
    }
}

/// Check a `.model ... LTRA(...)` card.
pub fn check_model(name: &str, m: &Model) -> Result<(), DeviceError> {
    Line::from_model(name, m).map(|_| ())
}

pub struct Ltra {
    name: String,
    ports: Ports,
    line: Line,
}

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    Extras::new(e, 0).finish()?;
    let (name, m) = b
        .model(e)
        .ok_or_else(|| DeviceError::at(e.line, format!("{}: no model", e.name)))?;
    if m.kind != "ltra" {
        return Err(DeviceError::at(
            e.line,
            format!("{}: model {name} is not an LTRA model", e.name),
        ));
    }
    let node = |i: usize| b.node(&e.card.nodes[i]);
    Ok(Box::new(Ltra {
        name: e.name.clone(),
        ports: Ports::new([0, 1, 2, 3].map(node)),
        line: Line::from_model(name, m)?,
    }))
}

impl Device for Ltra {
    fn unknowns(&self) -> Unknowns {
        Ports::unknowns(&self.name)
    }

    fn bind(&mut self, b: &Bind) -> Result<(), DeviceError> {
        self.ports.bind(b);
        Ok(())
    }

    fn dc_linear(&self, _dc: &Dc, out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        self.ports
            .dc(self.line.r, self.line.g, self.line.scale(), out);
        Ok(())
    }

    fn nonlinear(&self) -> Option<&dyn Nonlinear> {
        None
    }

    fn load_ac(&self, sys: &mut System, ac: &Ac) {
        let Line { r, l, g, c } = self.line;
        let (z, y) = (
            Complex64::new(r, ac.omega * l),
            Complex64::new(g, ac.omega * c),
        );
        self.ports.ac(sys, ac.n, z, y, self.line.scale());
    }

    /// A lossless line makes no noise. A lossy one's, spread along its
    /// length, is not supported.
    fn noise(&self, _: &Ac) -> Option<Vec<NoiseSource>> {
        (self.line.r == 0.0 && self.line.g == 0.0).then(Vec::new)
    }

    fn breakpoints(&self, _tran: &Tran) -> Result<Vec<f64>, DeviceError> {
        Ok(Vec::new())
    }

    fn tran_linear(&self, _: &Step, _: &[History], _: &mut Vec<Lin>) -> Result<(), DeviceError> {
        Err(needs_past(&self.name))
    }

    fn reactive(&self) -> Option<&dyn Reactive> {
        None
    }

    fn delayed(&self) -> Option<&dyn Delayed> {
        Some(self)
    }
}

/// The convolution of a kernel with a signal that is 0 up to the first time
/// point and straight between time points, at time `t` after it: for each
/// interval, its slope times the change of the kernel's `twice` repeated
/// integral. The interval from the last time point to `t` is left out:
/// its slope is `(y(t) - y_last) / h`, times `twice(h)`.
fn convolve(t: f64, past: &Past, j: [usize; 2], twice: impl Fn(f64) -> f64) -> [f64; 2] {
    let ts = past.times();
    let mut sum = [0.0; 2];
    let mut older = twice(t - ts[0]);
    for k in 1..ts.len() {
        let newer = twice(t - ts[k]);
        let weight = (older - newer) / (ts[k] - ts[k - 1]);
        let (a, b) = (past.at(k - 1), past.at(k));
        for (s, j) in sum.iter_mut().zip(j) {
            *s += weight * (b[j] - a[j]);
        }
        older = newer;
    }
    sum
}

/// Gauss-Legendre points and weights on [0, 1].
const GAUSS: [(f64, f64); 3] = [
    (0.112_701_665_379_258_31, 5.0 / 18.0),
    (0.5, 8.0 / 18.0),
    (0.887_298_334_620_741_7, 5.0 / 18.0),
];

impl Ltra {
    /// An RLC (or LC) line's step.
    fn rlc(&self, step: &Step, past: &Past, out: &mut Vec<Lin>) {
        let Line { r, l, c, .. } = self.line;
        let (delay, z0, b) = ((l * c).sqrt(), (l / c).sqrt(), r / (2.0 * l));
        let t = step.t;
        let first = past.at(0);
        let arriving = [0, 1, 2, 3].map(|j| past.value(t - delay, j));
        // What arrives at each port from the other one: index 0 is port 1,
        // which receives v2 and i2.
        let attenuation = (-b * delay).exp();
        let mut rhs = [
            attenuation * (arriving[2] + z0 * arriving[3]),
            attenuation * (arriving[0] + z0 * arriving[1]),
        ];
        let mut own = 1.0;
        if b > 0.0 {
            // The constant part of each signal, its value before the run:
            // the kernels' whole integrals are -1, 1 - exp(-b T) and
            // -exp(-b T). The rest starts at 0.
            for (port, rhs) in rhs.iter_mut().enumerate() {
                let far = 2 * (1 - port);
                *rhs += first[2 * port] + z0 * (1.0 - attenuation) * first[far + 1]
                    - attenuation * first[far];
            }
            // h1 * v, with the new time point's part on the left.
            let twice = |tau: f64| {
                let (i0, i1) = bessel_scaled(b * tau);
                tau * (i0 + i1) - tau
            };
            let sums = convolve(t, past, [0, 2], twice);
            let last = past.at(past.times().len() - 1);
            let newest = twice(step.h) / step.h;
            own += newest;
            for port in 0..2 {
                rhs[port] += newest * last[2 * port] - sums[port];
            }
            // Z0 h2 * i + h3 * v of the other port.
            let [from_1, from_2] = self.far_convolution(t, delay, z0, b, past);
            rhs[0] += from_2;
            rhs[1] += from_1;
        }
        self.ports.currents(out);
        self.ports.equation(0, [own, 0.0], [-z0, 0.0], rhs[0], out);
        self.ports.equation(1, [0.0, own], [0.0, -z0], rhs[1], out);
    }

    /// `Z0 h2 * i + h3 * v` for each port's own signals (their change since
    /// the first time point), over the past up to `t - delay`.
    fn far_convolution(&self, t: f64, delay: f64, z0: f64, b: f64, past: &Past) -> [f64; 2] {
        let ts = past.times();
        let first = past.at(0);
        let end = t - delay;
        let mut sum = [0.0; 2];
        for k in 1..ts.len() {
            let (t0, t1) = (ts[k - 1], ts[k]);
            if t0 >= end {
                break;
            }
            let (y0, y1) = (past.at(k - 1), past.at(k));
            // The kernels vary on the scale 1 / b.
            let span = t1.min(end) - t0;
            let parts = (b * span).ceil().max(1.0);
            let width = span / parts;
            for part in 0..parts as usize {
                for (x, w) in GAUSS {
                    let into = (part as f64 + x) * width;
                    let tau = t - t0 - into;
                    let (h2, h3) = far_kernels(tau, delay, b);
                    let f = into / (t1 - t0);
                    for (port, s) in sum.iter_mut().enumerate() {
                        let (v, i) = (2 * port, 2 * port + 1);
                        let at = |j: usize| y0[j] - first[j] + f * (y1[j] - y0[j]);
                        *s += w * width * (z0 * h2 * at(i) + h3 * at(v));
                    }
                }
            }
        }
        sum
    }

    /// An RC line's step.
    fn rc(&self, step: &Step, past: &Past, out: &mut Vec<Lin>) {
        let Line { r, c, .. } = self.line;
        let rc = r * c;
        let h1 = |tau: f64| (4.0 * c / r * tau / PI).sqrt();
        let far = |tau: f64| {
            if tau <= 0.0 {
                return (0.0, 0.0);
            }
            let q = rc / (4.0 * tau);
            let (e, g) = (erfc(q.sqrt()), (-q).exp());
            (
                (tau + rc / 2.0) * e - (tau * rc / PI).sqrt() * g,
                (c / r).sqrt() * (2.0 * (tau / PI).sqrt() * g - rc.sqrt() * e),
            )
        };
        let h = step.h;
        // The newest interval's slope times these is its part of each
        // convolution.
        let (a1, (a2, a3)) = (h1(h) / h, far(h));
        let (a2, a3) = (a2 / h, a3 / h);
        let own = convolve(step.t, past, [0, 2], h1);
        let currents = convolve(step.t, past, [1, 3], |tau| far(tau).0);
        let voltages = convolve(step.t, past, [0, 2], |tau| far(tau).1);
        let (first, last) = (past.at(0), past.at(past.times().len() - 1));
        self.ports.currents(out);
        for port in 0..2 {
            let other = 1 - port;
            let (v, i) = (2 * port, 2 * other + 1);
            // The constant part of the signals: the kernels' whole integrals
            // are 0, 1 and 0.
            let rhs = first[i] + currents[other] - a2 * last[i] + voltages[other]
                - a3 * last[2 * other]
                - own[port]
                + a1 * last[v];
            let (mut on_v, mut on_i) = ([0.0; 2], [0.0; 2]);
            on_v[port] = r * a1;
            on_v[other] = -r * a3;
            on_i[port] = -r;
            on_i[other] = -r * a2;
            self.ports.equation(port, on_v, on_i, r * rhs, out);
        }
    }
}

impl Delayed for Ltra {
    fn delay(&self) -> f64 {
        (self.line.l * self.line.c).sqrt()
    }

    fn record(&self, x: &[f64], out: &mut Vec<f64>) {
        self.ports.record(x, out);
    }

    /// A charge that charges the whole line, and a voltage for the time
    /// that takes.
    fn integral_scales(&self, peak: &[f64]) -> Option<Vec<f64>> {
        let Line { r, l, c, .. } = self.line;
        let volts = peak[0].max(peak[2]);
        let (flux, charge) = (volts * (r * c + (l * c).sqrt()), volts * c);
        (r > 0.0 && c > 0.0).then(|| vec![flux, charge, flux, charge])
    }

    fn tran_delayed(
        &self,
        step: &Step,
        past: &Past,
        out: &mut Vec<Lin>,
    ) -> Result<(), DeviceError> {
        if self.line.l > 0.0 {
            self.rlc(step, past, out);
        } else if self.line.c > 0.0 {
            self.rc(step, past, out);
        } else {
            self.ports
                .dc(self.line.r, self.line.g, self.line.scale(), out);
        }
        Ok(())
    }
}

/// An RLC line's kernels `h2` and `h3` at `tau >= delay`. With `s² = tau² -
/// delay²` they are `b² delay exp(-b tau) I1(b s) / (b s)` and
/// `b exp(-b tau) (b tau I1(b s) / (b s) - I0(b s))`.
fn far_kernels(tau: f64, delay: f64, b: f64) -> (f64, f64) {
    let s = ((tau - delay) * (tau + delay)).max(0.0).sqrt();
    // exp(-b tau) = exp(-b s) exp(-b (tau - s)).
    let decay = (-b * delay * delay / (tau + s)).exp();
    let (i0, i1) = bessel_scaled(b * s);
    let i1_over = if b * s < 1e-8 { 0.5 } else { i1 / (b * s) };
    (
        b * b * delay * decay * i1_over,
        b * decay * (b * tau * i1_over - i0),
    )
}

/// `exp(-x) I0(x)` and `exp(-x) I1(x)`, the scaled modified Bessel functions
/// of the first kind, for `x >= 0`.
fn bessel_scaled(x: f64) -> (f64, f64) {
    if x < 30.0 {
        // The power series, whose terms are all positive.
        let q = x * x / 4.0;
        let (mut term, mut i0, mut i1, mut k) = (1.0, 1.0, 1.0, 1.0);
        while term > 1e-17 * i0 {
            term *= q / (k * k);
            i0 += term;
            i1 += term / (k + 1.0);
            k += 1.0;
        }
        let e = (-x).exp();
        (e * i0, e * i1 * x / 2.0)
    } else {
        // The asymptotic series, to its smallest term (below 1e-17 here).
        let series = |mu: f64| {
            let (mut term, mut sum, mut k) = (1.0_f64, 1.0, 1.0);
            while term.abs() > 1e-17 && k < 2.0 * x {
                let odd = 2.0 * k - 1.0;
                term *= -(mu - odd * odd) / (k * 8.0 * x);
                sum += term;
                k += 1.0;
            }
            sum / (2.0 * PI * x).sqrt()
        };
        (series(0.0), series(4.0))
    }
}

/// The complementary error function, for `x >= 0`.
fn erfc(x: f64) -> f64 {
    if x < 2.0 {
        // erf(x) = 2 / sqrt(pi) exp(-x²) sum 2^n x^(2n+1) / (2n+1)!!.
        let (mut term, mut sum, mut n) = (x, x, 0.0);
        while term > 1e-17 * sum {
            n += 1.0;
            term *= 2.0 * x * x / (2.0 * n + 1.0);
            sum += term;
        }
        1.0 - 2.0 / PI.sqrt() * (-x * x).exp() * sum
    } else {
        // The continued fraction x + (1/2)/(x + (2/2)/(x + (3/2)/...)).
        let mut f = x;
        for n in (1..=60).rev() {
            f = x + f64::from(n) / 2.0 / f;
        }
        (-x * x).exp() / (PI.sqrt() * f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: f64, want: f64, rel: f64) {
        assert!((got - want).abs() <= rel * want.abs(), "{got:e} {want:e}");
    }

    #[test]
    fn special_functions() {
        // Abramowitz and Stegun's tables 7.1 and 9.8.
        close(erfc(0.5), 0.479_500_122_186_953_5, 1e-14);
        close(erfc(1.999_999_999), erfc(2.000_000_001), 2e-8);
        close(erfc(3.0), 2.209_049_699_858_544e-5, 1e-13);
        assert_eq!(erfc(0.0), 1.0);
        assert_eq!(bessel_scaled(0.0), (1.0, 0.0));
        let e = 1f64.exp();
        close(bessel_scaled(1.0).0 * e, 1.266_065_877_752_008_4, 1e-14);
        close(bessel_scaled(1.0).1 * e, 0.565_159_103_992_485, 1e-14);
        let (a, b) = (bessel_scaled(30.0 - 1e-12), bessel_scaled(30.0));
        close(a.0, b.0, 1e-13);
        close(a.1, b.1, 1e-13);
    }

    #[test]
    fn far_kernels_have_their_whole_integrals() {
        // Up to infinity, h2 integrates to 1 - exp(-b T) and h3 to
        // -exp(-b T); the tails beyond x fall as 1 / sqrt(x) and are
        // extrapolated away.
        let (delay, b) = (2.0, 0.7);
        let upto = |end: f64| {
            let mut sums = (0.0, 0.0);
            // Steps that grow with tau.
            let mut t0: f64 = delay;
            while t0 < end {
                let w = (0.01 * t0).min(end - t0);
                for (x, weight) in GAUSS {
                    let (h2, h3) = far_kernels(t0 + x * w, delay, b);
                    sums = (sums.0 + weight * w * h2, sums.1 + weight * w * h3);
                }
                t0 += w;
            }
            sums
        };
        let (a, b_) = (upto(1e6), upto(4e6));
        let whole = |a: f64, b: f64| 2.0 * b - a;
        let attenuation = (-b * delay).exp();
        close(whole(a.0, b_.0), 1.0 - attenuation, 1e-6);
        close(whole(a.1, b_.1), -attenuation, 1e-5);
    }

    #[test]
    fn invalid_models_are_refused() {
        for (params, want) in [
            ("R=1 C=1p", "len is required"),
            ("R=1 C=1p LEN=0", "len must be positive"),
            ("R=-1 C=1p LEN=1", "r must not be negative"),
            ("R=1 LEN=1", "must be RLC, RC, LC or RG"),
            ("R=1 L=1n LEN=1", "must be RLC, RC, LC or RG"),
            ("R=1 L=1n G=1m C=1p LEN=1", "must be RLC, RC, LC or RG"),
            ("R=1 C=1p LEN=1 Z0=50", "\"z0\" is not supported"),
        ] {
            let n = spice_netlist::parse(&format!("t\n.model x LTRA({params})\n.end\n")).unwrap();
            let e = check_model("x", &n.models["x"]).unwrap_err().to_string();
            assert!(e.starts_with("line 2: LTRA model x: "), "{e}");
            assert!(e.contains(want), "{e}");
        }
    }
}
