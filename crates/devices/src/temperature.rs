//! Temperatures, and how the parameters every semiconductor device shares
//! depend on them.
//!
//! Two temperatures matter to a device, both in kelvin here ([`Temps`]):
//! the one it runs at (its own `temp=`, or the circuit's plus its `dtemp=`)
//! and `TNOM`, the one its parameters were measured at (the model's own, or
//! `.options tnom`). Both are 27 °C by default, and at equal temperatures
//! every parameter is used exactly as written. The laws are ngspice's
//! (SPICE3's), with its constants.
//!
//! Netlists give temperatures in °C; [`kelvin`] converts them.

use crate::{BOLTZMANN, CHARGE, T_NOMINAL};

/// 0 °C, K.
pub const ZERO_CELSIUS: f64 = 273.15;

/// A netlist temperature `celsius` in kelvin; `None` if it isn't above
/// absolute zero.
pub fn kelvin(celsius: f64) -> Option<f64> {
    let t = celsius + ZERO_CELSIUS;
    (t > 0.0 && t.is_finite()).then_some(t)
}

/// Thermal voltage kT/q at `t` kelvin, V.
pub fn thermal_voltage_at(t: f64) -> f64 {
    BOLTZMANN * t / CHARGE
}

/// The band gap of silicon at `t` kelvin, eV.
fn band_gap(t: f64) -> f64 {
    1.16 - 7.02e-4 * t * t / (t + 1108.0)
}

/// A device's temperature and its parameters', K.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Temps {
    pub t: f64,
    pub tnom: f64,
}

impl Default for Temps {
    fn default() -> Self {
        Temps {
            t: T_NOMINAL,
            tnom: T_NOMINAL,
        }
    }
}

impl Temps {
    /// Thermal voltage at the device's temperature, V.
    pub fn vt(&self) -> f64 {
        thermal_voltage_at(self.t)
    }

    /// Whether the parameters apply as they are written.
    pub fn nominal(&self) -> bool {
        self.t == self.tnom
    }

    /// `T / TNOM`.
    pub fn ratio(&self) -> f64 {
        self.t / self.tnom
    }

    /// `T - TNOM`, K.
    pub fn rise(&self) -> f64 {
        self.t - self.tnom
    }

    /// `1 + tc1 (T - TNOM) + tc2 (T - TNOM)^2`: how a resistance with these
    /// temperature coefficients grows.
    pub fn quadratic(&self, tc1: f64, tc2: f64) -> f64 {
        1.0 + (tc1 + tc2 * self.rise()) * self.rise()
    }

    /// A resistance that is `r` at `TNOM` with these coefficients, or why it
    /// has no value: one that isn't zero must stay positive.
    pub fn resistance(&self, name: &str, r: f64, tc1: f64, tc2: f64) -> Result<f64, String> {
        let at_t = r * self.quadratic(tc1, tc2);
        if r == 0.0 || (at_t > 0.0 && at_t.is_finite()) {
            Ok(at_t)
        } else {
            Err(format!(
                "{name} is {at_t:e} ohms at {} C: its temperature coefficients don't hold there",
                self.t - ZERO_CELSIUS
            ))
        }
    }

    /// `value`, a positive parameter at the device's temperature, or an
    /// error if the temperature takes it out of range.
    pub fn positive(&self, name: &str, value: f64) -> Result<f64, String> {
        if value > 0.0 && value.is_finite() {
            Ok(value)
        } else {
            Err(format!(
                "{name} is {value:e} at {} C: the model doesn't hold there",
                self.t - ZERO_CELSIUS
            ))
        }
    }

    /// The logarithm of a saturation current's growth from `TNOM`, for an
    /// activation energy `eg` (eV) and temperature exponent `xti`, at an
    /// emission coefficient of 1: `(T / TNOM - 1) eg / vt + xti ln(T /
    /// TNOM)`. A junction with emission coefficient `n` divides it by `n`.
    pub fn ln_saturation(&self, eg: f64, xti: f64) -> f64 {
        (self.ratio() - 1.0) * eg / self.vt() + xti * self.ratio().ln()
    }

    /// The growth of a MOSFET bulk junction's saturation current, which
    /// follows silicon's own band gap: `exp(Eg(TNOM) / vt(TNOM) - Eg(T) /
    /// vt(T))`.
    pub fn band_gap_saturation(&self) -> f64 {
        (band_gap(self.tnom) / thermal_voltage_at(self.tnom) - band_gap(self.t) / self.vt()).exp()
    }

    /// How far silicon's band gap narrows from `TNOM`, V (positive when
    /// hotter).
    pub fn band_gap_narrowing(&self) -> f64 {
        band_gap(self.tnom) - band_gap(self.t)
    }

    /// A junction or surface potential that is `v` at `TNOM`, at the
    /// device's temperature, V: it falls as the intrinsic carrier density
    /// rises.
    pub fn potential(&self, v: f64) -> f64 {
        if self.nominal() {
            return v;
        }
        // The potential at t is `fact v0 + shift`, with v0 the one at 27 °C.
        let parts = |t: f64| {
            let fact = t / T_NOMINAL;
            // The gap at 27 °C as SPICE writes it, eV.
            let arg =
                1.115_087_7 / (2.0 * BOLTZMANN * T_NOMINAL) - band_gap(t) / (2.0 * BOLTZMANN * t);
            let shift = -2.0 * thermal_voltage_at(t) * (1.5 * fact.ln() + CHARGE * arg);
            (fact, shift)
        };
        let (fact1, shift1) = parts(self.tnom);
        let (fact2, shift2) = parts(self.t);
        fact2 * (v - shift1) / fact1 + shift2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temps(t: f64, tnom: f64) -> Temps {
        Temps {
            t: kelvin(t).unwrap(),
            tnom: kelvin(tnom).unwrap(),
        }
    }

    #[test]
    fn nothing_changes_at_tnom() {
        for c in [-40.0, 27.0, 125.0] {
            let t = temps(c, c);
            assert_eq!(t.potential(0.7), 0.7);
            assert_eq!(t.quadratic(1e-3, 1e-5), 1.0);
            assert_eq!(t.ln_saturation(1.11, 3.0), 0.0);
            assert_eq!(t.band_gap_saturation(), 1.0);
        }
        assert_eq!(Temps::default().vt(), crate::thermal_voltage());
        assert_eq!(kelvin(-273.15), None);
        assert_eq!(kelvin(f64::NAN), None);
    }

    #[test]
    fn silicon_behaves_as_expected() {
        let hot = temps(127.0, 27.0);
        // vt = kT/q: 34.48 mV at 400.15 K.
        assert!((hot.vt() - 0.034_482).abs() < 1e-6);
        // A potential falls by about 2 mV/K, and going there and back gives
        // the same one.
        let v = hot.potential(0.7);
        assert!((0.45..0.6).contains(&v), "{v}");
        let back = temps(27.0, 127.0).potential(v);
        assert!((back - 0.7).abs() < 1e-14, "{back}");
        // IS with EG = 1.11 and XTI = 3 grows by exp(1.11 (1/vt0 - 1/vt))
        // (T/T0)^3.
        let (t0, t) = (300.15, 400.15);
        let k = BOLTZMANN / CHARGE;
        let want = 1.11 / k * (1.0 / t0 - 1.0 / t) + 3.0 * f64::ln(t / t0);
        assert!((hot.ln_saturation(1.11, 3.0) - want).abs() < 1e-12 * want);
        assert!(hot.band_gap_saturation() > 1e4);
        assert!((hot.quadratic(1e-3, 1e-5) - 1.2).abs() < 1e-14);
    }
}
