//! Closed-form answers for the hand-computable circuits.

use spice_analysis::Complex64;

/// Boltzmann constant, J/K (CODATA 2014, as ngspice-42 uses, not the exact
/// 2019 SI value).
pub const BOLTZMANN: f64 = 1.380_648_52e-23;
/// Elementary charge, C (CODATA 2014, as ngspice-42 uses, not the exact 2019
/// SI value).
pub const CHARGE: f64 = 1.602_176_620_8e-19;
/// The default simulation temperature, 27 °C, as ngspice uses.
pub const T_NOMINAL: f64 = 300.15;
/// Junction conductance ngspice adds across every diode by default, S.
pub const GMIN: f64 = 1e-12;

/// Thermal voltage kT/q at `T_NOMINAL`.
pub fn thermal_voltage() -> f64 {
    BOLTZMANN * T_NOMINAL / CHARGE
}

/// Unit step response of an RC low-pass: 1 - exp(-t/tau).
pub fn rc_step(t: f64, tau: f64) -> f64 {
    1.0 - (-t / tau).exp()
}

/// Capacitor voltage of a series RLC driven by a unit step, starting at rest.
/// Handles the under- and overdamped cases.
pub fn rlc_series_step_vc(t: f64, r: f64, l: f64, c: f64) -> f64 {
    let alpha = r / (2.0 * l);
    let w0_sq = 1.0 / (l * c);
    let disc = alpha * alpha - w0_sq;
    if disc < 0.0 {
        let wd = (-disc).sqrt();
        1.0 - (-alpha * t).exp() * ((wd * t).cos() + alpha / wd * (wd * t).sin())
    } else {
        assert!(disc > 0.0, "critically damped case not needed");
        let s1 = -alpha + disc.sqrt();
        let s2 = -alpha - disc.sqrt();
        1.0 + (s2 * (s1 * t).exp() - s1 * (s2 * t).exp()) / (s1 - s2)
    }
}

/// Voltage across R in a series L-C-R loop driven by 1 V AC:
/// R / (R + jwL + 1/(jwC)).
pub fn rlc_series_ac_vr(f: f64, r: f64, l: f64, c: f64) -> Complex64 {
    let w = 2.0 * std::f64::consts::PI * f;
    let z = Complex64::new(r, w * l - 1.0 / (w * c));
    Complex64::new(r, 0.0) / z
}

/// Diode voltage for a source `vs` driving a diode through `r`, from the
/// Shockley equation plus a `gmin` conductance across the junction:
/// (vs - v)/r = is * (exp(v / (n vt)) - 1) + gmin * v. Solved by bisection,
/// which can't converge to the wrong root because the residual is monotonic.
pub fn diode_series_voltage(vs: f64, r: f64, is: f64, n: f64, gmin: f64) -> f64 {
    let vt = thermal_voltage();
    let residual = |v: f64| (vs - v) / r - is * ((v / (n * vt)).exp() - 1.0) - gmin * v;
    let (mut lo, mut hi) = (-vs.abs() - 1.0, vs.abs() + 1.0);
    assert!(residual(lo) > 0.0 && residual(hi) < 0.0);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if residual(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thermal_voltage_at_27c() {
        assert!((thermal_voltage() - 0.025_865).abs() < 1e-6);
    }

    #[test]
    fn rc_reaches_63_percent_at_tau() {
        assert!((rc_step(1e-3, 1e-3) - 0.632_120_558_8).abs() < 1e-9);
    }

    #[test]
    fn rlc_step_starts_at_rest_and_settles() {
        for r in [10.0, 200.0] {
            assert!(rlc_series_step_vc(0.0, r, 1e-3, 1e-6).abs() < 1e-12);
            assert!((rlc_series_step_vc(0.5, r, 1e-3, 1e-6) - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn rlc_ac_peaks_at_resonance() {
        let f0 = 1.0 / (2.0 * std::f64::consts::PI * (1e-3_f64 * 1e-6).sqrt());
        assert!((rlc_series_ac_vr(f0, 10.0, 1e-3, 1e-6) - 1.0).norm() < 1e-9);
        assert!(rlc_series_ac_vr(f0 * 1.1, 10.0, 1e-3, 1e-6).norm() < 0.9);
    }

    #[test]
    fn diode_solution_satisfies_kcl() {
        let v = diode_series_voltage(5.0, 1e3, 1e-14, 1.0, GMIN);
        let i_r = (5.0 - v) / 1e3;
        let i_d = 1e-14 * ((v / thermal_voltage()).exp() - 1.0) + GMIN * v;
        assert!((i_r - i_d).abs() < 1e-12);
        assert!((0.6..0.75).contains(&v));
    }
}
