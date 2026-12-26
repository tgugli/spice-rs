//! Physical constants and defaults that every semiconductor device shares.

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
/// part of the junction: it is in the reported currents.
pub const GMIN: f64 = 1e-12;

/// Thermal voltage kT/q at [`T_NOMINAL`], V.
pub fn thermal_voltage() -> f64 {
    BOLTZMANN * T_NOMINAL / CHARGE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thermal_voltage_uses_ngspice_constants() {
        // ngspice-42: CONSTKoverQ * (27 + 273.15) with CODATA 2014 k and q.
        let vt = 1.380_648_52e-23 / 1.602_176_620_8e-19 * 300.15;
        assert_eq!(thermal_voltage(), BOLTZMANN * T_NOMINAL / CHARGE);
        assert!((thermal_voltage() - vt).abs() <= 1e-15 * vt);
    }
}
