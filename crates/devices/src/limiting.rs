//! Limits on how far a voltage across a semiconductor moves in one Newton
//! iteration, as in SPICE. They change only the path to the solution: an
//! iteration that limits has not converged.

/// Junction voltage limiting (`pnjlim`), for a junction with thermal
/// voltage `vt` (times its emission coefficient) and critical voltage
/// `vcrit`. A new junction voltage `vnew` proposed by a Newton step is pulled
/// back towards the previous evaluation point `vold`:
///
/// - above `vcrit`, and more than `2 vt` from `vold`: from forward bias to
///   `vold + vt ln(1 + (vnew - vold) / vt)` (or `vcrit` if that log's
///   argument is not positive); from reverse bias to `vt ln(vnew / vt)`.
///   This is the classic SPICE3 form, which Xyce uses for every device: it
///   never moves the point backwards. ngspice-42's `DEVpnjlim` uses
///   `vold + vt (2 + ln(arg - 2))` instead, which sends a step only just
///   over `2 vt` below `vold`;
/// - below zero, to no lower than `-vold - 1` from forward bias or
///   `2 vold - 1` from reverse bias, as ngspice-42 does (SPICE3 and Xyce
///   have no such floor).
///
/// When `IS` is so large that `vcrit` is negative, a step from reverse bias
/// can end in `(vcrit, 0]`, where the log above would be of a non-positive
/// voltage (NaN in ngspice and Xyce). Such a step is treated as a reverse
/// bias step instead (the second rule).
///
/// Limiting changes only the Newton path, not the converged answer.
/// Returns the limited voltage and whether it was limited (an iteration
/// that limits has not converged).
pub fn pnjlim(vnew: f64, vold: f64, vt: f64, vcrit: f64) -> (f64, bool) {
    let big_step = vnew > vcrit && (vnew - vold).abs() > vt + vt;
    if big_step && (vold > 0.0 || vnew > 0.0) {
        let limited = if vold > 0.0 {
            let arg = 1.0 + (vnew - vold) / vt;
            if arg > 0.0 {
                vold + vt * arg.ln()
            } else {
                vcrit
            }
        } else {
            vt * (vnew / vt).ln()
        };
        (limited, true)
    } else if vnew < 0.0 {
        let floor = if vold > 0.0 {
            -vold - 1.0
        } else {
            2.0 * vold - 1.0
        };
        if vnew < floor {
            (floor, true)
        } else {
            (vnew, false)
        }
    } else {
        (vnew, false)
    }
}

/// ngspice's `DEVfetlim`: limit a gate voltage's step from `vold` to `vnew`
/// around the threshold `vto`. Returns the limited voltage and whether it
/// was changed.
pub fn fetlim(vnew: f64, vold: f64, vto: f64) -> (f64, bool) {
    let vtsthi = (2.0 * (vold - vto)).abs() + 2.0;
    let vtstlo = (vold - vto).abs() + 1.0;
    let vtox = vto + 3.5;
    let delv = vnew - vold;
    let limited = if vold >= vto {
        if vold >= vtox {
            if delv <= 0.0 {
                // Going off.
                if vnew >= vtox {
                    (-delv > vtstlo).then_some(vold - vtstlo)
                } else {
                    (vnew < vto + 2.0).then_some(vto + 2.0)
                }
            } else {
                // Staying on.
                (delv >= vtsthi).then_some(vold + vtsthi)
            }
        } else if delv <= 0.0 {
            // Middle region, decreasing.
            (vnew < vto - 0.5).then_some(vto - 0.5)
        } else {
            // Middle region, increasing.
            (vnew > vto + 4.0).then_some(vto + 4.0)
        }
    } else if delv <= 0.0 {
        // Off, going further off.
        (-delv > vtsthi).then_some(vold - vtsthi)
    } else {
        // Off, turning on.
        let vtemp = vto + 0.5;
        if vnew <= vtemp {
            (delv > vtstlo).then_some(vold + vtstlo)
        } else {
            Some(vtemp)
        }
    };
    match limited {
        Some(v) => (v, true),
        None => (vnew, false),
    }
}

/// ngspice's `DEVlimvds`: limit a drain-source voltage's step from `vold`
/// to `vnew`. Returns the limited voltage and whether it was changed.
pub fn limvds(vnew: f64, vold: f64) -> (f64, bool) {
    let limited = if vold >= 3.5 {
        if vnew > vold {
            (vnew > 3.0 * vold + 2.0).then_some(3.0 * vold + 2.0)
        } else {
            (vnew < 2.0).then_some(2.0)
        }
    } else if vnew > vold {
        (vnew > 4.0).then_some(4.0)
    } else {
        (vnew < -0.5).then_some(-0.5)
    };
    match limited {
        Some(v) => (v, true),
        None => (vnew, false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thermal_voltage;

    #[test]
    fn fetlim_cases() {
        let vto = 1.0;
        // Off, small step up stays; large step up stops at vto + 0.5.
        assert_eq!(fetlim(0.8, 0.5, vto), (0.8, false));
        assert_eq!(fetlim(5.0, 0.5, vto), (1.5, true));
        // Off, rising but staying below vto + 0.5: unchanged (vold + vtstlo
        // is vto + 1, above it).
        assert_eq!(fetlim(1.4, -3.0, vto), (1.4, false));
        // Off, going down by more than vtsthi = |2 (vold - vto)| + 2.
        assert_eq!(fetlim(-10.0, 0.0, vto), (-4.0, true));
        // Middle region: up to vto + 4, down to vto - 0.5.
        assert_eq!(fetlim(10.0, 2.0, vto), (5.0, true));
        assert_eq!(fetlim(-3.0, 2.0, vto), (0.5, true));
        assert_eq!(fetlim(1.8, 2.0, vto), (1.8, false));
        // Strongly on (above vto + 3.5): up by at most vtsthi; going off,
        // not below vto + 2.
        assert_eq!(fetlim(20.0, 5.0, vto), (15.0, true));
        assert_eq!(fetlim(5.0, 10.0, vto), (5.0, false));
        assert_eq!(fetlim(0.0, 10.0, vto), (3.0, true));
        assert_eq!(fetlim(4.0, 10.0, vto), (4.0, false));
    }

    #[test]
    fn fetlim_around_a_negative_threshold() {
        let vto = -2.0;
        // Off and turning on past vto + 0.5: stops there.
        assert_eq!(fetlim(3.0, -4.0, vto).0, -1.5);
        // Off, a rise that stays below vto + 0.5: unchanged (it can't be
        // more than |vold - vto| + 1).
        assert_eq!(fetlim(-3.0, -4.0, vto).0, -3.0);
        assert_eq!(fetlim(-1.6, -6.0, vto).0, -1.6);
        // Off, falling by more than 2 |vold - vto| + 2.
        assert_eq!(fetlim(-20.0, -3.0, vto).0, -3.0 - 4.0);
        // Middle region: no lower than vto - 0.5, no higher than vto + 4.
        assert_eq!(fetlim(-10.0, -1.0, vto).0, -2.5);
        assert_eq!(fetlim(10.0, -1.0, vto).0, 2.0);
        // Fully on: falling below vto + 3.5 stops at vto + 2; a big rise is
        // cut to 2 |vold - vto| + 2.
        assert_eq!(fetlim(-5.0, 2.0, vto).0, 0.0);
        assert_eq!(fetlim(30.0, 2.0, vto).0, 2.0 + 10.0);
        assert_eq!(fetlim(2.5, 2.0, vto).0, 2.5);
    }

    #[test]
    fn limvds_cases() {
        // Below 3.5 V: up to 4 V, down to -0.5 V.
        assert_eq!(limvds(10.0, 1.0), (4.0, true));
        assert_eq!(limvds(-3.0, 1.0), (-0.5, true));
        assert_eq!(limvds(3.0, 1.0), (3.0, false));
        // From 3.5 V up: up to 3 vold + 2, and a fall below 3.5 V stops at 2.
        assert_eq!(limvds(100.0, 5.0), (17.0, true));
        assert_eq!(limvds(0.0, 5.0), (2.0, true));
        assert_eq!(limvds(4.0, 5.0), (4.0, false));
    }

    #[test]
    fn pnjlim_cases() {
        let vt = thermal_voltage();
        let vcrit = 0.6;
        // Small steps, and steps that stay below vcrit and above the floor.
        assert_eq!(pnjlim(0.5, 0.0, vt, vcrit), (0.5, false));
        assert_eq!(pnjlim(-0.5, -1.0, vt, vcrit), (-0.5, false));
        // A big forward step from forward bias: vold + vt ln(1 + dv / vt).
        let (v, l) = pnjlim(5.0, 0.7, vt, vcrit);
        assert!(l && (v - (0.7 + vt * (1.0 + 4.3 / vt).ln())).abs() < 1e-15);
        // A big forward step from reverse bias: vt ln(vnew / vt).
        let (v, l) = pnjlim(5.0, -1.0, vt, vcrit);
        assert!(l && (v - vt * (5.0 / vt).ln()).abs() < 1e-15);
        // Downward above vcrit by more than vt: to vcrit.
        assert_eq!(pnjlim(0.65, 2.0, vt, vcrit), (vcrit, true));
        // Reverse floors (ngspice-42's): -vold - 1 from forward bias,
        // 2 vold - 1 from reverse bias.
        assert_eq!(pnjlim(-10.0, 0.5, vt, vcrit), (-1.5, true));
        assert_eq!(pnjlim(-10.0, -1.0, vt, vcrit), (-3.0, true));
        // Monotonic: a step just over 2 vt from forward bias moves forward
        // (ngspice-42's form would send 0.70 + 2.01 vt to about 0.633).
        let (v, l) = pnjlim(0.70 + 2.01 * vt, 0.70, vt, 0.67);
        assert!(l && (v - (0.70 + vt * 3.01f64.ln())).abs() < 1e-12);
        assert!(v > 0.70 && v < 0.70 + 2.01 * vt, "{v}");
        for dv in [2.001, 2.5, 5.0, 50.0, 500.0] {
            let (v, _) = pnjlim(0.7 + dv * vt, 0.7, vt, 0.67);
            assert!(v > 0.7, "{dv}: {v}");
        }
        // vcrit below zero (IS = 0.1 gives about -0.044): a step from reverse
        // bias that ends in (vcrit, 0] is a reverse-bias step, not the log of
        // a non-positive voltage (NaN in ngspice and Xyce).
        for (vnew, vold) in [(-0.01, -1.0), (0.0, -1.0), (-0.01, -0.001), (-0.022, -10.0)] {
            assert_eq!(pnjlim(vnew, vold, vt, -0.044), (vnew, false));
        }
        // From forward bias it is still a downward step above vcrit, and
        // below vcrit the floor still applies.
        assert_eq!(pnjlim(-0.01, 0.5, vt, -0.044), (-0.044, true));
        assert_eq!(pnjlim(-5.0, -1.0, vt, -0.044), (-3.0, true));
    }
}
