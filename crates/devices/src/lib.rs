//! Device models: R, C, L, independent V/I sources, diode.
//!
//! Each function stamps one device into an MNA [`System`]. Node arguments
//! are unknown indices, with `None` for ground; branch arguments are the
//! index of the device's branch-current unknown.
//!
//! Branch currents follow the ngspice convention: positive current flows
//! into the element's first (+) node, through the element, and out of its
//! second node.
//!
//! The [`ac`] module stamps small-signal (complex) models into a real system
//! of twice the size; see there.

use spice_mna::System;

/// A resistor of `ohms` (non-zero) between `a` and `b`.
pub fn resistor(sys: &mut System, a: Option<usize>, b: Option<usize>, ohms: f64) {
    sys.conductance(a, b, 1.0 / ohms);
}

/// An independent current source driving `amps` from `pos`, through the
/// source, to `neg`.
pub fn current_source(sys: &mut System, pos: Option<usize>, neg: Option<usize>, amps: f64) {
    sys.current(pos, neg, amps);
}

/// An independent voltage source holding `v(pos) - v(neg) = volts`, with
/// branch current unknown `branch`.
pub fn voltage_source(
    sys: &mut System,
    pos: Option<usize>,
    neg: Option<usize>,
    branch: usize,
    volts: f64,
) {
    sys.branch(pos, neg, branch);
    sys.add_rhs(Some(branch), volts);
}

/// An inductor at DC: a short circuit (a 0 V source), so its current is
/// solved for as branch unknown `branch`.
pub fn inductor_dc(sys: &mut System, a: Option<usize>, b: Option<usize>, branch: usize) {
    voltage_source(sys, a, b, branch, 0.0);
}

/// A capacitor at DC: an open circuit, so it stamps nothing. It exists so
/// the DC treatment of every element is stated in one place.
pub fn capacitor_dc(_sys: &mut System, _a: Option<usize>, _b: Option<usize>) {}

/// A conductance of `siemens` between `a` and `b`.
pub fn conductance(sys: &mut System, a: Option<usize>, b: Option<usize>, siemens: f64) {
    sys.conductance(a, b, siemens);
}

/// A branch from `pos` to `neg` with current unknown `branch`, obeying
/// `v(pos) - v(neg) - ohms * i = volts`: a voltage source in series with a
/// resistance (a Thevenin source). With `ohms == 0` it is exactly
/// [`voltage_source`].
pub fn thevenin_branch(
    sys: &mut System,
    pos: Option<usize>,
    neg: Option<usize>,
    branch: usize,
    ohms: f64,
    volts: f64,
) {
    voltage_source(sys, pos, neg, branch, volts);
    if ohms != 0.0 {
        sys.add(Some(branch), Some(branch), -ohms);
    }
}

// ------------------------------------------------------------------ diode

/// Boltzmann constant, J/K (CODATA 2018, exact).
pub const BOLTZMANN: f64 = 1.380_649e-23;
/// Elementary charge, C (CODATA 2018, exact).
pub const CHARGE: f64 = 1.602_176_634e-19;
/// The simulation temperature, 27 °C, as ngspice uses by default.
pub const T_NOMINAL: f64 = 300.15;
/// The conductance ngspice puts across every junction by default, S. It is
/// part of the diode model: it is in the reported currents.
pub const GMIN: f64 = 1e-12;

/// Thermal voltage kT/q at [`T_NOMINAL`], V.
pub fn thermal_voltage() -> f64 {
    BOLTZMANN * T_NOMINAL / CHARGE
}

/// The junction of a diode: `i = IS (exp(v / (N vt)) - 1) + GMIN v`, with
/// `v` the voltage from anode to cathode across the junction. A series
/// resistance `RS` is a separate resistor, stamped by the caller.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Diode {
    /// Saturation current, A (positive).
    pub is: f64,
    /// Emission coefficient (positive).
    pub n: f64,
}

impl Diode {
    /// `N vt`, V.
    pub fn vte(&self) -> f64 {
        self.n * thermal_voltage()
    }

    /// The voltage above which the junction current's curvature makes an
    /// undamped Newton step overshoot (SPICE's `vcrit`): `vte ln(vte / (sqrt
    /// 2 IS))`. Also the starting junction voltage for a DC operating point,
    /// as in SPICE.
    pub fn vcrit(&self) -> f64 {
        let vte = self.vte();
        vte * (vte / (std::f64::consts::SQRT_2 * self.is)).ln()
    }

    /// Junction current and its derivative (the small-signal conductance),
    /// both including [`GMIN`], at junction voltage `v`. Either is infinite
    /// if `exp` overflows; callers keep `v` bounded with [`Diode::limit`].
    pub fn eval(&self, v: f64) -> (f64, f64) {
        let vte = self.vte();
        let arg = v / vte;
        let i = self.is * arg.exp_m1() + GMIN * v;
        let g = self.is * arg.exp() / vte + GMIN;
        (i, g)
    }

    /// SPICE's junction voltage limiting (`pnjlim`): a new junction voltage
    /// `vnew` proposed by a Newton step is pulled back towards the previous
    /// evaluation point `vold` when it is above `vcrit` and more than `2 N vt`
    /// away, so the exponential is followed logarithmically instead of
    /// overshooting. Returns the voltage to evaluate the junction at, and
    /// whether it was limited (an iteration that limits has not converged).
    pub fn limit(&self, vnew: f64, vold: f64) -> (f64, bool) {
        let vte = self.vte();
        let vcrit = self.vcrit();
        if vnew > vcrit && (vnew - vold).abs() > 2.0 * vte {
            let limited = if vold > 0.0 {
                let arg = 1.0 + (vnew - vold) / vte;
                if arg > 0.0 {
                    vold + vte * arg.ln()
                } else {
                    vcrit
                }
            } else if vnew > 0.0 {
                vte * (vnew / vte).ln()
            } else {
                // Only reachable when IS is so large that vcrit is negative:
                // the log needs a positive voltage, and a step that ends
                // reverse biased needs no limiting.
                return (vnew, false);
            };
            (limited, true)
        } else {
            (vnew, false)
        }
    }

    /// Stamp the junction from `anode` to `cathode`, linearized at junction
    /// voltage `v`: a conductance `g` in parallel with a current source of
    /// `i - g v`, so the stamped current is exact at `v` and tangent there.
    pub fn stamp(&self, sys: &mut System, anode: Option<usize>, cathode: Option<usize>, v: f64) {
        let (i, g) = self.eval(v);
        sys.conductance(anode, cathode, g);
        sys.current(anode, cathode, i - g * v);
    }
}

// ----------------------------------------------------------------------- AC

/// Small-signal (AC) stamps.
///
/// The complex system `(G + jB)(xr + j xi) = br + j bi` of `n` unknowns is
/// stamped as the real system `[[G, -B], [B, G]] [xr; xi] = [br; bi]` of
/// `2 n` unknowns: unknown `k` is the real part of complex unknown `k`, and
/// unknown `k + n` its imaginary part. Each function takes that `n`.
pub mod ac {
    use spice_mna::System;

    fn im(n: usize, x: Option<usize>) -> Option<usize> {
        x.map(|i| i + n)
    }

    /// A real conductance `g` between `a` and `b`.
    pub fn conductance(sys: &mut System, n: usize, a: Option<usize>, b: Option<usize>, g: f64) {
        sys.conductance(a, b, g);
        sys.conductance(im(n, a), im(n, b), g);
    }

    /// A susceptance `jB` between `a` and `b`: the current from `a` to `b` is
    /// `jB (v(a) - v(b))`.
    pub fn susceptance(sys: &mut System, n: usize, a: Option<usize>, b: Option<usize>, b_: f64) {
        let (ai, bi) = (im(n, a), im(n, b));
        // Real KCL rows: Re(jB v) = -B Im(v).
        sys.add_group(a, &[(ai, -b_), (bi, b_)]);
        sys.add_group(b, &[(bi, -b_), (ai, b_)]);
        // Imaginary KCL rows: Im(jB v) = B Re(v).
        sys.add_group(ai, &[(a, b_), (b, -b_)]);
        sys.add_group(bi, &[(b, b_), (a, -b_)]);
    }

    /// A capacitor of `farads` at angular frequency `omega`: `jωC`.
    pub fn capacitor(
        sys: &mut System,
        n: usize,
        a: Option<usize>,
        b: Option<usize>,
        omega: f64,
        farads: f64,
    ) {
        susceptance(sys, n, a, b, omega * farads);
    }

    /// An inductor of `henries` at angular frequency `omega`, with branch
    /// current unknown `branch`: `v(a) - v(b) - jωL i = 0`.
    pub fn inductor(
        sys: &mut System,
        n: usize,
        a: Option<usize>,
        b: Option<usize>,
        branch: usize,
        omega: f64,
        henries: f64,
    ) {
        let wl = omega * henries;
        sys.branch(a, b, branch);
        sys.branch(im(n, a), im(n, b), branch + n);
        // Re: vr(a) - vr(b) + ωL ii = 0;  Im: vi(a) - vi(b) - ωL ir = 0.
        sys.add(Some(branch), Some(branch + n), wl);
        sys.add(Some(branch + n), Some(branch), -wl);
    }

    /// An independent voltage source with phasor `re + j im`, branch current
    /// unknown `branch`.
    pub fn voltage_source(
        sys: &mut System,
        n: usize,
        pos: Option<usize>,
        neg: Option<usize>,
        branch: usize,
        (re, im_): (f64, f64),
    ) {
        sys.branch(pos, neg, branch);
        sys.branch(im(n, pos), im(n, neg), branch + n);
        if re != 0.0 {
            sys.add_rhs(Some(branch), re);
        }
        if im_ != 0.0 {
            sys.add_rhs(Some(branch + n), im_);
        }
    }

    /// An independent current source with phasor `re + j im`, driving it
    /// from `pos`, through the source, to `neg`.
    pub fn current_source(
        sys: &mut System,
        n: usize,
        pos: Option<usize>,
        neg: Option<usize>,
        (re, im_): (f64, f64),
    ) {
        if re != 0.0 {
            sys.current(pos, neg, re);
        }
        if im_ != 0.0 {
            sys.current(im(n, pos), im(n, neg), im_);
        }
    }
}

// ---------------------------------------------------------------- transient

/// Companion models for one transient time step: each reactive element
/// becomes a resistive one whose stamp depends on the step `h` and the
/// element's state at the previous time point.
pub mod tran {
    /// The integration formula for a step.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Method {
        /// Backward Euler: first order, L-stable. Used for the first step
        /// and after every breakpoint, where trapezoidal would ring.
        BackwardEuler,
        /// Trapezoidal: second order, A-stable.
        Trapezoidal,
    }

    /// A capacitor of `farads` over a step of `h`, from voltage `v_prev` and
    /// current `i_prev` (from its first node to its second) at the previous
    /// time point. Returns `(g, i0)`: the current at the new time point is
    /// `g v + i0`, a conductance in parallel with a current source.
    ///
    /// Backward Euler: `i = C (v - v_prev) / h`.
    /// Trapezoidal: `(i + i_prev) / 2 = C (v - v_prev) / h`.
    pub fn capacitor(farads: f64, h: f64, method: Method, v_prev: f64, i_prev: f64) -> (f64, f64) {
        match method {
            Method::BackwardEuler => {
                let g = farads / h;
                (g, -g * v_prev)
            }
            Method::Trapezoidal => {
                let g = 2.0 * farads / h;
                (g, -g * v_prev - i_prev)
            }
        }
    }

    /// An inductor of `henries` over a step of `h`, from current `i_prev`
    /// and voltage `v_prev` at the previous time point. Returns
    /// `(ohms, volts)` with `v - ohms * i = volts` at the new time point, for
    /// [`crate::thevenin_branch`].
    ///
    /// Backward Euler: `v = L (i - i_prev) / h`.
    /// Trapezoidal: `(v + v_prev) / 2 = L (i - i_prev) / h`.
    pub fn inductor(henries: f64, h: f64, method: Method, i_prev: f64, v_prev: f64) -> (f64, f64) {
        match method {
            Method::BackwardEuler => {
                let r = henries / h;
                (r, -r * i_prev)
            }
            Method::Trapezoidal => {
                let r = 2.0 * henries / h;
                (r, -r * i_prev - v_prev)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spice_mna::solve;

    #[test]
    fn divider_through_an_inductor() {
        // V1 in 0 10; L1 in a; R1 a mid 1k; R2 mid 0 3k; C1 mid 0.
        // Unknowns: in, a, mid, i(v1), i(l1).
        let (vin, va, vmid, iv, il) = (0, 1, 2, 3, 4);
        let mut s = System::new(5);
        voltage_source(&mut s, Some(vin), None, iv, 10.0);
        inductor_dc(&mut s, Some(vin), Some(va), il);
        resistor(&mut s, Some(va), Some(vmid), 1e3);
        resistor(&mut s, Some(vmid), None, 3e3);
        capacitor_dc(&mut s, Some(vmid), None);
        let x = solve(&s).unwrap().x;
        let want = [10.0, 10.0, 7.5, -2.5e-3, 2.5e-3];
        for (got, want) in x.iter().zip(want) {
            assert!((got - want).abs() <= 1e-15 * want.abs().max(1.0), "{x:?}");
        }
    }

    #[test]
    fn current_source_direction() {
        // I1 a 0 1m pulls 1 mA out of a, through 1k: v(a) = -1 V.
        let mut s = System::new(1);
        current_source(&mut s, Some(0), None, 1e-3);
        resistor(&mut s, Some(0), None, 1e3);
        let x = solve(&s).unwrap().x;
        assert!((x[0] + 1.0).abs() < 1e-15);
    }

    #[test]
    fn diode_conductance_is_the_derivative() {
        let d = Diode { is: 1e-14, n: 1.5 };
        for v in [-5.0, -0.1, 0.0, 0.3, 0.6, 0.9] {
            let (_, g) = d.eval(v);
            let dv = 1e-6;
            let fd = (d.eval(v + dv).0 - d.eval(v - dv).0) / (2.0 * dv);
            assert!((g - fd).abs() <= 1e-6 * g, "v={v}: {g} vs {fd}");
        }
        // gmin is part of the model: the reverse current is -IS + GMIN v.
        let (i, g) = d.eval(-5.0);
        assert!((i - (-1e-14 - 5.0 * GMIN)).abs() < 1e-27);
        assert!((g - GMIN).abs() < 1e-24);
    }

    #[test]
    fn junction_limiting() {
        let d = Diode { is: 1e-14, n: 1.0 };
        let (vte, vcrit) = (d.vte(), d.vcrit());
        assert!((0.7..0.8).contains(&vcrit), "{vcrit}");
        // Below vcrit, or a small step: unchanged.
        assert_eq!(d.limit(0.5, 0.0), (0.5, false));
        assert_eq!(d.limit(-50.0, 0.7), (-50.0, false));
        assert_eq!(d.limit(vcrit + vte, vcrit), (vcrit + vte, false));
        // A big forward step from a forward-biased junction: logarithmic.
        let (v, limited) = d.limit(100.0, 0.8);
        assert!(limited);
        assert!((v - (0.8 + vte * (1.0 + 99.2 / vte).ln())).abs() < 1e-15);
        assert!(v < 1.1);
        // From reverse bias: vte ln(vnew / vte).
        let (v, limited) = d.limit(100.0, -1.0);
        assert!(limited && (v - vte * (100.0 / vte).ln()).abs() < 1e-15);
        // An IS so large that vcrit is negative: no log of a non-positive
        // voltage, at 0 or below.
        let big = Diode { is: 0.1, n: 1.0 };
        assert!(big.vcrit() < 0.0);
        for vnew in [-0.01, 0.0] {
            let (v, limited) = big.limit(vnew, -0.1);
            assert!(v.is_finite() && v == vnew && !limited, "{vnew}: {v}");
        }
    }

    #[test]
    fn companions_are_exact_for_their_order() {
        use tran::{capacitor, inductor, Method};
        // Backward Euler and trapezoidal are exact for a linear ramp:
        // v = 2 t on C = 3 gives i = 6.
        let (c, h) = (3.0, 0.5);
        for m in [Method::BackwardEuler, Method::Trapezoidal] {
            let (g, i0) = capacitor(c, h, m, 2.0 * 1.0, 6.0);
            assert!((g * (2.0 * 1.5) + i0 - 6.0).abs() < 1e-14, "{m:?}");
            // i = 2 t through L = 3 gives v = 6: v - ohms i = volts.
            let (r, vv) = inductor(c, h, m, 2.0 * 1.0, 6.0);
            assert!((6.0 - r * (2.0 * 1.5) - vv).abs() < 1e-14, "{m:?}");
        }
        // Trapezoidal is exact for a parabola, backward Euler isn't:
        // v = t^2 on C = 1 gives i = 2 t; step from t = 1 to 1.5.
        let (g, i0) = capacitor(1.0, h, Method::Trapezoidal, 1.0, 2.0);
        assert!((g * 2.25 + i0 - 3.0).abs() < 1e-14);
        let (g, i0) = capacitor(1.0, h, Method::BackwardEuler, 1.0, 2.0);
        assert!((g * 2.25 + i0 - 3.0).abs() > 0.1);
    }

    #[test]
    fn ac_rc_divider() {
        // V1 = 1 at node 0 (branch 2), R = 1k from 0 to 1, C = 1u from 1 to 0.
        let n = 3;
        let w = 1e3;
        let mut s = System::new(2 * n);
        ac::voltage_source(&mut s, n, Some(0), None, 2, (1.0, 0.0));
        ac::conductance(&mut s, n, Some(0), Some(1), 1e-3);
        ac::capacitor(&mut s, n, Some(1), None, w, 1e-6);
        let x = solve(&s).unwrap().x;
        // 1 / (1 + jwRC) = 1 / (1 + j).
        assert!(
            (x[1] - 0.5).abs() < 1e-15 && (x[1 + n] + 0.5).abs() < 1e-15,
            "{x:?}"
        );
    }
}
