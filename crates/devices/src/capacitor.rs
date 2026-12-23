//! `Cxxx n1 n2 value [ic=volts] [m=..]`: a linear capacitor.
//!
//! Supported input: two nodes, a capacitance, an initial voltage, and `m=`,
//! the number of copies in parallel (1 by default). No model, other
//! parameters or flags. As in SPICE, `ic=` is used only by a transient run
//! with `uic`; without it the run starts from the operating point.
//!
//! - DC: an open circuit (no stamps).
//! - AC: a susceptance `jωC`.
//! - Transient: its voltage is a state variable; each step is the
//!   companion model of [`companion`], a conductance in parallel with a
//!   current source.

use crate::device::{voltage, Extras};
use crate::{
    ac, Ac, Build, Dc, Device, DeviceError, History, Lin, Method, Node, Nonlinear, Quantity,
    Reactive, Step, Tran,
};
use spice_mna::System;
use spice_netlist::Element;

pub struct Capacitor {
    a: Node,
    b: Node,
    farads: f64,
    /// `ic=`, V.
    ic: Option<f64>,
}

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    let mut x = Extras::new(e, 1);
    let m = x.multiplier()?;
    x.finish()?;
    Ok(Box::new(Capacitor {
        a: b.node(&e.card.nodes[0]),
        b: b.node(&e.card.nodes[1]),
        farads: m * e.card.values[0],
        ic: e.card.ic.first().copied(),
    }))
}

/// A capacitor of `farads` over a step of `h`, from voltage `v_prev` and
/// current `i_prev` (from its first node to its second) at the previous
/// time point. Returns `(g, i0)`: the current at the new time point is
/// `g v + i0`, a conductance in parallel with a current source.
///
/// Backward Euler: `i = C (v - v_prev) / h`.
/// Trapezoidal: `(i + i_prev) / 2 = C (v - v_prev) / h`.
pub fn companion(farads: f64, h: f64, method: Method, v_prev: f64, i_prev: f64) -> (f64, f64) {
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

impl Capacitor {
    fn companion(&self, step: &Step, h: &History) -> (f64, f64) {
        companion(self.farads, step.h, step.method, h.y, h.dy)
    }
}

impl Device for Capacitor {
    fn dc_linear(&self, _dc: &Dc, _out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        Ok(())
    }

    fn nonlinear(&self) -> Option<&dyn Nonlinear> {
        None
    }

    fn load_ac(&self, sys: &mut System, ac: &Ac) {
        ac::susceptance(sys, ac.n, self.a, self.b, ac.omega * self.farads);
    }

    fn breakpoints(&self, _tran: &Tran) -> Result<Vec<f64>, DeviceError> {
        Ok(Vec::new())
    }

    fn tran_linear(
        &self,
        step: &Step,
        hist: &[History],
        out: &mut Vec<Lin>,
    ) -> Result<(), DeviceError> {
        let (g, i0) = self.companion(step, &hist[0]);
        out.push(Lin::G {
            a: self.a,
            b: self.b,
            g,
        });
        out.push(Lin::I {
            from: self.a,
            to: self.b,
            amps: i0,
        });
        Ok(())
    }

    fn reactive(&self) -> Option<&dyn Reactive> {
        Some(self)
    }
}

impl Reactive for Capacitor {
    fn states(&self) -> &'static [Quantity] {
        &[Quantity::Voltage]
    }

    fn state(&self, _j: usize, x: &[f64]) -> f64 {
        voltage(x, self.a, self.b)
    }

    fn uic_init(&self, x: &[f64], hist: &mut [History]) {
        hist[0] = History {
            y: self.ic.unwrap_or_else(|| self.state(0, x)),
            dy: 0.0,
        };
    }

    fn tran_accept(&self, x: &[f64], step: &Step, hist: &mut [History]) {
        let (g, i0) = self.companion(step, &hist[0]);
        let y = self.state(0, x);
        // The companion's current: g v + i0.
        hist[0] = History { y, dy: g * y + i0 };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::bench;

    #[test]
    fn ac_rc_divider() {
        // V1 = 1 at node 0 (branch 2), R = 1k from 0 to 1, C = 1u from 1 to 0.
        let b = bench("V1 in 0 AC 1\nR1 in out 1k\nC1 out 0 1u");
        let n = b.n;
        assert_eq!(n, 3);
        let mut s = System::new(2 * n);
        let x_op = vec![0.0; n];
        let ac = Ac {
            n,
            omega: 1e3,
            x_op: &x_op,
            eval_op: &[],
        };
        for d in &b.devices {
            d.load_ac(&mut s, &ac);
        }
        let x = spice_mna::solve(&s).unwrap().x;
        // 1 / (1 + jwRC) = 1 / (1 + j).
        assert!(
            (x[1] - 0.5).abs() < 1e-15 && (x[1 + n] + 0.5).abs() < 1e-15,
            "{x:?}"
        );
    }

    #[test]
    fn companion_is_exact_for_its_order() {
        // Backward Euler and trapezoidal are exact for a linear ramp:
        // v = 2 t on C = 3 gives i = 6.
        let (c, h) = (3.0, 0.5);
        for m in [Method::BackwardEuler, Method::Trapezoidal] {
            let (g, i0) = companion(c, h, m, 2.0 * 1.0, 6.0);
            assert!((g * (2.0 * 1.5) + i0 - 6.0).abs() < 1e-14, "{m:?}");
        }
        // Trapezoidal is exact for a parabola, backward Euler isn't:
        // v = t^2 on C = 1 gives i = 2 t; step from t = 1 to 1.5.
        let (g, i0) = companion(1.0, h, Method::Trapezoidal, 1.0, 2.0);
        assert!((g * 2.25 + i0 - 3.0).abs() < 1e-14);
        let (g, i0) = companion(1.0, h, Method::BackwardEuler, 1.0, 2.0);
        assert!((g * 2.25 + i0 - 3.0).abs() > 0.1);
    }
}
