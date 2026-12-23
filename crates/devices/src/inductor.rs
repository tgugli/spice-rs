//! `Lxxx n1 n2 value [ic=amps] [m=..]`: a linear inductor.
//!
//! Supported input: two nodes, an inductance, an initial current (of all the
//! copies together), and `m=`, the number of copies in parallel (1 by
//! default), which divides the inductance. No model, other parameters or
//! flags. As in SPICE, `ic=` is used only by a transient run with `uic`;
//! without it the run starts from the operating point. Its current is a
//! branch unknown, reported as `i(lxxx)`.
//!
//! - DC: a short circuit (a 0 V source).
//! - AC: `v(a) - v(b) - jωL i = 0` in its branch.
//! - Transient: its current is a state variable; each step is the
//!   companion model of [`companion`], a Thevenin branch.

use crate::device::{voltage, Extras};
use crate::{
    ac, Ac, Bind, Build, Dc, Device, DeviceError, History, Lin, Method, Node, Nonlinear, Quantity,
    Reactive, Step, Tran, Unknowns,
};
use spice_mna::System;
use spice_netlist::Element;

pub struct Inductor {
    name: String,
    a: Node,
    b: Node,
    /// The branch current unknown, set in `bind`.
    k: usize,
    henries: f64,
    /// `ic=`, A.
    ic: Option<f64>,
}

/// Element `e`'s inductance, H: the value over the number of copies in
/// parallel. The mutual inductances of [`crate::mutual`] are relative to
/// this one.
pub(crate) fn inductance(e: &Element) -> Result<f64, DeviceError> {
    let mut x = Extras::new(e, 1);
    let m = x.multiplier()?;
    x.finish()?;
    Ok(e.card.values[0] / m)
}

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    Ok(Box::new(Inductor {
        name: e.name.clone(),
        a: b.node(&e.card.nodes[0]),
        b: b.node(&e.card.nodes[1]),
        k: usize::MAX,
        henries: inductance(e)?,
        ic: e.card.ic.first().copied(),
    }))
}

/// An inductor of `henries` over a step of `h`, from current `i_prev`
/// and voltage `v_prev` at the previous time point. Returns
/// `(ohms, volts)` with `v - ohms * i = volts` at the new time point, for
/// [`crate::thevenin_branch`].
///
/// Backward Euler: `v = L (i - i_prev) / h`.
/// Trapezoidal: `(v + v_prev) / 2 = L (i - i_prev) / h`.
pub fn companion(henries: f64, h: f64, method: Method, i_prev: f64, v_prev: f64) -> (f64, f64) {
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

impl Device for Inductor {
    fn unknowns(&self) -> Unknowns {
        Unknowns {
            branches: vec![self.name.clone()],
            ..Unknowns::default()
        }
    }

    fn bind(&mut self, b: &Bind) -> Result<(), DeviceError> {
        self.k = b.branches[0];
        Ok(())
    }

    fn dc_linear(&self, _dc: &Dc, out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        out.push(Lin::Branch {
            pos: self.a,
            neg: self.b,
            k: self.k,
            ohms: 0.0,
            volts: 0.0,
        });
        Ok(())
    }

    fn nonlinear(&self) -> Option<&dyn Nonlinear> {
        None
    }

    fn load_ac(&self, sys: &mut System, ac: &Ac) {
        let (n, k) = (ac.n, self.k);
        let wl = ac.omega * self.henries;
        ac::branch(sys, n, self.a, self.b, k);
        // Re: vr(a) - vr(b) + ωL ii = 0;  Im: vi(a) - vi(b) - ωL ir = 0.
        sys.add(Some(k), Some(k + n), wl);
        sys.add(Some(k + n), Some(k), -wl);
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
        let (ohms, volts) = companion(self.henries, step.h, step.method, hist[0].y, hist[0].dy);
        out.push(Lin::Branch {
            pos: self.a,
            neg: self.b,
            k: self.k,
            ohms,
            volts,
        });
        Ok(())
    }

    fn reactive(&self) -> Option<&dyn Reactive> {
        Some(self)
    }

    fn uic_unknowns(&self, x: &mut [f64]) {
        // A coupling (K) reads its inductors' currents from here too.
        x[self.k] = self.ic.unwrap_or(0.0);
    }
}

impl Reactive for Inductor {
    fn states(&self) -> &'static [Quantity] {
        &[Quantity::Current]
    }

    fn state(&self, _j: usize, x: &[f64]) -> f64 {
        x[self.k]
    }

    fn tran_accept(&self, x: &[f64], _step: &Step, hist: &mut [History]) {
        hist[0] = History {
            y: self.state(0, x),
            dy: voltage(x, self.a, self.b),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::bench;
    use crate::DcMode;
    use spice_mna::solve;

    #[test]
    fn companion_is_exact_for_a_ramp() {
        // i = 2 t through L = 3 gives v = 6: v - ohms i = volts.
        for m in [Method::BackwardEuler, Method::Trapezoidal] {
            let (r, vv) = companion(3.0, 0.5, m, 2.0 * 1.0, 6.0);
            assert!((6.0 - r * (2.0 * 1.5) - vv).abs() < 1e-14, "{m:?}");
        }
    }

    #[test]
    fn divider_through_an_inductor() {
        // Unknowns: in, a, mid, i(v1), i(l1).
        let b = bench("V1 in 0 10\nL1 in a 1m\nR1 a mid 1k\nR2 mid 0 3k\nC1 mid 0 1u");
        assert_eq!(b.n, 5);
        let mut lin = Vec::new();
        for d in &b.devices {
            d.dc_linear(&Dc { mode: DcMode::Op }, &mut lin).unwrap();
        }
        let mut s = System::new(b.n);
        for l in &lin {
            l.stamp(&mut s);
        }
        let x = solve(&s).unwrap().x;
        let want = [10.0, 10.0, 7.5, -2.5e-3, 2.5e-3];
        for (got, want) in x.iter().zip(want) {
            assert!((got - want).abs() <= 1e-15 * want.abs().max(1.0), "{x:?}");
        }
    }
}
