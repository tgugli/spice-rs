//! `Lxxx n1 n2 value [ic=amps] [m=..]`: a linear inductor.
//!
//! Supported input: two nodes, an inductance, an initial current, and `m=`,
//! the number of copies in parallel (1 by default), which divides the
//! inductance. No model, other parameters or flags. As in SPICE, `ic=` is
//! used only by a transient run with `uic`; without it the run starts from
//! the operating point. Its current is a branch unknown, reported as
//! `i(lxxx)`: the current of all the copies together, as is `ic=`.
//!
//! - DC: a short circuit (a 0 V source).
//! - AC: `v(a) - v(b) - jωL i = 0` in its branch.
//! - Transient: its current is a state variable; each step is the
//!   companion model of [`Step::companion`], a Thevenin branch.

use crate::device::{voltage, Extras};
use crate::{
    ac, Ac, Bind, Build, Dc, Device, DeviceError, History, Lin, Node, NoiseSource, Nonlinear,
    Quantity, Reactive, Step, Tran, Unknowns,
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

    fn noise(&self, _: &Ac) -> Option<Vec<NoiseSource>> {
        Some(Vec::new())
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
        let (ohms, volts) = step.companion(self.henries, &hist[0]);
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
            ..hist[0]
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
