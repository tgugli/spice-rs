//! MOSFETs whose model gives a current and a charge for every terminal (the
//! BSIM models): how such a model is placed in a circuit.
//!
//! The model works in the NMOS frame (a PMOS's voltages and currents are
//! negated around it) on `vgs`, `vds` and `vbs` between the internal drain
//! and source nodes that series resistances add.

use crate::device::{voltage, Branch};
use crate::mosfet::limit;
use crate::series::{self, Lead};
use crate::{
    ac, Ac, Bind, Dc, Device, DeviceError, History, Lin, Node, Nonlinear, Quantity, Reactive, Step,
    Tran, Unknowns,
};
use spice_compact::{Compact, Polarity, Terminals};
use spice_mna::System;
use std::cell::Cell;

/// The nodes of an element line and what the model makes of it.
pub(crate) struct Instance {
    /// The drain's and the source's.
    pub leads: [Lead; 2],
    pub gate: Node,
    pub bulk: Node,
    pub polarity: Polarity,
    pub model: Box<dyn Compact>,
    pub off: bool,
    /// `ic=`: vds, vgs, vbs, V, as many as are given.
    pub ic: Vec<f64>,
}

/// A transistor in a circuit.
pub(crate) struct CompactDevice {
    i: Instance,
    currents: Recent,
    charges: Recent,
}

/// The bits of `vgs`, `vds` and `vbs`, and what the model gave there.
type Evaluated = ([u64; 3], Terminals);

/// What the model gave at the last two voltages it was asked about.
///
/// A Newton iteration works at two: it linearizes at one and checks the
/// equations at the next, where the iteration after it linearizes. The
/// fully checked solve goes back to the first, and the truncation error and
/// the accepted step ask for the charges at the second again. The model
/// depends on nothing but the voltages, so the answer is the same to the bit.
#[derive(Default)]
struct Recent {
    /// The older one, then the newer one.
    seen: [Cell<Option<Evaluated>>; 2],
}

impl Recent {
    /// `eval(v)`, evaluated only if `v` isn't one of the last two voltages.
    fn at(&self, v: [f64; 3], eval: impl FnOnce([f64; 3]) -> Terminals) -> Terminals {
        let [older, newer] = &self.seen;
        // To the bit: 0 and -0, which are equal, can give different signs.
        let key = v.map(f64::to_bits);
        if let Some((_, t)) = newer.get().filter(|(k, _)| *k == key) {
            return t;
        }
        // The other one, if it is that, is now the newer one.
        let t = match older.get() {
            Some((k, t)) if k == key => t,
            _ => eval(v),
        };
        older.set(newer.replace(Some((key, t))));
        t
    }
}

impl CompactDevice {
    pub fn new(i: Instance) -> CompactDevice {
        CompactDevice {
            i,
            currents: Recent::default(),
            charges: Recent::default(),
        }
    }

    fn sp(&self) -> Node {
        self.i.leads[1].inner()
    }

    fn sign(&self) -> f64 {
        self.i.polarity.sign()
    }

    /// `[vgs, vds, vbs]` in solution `x`, in the NMOS frame.
    fn bias(&self, x: &[f64]) -> [f64; 3] {
        self.controls().map(|(p, n)| self.sign() * voltage(x, p, n))
    }

    /// The model's currents at `v`.
    fn currents_at(&self, v: [f64; 3]) -> Terminals {
        self.currents.at(v, |v| self.i.model.currents(v))
    }

    /// The model's charges at `v`.
    fn charges_at(&self, v: [f64; 3]) -> Terminals {
        self.charges.at(v, |v| self.i.model.charges(v))
    }

    /// The nodes of the currents and charges of [`Terminals`].
    fn ends(&self) -> [Node; 3] {
        [self.i.gate, self.i.leads[0].inner(), self.i.bulk]
    }

    /// The nodes that `vgs`, `vds` and `vbs` are between.
    fn controls(&self) -> [(Node, Node); 3] {
        self.ends().map(|n| (n, self.sp()))
    }

    /// Hand each terminal's current `amps`, linearized at `v`, to `f`.
    fn branches(&self, v: [f64; 3], amps: Terminals, f: &mut dyn FnMut(&Branch)) {
        let c = self.controls();
        for (from, i) in self.ends().into_iter().zip(amps) {
            f(&Branch {
                from,
                to: self.sp(),
                sign: self.sign(),
                amps: i.v,
                controls: &std::array::from_fn::<_, 3, _>(|k| (c[k].0, c[k].1, v[k], i.d[k])),
            });
        }
    }

    /// The charges' currents over `step` at `v`.
    fn charge_currents_at(&self, v: [f64; 3], step: &Step, hist: &[History]) -> Terminals {
        let q = self.charges_at(v);
        std::array::from_fn(|k| {
            let (a, c) = step.derivative(&hist[k]);
            q[k] * a + c
        })
    }
}

impl Device for CompactDevice {
    fn unknowns(&self) -> Unknowns {
        series::unknowns(&self.i.leads)
    }

    fn bind(&mut self, b: &Bind) -> Result<(), DeviceError> {
        series::bind(&mut self.i.leads, b.internal);
        Ok(())
    }

    fn dc_linear(&self, _dc: &Dc, out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        series::linear(&self.i.leads, out);
        Ok(())
    }

    fn nonlinear(&self) -> Option<&dyn Nonlinear> {
        Some(self)
    }

    fn load_ac(&self, sys: &mut System, a: &Ac) {
        series::load_ac(&self.i.leads, sys, a);
        let v = self.bias(a.x_op);
        let (i, q) = (self.currents_at(v), self.charges_at(v));
        for (k, from) in self.ends().into_iter().enumerate() {
            for (j, control) in self.controls().into_iter().enumerate() {
                let (g, b) = (i[k].d[j], a.omega * q[k].d[j]);
                ac::transadmittance(sys, a.n, (from, self.sp()), control, g, b);
            }
        }
    }

    fn tran_linear(&self, _: &Step, _: &[History], out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        series::linear(&self.i.leads, out);
        Ok(())
    }

    fn breakpoints(&self, _tran: &Tran) -> Result<Vec<f64>, DeviceError> {
        Ok(Vec::new())
    }

    fn reactive(&self) -> Option<&dyn Reactive> {
        Some(self)
    }

    fn uic_unknowns(&self, x: &mut [f64]) {
        series::at_terminals(&self.i.leads, x);
    }
}

/// The states are the gate's, the drain's and the bulk's charge.
impl Reactive for CompactDevice {
    fn states(&self) -> &'static [Quantity] {
        &[Quantity::Charge; 3]
    }

    fn state(&self, j: usize, x: &[f64]) -> f64 {
        self.charges_at(self.bias(x))[j].v
    }

    fn tran_init(&self, x_op: &[f64], hist: &mut [History]) {
        for (h, q) in hist.iter_mut().zip(self.charges_at(self.bias(x_op))) {
            *h = History {
                y: q.v,
                ..History::default()
            };
        }
    }

    /// From the voltages of [`Nonlinear::uic_start`], so that the charges
    /// start from `ic=`.
    fn uic_init(&self, x: &[f64], hist: &mut [History]) {
        let mut v = [0.0; 3];
        self.uic_start(x, &[], &mut v);
        for (h, q) in hist.iter_mut().zip(self.charges_at(v)) {
            *h = History {
                y: q.v,
                ..History::default()
            };
        }
    }

    fn tran_accept(&self, x: &[f64], step: &Step, hist: &mut [History]) {
        for (h, q) in hist.iter_mut().zip(self.charges_at(self.bias(x))) {
            *h = step.advance(h, q.v);
        }
    }
}

impl Nonlinear for CompactDevice {
    fn eval_points(&self) -> usize {
        3
    }

    fn dc_start(&self, eval: &mut [f64]) {
        if self.i.off {
            eval.fill(0.0);
        } else {
            eval.copy_from_slice(&self.i.model.dc_start());
        }
    }

    fn eval_from(&self, x: &[f64], _hist: &[History], eval: &mut [f64]) {
        eval.copy_from_slice(&self.bias(x));
    }

    fn uic_start(&self, x: &[f64], hist: &[History], eval: &mut [f64]) {
        self.eval_from(x, hist, eval);
        // ic= gives vds, vgs and vbs as they are in the circuit; what it
        // leaves out comes from the initial solution.
        for (v, k) in self.i.ic.iter().zip([1, 0, 2]) {
            eval[k] = self.sign() * v;
        }
    }

    fn limit(&self, x: &[f64], eval: &mut [f64]) -> bool {
        let old = [eval[0], eval[1], eval[2]];
        // For 27 °C and 1e-14 A, whatever the junctions' own, as in ngspice.
        let vt = crate::thermal_voltage();
        let vcrit = vt * (vt / (std::f64::consts::SQRT_2 * 1e-14)).ln();
        let von = self.i.model.von(old);
        let (next, limited) = limit(self.bias(x), old, von, vt, [vcrit; 2]);
        eval.copy_from_slice(&next);
        limited
    }

    fn load(&self, sys: &mut System, eval: &[f64]) {
        let v = [eval[0], eval[1], eval[2]];
        self.branches(v, self.currents_at(v), &mut |b| b.stamp(sys));
    }

    fn currents(&self, x: &[f64], add: &mut dyn FnMut(Node, f64, f64)) {
        let v = self.bias(x);
        self.branches(v, self.currents_at(v), &mut |b| b.report(x, add));
    }

    fn load_charges(&self, sys: &mut System, eval: &[f64], step: &Step, hist: &[History]) {
        let v = [eval[0], eval[1], eval[2]];
        let amps = self.charge_currents_at(v, step, hist);
        self.branches(v, amps, &mut |b| b.stamp(sys));
    }

    fn charge_currents(
        &self,
        x: &[f64],
        step: &Step,
        hist: &[History],
        add: &mut dyn FnMut(Node, f64, f64),
    ) {
        let v = self.bias(x);
        let q = self.charges_at(v);
        let derivative: [_; 3] = std::array::from_fn(|k| step.derivative(&hist[k]));
        let amps = std::array::from_fn(|k| q[k] * derivative[k].0 + derivative[k].1);
        self.branches(v, amps, &mut |b| b.report(x, add));
        // Some charges are large at no bias at all (the bulk's under the
        // gate), and are only known to their own rounding. Over a short step
        // that is more current than the voltages' rounding accounts for.
        let size: f64 = q.iter().map(|q| q.v.abs()).sum();
        for (end, (a, _)) in self.ends().into_iter().zip(derivative) {
            add(end, 0.0, size * a.abs());
            add(self.sp(), 0.0, size * a.abs());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_two_voltages_are_not_evaluated_again() {
        let recent = Recent::default();
        let evaluated = Cell::new(0);
        let ask = |v: f64| {
            let t = recent.at([v, 1.0, 2.0], |v| {
                evaluated.set(evaluated.get() + 1);
                std::array::from_fn(|k| spice_compact::Dual::var(10.0 * v[0], k))
            });
            assert_eq!(t[1].v.to_bits(), (10.0 * v).to_bits());
            assert_eq!(t[1].d, [0.0, 1.0, 0.0]);
            evaluated.replace(0)
        };
        assert_eq!(ask(1.0), 1);
        assert_eq!(ask(1.0), 0);
        assert_eq!(ask(2.0), 1);
        // Both are kept, and going back to one makes the other the older.
        assert_eq!(ask(1.0), 0);
        assert_eq!(ask(2.0), 0);
        assert_eq!(ask(1.0), 0);
        assert_eq!(ask(3.0), 1);
        assert_eq!(ask(1.0), 0);
        assert_eq!(ask(2.0), 1);
        // Equal is not enough.
        assert_eq!(ask(0.0), 1);
        assert_eq!(ask(-0.0), 1);
    }

    #[test]
    fn any_voltage_that_differs_is_evaluated() {
        let recent = Recent::default();
        let sum = |v: [f64; 3]| {
            recent.at(v, |v| {
                [spice_compact::Dual::from(v[0] + 10.0 * v[1] + 100.0 * v[2]); 3]
            })[0]
                .v
        };
        assert_eq!(sum([1.0, 1.0, 1.0]), 111.0);
        assert_eq!(sum([2.0, 1.0, 1.0]), 112.0);
        assert_eq!(sum([2.0, 2.0, 1.0]), 122.0);
        assert_eq!(sum([2.0, 2.0, 2.0]), 222.0);
    }
}
