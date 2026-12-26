//! MOSFETs whose model gives a current and a charge for every terminal (the
//! BSIM models), as [`Model`]s of the shared transistor.

use crate::mosfet::limit;
use crate::transistor::{End, Flow, Model};
use crate::Quantity;
use spice_compact::{Compact, Terminals};
use std::cell::Cell;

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

/// The gate, drain, source and bulk, in the order of [`Terminals`] with the
/// source last.
const GATE: End = 0;
const DRAIN: End = 1;
const BULK: End = 2;
const SOURCE: End = 3;

/// `vgs`, `vds` and `vbs`. Every current and charge is from the positive end
/// of one of them to the source, and depends on all three.
const VOLTAGES: [(End, End); 3] = [(GATE, SOURCE), (DRAIN, SOURCE), (BULK, SOURCE)];

/// Such a model, which remembers what it was last asked.
pub(crate) struct CompactModel {
    model: Box<dyn Compact>,
    currents: Recent,
    charges: Recent,
}

impl CompactModel {
    pub fn new(model: Box<dyn Compact>) -> CompactModel {
        CompactModel {
            model,
            currents: Recent::default(),
            charges: Recent::default(),
        }
    }

    fn charges_at(&self, v: &[f64]) -> Terminals {
        self.charges.at(bias(v), |v| self.model.charges(v))
    }
}

fn bias(v: &[f64]) -> [f64; 3] {
    [v[0], v[1], v[2]]
}

/// Hand each of `terminals`, evaluated at `v`, to `f` with its index.
fn flows(v: &[f64], terminals: Terminals, f: &mut dyn FnMut(usize, &Flow)) {
    for (k, i) in terminals.into_iter().enumerate() {
        let (from, to) = VOLTAGES[k];
        let control = |j: usize| (VOLTAGES[j].0, VOLTAGES[j].1, v[j], i.d[j]);
        let flow = Flow {
            from,
            to,
            value: i.v,
            controls: &[control(0), control(1), control(2)],
        };
        f(k, &flow);
    }
}

impl Model for CompactModel {
    fn voltages(&self) -> &'static [(End, End)] {
        &VOLTAGES
    }

    fn dc_start(&self, v: &mut [f64]) {
        v.copy_from_slice(&self.model.dc_start());
    }

    /// `ic=` gives `vds`, `vgs` and `vbs`.
    fn initial(&self, ic: &[f64], v: &mut [f64]) {
        for (given, k) in ic.iter().zip([1, 0, 2]) {
            v[k] = *given;
        }
    }

    fn limit(&self, old: &[f64], v: &mut [f64]) -> bool {
        // For 27 °C and 1e-14 A, whatever the junctions' own, as in ngspice.
        let vt = crate::thermal_voltage();
        let vcrit = vt * (vt / (std::f64::consts::SQRT_2 * 1e-14)).ln();
        let old = bias(old);
        let (next, limited) = limit(bias(v), old, self.model.von(old), vt, [vcrit; 2]);
        v.copy_from_slice(&next);
        limited
    }

    fn currents(&self, v: &[f64], f: &mut dyn FnMut(&Flow)) {
        let i = self.currents.at(bias(v), |v| self.model.currents(v));
        flows(v, i, &mut |_, flow| f(flow));
    }

    /// The gate's, the drain's and the bulk's charge.
    fn states(&self) -> &'static [Quantity] {
        &[Quantity::Charge; 3]
    }

    fn state(&self, j: usize, v: &[f64]) -> f64 {
        self.charges_at(v)[j].v
    }

    /// Some charges are large at no bias at all (the bulk's under the gate),
    /// and are only known to their own rounding. Over a short step that is
    /// more current than the voltages' rounding accounts for.
    fn charges(&self, v: &[f64], f: &mut dyn FnMut(usize, &Flow, f64)) {
        let q = self.charges_at(v);
        let size = q.iter().map(|q| q.v.abs()).sum();
        flows(v, q, &mut |k, flow| f(k, flow, size));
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

    #[test]
    fn stamps_are_the_derivatives_of_the_currents_for_both_polarities() {
        for (kind, sign) in [("NMOS", 1.0), ("PMOS", -1.0)] {
            let b = crate::testing::bench(&format!(
                "M1 d g s b mm L=1u W=10u AD=5p AS=6p PD=8u PS=9u NRD=1 NRS=1 m=2\n\
                 .model mm {kind}(LEVEL=14 RSH=5)"
            ));
            // Drain, gate, source, bulk, internal drain and source: on and
            // off, forwards and backwards.
            for x in [
                [1.5, 1.2, 0.0, -0.3, 1.4, 0.1],
                [0.0, 1.2, 1.5, -0.3, 0.1, 1.4],
                [1.5, 0.1, 0.0, 0.0, 1.5, 0.0],
            ] {
                let x = x.map(|v| sign * v);
                crate::testing::assert_charges_consistent(&*b.devices[0], &x);
            }
        }
    }
}
