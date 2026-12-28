//! MOSFETs whose model gives a current and a charge for every terminal (the
//! BSIM models), as [`Model`]s of the shared transistor.

use crate::mosfet::{self, bias, limit, VOLTAGES};
use crate::recent::{Recent, Tangent};
use crate::transistor::{End, Flow, Model};
use crate::{History, Quantity};
use spice_compact::{Compact, Evaluation, Terminals};
use std::cell::Cell;

impl Tangent for Evaluation {
    fn follow(&self, from: [f64; 3], to: [f64; 3]) -> Option<Evaluation> {
        let step: [f64; 3] = std::array::from_fn(|k| to[k] - from[k]);
        let follow = |terminals: &Terminals| {
            terminals.map(|mut i| {
                i.v += i.d[0] * step[0] + i.d[1] * step[1] + i.d[2] * step[2];
                i
            })
        };
        Some(Evaluation {
            currents: follow(&self.currents),
            charges: self.charges.as_ref().map(follow),
            von: self.von,
        })
    }
}

/// Such a model, which remembers what it was last asked.
pub(crate) struct CompactModel {
    model: Box<dyn Compact>,
    recent: Recent<Evaluation>,
    /// Whether its charges have been asked for. From then on, as in a
    /// transient, they will be wherever the currents are.
    charging: Cell<bool>,
}

impl CompactModel {
    pub fn new(model: Box<dyn Compact>) -> CompactModel {
        CompactModel {
            model,
            recent: Recent::default(),
            charging: Cell::new(false),
        }
    }

    /// What `then` makes of the model at `v`.
    fn at<R>(&self, v: &[f64], then: impl FnOnce(&Evaluation) -> R) -> R {
        let eval = |v| self.model.evaluate(v, self.charging.get());
        self.recent.at(bias(v), |_| true, eval, then)
    }

    /// What `then` makes of the charges at `v`.
    fn charges_at<R>(&self, v: &[f64], then: impl FnOnce(&Terminals) -> R) -> R {
        self.charging.set(true);
        let eval = |v| self.model.evaluate(v, true);
        let charges = |e: &Evaluation| then(e.charges.as_ref().expect("they were asked for"));
        self.recent
            .at(bias(v), |e| e.charges.is_some(), eval, charges)
    }
}

/// Hand each of `terminals`, evaluated at `v`, to `f` with its index. Each
/// is from the positive end of one of the [`VOLTAGES`] to the source, and
/// depends on all three.
#[inline]
fn flows(v: &[f64], terminals: &Terminals, mut f: impl FnMut(usize, &Flow)) {
    for (k, i) in terminals.iter().enumerate() {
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

    fn allow_tangents(&self, volts: f64) {
        self.recent.allow(volts);
    }

    fn initial(&self, ic: &[f64], v: &mut [f64]) {
        mosfet::initial(ic, v);
    }

    fn limit(&self, old: &[f64], v: &mut [f64]) -> bool {
        // For 27 °C and 1e-14 A, whatever the junctions' own, as in ngspice.
        let vt = crate::thermal_voltage();
        let vcrit = vt * (vt / (std::f64::consts::SQRT_2 * 1e-14)).ln();
        let von = self.at(old, |e| e.von);
        let (next, limited) = limit(bias(v), bias(old), von, vt, [vcrit; 2]);
        v.copy_from_slice(&next);
        limited
    }

    fn currents(&self, v: &[f64], mut f: impl FnMut(&Flow)) {
        self.at(v, |e| flows(v, &e.currents, |_, flow| f(flow)));
    }

    /// The gate's, the drain's and the bulk's charge.
    fn states(&self) -> &'static [Quantity] {
        &[Quantity::Charge; 3]
    }

    fn state(&self, j: usize, v: &[f64]) -> f64 {
        self.charges_at(v, |q| q[j].v)
    }

    fn all_states(&self, v: &[f64], out: &mut Vec<f64>) {
        self.charges_at(v, |q| out.extend(q.iter().map(|q| q.v)));
    }

    /// Some charges are large at no bias at all (the bulk's under the gate),
    /// and are only known to their own rounding. Over a short step that is
    /// more current than the voltages' rounding accounts for.
    fn charges(&self, v: &[f64], _: &[History], mut f: impl FnMut(usize, &Flow, f64)) {
        self.charges_at(v, |q| {
            let size = q.iter().map(|q| q.v.abs()).sum();
            flows(v, q, |k, flow| f(k, flow, size));
        });
    }
}

#[cfg(test)]
mod tests {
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
