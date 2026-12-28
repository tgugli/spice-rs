//! MOSFETs whose model gives a current and a charge for every terminal (the
//! BSIM models), as [`Model`]s of the shared transistor.

use crate::mosfet::{self, bias, limit, VOLTAGES};
use crate::recent::{Recent, Tangent};
use crate::shared::Shared;
use crate::transistor::{End, Flow, Model};
use crate::{History, Quantity};
use spice_compact::{Compact, Evaluation, Fingers, Geometry, Terminals};
use spice_netlist::Model as Card;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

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

/// The model of every transistor of a circuit that is the same: of one card,
/// with the same dimensions, at the same temperature.
pub(crate) struct Same {
    model: Box<dyn Compact>,
    /// What it gave for any of them, if it is worth looking there first.
    shared: Option<Shared<Evaluation>>,
}

impl Same {
    /// `costly` is whether `model` takes much longer to evaluate than to look
    /// up what it gave.
    pub fn new(model: Box<dyn Compact>, costly: bool) -> Same {
        Same {
            model,
            shared: costly.then(Shared::default),
        }
    }
}

/// The models of the transistors of a circuit so far, while it is built.
#[derive(Default)]
pub(crate) struct Models(RefCell<HashMap<Key, Rc<Same>>>);

/// What makes transistors the same: the card, by where it is in the netlist
/// (which stays there while the circuit is built), and the bits of every number
/// that the element line gives.
type Key = (*const Card, [Option<u64>; 14]);

impl Models {
    /// The model of a transistor of `card` with dimensions `g`, at temperature
    /// `t` with its parameters' at `tnom`. `new` makes it if this is the first.
    pub fn get<E>(
        &self,
        card: &Card,
        g: &Geometry,
        [t, tnom]: [f64; 2],
        new: impl FnOnce() -> Result<Same, E>,
    ) -> Result<Rc<Same>, E> {
        let &Geometry {
            l,
            w,
            ad,
            as_,
            pd,
            ps,
            fingers: Fingers { nf, min, geomod },
            delvto,
            mulu0,
            m,
        } = g;
        let min = f64::from(u8::from(min));
        let numbers = [
            Some(l),
            Some(w),
            ad,
            as_,
            pd,
            ps,
            Some(nf),
            Some(min),
            geomod.map(f64::from),
            Some(delvto),
            Some(mulu0),
            Some(m),
            Some(t),
            Some(tnom),
        ];
        let key: Key = (card, numbers.map(|x| x.map(f64::to_bits)));
        if let Some(same) = self.0.borrow().get(&key) {
            return Ok(same.clone());
        }
        let same = Rc::new(new()?);
        self.0.borrow_mut().insert(key, same.clone());
        Ok(same)
    }
}

/// Such a model, which remembers what it was last asked.
pub(crate) struct CompactModel {
    same: Rc<Same>,
    recent: Recent<Evaluation>,
    /// Whether its charges have been asked for. From then on, as in a
    /// transient, they will be wherever the currents are.
    charging: Cell<bool>,
    /// Whether to look at what the model gave for the others.
    sharing: Cell<bool>,
}

impl CompactModel {
    pub fn new(same: Rc<Same>) -> CompactModel {
        CompactModel {
            same,
            recent: Recent::default(),
            charging: Cell::new(false),
            sharing: Cell::new(false),
        }
    }

    /// What `then` makes of the model at `v`.
    fn at<R>(&self, v: &[f64], then: impl FnOnce(&Evaluation) -> R) -> R {
        self.look(v, self.charging.get(), |_| true, then)
    }

    /// What `then` makes of the charges at `v`.
    fn charges_at<R>(&self, v: &[f64], then: impl FnOnce(&Terminals) -> R) -> R {
        self.charging.set(true);
        let charges = |e: &Evaluation| then(e.charges.as_ref().expect("they were asked for"));
        self.look(v, true, |e| e.charges.is_some(), charges)
    }

    /// What `then` makes of the model at `v`, evaluated with its charges if
    /// `charges`, unless it is known well `enough`.
    #[inline]
    fn look<R>(
        &self,
        v: &[f64],
        charges: bool,
        enough: impl Fn(&Evaluation) -> bool,
        then: impl FnOnce(&Evaluation) -> R,
    ) -> R {
        let Same { model, shared } = &*self.same;
        let shared = shared.as_ref().filter(|_| self.sharing.get());
        let sharers = Rc::strong_count(&self.same);
        let find = |v: [f64; 3], volts| {
            // The capacitances jump where the drain and the source trade places,
            // so a tangent from the other side would be off by far more.
            let will_do = |from: [f64; 3], e: &Evaluation| {
                (e.charges.is_some() || !charges) && (from[1] >= 0.0) == (v[1] >= 0.0)
            };
            shared?.find(v, volts, sharers, will_do)
        };
        let eval = |v| {
            let e = model.evaluate(v, charges);
            if let Some(shared) = shared {
                shared.keep(v, e, sharers);
            }
            e
        };
        self.recent.at_or_near(bias(v), enough, find, eval, then)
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
        v.copy_from_slice(&self.same.model.dc_start());
    }

    fn allow_tangents(&self, volts: f64) {
        self.recent.allow(volts);
    }

    fn share_evaluations(&self, share: bool) {
        if let Some(shared) = &self.same.shared {
            shared.clear();
            self.sharing.set(share && Rc::strong_count(&self.same) > 1);
        }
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
    use super::*;

    #[test]
    fn only_transistors_that_are_the_same_share_a_model() {
        let n = spice_netlist::parse(
            "t\nM1 d g 0 0 a\nM2 d g 0 0 b\n.model a NMOS(LEVEL=14)\n.model b NMOS(LEVEL=14)\n.end\n",
        )
        .unwrap();
        let (a, b) = (&n.models["a"], &n.models["b"]);
        let one = Geometry {
            l: 1e-6,
            w: 1e-5,
            ad: None,
            as_: None,
            pd: None,
            ps: None,
            fingers: Fingers::default(),
            delvto: 0.0,
            mulu0: 1.0,
            m: 1.0,
        };
        let models = Models::default();
        let get = |card: &Card, g: Geometry, t: f64| {
            let new = || {
                let card = spice_bsim4::Bsim4Model::read(card, spice_compact::Polarity::N)?;
                let model = spice_compact::Card::at(&card, &g, t, 300.0, 1e-12);
                model
                    .map(|m| Same::new(m, true))
                    .map_err(crate::DeviceError::Unsupported)
            };
            models.get(card, &g, [t, 300.0], new).unwrap()
        };
        let first = get(a, one, 300.0);
        assert!(Rc::ptr_eq(&first, &get(a, one, 300.0)));
        for other in [
            get(b, one, 300.0),
            get(a, one, 301.0),
            get(a, Geometry { w: 1.1e-5, ..one }, 300.0),
            get(
                a,
                Geometry {
                    delvto: 1e-3,
                    ..one
                },
                300.0,
            ),
            // Not given is not the same as 0.
            get(
                a,
                Geometry {
                    ad: Some(0.0),
                    ..one
                },
                300.0,
            ),
        ] {
            assert!(!Rc::ptr_eq(&first, &other));
        }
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
