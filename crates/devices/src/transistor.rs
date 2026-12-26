//! A transistor in a circuit, for any model: how its currents and charges
//! become equations.
//!
//! A [`Model`] says what flows between the transistor's ends at given
//! voltages, and nothing about circuits. [`Transistor`] does the rest once
//! for all of them: series resistances and their internal nodes, polarity,
//! the stamps and exact currents of every analysis, the integration of
//! charges, and the start from `off` or `ic=`. Since the stamps and the
//! exact currents both come from the same [`Flow`]s, they can't disagree.

use crate::device::{voltage, Branch};
use crate::series::{self, Lead};
use crate::{
    ac, Ac, Bind, Dc, Device, DeviceError, History, Lin, Node, Nonlinear, Quantity, Reactive, Step,
    Tran, Unknowns,
};
use spice_compact::Polarity;
use spice_mna::System;

/// One of a transistor's ends, as its model numbers them.
pub(crate) type End = usize;

/// The most voltages a model is evaluated at, or that control one flow.
const MOST_VOLTAGES: usize = 4;
/// The most state variables a model has.
const MOST_STATES: usize = 3;

/// What flows from one end through the transistor to another at one bias: a
/// current, A, or a charge, C, that is positive at `from`.
pub(crate) struct Flow<'a> {
    pub from: End,
    pub to: End,
    pub value: f64,
    /// Each voltage that controls it: its two ends (positive first), its
    /// value, and the flow's derivative with respect to it.
    pub controls: &'a [(End, End, f64, f64)],
}

/// A transistor model with one instance's dimensions, at its temperature. It
/// works in the frame of an N-type device: a P-type's voltages and currents
/// are negated around it.
pub(crate) trait Model {
    /// The voltages it is evaluated at, each between two ends (positive
    /// first). Every `v` below holds their values, in this order.
    fn voltages(&self) -> &'static [(End, End)];

    /// Where the DC iteration starts, unless the transistor is `off`: then
    /// it starts from zeros.
    fn dc_start(&self, v: &mut [f64]);

    /// Put the voltages an element line gives with `ic=` into `v`.
    fn initial(&self, ic: &[f64], v: &mut [f64]);

    /// Limit the step of one Newton iteration from `old` to `v`. Returns
    /// whether that changed anything.
    fn limit(&self, old: &[f64], v: &mut [f64]) -> bool;

    /// Hand every static current at `v` to `f`.
    fn currents(&self, v: &[f64], f: &mut dyn FnMut(&Flow));

    /// Its state variables: at least one if it stores any charge.
    fn states(&self) -> &'static [Quantity];

    /// State variable `j` at `v`.
    fn state(&self, j: usize, v: &[f64]) -> f64;

    /// Hand every charge at `v` to `f`, as `f(j, charge, rounding)`: `j` is
    /// the charge's state variable, and `rounding` the size of the terms it
    /// is made of, C, where they are larger than its derivatives times the
    /// voltages show.
    fn charges(&self, v: &[f64], f: &mut dyn FnMut(usize, &Flow, f64));
}

/// Where an end of the transistor is in the circuit.
pub(crate) enum Place {
    /// Behind the series resistance of this lead.
    Inner(usize),
    Node(Node),
}

/// What an element line says about a transistor, besides its model's own
/// parameters.
pub(crate) struct Instance {
    pub leads: Vec<Lead>,
    /// The place of each of the model's ends.
    pub places: Vec<Place>,
    pub polarity: Polarity,
    /// Whether a DC solution starts with the transistor off.
    pub off: bool,
    /// `ic=`: voltages as they are in the circuit, as many as are given.
    pub ic: Vec<f64>,
}

/// A transistor in a circuit.
pub(crate) struct Transistor<M> {
    i: Instance,
    /// The node of each end, up to date after `bind`.
    ends: Vec<Node>,
    model: M,
}

impl<M: Model> Transistor<M> {
    pub fn new(i: Instance, model: M) -> Transistor<M> {
        assert!(model.voltages().len() <= MOST_VOLTAGES);
        assert!(model.states().len() <= MOST_STATES);
        let mut new = Transistor {
            i,
            ends: Vec::new(),
            model,
        };
        new.find_ends();
        new
    }

    fn find_ends(&mut self) {
        let leads = &self.i.leads;
        let node = |p: &Place| match *p {
            Place::Inner(k) => leads[k].inner(),
            Place::Node(n) => n,
        };
        self.ends = self.i.places.iter().map(node).collect();
    }

    fn sign(&self) -> f64 {
        self.i.polarity.sign()
    }

    /// Put the model's voltages in solution `x` into `v`.
    fn bias(&self, x: &[f64], v: &mut [f64]) {
        for (v, &(p, n)) in v.iter_mut().zip(self.model.voltages()) {
            *v = self.sign() * voltage(x, self.ends[p], self.ends[n]);
        }
    }

    /// Call `f` with the model's voltages in solution `x`.
    fn at<T>(&self, x: &[f64], f: impl FnOnce(&[f64]) -> T) -> T {
        let mut v = [0.0; MOST_VOLTAGES];
        let v = &mut v[..self.model.voltages().len()];
        self.bias(x, v);
        f(v)
    }

    /// Hand `a` times `flow` plus `c` to `f`, as a current of the circuit.
    fn branch(&self, flow: &Flow, (a, c): (f64, f64), f: &mut dyn FnMut(&Branch)) {
        let mut controls = [(None, None, 0.0, 0.0); MOST_VOLTAGES];
        let controls = &mut controls[..flow.controls.len()];
        for (to, &(p, n, v, d)) in controls.iter_mut().zip(flow.controls) {
            *to = (self.ends[p], self.ends[n], v, a * d);
        }
        f(&Branch {
            from: self.ends[flow.from],
            to: self.ends[flow.to],
            sign: self.sign(),
            amps: a * flow.value + c,
            controls,
        });
    }

    /// Hand every static current at `v` to `f`.
    fn currents_at(&self, v: &[f64], f: &mut dyn FnMut(&Branch)) {
        self.model
            .currents(v, &mut |flow| self.branch(flow, (1.0, 0.0), f));
    }

    /// Hand the current of every charge over `step`, at `v`, to `f`, with
    /// the rounding of the charge as a current.
    fn charge_currents_at(
        &self,
        v: &[f64],
        step: &Step,
        hist: &[History],
        f: &mut dyn FnMut(&Branch, f64),
    ) {
        self.model.charges(v, &mut |j, flow, rounding| {
            let (a, c) = step.derivative(&hist[j]);
            self.branch(flow, (a, c), &mut |b| f(b, rounding * a.abs()));
        });
    }

    /// The state history at rest at `v`.
    fn rest(&self, v: &[f64], hist: &mut [History]) {
        for (j, h) in hist.iter_mut().enumerate() {
            *h = History {
                y: self.model.state(j, v),
                ..History::default()
            };
        }
    }
}

impl<M: Model> Device for Transistor<M> {
    fn unknowns(&self) -> Unknowns {
        series::unknowns(&self.i.leads)
    }

    fn bind(&mut self, b: &Bind) -> Result<(), DeviceError> {
        series::bind(&mut self.i.leads, b.internal);
        self.find_ends();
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
        // The derivatives with respect to the controlling voltages: a
        // conductance each for a current, a capacitance each for a charge.
        let mut stamp = |flow: &Flow, charge: bool| {
            let ends = (self.ends[flow.from], self.ends[flow.to]);
            for &(p, n, _, d) in flow.controls {
                let (g, b) = if charge { (0.0, a.omega * d) } else { (d, 0.0) };
                ac::transadmittance(sys, a.n, ends, (self.ends[p], self.ends[n]), g, b);
            }
        };
        self.at(a.x_op, |v| {
            self.model.currents(v, &mut |flow| stamp(flow, false));
            self.model.charges(v, &mut |_, flow, _| stamp(flow, true));
        });
    }

    fn tran_linear(&self, _: &Step, _: &[History], out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        series::linear(&self.i.leads, out);
        Ok(())
    }

    fn breakpoints(&self, _tran: &Tran) -> Result<Vec<f64>, DeviceError> {
        Ok(Vec::new())
    }

    fn reactive(&self) -> Option<&dyn Reactive> {
        (!self.model.states().is_empty()).then_some(self as &dyn Reactive)
    }

    fn uic_unknowns(&self, x: &mut [f64]) {
        series::at_terminals(&self.i.leads, x);
    }
}

impl<M: Model> Reactive for Transistor<M> {
    fn states(&self) -> &'static [Quantity] {
        self.model.states()
    }

    fn state(&self, j: usize, x: &[f64]) -> f64 {
        self.at(x, |v| self.model.state(j, v))
    }

    fn tran_init(&self, x_op: &[f64], hist: &mut [History]) {
        self.at(x_op, |v| self.rest(v, hist));
    }

    /// From the voltages of [`Nonlinear::uic_start`], so that the charges
    /// start from `ic=`.
    fn uic_init(&self, x: &[f64], hist: &mut [History]) {
        let mut v = [0.0; MOST_VOLTAGES];
        let v = &mut v[..self.eval_points()];
        self.uic_start(x, &[], v);
        self.rest(v, hist);
    }

    fn tran_accept(&self, x: &[f64], step: &Step, hist: &mut [History]) {
        self.at(x, |v| {
            let mut next = [None; MOST_STATES];
            self.model
                .charges(v, &mut |j, flow, _| next[j] = Some(flow.value));
            for (h, q) in hist.iter_mut().zip(next) {
                if let Some(q) = q {
                    *h = step.advance(h, q);
                }
            }
        });
    }
}

impl<M: Model> Nonlinear for Transistor<M> {
    fn eval_points(&self) -> usize {
        self.model.voltages().len()
    }

    fn dc_start(&self, eval: &mut [f64]) {
        eval.fill(0.0);
        if !self.i.off {
            self.model.dc_start(eval);
        }
    }

    fn eval_from(&self, x: &[f64], _hist: &[History], eval: &mut [f64]) {
        self.bias(x, eval);
    }

    fn uic_start(&self, x: &[f64], hist: &[History], eval: &mut [f64]) {
        // What ic= leaves out comes from the initial solution.
        self.eval_from(x, hist, eval);
        let ic: Vec<f64> = self.i.ic.iter().map(|v| self.sign() * v).collect();
        self.model.initial(&ic, eval);
    }

    fn limit(&self, x: &[f64], eval: &mut [f64]) -> bool {
        let mut old = [0.0; MOST_VOLTAGES];
        let old = &mut old[..eval.len()];
        old.copy_from_slice(eval);
        self.bias(x, eval);
        self.model.limit(old, eval)
    }

    fn load(&self, sys: &mut System, eval: &[f64]) {
        self.currents_at(eval, &mut |b| b.stamp(sys));
    }

    fn currents(&self, x: &[f64], add: &mut dyn FnMut(Node, f64, f64)) {
        self.at(x, |v| self.currents_at(v, &mut |b| b.report(x, add)));
    }

    fn load_charges(&self, sys: &mut System, eval: &[f64], step: &Step, hist: &[History]) {
        self.charge_currents_at(eval, step, hist, &mut |b, _| b.stamp(sys));
    }

    fn charge_currents(
        &self,
        x: &[f64],
        step: &Step,
        hist: &[History],
        add: &mut dyn FnMut(Node, f64, f64),
    ) {
        self.at(x, |v| {
            self.charge_currents_at(v, step, hist, &mut |b, rounding| {
                b.report(x, add);
                if rounding > 0.0 {
                    add(b.from, 0.0, rounding);
                    add(b.to, 0.0, rounding);
                }
            });
        });
    }
}
