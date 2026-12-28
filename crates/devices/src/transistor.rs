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
    ac, noise, Ac, Bind, Dc, Device, DeviceError, History, Lin, Node, NoiseSource, Nonlinear,
    Quantity, Reactive, Step, Tran, Unknowns, SETTLED,
};
use spice_compact::Polarity;
use spice_mna::{Block, System, ENDS};

/// One of a transistor's ends, as its model numbers them.
pub(crate) type End = usize;

/// The most ends a model numbers.
const MOST_ENDS: usize = ENDS;
/// The most voltages a model is evaluated at, or that control one flow.
const MOST_VOLTAGES: usize = 4;
/// The most state variables a model has.
const MOST_STATES: usize = 11;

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

    /// See [`Nonlinear::allow_tangents`].
    fn allow_tangents(&self, _volts: f64) {}

    /// See [`Nonlinear::share_evaluations`].
    fn share_evaluations(&self, _share: bool) {}

    /// Hand every static current at `v` to `f`.
    fn currents(&self, v: &[f64], f: impl FnMut(&Flow));

    /// Its state variables: at least one if it stores any charge.
    fn states(&self) -> &'static [Quantity];

    /// State variable `j` at `v`.
    fn state(&self, j: usize, v: &[f64]) -> f64;

    /// Add every state variable at `v` at the end of `out`.
    fn all_states(&self, v: &[f64], out: &mut Vec<f64>) {
        out.extend((0..self.states().len()).map(|j| self.state(j, v)));
    }

    /// Hand every charge at `v` to `f`, as `f(j, charge, rounding)`: `j` is
    /// the charge's state variable, and `rounding` the size of the terms it
    /// is made of, C, where they are larger than its derivatives times the
    /// voltages show. `hist` is the history of the state variables, for a
    /// charge that depends on the path the voltages took.
    fn charges(&self, v: &[f64], hist: &[History], f: impl FnMut(usize, &Flow, f64));

    /// Set the state variables that aren't charges, if there are any, in
    /// `hist` once the voltages `v` are accepted at the end of `step`, or for
    /// `v` at rest without one.
    fn remember(&self, _v: &[f64], _step: Option<&Step>, _hist: &mut [History]) {}

    /// Hand to `f` what a delay in the currents changes about them at the end
    /// of `step`, if the model has any.
    fn delay(&self, _v: &[f64], _step: &Step, _hist: &[History], _f: impl FnMut(&Flow)) {}

    /// The same for a small signal of angular frequency `omega`, rad/s.
    fn delay_ac(&self, _v: &[f64], _omega: f64) -> Option<Transadmittance> {
        None
    }

    /// Its noise at `v`, or `None` if that isn't implemented.
    fn noise(&self, _v: &[f64]) -> Option<Noise> {
        None
    }
}

/// A small-signal current between the ends `current` that follows the voltage
/// between the ends `voltage`: `g + j b` times it, S.
pub(crate) struct Transadmittance {
    pub current: (End, End),
    pub voltage: (End, End),
    pub g: f64,
    pub b: f64,
}

/// A model's noise.
pub(crate) struct Noise {
    /// Thermal voltage at the transistor's temperature, V.
    pub vt: f64,
    /// Conductances with thermal noise: their ends, and S.
    pub thermal: Vec<(End, End, f64)>,
    /// Currents with shot noise: their ends, and A.
    pub shot: Vec<(End, End, f64)>,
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
    ends: [Node; MOST_ENDS],
    model: M,
}

impl<M: Model> Transistor<M> {
    pub fn new(i: Instance, model: M) -> Transistor<M> {
        assert!(i.places.len() <= MOST_ENDS);
        assert!(model.voltages().len() <= MOST_VOLTAGES);
        assert!(model.states().len() <= MOST_STATES);
        let mut new = Transistor {
            i,
            ends: [None; MOST_ENDS],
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
        for (end, place) in self.ends.iter_mut().zip(&self.i.places) {
            *end = node(place);
        }
    }

    fn sign(&self) -> f64 {
        self.i.polarity.sign()
    }

    /// Put the model's voltages in solution `x` into `v`.
    #[inline(always)]
    fn bias(&self, x: &[f64], v: &mut [f64]) {
        let sign = self.sign();
        for (v, &(p, n)) in v.iter_mut().zip(self.model.voltages()) {
            *v = sign * voltage(x, self.ends[p], self.ends[n]);
        }
    }

    /// Call `f` with the model's voltages in solution `x`.
    #[inline]
    fn at<T>(&self, x: &[f64], f: impl FnOnce(&[f64]) -> T) -> T {
        let mut v = [0.0; MOST_VOLTAGES];
        let v = &mut v[..self.model.voltages().len()];
        self.bias(x, v);
        f(v)
    }

    /// `a` times `flow` plus `c`, as a current of the circuit.
    #[inline(always)]
    fn branch<'a>(
        &'a self,
        flow: &'a Flow,
        (a, c): (f64, f64),
    ) -> Branch<impl Iterator<Item = (Node, Node, f64, f64)> + Clone + 'a> {
        let ends = &self.ends;
        let control = move |&(p, n, v, d): &(End, End, f64, f64)| (ends[p], ends[n], v, a * d);
        Branch {
            from: ends[flow.from],
            to: ends[flow.to],
            sign: self.sign(),
            amps: a * flow.value + c,
            controls: flow.controls.iter().map(control),
        }
    }

    /// Hand the current of every charge over `step`, at `v`, to `f`, and what a
    /// delay changes: as a flow, what to multiply it by and add to it, and the
    /// rounding of the charge as a current.
    #[inline]
    fn charge_currents_at(
        &self,
        v: &[f64],
        step: &Step,
        hist: &[History],
        mut f: impl FnMut(&Flow, (f64, f64), f64),
    ) {
        self.model.charges(v, hist, |j, flow, rounding| {
            let (a, c) = step.derivative(&hist[j]);
            f(flow, (a, c), rounding * a.abs());
        });
        self.model
            .delay(v, step, hist, |flow| f(flow, (1.0, 0.0), 0.0));
    }

    /// The state history at rest at `v`.
    fn rest(&self, v: &[f64], hist: &mut [History]) {
        for (j, h) in hist.iter_mut().enumerate() {
            *h = History {
                y: self.model.state(j, v),
                ..History::default()
            };
        }
        self.model.remember(v, None, hist);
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
            self.model.currents(v, |flow| stamp(flow, false));
            let mut hist = [History::default(); MOST_STATES];
            let hist = &mut hist[..self.model.states().len()];
            self.rest(v, hist);
            self.model.charges(v, hist, |_, flow, _| stamp(flow, true));
        });
        if let Some(d) = self.at(a.x_op, |v| self.model.delay_ac(v, a.omega)) {
            let at = |(p, n): (End, End)| (self.ends[p], self.ends[n]);
            ac::transadmittance(sys, a.n, at(d.current), at(d.voltage), d.g, d.b);
        }
    }

    fn noise(&self, a: &Ac) -> Option<Vec<NoiseSource>> {
        let Noise { vt, thermal, shot } = self.at(a.x_op, |v| self.model.noise(v))?;
        let end = |k: End| self.ends[k];
        let thermal = thermal
            .into_iter()
            .map(|(p, n, g)| noise::thermal(end(p), end(n), g, vt));
        let shot = shot
            .into_iter()
            .map(|(p, n, i)| noise::shot(end(p), end(n), i));
        let leads = series::noise(&self.i.leads, vt);
        Some(thermal.chain(shot).chain(leads).collect())
    }

    fn steady(&self) -> bool {
        true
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

    fn all_states(&self, x: &[f64], out: &mut Vec<f64>) {
        self.at(x, |v| self.model.all_states(v, out));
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
                .charges(v, hist, |j, flow, _| next[j] = Some(flow.value));
            for (h, q) in hist.iter_mut().zip(next) {
                if let Some(q) = q {
                    *h = step.advance(h, q);
                }
            }
            self.model.remember(v, Some(step), hist);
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

    fn settled(&self, at: &[f64], now: &[f64]) -> bool {
        at.iter().zip(now).all(|(a, b)| (a - b).abs() <= SETTLED)
    }

    fn moves(&self, x: &[f64], eval: &mut [f64]) -> bool {
        let mut new = [0.0; MOST_VOLTAGES];
        let new = &mut new[..eval.len()];
        self.bias(x, new);
        if self.settled(eval, new) {
            return false;
        }
        self.limit(x, eval);
        true
    }

    fn allow_tangents(&self, volts: f64) {
        self.model.allow_tangents(volts);
    }

    fn share_evaluations(&self, share: bool) {
        self.model.share_evaluations(share);
    }

    fn ends(&self) -> Option<&[Node]> {
        Some(&self.ends)
    }

    fn load_block(&self, eval: &[f64], charges: Option<(&Step, &[History])>, block: &mut Block) {
        let sign = self.sign();
        let mut add = |flow: &Flow, (a, c): (f64, f64)| {
            let controls = flow.controls.iter().map(|&(p, n, v, d)| (p, n, v, a * d));
            block.current((flow.from, flow.to), sign, a * flow.value + c, controls);
        };
        self.model.currents(eval, |flow| add(flow, (1.0, 0.0)));
        if let Some((step, hist)) = charges {
            self.charge_currents_at(eval, step, hist, |flow, by, _| add(flow, by));
        }
    }

    fn load(&self, sys: &mut System, eval: &[f64]) {
        self.model
            .currents(eval, |flow| self.branch(flow, (1.0, 0.0)).stamp(sys));
    }

    fn currents(&self, x: &[f64], add: &mut dyn FnMut(Node, f64, f64)) {
        self.at(x, |v| {
            self.model
                .currents(v, |flow| self.branch(flow, (1.0, 0.0)).report(x, add));
        });
    }

    fn load_charges(&self, sys: &mut System, eval: &[f64], step: &Step, hist: &[History]) {
        self.charge_currents_at(eval, step, hist, |flow, by, _| {
            self.branch(flow, by).stamp(sys);
        });
    }

    fn charge_currents(
        &self,
        x: &[f64],
        step: &Step,
        hist: &[History],
        add: &mut dyn FnMut(Node, f64, f64),
    ) {
        self.at(x, |v| {
            self.charge_currents_at(v, step, hist, |flow, by, rounding| {
                let b = self.branch(flow, by);
                b.report(x, add);
                if rounding > 0.0 {
                    add(b.from, 0.0, rounding);
                    add(b.to, 0.0, rounding);
                }
            });
        });
    }
}
