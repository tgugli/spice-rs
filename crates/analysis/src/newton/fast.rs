//! The Newton iteration of [`crate::Engine::Fast`].
//!
//! A solution of the linearized circuit is the circuit's own once every device
//! is close to where it was linearized: a junction [`spice_devices::SETTLED`]
//! away is off by what another iteration would correct, which is far less than
//! the step control allows. So the iteration ends when no device moves, without
//! solving again to see that nothing changes, and without evaluating the
//! devices at the solution. In between, only the devices that moved are
//! linearized again.

use super::Params;
use crate::circuit::Circuit;
use spice_devices::{Lin, Nonlinear};
use spice_mna::{Block, End, Entry, Fixed, Quick, Row, System};
use spice_timing::{self as timing, Counter, Phase};
use std::ops::Range;

/// What one time point leaves for the next.
#[derive(Default)]
pub(crate) struct FastState {
    quick: Quick,
    /// The linear stamps that `quick` was loaded with but for the steady ones,
    /// and where each goes.
    linear: Vec<(Lin, Slots)>,
    /// Where each nonlinear device is linearized in `quick`.
    points: Vec<f64>,
    /// The memory for the stamps of the whole circuit, and of one device.
    all: Option<System>,
    ends: Vec<End>,
    one: Option<System>,
    /// Whether `quick` has every device, at `points`.
    loaded: bool,
}

/// Where the terms of one linear stamp go.
#[derive(Clone, Copy)]
enum Slots {
    G([Entry; 4]),
    I([Row; 2]),
    Branch([Entry; 5], Row),
    Terms([Entry; 2], Row),
}

/// A nonlinear device, and its slices of the evaluation points and of the state
/// variables.
type Part<'a> = (&'a dyn Nonlinear, Range<usize>, Range<usize>);

/// Solve a time point from the guess `x` and the evaluation points `eval`, which
/// receive the answer and where the devices were linearized for it. `lin` are the
/// linear stamps of the devices that aren't steady. Returns the iterations it
/// took, or `None`, leaving both as they were, if it didn't get there.
pub(crate) fn solve(
    c: &Circuit,
    lin: &[Lin],
    x: &mut [f64],
    eval: &mut [f64],
    p: &Params,
) -> Option<usize> {
    let _t = timing::newton();
    let mut state = c.quick.take().unwrap_or_default();
    c.allow_tangents(true);
    let solved = state.iterate(c, lin, eval, p);
    if let Some((solution, _)) = &solved {
        x.copy_from_slice(solution);
        eval.copy_from_slice(&state.points);
    } else {
        state.loaded = false;
    }
    c.quick.set(Some(state));
    solved.map(|(_, iterations)| iterations)
}

impl FastState {
    fn iterate(
        &mut self,
        c: &Circuit,
        lin: &[Lin],
        eval: &[f64],
        p: &Params,
    ) -> Option<(Vec<f64>, usize)> {
        let (step, hist) = p.charges?;
        let stamp = |sys: &mut System, (d, slot, states): Part, eval: &[f64]| {
            d.load(sys, &eval[slot.clone()]);
            if !states.is_empty() {
                d.load_charges(sys, &eval[slot], step, &hist[states]);
            }
        };
        let mut one = self.one.take().unwrap_or_else(|| System::new(c.u.len()));
        let replace = |quick: &mut Quick, one: &mut System, k: usize, part: Part, eval: &[f64]| {
            let (d, slot, states) = part;
            if d.ends().is_some() {
                let charges = (!states.is_empty()).then(|| (step, &hist[states]));
                let mut block = Block::default();
                d.load_block(&eval[slot], charges, &mut block);
                return quick.replace_block(k + 1, &block);
            }
            one.clear();
            stamp(one, (d, slot, states), eval);
            quick.replace(k + 1, one)
        };
        let mut fits = self.loaded && self.load_linear(lin);
        if fits {
            let _t = timing::enter(Phase::Linearize);
            for (k, part) in c.nonlinear().enumerate() {
                let (at, now) = (&mut self.points[part.1.clone()], &eval[part.1.clone()]);
                // What a device's charges carry depends on the step.
                if part.2.is_empty() && part.0.settled(at, now) {
                    continue;
                }
                at.copy_from_slice(now);
                fits = fits && replace(&mut self.quick, &mut one, k, part, eval);
            }
        } else {
            self.points.clear();
            self.points.extend_from_slice(eval);
        }

        for iteration in 1..=p.max_iterations {
            timing::count(Counter::TranIterations, 1);
            if !fits {
                self.load(c, lin, stamp);
                for (k, part) in c.nonlinear().enumerate() {
                    if part.0.ends().is_some() {
                        replace(&mut self.quick, &mut one, k, part, &self.points).then_some(())?;
                    }
                }
            }
            let x = self.quick.solve().ok()?;
            let _t = timing::enter(Phase::Linearize);
            let mut settled = true;
            fits = true;
            for (k, part) in c.nonlinear().enumerate() {
                if !part.0.moves(&x, &mut self.points[part.1.clone()]) {
                    continue;
                }
                settled = false;
                fits = fits && replace(&mut self.quick, &mut one, k, part, &self.points);
            }
            if settled {
                self.one = Some(one);
                return Some((x, iteration));
            }
        }
        None
    }

    /// Load the whole circuit, linearized at `points`, as a system that may have
    /// another structure.
    fn load(&mut self, c: &Circuit, lin: &[Lin], stamp: impl Fn(&mut System, Part, &[f64])) {
        let n = c.u.len();
        let all = self.all.get_or_insert_with(|| System::new(n));
        let stamping = timing::enter(Phase::LinearParts);
        all.restart(n);
        let steady = c.steady.get().map_or(&[][..], |s| s);
        for l in steady.iter().chain(lin) {
            l.stamp(all);
        }
        self.ends.clear();
        self.ends.push(all.end());
        drop(stamping);
        let linearizing = timing::enter(Phase::Linearize);
        for part in c.nonlinear() {
            stamp(all, part, &self.points);
            self.ends.push(all.end());
        }
        drop(linearizing);
        let blocks: Vec<_> = c.nonlinear().map(|(d, _, _)| d.ends()).collect();
        self.quick.load(all, &self.ends, &blocks);
        let mut fixed = self.quick.fixed();
        for l in steady {
            Slots::of(l, &fixed).add(l, l, &mut fixed);
        }
        let slots = |l: &Lin| (*l, Slots::of(l, &fixed));
        self.linear = lin.iter().map(slots).collect();
        self.quick.keep();
        self.load_linear(lin);
        self.loaded = true;
    }

    /// Load the linear part again, in the places it had. Returns `false` if
    /// its stamps are not the same ones as last time.
    fn load_linear(&mut self, lin: &[Lin]) -> bool {
        let _t = timing::enter(Phase::LinearParts);
        let mut fixed = self.quick.fixed();
        if self.linear.len() != lin.len() {
            return false;
        }
        for (l, (old, slots)) in lin.iter().zip(&self.linear) {
            if !slots.add(l, old, &mut fixed) {
                return false;
            }
        }
        true
    }
}

impl Slots {
    fn of(l: &Lin, fixed: &Fixed) -> Slots {
        match *l {
            Lin::G { a, b, .. } => {
                // (Nothing flows from a node to itself.)
                let (a, b) = if a == b { (None, None) } else { (a, b) };
                Slots::G([(a, a), (b, b), (a, b), (b, a)].map(|(r, c)| fixed.entry(r, c)))
            }
            Lin::I { from, to, .. } => Slots::I([from, to].map(|r| fixed.row(r))),
            Lin::Branch {
                pos, neg, k, ohms, ..
            } => {
                let k = Some(k);
                let own = if ohms == 0.0 { None } else { k };
                Slots::Branch(
                    [(pos, k), (k, pos), (neg, k), (k, neg), (own, own)]
                        .map(|(r, c)| fixed.entry(r, c)),
                    fixed.row(k),
                )
            }
            Lin::Terms { row, terms, .. } => {
                Slots::Terms(terms.map(|(c, _)| fixed.entry(row, c)), fixed.row(row))
            }
        }
    }

    /// Add `new`, if it goes where `old` did, whose places these are.
    #[inline]
    fn add(&self, new: &Lin, old: &Lin, fixed: &mut Fixed) -> bool {
        match (*self, new, old) {
            (Slots::G(at), &Lin::G { a, b, g }, &Lin::G { a: a0, b: b0, .. })
                if (a, b) == (a0, b0) =>
            {
                for (at, v) in at.into_iter().zip([g, g, -g, -g]) {
                    fixed.add(at, v);
                }
                true
            }
            (
                Slots::I(at),
                &Lin::I { from, to, amps },
                &Lin::I {
                    from: f0, to: t0, ..
                },
            ) if (from, to) == (f0, t0) => {
                fixed.add_rhs(at[0], -amps);
                fixed.add_rhs(at[1], amps);
                true
            }
            (
                Slots::Branch(at, row),
                &Lin::Branch {
                    pos,
                    neg,
                    k,
                    ohms,
                    volts,
                },
                &Lin::Branch {
                    pos: p0,
                    neg: n0,
                    k: k0,
                    ohms: o0,
                    ..
                },
            ) if (pos, neg, k, ohms == 0.0) == (p0, n0, k0, o0 == 0.0) => {
                for (at, v) in at.into_iter().zip([1.0, 1.0, -1.0, -1.0, -ohms]) {
                    fixed.add(at, v);
                }
                fixed.add_rhs(row, volts);
                true
            }
            (
                Slots::Terms(at, equation),
                &Lin::Terms { row, terms, rhs },
                &Lin::Terms {
                    row: r0, terms: t0, ..
                },
            ) if (row, terms.map(|t| t.0)) == (r0, t0.map(|t| t.0)) => {
                for (at, (_, v)) in at.into_iter().zip(terms) {
                    fixed.add(at, v);
                }
                fixed.add_rhs(equation, rhs);
                true
            }
            _ => false,
        }
    }
}
