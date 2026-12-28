//! What a device's model gave at the last voltages it was asked about.

use std::cell::{Cell, RefCell};

/// The bits of the voltages, and what the model gave there.
type Evaluated<T, const N: usize> = Option<([u64; N], T)>;

/// What a model of `N` voltages gave at the last two sets of them it was asked
/// about.
///
/// A Newton iteration works at two: it linearizes at one and checks the
/// equations at the next, where the iteration after it linearizes. The step
/// limiting goes back to the first, and the truncation error and the accepted
/// step ask for the second again. A model depends on nothing but the
/// voltages, so the answer is the same to the bit.
pub(crate) struct Recent<T, const N: usize = 3> {
    /// How far a voltage may be from one it was asked about, V, to be answered
    /// with the tangent there. 0 is not at all.
    within: Cell<f64>,
    seen: [RefCell<Evaluated<T, N>>; 2],
    /// Which of `seen` was asked about last.
    newer: Cell<usize>,
}

/// How near an evaluation made elsewhere has to be, V: at most the square root of
/// this times how far the voltages moved since the last one made here.
///
/// The current of a charge is its change over a step, however short that is. The
/// tangents at two bias points each have an error of their own, about
/// `C / vt * near^2 / 2`, that doesn't cancel in the change, which is about
/// `C * moved`. This keeps the one to 1e-6 of the other, for a `vt` of 50 mV. (At
/// a fixed 10 uV, the first steps after a corner, of less than 1 fs, left an
/// error in the supply's current that the trapezoidal rule turned to and fro, and
/// the step control took up to a quarter more steps.)
const OTHERS: f64 = 1e-7;

/// What a model gave at one bias, with its derivatives.
pub(crate) trait Tangent<const N: usize = 3>: Sized {
    /// The tangent at the voltages `from`, where this is from, followed to `to`
    /// close by. `None` if other equations hold there.
    fn follow(&self, from: [f64; N], to: [f64; N]) -> Option<Self>;
}

impl<T, const N: usize> Default for Recent<T, N> {
    fn default() -> Recent<T, N> {
        Recent {
            within: Cell::new(0.0),
            seen: [RefCell::new(None), RefCell::new(None)],
            newer: Cell::new(0),
        }
    }
}

impl<T: Tangent<N>, const N: usize> Recent<T, N> {
    /// From here on, answer for a voltage up to `volts` from one of the last
    /// two that were evaluated with the tangent there. That is off by about
    /// `(volts / vt)^2 / 2` of a junction's current. 0 turns it off.
    pub fn allow(&self, volts: f64) {
        self.within.set(volts);
    }

    /// What `then` makes of `eval(v)`, which is evaluated only if `v` isn't
    /// one of the last two voltages, or if what is known there isn't `enough`.
    #[inline]
    pub fn at<R>(
        &self,
        v: [f64; N],
        enough: impl Fn(&T) -> bool,
        eval: impl FnOnce([f64; N]) -> T,
        then: impl FnOnce(&T) -> R,
    ) -> R {
        self.at_or_near(v, enough, |_, _| None, eval, then)
    }

    /// [`Recent::at`], where `find(v, volts)` may know another evaluation that
    /// is `enough`, up to `volts` from `v`, and says where it was made. (That is
    /// less than what is allowed after a short move: see [`OTHERS`].) It is
    /// asked before `eval` where tangents are allowed, and what it finds is
    /// remembered as if it had been evaluated here.
    #[inline]
    pub fn at_or_near<R>(
        &self,
        v: [f64; N],
        enough: impl Fn(&T) -> bool,
        find: impl FnOnce([f64; N], f64) -> Option<([f64; N], T)>,
        eval: impl FnOnce([f64; N]) -> T,
        then: impl FnOnce(&T) -> R,
    ) -> R {
        // To the bit: 0 and -0, which are equal, can give different signs.
        let key = v.map(f64::to_bits);
        let newer = self.newer.get();
        let is_at = |k: usize| matches!(&*self.seen[k].borrow(), Some((at, _)) if *at == key);
        let k = if is_at(newer) { newer } else { 1 - newer };
        let within = self.within.get();
        if within > 0.0 && !is_at(k) {
            // (Only what was evaluated is kept, so that these errors don't add
            // up.)
            for seen in [&self.seen[newer], &self.seen[1 - newer]] {
                if let Some((at, t)) = &*seen.borrow() {
                    let from = at.map(f64::from_bits);
                    let near = |k: usize| (from[k] - v[k]).abs() <= within;
                    if enough(t) && (0..N).all(near) {
                        if let Some(t) = t.follow(from, v) {
                            return then(&t);
                        }
                    }
                }
            }
            // (From nowhere, only the same voltages will do.)
            let from = self.seen[newer].borrow().as_ref().map(|(at, _)| *at);
            let from = from.map_or(v, |at| at.map(f64::from_bits));
            let moved = (0..N).fold(0.0, |m: f64, k| m.max((from[k] - v[k]).abs()));
            if let Some((from, t)) = find(v, within.min((OTHERS * moved).sqrt())) {
                if let Some(moved) = t.follow(from, v) {
                    self.newer.set(k);
                    *self.seen[k].borrow_mut() = Some((from.map(f64::to_bits), t));
                    return then(&moved);
                }
            }
        }
        // The other one is now the newer one, if it is that, or else the
        // older one makes room for it.
        self.newer.set(k);
        let known = matches!(&*self.seen[k].borrow(), Some((at, t)) if *at == key && enough(t));
        if !known {
            let t = eval(v);
            *self.seen[k].borrow_mut() = Some((key, t));
        }
        let seen = self.seen[k].borrow();
        then(&seen.as_ref().expect("it was just evaluated").1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (Tests of exact voltages follow no tangent.)
    impl Tangent for f64 {
        fn follow(&self, from: [f64; 3], to: [f64; 3]) -> Option<f64> {
            Some(self + 10.0 * (to[0] - from[0]))
        }
    }

    impl Tangent for i32 {
        fn follow(&self, _: [f64; 3], _: [f64; 3]) -> Option<i32> {
            None
        }
    }

    #[test]
    fn a_voltage_close_by_is_on_the_tangent_of_one_that_was_evaluated() {
        let recent = Recent::default();
        recent.allow(1e-3);
        let evaluated = Cell::new(0);
        let ask = |v: f64| {
            let eval = |v: [f64; 3]| {
                evaluated.set(evaluated.get() + 1);
                10.0 * v[0] + v[0] * v[0]
            };
            let t = recent.at([v, 1.0, 2.0], |_| true, eval, |t| *t);
            (t, evaluated.get())
        };
        assert_eq!(ask(0.0), (0.0, 1));
        assert_eq!(ask(1e-3), (1e-2, 1));
        // The steps are from where it was evaluated, not from the last one.
        assert_eq!(ask(2e-3), (2e-2 + 4e-6, 2));
        assert_eq!(ask(2e-3), (2e-2 + 4e-6, 2));
        recent.allow(0.0);
        assert_eq!(ask(1e-3), (1e-2 + 1e-6, 3));
    }

    #[test]
    fn what_another_found_close_by_is_followed_and_remembered() {
        let recent = Recent::default();
        let ask = |v: f64, known: Option<f64>| {
            let find = |_: [f64; 3], _: f64| known.map(|at| ([at, 1.0, 2.0], 10.0 * at));
            recent.at_or_near([v, 1.0, 2.0], |_| true, find, |_| -1.0, |t| *t)
        };
        // Only where tangents are allowed.
        assert_eq!(ask(1.0, Some(1.0)), -1.0);
        recent.allow(0.25);
        assert_eq!(ask(2.25, Some(2.0)), 22.5);
        // From where it was evaluated, not from where it was asked for.
        assert_eq!(ask(1.75, None), 17.5);
        assert_eq!(ask(2.5, None), -1.0);
    }

    #[test]
    fn a_short_move_asks_for_a_nearer_one() {
        let recent = Recent::default();
        recent.allow(1e-5);
        let asked = |v: f64| {
            let asked = Cell::new(f64::NAN);
            let find = |_: [f64; 3], volts: f64| {
                asked.set(volts);
                None
            };
            recent.at_or_near([v, 1.0, 2.0], |_| true, find, |_| 0.0, |_| ());
            asked.get()
        };
        assert_eq!(asked(0.0), 0.0);
        assert_eq!(asked(0.1), 1e-5);
        assert!((asked(0.10004) - 2e-6).abs() < 1e-12);
        assert_eq!(asked(1.0), 1e-5);
    }

    #[test]
    fn the_last_two_voltages_are_not_evaluated_again() {
        let recent = Recent::default();
        let evaluated = Cell::new(0);
        let ask = |v: f64| {
            let eval = |v: [f64; 3]| {
                evaluated.set(evaluated.get() + 1);
                10.0 * v[0]
            };
            let t = recent.at([v, 1.0, 2.0], |_| true, eval, |t| *t);
            assert_eq!(t.to_bits(), (10.0 * v).to_bits());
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
            let eval = |v: [f64; 3]| v[0] + 10.0 * v[1] + 100.0 * v[2];
            recent.at(v, |_| true, eval, |t| *t)
        };
        assert_eq!(sum([1.0, 1.0, 1.0]), 111.0);
        assert_eq!(sum([2.0, 1.0, 1.0]), 112.0);
        assert_eq!(sum([2.0, 2.0, 1.0]), 122.0);
        assert_eq!(sum([2.0, 2.0, 2.0]), 222.0);
    }

    #[test]
    fn what_is_not_enough_is_evaluated_again() {
        let recent = Recent::default();
        let v = [1.0; 3];
        let ask = |least: i32, new: i32| recent.at(v, |t| *t >= least, |_| new, |t| *t);
        assert_eq!(ask(1, 1), 1);
        assert_eq!(ask(2, 5), 5);
        assert_eq!(ask(1, 7), 5);
    }
}
