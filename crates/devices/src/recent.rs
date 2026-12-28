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
