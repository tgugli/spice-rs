//! What a transistor's model gave at the last voltages it was asked about.

use std::cell::{Cell, RefCell};

/// The bits of `vgs`, `vds` and `vbs`, and what the model gave there.
type Evaluated<T> = Option<([u64; 3], T)>;

/// What a model gave at the last two voltages it was asked about.
///
/// A Newton iteration works at two: it linearizes at one and checks the
/// equations at the next, where the iteration after it linearizes. The step
/// limiting goes back to the first, and the truncation error and the accepted
/// step ask for the second again. A model depends on nothing but the
/// voltages, so the answer is the same to the bit.
pub(crate) struct Recent<T> {
    seen: [RefCell<Evaluated<T>>; 2],
    /// Which of `seen` was asked about last.
    newer: Cell<usize>,
}

impl<T> Default for Recent<T> {
    fn default() -> Recent<T> {
        Recent {
            seen: [RefCell::new(None), RefCell::new(None)],
            newer: Cell::new(0),
        }
    }
}

impl<T> Recent<T> {
    /// What `then` makes of `eval(v)`, which is evaluated only if `v` isn't
    /// one of the last two voltages, or if what is known there isn't `enough`.
    #[inline]
    pub fn at<R>(
        &self,
        v: [f64; 3],
        enough: impl Fn(&T) -> bool,
        eval: impl FnOnce([f64; 3]) -> T,
        then: impl FnOnce(&T) -> R,
    ) -> R {
        // To the bit: 0 and -0, which are equal, can give different signs.
        let key = v.map(f64::to_bits);
        let newer = self.newer.get();
        let is_at = |k: usize| matches!(&*self.seen[k].borrow(), Some((at, _)) if *at == key);
        let k = if is_at(newer) { newer } else { 1 - newer };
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
