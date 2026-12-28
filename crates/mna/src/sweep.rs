//! Triangular solves in an order that the processor can overlap.
//!
//! Eliminating in the order of the factorization follows one chain of the
//! circuit from end to end, then the next. Every value on a chain waits for
//! the one before it, and the processor with it. A [`Sweep`] takes the steps
//! of many chains side by side instead: those that wait for nothing first,
//! then those that wait only for these, and so on. Each value is still the
//! same sum, added up in the same order, so it is the same to the bit.

use crate::extended::Scalar;

/// How many consecutive steps are reordered among themselves. Enough to have
/// independent ones, and few enough to stay in the fastest memory.
const WINDOW: usize = 1024;

/// One triangular solve: for each step `s` with entries, in an order that
/// respects what waits for what, `y[s] -= value * y[from]` for every entry.
#[derive(Debug, Clone, Default)]
pub(crate) struct Sweep {
    /// Each step that has entries, and the end of those in `entries` (they
    /// start where the last step's end).
    steps: Vec<(u32, u32)>,
    /// The step an entry takes from, and where its value is.
    entries: Vec<(u32, u32)>,
}

impl Sweep {
    /// The solve of `n` steps that `entries` make up, as `(step, from, index of
    /// the value)`, in the order a step's own are to be subtracted. A step takes
    /// from earlier ones only, or with `backwards` from later ones only.
    pub fn new(
        n: usize,
        backwards: bool,
        entries: impl Iterator<Item = (usize, usize, usize)> + Clone,
    ) -> Sweep {
        let index = |k: usize| u32::try_from(k).expect("a sweep is of a small factor");
        // The entries step by step.
        let mut ptr = vec![0; n + 1];
        for (s, _, _) in entries.clone() {
            ptr[s + 1] += 1;
        }
        for s in 0..n {
            ptr[s + 1] += ptr[s];
        }
        let mut next = ptr.clone();
        let mut by_step = vec![(0, 0); ptr[n]];
        for (s, from, at) in entries {
            by_step[next[s]] = (index(from), index(at));
            next[s] += 1;
        }

        let order: Vec<usize> = if backwards {
            (0..n).rev().collect()
        } else {
            (0..n).collect()
        };
        let mut sweep = Sweep::default();
        // How many steps of its window a step waits for, one after another.
        let mut depth = vec![0_u32; n];
        for window in order.chunks(WINDOW) {
            let mut steps = Vec::new();
            for &s in window {
                let from = &by_step[ptr[s]..ptr[s + 1]];
                let deepest = from.iter().map(|&(k, _)| depth[k as usize]).max();
                if let Some(d) = deepest {
                    depth[s] = d + 1;
                    steps.push(s);
                }
            }
            steps.sort_by_key(|&s| depth[s]);
            for &s in &steps {
                sweep.entries.extend(&by_step[ptr[s]..ptr[s + 1]]);
                sweep.steps.push((index(s), index(sweep.entries.len())));
            }
            for &s in &steps {
                depth[s] = 0;
            }
        }
        sweep
    }

    /// Subtract each step's entries from `y`.
    pub fn subtract<T: Scalar>(&self, vals: &[T], y: &mut [T]) {
        for (s, entries) in self.steps() {
            let mut left = y[s];
            for &(from, at) in entries {
                left -= vals[at as usize] * y[from as usize];
            }
            y[s] = left;
        }
    }

    /// The same where each step is then divided by its `diagonal`, and what the
    /// others take from it is the quotient. Returns the quotients.
    pub fn divide<T: Scalar>(&self, vals: &[T], y: &[T], diagonal: &[T]) -> Vec<T> {
        let mut z: Vec<T> = y.iter().zip(diagonal).map(|(&y, &d)| y / d).collect();
        for (s, entries) in self.steps() {
            let mut left = y[s];
            for &(from, at) in entries {
                left -= vals[at as usize] * z[from as usize];
            }
            z[s] = left / diagonal[s];
        }
        z
    }

    #[inline(always)]
    fn steps(&self) -> impl Iterator<Item = (usize, &[(u32, u32)])> + '_ {
        let mut start = 0;
        self.steps.iter().map(move |&(s, end)| {
            let range = std::mem::replace(&mut start, end as usize)..end as usize;
            (s as usize, &self.entries[range])
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Entries of a strictly lower (or upper) triangle over several windows:
    /// chains, steps that wait for nothing, and steps that take from others in
    /// their own window and in earlier ones, in no particular order.
    fn triangle(n: usize, backwards: bool) -> Vec<(usize, usize, usize)> {
        let mut entries = Vec::new();
        let mut random = 1_u64;
        for s in 0..n {
            for near in [true, true, false] {
                random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
                let pick = (random >> 33) as usize;
                if s == 0 || pick.is_multiple_of(3) {
                    continue;
                }
                let back = 1 + (pick / 3) % if near { s.min(5) } else { s };
                let (step, from) = match backwards {
                    false => (s, s - back),
                    true => (n - 1 - s, n - 1 - s + back),
                };
                entries.push((step, from, entries.len()));
            }
        }
        entries
    }

    #[test]
    fn a_sweep_is_the_solve_in_order_to_the_bit() {
        let n = 3 * WINDOW + 100;
        let value = |k: usize| ((k * 37 % 101) as f64 - 50.3) / 97.0;
        for backwards in [false, true] {
            let entries = triangle(n, backwards);
            let vals: Vec<f64> = (0..entries.len()).map(value).collect();
            let y: Vec<f64> = (0..n).map(|s| value(s + 7)).collect();
            let diagonal: Vec<f64> = (0..n).map(|s| 1.0 + value(s + 3).abs()).collect();
            let sweep = Sweep::new(n, backwards, entries.iter().copied());

            let mut order: Vec<usize> = (0..n).collect();
            if backwards {
                order.reverse();
            }
            let (mut subtracted, mut divided) = (y.clone(), vec![0.0; n]);
            for s in order {
                let mut left = y[s];
                for &(_, from, at) in entries.iter().filter(|e| e.0 == s) {
                    subtracted[s] -= vals[at] * subtracted[from];
                    left -= vals[at] * divided[from];
                }
                divided[s] = left / diagonal[s];
            }

            let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            let mut swept = y.clone();
            sweep.subtract(&vals, &mut swept);
            assert_eq!(bits(&swept), bits(&subtracted));
            assert_eq!(bits(&sweep.divide(&vals, &y, &diagonal)), bits(&divided));
        }
    }
}
