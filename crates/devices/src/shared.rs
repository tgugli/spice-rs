//! What a model gave at the voltages that any of the transistors that are the
//! same was evaluated at, for a model that takes much longer to evaluate than
//! to look up.

use std::cell::RefCell;

/// The width of the cells that the voltages are sorted into, V. A voltage is
/// looked for in each cell that it is close enough to, which for one much
/// closer than this is usually only its own.
const CELL: f64 = 160e-6;
/// How many evaluations a set of the table holds.
const WAYS: usize = 4;
/// How often each transistor looks, on average, before it is judged whether
/// that pays. (A time step takes about one new evaluation for each.)
const TRIAL: usize = 8;
/// How often each goes without looking after it didn't.
const REST: usize = 56;
/// It pays if at least one in this many is found. Looking for one and keeping
/// it takes about a tenth of the time of an evaluation, and starting from
/// another transistor's takes a few more time steps than from its own.
const WORTH: usize = 3;

/// The evaluations of the transistors that are the same.
///
/// There is room for about one evaluation of each, so an old one soon makes
/// room for a new one, and the memory doesn't grow over a run. Whatever is
/// found is a real evaluation, however old: a model depends on nothing but the
/// voltages.
pub(crate) struct Shared<T>(RefCell<Table<T>>);

struct Table<T> {
    /// `WAYS` for each set: the voltages (NaN for none), and what the model
    /// gave there.
    at: Vec<[f64; 3]>,
    what: Vec<Option<T>>,
    /// The next of each set to make room.
    next: Vec<u8>,
    /// How many looked, and how many of them found one, since this trial or
    /// rest began.
    asked: usize,
    found: usize,
    resting: bool,
}

impl<T> Default for Shared<T> {
    fn default() -> Shared<T> {
        Shared(RefCell::new(Table {
            at: Vec::new(),
            what: Vec::new(),
            next: Vec::new(),
            asked: 0,
            found: 0,
            resting: false,
        }))
    }
}

impl<T: Copy> Shared<T> {
    /// Forget everything.
    pub fn clear(&self) {
        *self.0.borrow_mut() = Shared::default().0.into_inner();
    }

    /// The evaluation nearest to `v` with every voltage within `volts` of it
    /// that `will_do`, given where it was made, and where that is. `sharers` is
    /// how many transistors there are.
    pub fn find(
        &self,
        v: [f64; 3],
        volts: f64,
        sharers: usize,
        will_do: impl Fn([f64; 3], &T) -> bool,
    ) -> Option<([f64; 3], T)> {
        let mut table = self.0.borrow_mut();
        if !table.looks(sharers) {
            return None;
        }
        let found = table.nearest(v, volts, will_do)?;
        table.found += 1;
        Some(found)
    }

    /// Keep that the model gave `t` at `v`.
    pub fn keep(&self, v: [f64; 3], t: T, sharers: usize) {
        self.0.borrow_mut().keep(v, t, sharers);
    }
}

impl<T: Copy> Table<T> {
    /// Count one that looks, and say whether it should.
    fn looks(&mut self, sharers: usize) -> bool {
        let turn = if self.resting { REST } else { TRIAL };
        if self.asked >= turn * sharers {
            self.resting = !self.resting && self.found * WORTH < self.asked;
            (self.asked, self.found) = (0, 0);
        }
        self.asked += 1;
        !self.resting
    }

    /// Where the set for a cell starts in `at` and `what`.
    fn set(&self, cell: [i64; 3]) -> usize {
        let mix =
            |h: u64, c: i64| (h.rotate_left(23) ^ c as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let hash = cell.into_iter().fold(0, mix);
        // (The number of sets is a power of two.)
        ((hash >> 32) as usize & (self.next.len() - 1)) * WAYS
    }

    fn nearest(
        &self,
        v: [f64; 3],
        volts: f64,
        will_do: impl Fn([f64; 3], &T) -> bool,
    ) -> Option<([f64; 3], T)> {
        if self.next.is_empty() {
            return None;
        }
        let [a, b, c] = v.map(|v| cell(v - volts)..=cell(v + volts));
        let mut best = None;
        let mut nearest = volts;
        for a in a {
            for b in b.clone() {
                for c in c.clone() {
                    let set = self.set([a, b, c]);
                    for i in set..set + WAYS {
                        let off = |k: usize| (self.at[i][k] - v[k]).abs();
                        // (Not so for NaN.)
                        let near = (0..3).all(|k| off(k) <= nearest);
                        if near && self.what[i].is_some_and(|t| will_do(self.at[i], &t)) {
                            nearest = off(0).max(off(1)).max(off(2));
                            best = Some(i);
                        }
                    }
                }
            }
        }
        best.and_then(|i| Some((self.at[i], self.what[i]?)))
    }

    fn keep(&mut self, v: [f64; 3], t: T, sharers: usize) {
        if self.resting {
            return;
        }
        if self.next.is_empty() {
            let sets = sharers.div_ceil(WAYS).next_power_of_two();
            self.at = vec![[f64::NAN; 3]; sets * WAYS];
            self.what = vec![None; sets * WAYS];
            self.next = vec![0; sets];
        }
        let set = self.set(v.map(cell));
        let next = &mut self.next[set / WAYS];
        let i = set + usize::from(*next);
        *next = (*next + 1) % WAYS as u8;
        (self.at[i], self.what[i]) = (v, Some(t));
    }
}

/// The cell of a voltage.
fn cell(v: f64) -> i64 {
    (v / CELL).floor() as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    const NEAR: f64 = 1e-5;

    fn find(shared: &Shared<i32>, v: [f64; 3]) -> Option<([f64; 3], i32)> {
        shared.find(v, NEAR, 100, |_, _| true)
    }

    #[test]
    fn finds_what_is_near_in_every_voltage() {
        let shared = Shared::default();
        assert_eq!(find(&shared, [0.0; 3]), None);
        // At the corner of a cell, so that its neighbours are in others.
        let at = [0.0, 100.0 * CELL, -CELL];
        shared.keep(at, 7, 100);
        for k in 0..3 {
            for (off, near) in [(0.9, true), (-0.9, true), (1.1, false), (-1.1, false)] {
                let mut v = at.map(|v| v - 0.5 * NEAR);
                v[k] = at[k] + off * NEAR;
                assert_eq!(find(&shared, v), near.then_some((at, 7)), "{k} {off}");
            }
        }
        shared.clear();
        assert_eq!(find(&shared, at), None);
    }

    #[test]
    fn finds_the_nearest_that_will_do() {
        let shared = Shared::default();
        for (k, v) in [0.0, 6e-6, 9e-6].into_iter().enumerate() {
            shared.keep([v, 1.0, 1.0], k as i32, 100);
        }
        let at = |v: f64| find(&shared, [v, 1.0, 1.0]).map(|(_, k)| k);
        assert_eq!([0.0, 2e-6, 5e-6, 8e-6].map(at), [0, 0, 1, 2].map(Some));
        let odd = |_: [f64; 3], k: &i32| k % 2 == 1;
        let found = shared.find([8e-6, 1.0, 1.0], NEAR, 100, odd);
        assert_eq!(found, Some(([6e-6, 1.0, 1.0], 1)));
        assert_eq!(shared.find([-5e-6, 1.0, 1.0], NEAR, 100, odd), None);
    }

    #[test]
    fn keeps_about_one_for_each() {
        let shared = Shared::default();
        for k in 0..10_000 {
            shared.keep([f64::from(k), 0.0, 0.0], k, 100);
        }
        assert_eq!(shared.0.borrow().at.len(), 128);
        assert_eq!(find(&shared, [9999.0, 0.0, 0.0]).unwrap().1, 9999);
    }

    #[test]
    fn looks_less_often_where_little_is_found() {
        // How many of `n` look, if every `every`th is found.
        let looked = |every: i32, n: i32| {
            let shared = Shared::default();
            let mut looked = 0;
            for k in 0..n {
                let v = [f64::from(if k % every == 0 { 0 } else { k }), 0.0, 0.0];
                if k % every == 0 {
                    shared.keep([0.0; 3], 0, 10);
                }
                shared.find(v, NEAR, 10, |_, _| true);
                looked += i32::from(!shared.0.borrow().resting);
            }
            looked
        };
        assert_eq!(looked(2, 6400), 6400);
        assert_eq!(looked(5, 6400), 800);
    }
}
