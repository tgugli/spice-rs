//! Finds the states that ring, and how, so that the integration formula can
//! take out its phase lag.
//!
//! The trapezoidal rule follows a ringing at `w` rad/s with a lag of
//! `(w h)^3 / 12` radians a step of `h` (Gear's is four times that). No step's
//! error is large, but nothing damps the lag, so it adds up for as long as
//! the circuit rings: in proportion to its Q, or without end in an
//! oscillator.
//!
//! The lag is the formula's leading error, `k h^2 y'''`. A formula that takes
//! `y'''` from the points before it has a higher order, and none of those is
//! stable for every circuit that is: in a circuit with little loss, something
//! far too fast and too small to see would grow until it ruins the result. So
//! this predicts `y'''` from what the state is known to be doing instead. A
//! sum of two sinusoids has
//!
//! `y''' = a y' + b z`, where `z'' = y'` and `z` has no constant part,
//!
//! with constant `a` and `b` (one sinusoid has `a = -w^2`, `b = 0`). The first
//! term only scales the derivative, as if the capacitance were a little
//! smaller, and the second acts as a very large inductance in parallel: with
//! constant `a` and `b` neither adds energy to a ringing or takes any out.
//!
//! `a` and `b` are a least-squares fit, for each state on its own, as parts of
//! a circuit ring at their own frequencies. A state with more than two gets
//! the best that two terms can do. They are held from one fit to the next:
//! when they followed the state from step to step, the lossless circuits
//! tried slowly gained energy. What doesn't go back and forth, or fits badly
//! (a decay, an edge, a ramp), is integrated as it is.
//!
//! The step control doesn't count on any of this: it judges each step by the
//! formula's error without the correction.

use spice_devices::{History, Method};

/// The turns (changes of direction) of a state before its first fit: two
/// periods. (After one, the step control took up to 7% more steps on switching
/// logic, which overshoots but doesn't ring.)
const FIRST_FIT: u32 = 4;
/// The fewest steps from one turn to the next. A state that turns sooner is
/// not followed but jitters from step to step, as the trapezoidal rule can.
const MIN_STEPS: u32 = 6;
/// The least that a state changes from one turn to the next, relative to its
/// largest magnitude: what the error control allows a step to be off by
/// (`LTE_RELTOL`). Of a state that is as good as still, rounding errors and
/// their echoes turn now and then too, and a fit to those says nothing about
/// what it does next. (When such fits were used, they pushed the ends of a
/// wire 0.8 mV past the 1.8 V supply that nothing else took them above.)
const MIN_SWING: f64 = 1e-6;
/// The most turns between two fits. The first few follow each other closely:
/// they are the ones that the integrals' start still spoils.
const FIT_GAP: u32 = 8;
/// How much of what one fit saw counts in the next. A decaying state's past is
/// larger than its present, but its frequencies are the same.
const KEEP: f64 = 0.8;
/// The part of `y'''` (of its mean square) that a fit must explain to be used.
const MIN_FIT: f64 = 0.5;
/// A state has stopped ringing when it hasn't turned for this many radians at
/// its last frequency. (A sinusoid turns every pi.)
const QUIET: f64 = 5.0;
/// The rate at which the integrals of a state forget its constant part,
/// relative to its frequency, once it has turned many times. (At twice this
/// the lossless circuits tried gained a few times more energy.) One over the
/// number of turns is added to it, to forget the start sooner.
const LEAK: f64 = 0.05;
/// Added to the mean square of `z` in the fit, relative to it: for a single
/// sinusoid `z` is a multiple of `y'`, and any mix of the two would fit.
const RIDGE: f64 = 1e-4;
/// The largest `|a| h^2` that is corrected: half a radian a step. (The error
/// control lets a step be longer only where the ringing is tiny.)
const MAX_ANGLE2: f64 = 0.25;

/// Sums over the accepted steps: `p` is `y'`, `z` as above, `d` is `y'''`, and
/// `u` is `y` without its constant part.
#[derive(Clone, Copy, Default)]
struct Sums {
    pp: f64,
    pz: f64,
    zz: f64,
    pd: f64,
    zd: f64,
    dd: f64,
    uu: f64,
}

/// The interval that a state's last four points are taken to be about: the
/// middle one of three.
pub(super) struct Middle {
    h: f64,
    /// How much it counts: the interval, and its cube on each factor, which is
    /// what `y'''` changes `y` by. That keeps the rounding error of the very
    /// short steps after a corner out of the sums.
    weight: f64,
}

impl Middle {
    pub(super) fn new(h: f64) -> Middle {
        Middle {
            h,
            weight: h.powi(7),
        }
    }
}

/// How a state rings.
#[derive(Clone, Copy, Default)]
struct Ringing {
    sums: Sums,
    /// `y` without its constant part, and its first and second integrals, as
    /// of the last point but one. All three forget at the rate `leak`, 1/s.
    u: f64,
    z: f64,
    zz: f64,
    leak: f64,
    /// The state's frequency, rad/s, as of the last turn. Zero before it.
    w: f64,
    rising: bool,
    turns: u32,
    /// The turn of the next fit.
    next_fit: u32,
    /// Steps since the state last changed direction, and its change over them.
    steps: u32,
    swing: f64,
    /// Radians since the last turn.
    since: f64,
    /// The fit. Both zero if there is none.
    a: f64,
    b: f64,
}

/// How every state of a circuit rings.
#[derive(Clone, Default)]
pub(super) struct Rings {
    /// Each state. Empty if the circuit can't ring.
    each: Vec<Ringing>,
    /// The states that have a fit: the only ones whose history is corrected.
    fitted: Vec<usize>,
}

impl Rings {
    pub(super) fn new(states: usize) -> Rings {
        Rings {
            each: vec![Ringing::default(); states],
            fitted: Vec::new(),
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.each.is_empty()
    }

    /// Set the corrections in the states' history `hist` for a step of `h` by
    /// `method`.
    pub(super) fn correct(&self, method: Method, h: f64, hist: &mut [History]) {
        for &j in &self.fitted {
            self.each[j].correct(method, h, &mut hist[j]);
        }
    }

    /// Take in the last four points of every state that `change` gives
    /// something for: what [`Ringing::add`] needs of it. `hist` is no longer
    /// corrected where that ends a fit.
    pub(super) fn add(
        &mut self,
        middle: &Middle,
        change: impl Fn(usize) -> Option<(f64, f64, f64)>,
        hist: &mut [History],
    ) {
        for j in self.fitted.drain(..) {
            (hist[j].lag, hist[j].shift) = (0.0, 0.0);
        }
        for (j, r) in self.each.iter_mut().enumerate() {
            let Some((dy, difference, peak)) = change(j) else {
                continue;
            };
            r.add(middle, dy, difference, peak);
            if (r.a, r.b) != (0.0, 0.0) {
                self.fitted.push(j);
            }
        }
    }
}

impl Ringing {
    /// Take in the state's last four points: its change `dy` over the middle
    /// one of the three intervals, where the four points give `y'''`, and
    /// their divided difference. `peak` is its largest magnitude so far.
    fn add(&mut self, middle: &Middle, dy: f64, difference: f64, peak: f64) {
        let &Middle { h, weight } = middle;
        let d = 6.0 * difference;
        let p = dy / h;
        // u' = y' - leak u, z' = u - leak z, zz' = z - leak zz, by the
        // trapezoidal rule.
        let e = self.leak * h / 2.0;
        let next = |old: f64, rise: f64| (old * (1.0 - e) + rise) / (1.0 + e);
        let u = next(self.u, dy);
        let z = next(self.z, h * (self.u + u) / 2.0);
        let zz = next(self.zz, h * (self.z + z) / 2.0);
        let mid_u = (self.u + u) / 2.0;
        let mid_z = (self.z + z) / 2.0 + self.leak * (self.zz + zz);
        (self.u, self.z, self.zz) = (u, z, zz);

        let s = &mut self.sums;
        s.pp += weight * p * p;
        s.pz += weight * p * mid_z;
        s.zz += weight * mid_z * mid_z;
        s.pd += weight * p * d;
        s.zd += weight * mid_z * d;
        s.dd += weight * d * d;
        s.uu += weight * mid_u * mid_u;

        self.steps += 1;
        self.since += self.w * h;
        if self.since > QUIET {
            *self = Ringing {
                rising: dy > 0.0,
                ..Ringing::default()
            };
        } else if (dy > 0.0) != self.rising {
            self.rising = !self.rising;
            if self.steps >= MIN_STEPS && self.swing.abs() > MIN_SWING * peak {
                self.since = 0.0;
                self.turn();
            }
            self.steps = 0;
            self.swing = 0.0;
        }
        self.swing += dy;
    }

    /// The state has changed direction.
    fn turn(&mut self) {
        self.turns += 1;
        if self.turns < FIRST_FIT {
            self.find_frequency();
        } else if self.turns >= self.next_fit {
            self.find_frequency();
            self.fit();
            self.next_fit = self.turns + (self.turns / 4).clamp(1, FIT_GAP);
        }
    }

    fn find_frequency(&mut self) {
        let w = (self.sums.pp / self.sums.uu).sqrt();
        self.w = if w.is_finite() { w } else { 0.0 };
        self.leak = (LEAK + 1.0 / f64::from(self.turns)) * self.w;
    }

    fn fit(&mut self) {
        let Sums {
            pp, pz, pd, zd, dd, ..
        } = self.sums;
        let zz = self.sums.zz * (1.0 + RIDGE);
        let det = pp * zz - pz * pz;
        let a = (pd * zz - zd * pz) / det;
        let b = (zd * pp - pd * pz) / det;
        // (Not finite where the sums underflow: a state that hardly moves.)
        let explained = (a * pd + b * zd) / dd;
        (self.a, self.b) = if a.is_finite() && b.is_finite() && explained > MIN_FIT {
            (a, b)
        } else {
            (0.0, 0.0)
        };
        let s = &mut self.sums;
        for sum in [
            &mut s.pp, &mut s.pz, &mut s.zz, &mut s.pd, &mut s.zd, &mut s.dd, &mut s.uu,
        ] {
            *sum *= KEEP;
        }
    }

    /// Set the correction in the state's history `hist` for a step of `h` by
    /// `method`.
    fn correct(&self, method: Method, h: f64, hist: &mut History) {
        (hist.lag, hist.shift) = (0.0, 0.0);
        if (self.a, self.b) == (0.0, 0.0) || (self.a * h * h).abs() > MAX_ANGLE2 {
            return;
        }
        // The formula makes the derivative too large by `-k h^2 y'''`, with
        // `y'''` at the middle of the step for the trapezoidal rule and at
        // its end for Gear's: this many steps after the point `z` is from
        // (taking the last step to have been as long as this one).
        let (k, ahead) = match method {
            Method::BackwardEuler => return,
            Method::Trapezoidal => (1.0 / 12.0, 1.5),
            Method::Gear2 { ratio } => ((1.0 + 1.0 / ratio) / 6.0, 2.0),
        };
        let slope = self.u + self.leak * self.z;
        let z = self.z + 2.0 * self.leak * self.zz + ahead * h * slope;
        hist.lag = -k * h * h * self.a;
        hist.shift = k * h * h * self.b * z;
    }
}

#[cfg(test)]
mod tests {
    use super::super::control::divided_difference;
    use super::*;

    /// The corrections for a step of `h` from each of the `steps` last points
    /// `t` of a run of steps of `h` along `y` up to `end`.
    fn corrected(
        y: impl Fn(f64) -> f64,
        h: f64,
        end: f64,
        steps: usize,
        method: Method,
    ) -> Vec<(f64, History)> {
        let mut ringing = Ringing::default();
        let at = |k: usize| k as f64 * h;
        let last = (end / h) as usize;
        let mut out = Vec::new();
        for k in 3..=last {
            let t = [at(k), at(k - 1), at(k - 2), at(k - 3)];
            let v = t.map(&y);
            ringing.add(
                &Middle::new(t[1] - t[2]),
                v[1] - v[2],
                divided_difference(&t, &v),
                t.map(|t| y(t).abs()).into_iter().fold(0.0, f64::max),
            );
            if k + steps > last {
                let mut hist = History::default();
                ringing.correct(method, h, &mut hist);
                out.push((at(k), hist));
            }
        }
        out
    }

    #[test]
    fn a_sum_of_two_sinusoids_is_followed_to_higher_order() {
        // The formula's derivative, corrected, against the exact one, on an
        // offset and two frequencies.
        let y = |t: f64| 3.0 + (2.0 * t).sin() + 0.4 * (5.0 * t + 1.0).cos();
        let dy = |t: f64| 2.0 * (2.0 * t).cos() - 2.0 * (5.0 * t + 1.0).sin();
        let h = 0.01;
        for method in [Method::Trapezoidal, Method::Gear2 { ratio: 1.0 }] {
            let (mut plain, mut better) = (0.0f64, 0.0f64);
            for (t, hist) in corrected(y, h, 400.0, 400, method) {
                // What the formula makes of the derivative, and what it is a
                // formula for.
                let (rough, want) = match method {
                    Method::Trapezoidal => ((y(t + h) - y(t)) / h, (dy(t) + dy(t + h)) / 2.0),
                    _ => (
                        (1.5 * y(t + h) - 2.0 * y(t) + 0.5 * y(t - h)) / h,
                        dy(t + h),
                    ),
                };
                plain = plain.max((rough - want).abs());
                better = better.max((rough * (1.0 - hist.lag) + hist.shift - want).abs());
            }
            assert!(better < 0.1 * plain, "{method:?}: {plain:e} -> {better:e}");
        }
    }

    #[test]
    fn what_does_not_ring_is_left_alone() {
        let decay = |t: f64| (-t).exp();
        let ramp = |t: f64| 2.0 * t;
        let triangle = |t: f64| (t.rem_euclid(2.0) - 1.0).abs();
        let still = |_: f64| 1.0;
        let after_ringing = |t: f64| if t < 20.0 { t.sin() } else { 20f64.sin() };
        let signals: [&dyn Fn(f64) -> f64; 5] = [&decay, &ramp, &triangle, &still, &after_ringing];
        for (k, y) in signals.into_iter().enumerate() {
            for (t, hist) in corrected(y, 0.01, 40.0, 1000, Method::Trapezoidal) {
                assert_eq!((hist.lag, hist.shift), (0.0, 0.0), "signal {k} at {t}");
            }
        }
    }

    #[test]
    fn the_noise_on_a_still_state_is_not_a_ringing() {
        // Whether or not the state moves later on. What is as large as the error
        // control can tell is one.
        let correction = |size: f64, edge: f64| {
            let y = |t: f64| 1.8 + size * t.sin() - edge * (t - 39.0).max(0.0);
            let points = corrected(y, 0.01, 40.0, 1000, Method::Trapezoidal);
            points
                .iter()
                .fold(0.0, |most, (_, h)| h.lag.abs().max(h.shift.abs()).max(most))
        };
        for edge in [0.0, 1.0] {
            for size in [1e-13, 1e-10, 5e-7] {
                assert_eq!(correction(size, edge), 0.0, "{size:e}, {edge}");
            }
        }
        assert!(correction(1e-5, 0.0) > 0.0);
    }

    #[test]
    fn backward_euler_and_long_steps_are_not_corrected() {
        let correction = |h: f64, method| {
            let (_, hist) = corrected(f64::sin, h, 40.0, 1, method)[0];
            (hist.lag, hist.shift)
        };
        assert_eq!(correction(0.01, Method::BackwardEuler), (0.0, 0.0));
        assert_eq!(correction(0.6, Method::Trapezoidal), (0.0, 0.0));
        let (lag, _) = correction(0.1, Method::Trapezoidal);
        assert!((lag - 0.01 / 12.0).abs() < 1e-5, "{lag}");
    }
}
