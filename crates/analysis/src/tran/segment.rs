//! A segment of the transient run: the accepted time points since the last
//! place where a signal may have a corner or jump, which no error estimate
//! may look across.

use super::control::divided_difference;
use super::output::Samples;
use super::ringing::{Middle, Rings};
use crate::circuit::Circuit;
use crate::past::Logs;
use spice_devices::{History, Quantity};

/// The state of the run at an accepted time point.
#[derive(Clone)]
pub(super) struct State {
    pub(super) t: f64,
    /// The solution.
    pub(super) x: Vec<f64>,
    /// Every state variable.
    pub(super) hist: Vec<History>,
    /// The largest magnitude so far of each unknown.
    pub(super) peak: Vec<f64>,
    /// The largest magnitude so far of each state variable.
    pub(super) state_peak: Vec<f64>,
    /// How each state variable rings.
    pub(super) ringing: Rings,
}

impl State {
    /// The start of a run: solution `x`, with the nonlinear devices'
    /// evaluation points `eval`.
    pub(super) fn new(c: &Circuit, x: Vec<f64>, eval: &[f64]) -> State {
        let mut hist = vec![History::default(); c.states.len()];
        for (d, slot) in c.devices.iter().zip(&c.slots) {
            if let Some(r) = d.reactive() {
                r.tran_init(&x, &mut hist[slot.states.clone()]);
            }
        }
        for (d, slot, states) in c.nonlinear() {
            d.accept(&eval[slot], &mut hist[states]);
        }
        let mut state = State {
            t: 0.0,
            peak: vec![0.0; x.len()],
            state_peak: vec![0.0; hist.len()],
            ringing: Rings::new(if c.may_ring { hist.len() } else { 0 }),
            x,
            hist,
        };
        state.raise_peaks();
        state
    }

    /// Take the present values into the largest magnitudes.
    pub(super) fn raise_peaks(&mut self) {
        for (p, v) in self.peak.iter_mut().zip(&self.x) {
            *p = p.max(v.abs());
        }
        for (p, h) in self.state_peak.iter_mut().zip(&self.hist) {
            *p = p.max(h.y.abs());
        }
    }

    fn point(&self) -> Point {
        Point {
            t: self.t,
            y: self.hist.iter().map(|h| h.y).collect(),
            x: self.x.clone(),
        }
    }
}

/// An accepted time point.
pub(super) struct Point {
    pub(super) t: f64,
    /// Each state variable.
    pub(super) y: Vec<f64>,
    /// The solution.
    pub(super) x: Vec<f64>,
}

/// A step that a branch current's interpolation error rejected.
pub(super) struct Rejected {
    /// The current (its unknown).
    pub(super) current: usize,
    pub(super) step: f64,
    pub(super) end: f64,
    /// The current's change over the step.
    pub(super) change: f64,
}

/// The accepted time points of a segment, and what it takes to go back to
/// its start.
pub(super) struct Segment {
    /// The points, oldest first: all of them up to [`KEPT`], then the last
    /// ones.
    points: Vec<Point>,
    start: State,
    /// How many samples and time points of the delayed devices' records
    /// there were at the start.
    samples: usize,
    logged: usize,
    /// The step to compare with when a branch current seems to jump.
    pub(super) rejected: Option<Rejected>,
}

/// The truncation error's estimate uses three points (with the new one,
/// four), and the test for ringing four. Once there are more than three, the
/// method is of second order for good.
const KEPT: usize = 4;

impl Segment {
    /// A segment that starts at `now`, the last point of `samples` and
    /// `logs`.
    pub(super) fn new(now: &State, samples: &Samples, logs: &Logs) -> Segment {
        Segment {
            points: vec![now.point()],
            start: now.clone(),
            samples: samples.len(),
            logged: logs.len(),
            rejected: None,
        }
    }

    /// Add the accepted point `now`.
    pub(super) fn push(&mut self, now: &State) {
        if self.points.len() < KEPT {
            self.points.push(now.point());
            return;
        }
        // (The oldest one's memory serves again.)
        self.points.rotate_left(1);
        let last = &mut self.points[KEPT - 1];
        last.t = now.t;
        last.x.clone_from(&now.x);
        last.y.clear();
        last.y.extend(now.hist.iter().map(|h| h.y));
    }

    /// Forget every point after the first, in `samples` and `logs` too, and
    /// return the state there. Only a segment of at most [`KEPT`] points
    /// still has its first.
    pub(super) fn go_back(&mut self, samples: &mut Samples, logs: &mut Logs) -> State {
        self.points.truncate(1);
        samples.truncate(self.samples);
        logs.truncate(self.logged);
        self.start.clone()
    }

    /// Take the segment's last four points into how each state rings, once
    /// there are four. `known` has the divided differences of those of the
    /// `states` that are tracked, if they are known.
    pub(super) fn track_ringing(&self, now: &mut State, states: &[Quantity], known: &[f64]) {
        let [a, b, c, d] = &self.points[..] else {
            return;
        };
        if now.ringing.is_empty() {
            return;
        }
        let t = [d.t, c.t, b.t, a.t];
        let middle = Middle::new(c.t - b.t);
        let peak = &now.state_peak;
        let change = |j: usize| {
            let difference = match known.get(j) {
                _ if states[j] == Quantity::Kept => return None,
                Some(&d) if states[j].is_tracked() => d,
                _ => divided_difference(&t, &[d.y[j], c.y[j], b.y[j], a.y[j]]),
            };
            Some((c.y[j] - b.y[j], difference, peak[j]))
        };
        now.ringing.add(&middle, change, &mut now.hist);
    }

    /// How many points it has, at most [`KEPT`].
    pub(super) fn len(&self) -> usize {
        self.points.len()
    }

    pub(super) fn newest_first(&self) -> impl Iterator<Item = &Point> {
        self.points.iter().rev()
    }

    /// The last two points, the older one first.
    pub(super) fn last_two(&self) -> Option<[&Point; 2]> {
        match &self.points[..] {
            [.., a, b] => Some([a, b]),
            _ => None,
        }
    }

    /// The length of the first step. (There must have been one.)
    pub(super) fn first_step(&self) -> f64 {
        self.points[1].t - self.points[0].t
    }

    /// The times and values of a signal, newest first: `new` at `t`, then
    /// what `value` gives at each point.
    pub(super) fn points<'a>(
        &'a self,
        t: f64,
        new: f64,
        value: impl Fn(&Point) -> f64 + 'a,
    ) -> impl Iterator<Item = (f64, f64)> + 'a {
        let old = self.newest_first().map(move |p| (p.t, value(p)));
        std::iter::once((t, new)).chain(old)
    }
}
