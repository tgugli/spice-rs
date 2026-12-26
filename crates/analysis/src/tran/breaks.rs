//! The breakpoints of a transient run: the times that a step must end at.

use crate::circuit::Circuit;
use crate::SimError;
use spice_devices::{Corner, Tran};
use std::iter::Peekable;

/// The breakpoints, and how far the run has come through them.
pub(super) struct Breakpoints {
    /// Every breakpoint, ascending. The last is the end of the run.
    times: Vec<f64>,
    /// The index of the next one.
    next: usize,
    /// The last one passed, or 0.
    last: f64,
    /// What the devices say about their breakpoints, for those to come.
    corners: Peekable<std::vec::IntoIter<Corner>>,
    /// Breakpoints closer together than this are one.
    apart: f64,
}

impl Breakpoints {
    /// Every device's breakpoints in `tran`, whose steps are at least
    /// `h_min` long.
    pub(super) fn new(c: &Circuit, tran: &Tran, h_min: f64) -> Result<Breakpoints, SimError> {
        let mut times: Vec<f64> = Vec::new();
        let mut corners: Vec<Corner> = Vec::new();
        for d in &c.devices {
            times.extend(d.breakpoints(tran)?);
            corners.extend(d.corners(tran)?);
        }
        corners.sort_by(|a, b| a.t.total_cmp(&b.t));
        times.push(tran.tstop);
        times.sort_by(f64::total_cmp);
        // Corners too close together to step between are one corner: after a
        // breakpoint the first step is a tenth of the gap to the next, which
        // must not be below the minimum step. (Corners meant to coincide can
        // come out an ulp or so apart from different devices' arithmetic.)
        let apart = 10.0 * h_min;
        times.dedup_by(|later, earlier| *later - *earlier < apart);
        if let Some(last) = times.last_mut() {
            *last = tran.tstop;
        }
        Ok(Breakpoints {
            times,
            next: 0,
            last: 0.0,
            corners: corners.into_iter().peekable(),
            apart,
        })
    }

    /// The next breakpoint, if the run isn't over.
    pub(super) fn next(&self) -> Option<f64> {
        self.times.get(self.next).copied()
    }

    /// The gap between the breakpoints around the present time, of which
    /// `next` is the next.
    pub(super) fn gap(&self, next: f64) -> f64 {
        next - self.last
    }

    /// The least length of a first step after a breakpoint.
    pub(super) fn apart(&self) -> f64 {
        self.apart
    }

    /// Add breakpoints at `times`, except where there is one close by (which
    /// includes the end of the run) or the run ends before.
    pub(super) fn add(&mut self, times: Vec<f64>) {
        for t in times {
            let k = self.times.partition_point(|&b| b < t);
            let near = |b: Option<&f64>| b.is_some_and(|b| (b - t).abs() < self.apart);
            let before = k.checked_sub(1).and_then(|k| self.times.get(k));
            if k < self.times.len() && !near(before) && !near(self.times.get(k)) {
                self.times.insert(k, t);
            }
        }
    }

    /// Pass the next breakpoint, at `t`. Returns whether a source jumps
    /// there, and the longest first step the sources ask for after it.
    pub(super) fn pass(&mut self, t: f64) -> (bool, f64) {
        self.last = t;
        self.next += 1;
        // The corners this breakpoint stands for include those merged into
        // it, which are later.
        let (mut jump, mut first_step) = (false, f64::INFINITY);
        while let Some(k) = self.corners.next_if(|k| k.t < t + self.apart) {
            jump |= k.jump;
            first_step = first_step.min(k.first_step);
        }
        (jump, first_step)
    }
}
