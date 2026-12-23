//! What the devices with a delay ([`spice_devices::Delayed`], transmission
//! lines) recorded over a transient run, and the corners that come back out
//! of them later.

use crate::circuit::Circuit;
use spice_devices::{DeviceError, History, Lin, Past, Step};

/// A corner in a signal comes back out of a delay as a breakpoint if it
/// moves the signal by more than this in one full step, relative to the
/// signal's largest magnitude so far. (The interpolation check deals with
/// smaller ones, which a step can pass over.)
const ECHO_RELTOL: f64 = 1e-4;

/// What one delayed device recorded.
struct Log {
    /// The device's index in the circuit.
    device: usize,
    delay: f64,
    /// Its quantities at each time point, one point after another.
    values: Vec<f64>,
    /// How many quantities it records.
    width: usize,
    /// The largest magnitude of each.
    peak: Vec<f64>,
}

impl Log {
    /// Whether a recorded quantity changed slope at point `k` (the first,
    /// before which nothing moved, or a corner), by enough to matter over a
    /// step of `h`.
    fn turns(&self, k: usize, times: &[f64], h: f64) -> bool {
        let y = |k: usize, j: usize| self.values[k * self.width + j];
        let slope = |k: usize, j: usize| (y(k + 1, j) - y(k, j)) / (times[k + 1] - times[k]);
        (0..self.width).any(|j| {
            let before = if k == 0 { 0.0 } else { slope(k - 1, j) };
            (slope(k, j) - before).abs() * h > ECHO_RELTOL * self.peak[j]
        })
    }
}

/// Every delayed device's record of the run so far.
pub(crate) struct Logs {
    logs: Vec<Log>,
    /// The time points. Without delayed devices only the last one is kept.
    times: Vec<f64>,
    /// The points where a signal may have a corner or jump (indices).
    corners: Vec<usize>,
    /// When a corner comes back out of a device, not yet taken.
    echoes: Vec<f64>,
    /// The run's largest step.
    h_max: f64,
}

impl Logs {
    /// The record of a run whose devices were at rest in solution `x` up to
    /// time `t`.
    pub fn new(c: &Circuit, t: f64, x: &[f64], h_max: f64) -> Logs {
        let logs = c.devices.iter().enumerate().filter_map(|(device, d)| {
            d.delayed().map(|d| Log {
                device,
                delay: d.delay(),
                values: Vec::new(),
                width: 0,
                peak: Vec::new(),
            })
        });
        let mut new = Logs {
            logs: logs.collect(),
            times: Vec::new(),
            corners: vec![0],
            echoes: Vec::new(),
            h_max,
        };
        new.record(c, t, x);
        new
    }

    /// Add solution `x` at the accepted time point `t`.
    pub fn record(&mut self, c: &Circuit, t: f64, x: &[f64]) {
        if self.logs.is_empty() {
            self.times = vec![t];
            return;
        }
        self.times.push(t);
        // The first step after a corner shows what the corner did.
        let before = self.times.len().checked_sub(2);
        let corner = before.filter(|k| self.corners.last() == Some(k));
        for log in &mut self.logs {
            let d = c.devices[log.device].delayed().expect("it has a log");
            let start = log.values.len();
            d.record(x, &mut log.values);
            log.width = log.values.len() - start;
            log.peak.resize(log.width, 0.0);
            for (p, v) in log.peak.iter_mut().zip(&log.values[start..]) {
                *p = p.max(v.abs());
            }
            if let Some(k) = corner {
                if log.delay > 0.0 && log.turns(k, &self.times, self.h_max) {
                    self.echoes.push(self.times[k] + log.delay);
                }
            }
        }
    }

    /// Mark the last time point as one where signals may have a corner.
    pub fn corner(&mut self) {
        let k = self.times.len() - 1;
        if !self.logs.is_empty() && self.corners.last() != Some(&k) {
            self.corners.push(k);
        }
    }

    /// The times when corners come back out of a device, each once.
    pub fn take_echoes(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.echoes)
    }

    /// How many time points there are, to go back to with [`Logs::truncate`].
    pub fn len(&self) -> usize {
        self.times.len()
    }

    /// Forget every time point after the first `len`, none of them a corner.
    pub fn truncate(&mut self, len: usize) {
        self.times.truncate(len);
        for log in &mut self.logs {
            log.values.truncate(len * log.width);
        }
    }

    /// Every device's linear stamps for `step`, which starts at the last
    /// time point.
    pub fn stamps(
        &self,
        c: &Circuit,
        step: &Step,
        hist: &[History],
    ) -> Result<Vec<Lin>, DeviceError> {
        let mut lin = Vec::with_capacity(c.devices.len() + hist.len());
        // At the start of a run the record's times are not the step's (see
        // `initial::release`), so its end is measured from the last of them.
        let last = self.times[self.times.len() - 1];
        let delayed = Step {
            t: last + step.h,
            ..*step
        };
        let mut logs = self.logs.iter();
        for (d, slot) in c.devices.iter().zip(&c.slots) {
            if let Some(d) = d.delayed() {
                let log = logs.next().expect("one log for each delayed device");
                let past = Past::new(&self.times, &log.values, &self.corners);
                d.tran_delayed(&delayed, &past, &mut lin)?;
            } else {
                d.tran_linear(step, &hist[slot.states.clone()], &mut lin)?;
            }
        }
        Ok(lin)
    }
}
