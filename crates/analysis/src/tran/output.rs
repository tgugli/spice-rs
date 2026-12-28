//! The samples a transient run reports.

use crate::circuit::Circuit;
use crate::Waveform;

/// The accepted time points, and every reported unknown at each.
pub(super) struct Samples {
    time: Vec<f64>,
    /// The reported unknowns: node voltages in node order, then branch
    /// currents in branch order.
    unknowns: Vec<usize>,
    /// Their values, in the same order, one time after another.
    rows: Vec<f64>,
}

impl Samples {
    /// Start with solution `x` at t = 0.
    pub(super) fn new(c: &Circuit, x: &[f64]) -> Samples {
        let unknowns: Vec<usize> = (0..c.u.nodes.len())
            .chain(c.u.branches.iter().map(|&(_, k)| k))
            .collect();
        Samples {
            time: vec![0.0],
            rows: unknowns.iter().map(|&k| x[k]).collect(),
            unknowns,
        }
    }

    pub(super) fn push(&mut self, t: f64, x: &[f64]) {
        self.time.push(t);
        self.rows.extend(self.unknowns.iter().map(|&k| x[k]));
    }

    pub(super) fn len(&self) -> usize {
        self.time.len()
    }

    /// Forget every sample after the first `len`.
    pub(super) fn truncate(&mut self, len: usize) {
        self.time.truncate(len);
        self.rows.truncate(len * self.unknowns.len());
    }

    /// The waveform from `tstart` on.
    pub(super) fn into_waveform(mut self, c: &Circuit, tstart: f64) -> Waveform {
        let mut columns = columns(&self.rows, self.unknowns.len(), self.time.len());
        if tstart > 0.0 {
            start_at(tstart, &mut self.time, &mut columns);
        }
        let mut columns = columns.into_iter();
        let nodes = c.u.nodes.iter().cloned();
        let branches = c.u.branches.iter().map(|(name, _)| name.clone());
        Waveform {
            time: self.time,
            voltages: nodes.zip(columns.by_ref()).collect(),
            currents: branches.zip(columns).collect(),
        }
    }
}

/// The columns of a table of `width` by `len` that `rows` has row by row.
fn columns(rows: &[f64], width: usize, len: usize) -> Vec<Vec<f64>> {
    /// As many rows at a time as leave each one's next values in the cache for
    /// the next column.
    const BLOCK: usize = 64;
    let mut columns: Vec<_> = (0..width).map(|_| Vec::with_capacity(len)).collect();
    for block in rows.chunks((BLOCK * width).max(1)) {
        for (k, column) in columns.iter_mut().enumerate() {
            column.extend(block.iter().skip(k).step_by(width));
        }
    }
    columns
}

/// Drop the samples before `tstart`, which is before the last one, and
/// start with a sample at `tstart` itself. That one is read off the line
/// between its neighbours, which is as accurate as the step control keeps
/// every line between two samples.
fn start_at(tstart: f64, time: &mut Vec<f64>, columns: &mut [Vec<f64>]) {
    let first = time.partition_point(|&t| t < tstart);
    if time[first] == tstart {
        time.drain(..first);
        for v in columns {
            v.drain(..first);
        }
        return;
    }
    let before = first - 1;
    let w = (tstart - time[before]) / (time[first] - time[before]);
    for v in columns {
        v[before] += w * (v[first] - v[before]);
        v.drain(..before);
    }
    time[before] = tstart;
    time.drain(..before);
}
