//! `.four`: the harmonics of a transient's last period.
//!
//! The method is ngspice's, with its default settings, because its choice of
//! points is visible in the answer. The last `1/f` seconds of the signal are
//! sampled at [`GRID`] equally spaced times (the end excluded) by linear
//! interpolation, and harmonic k is the discrete Fourier sum of those
//! samples, for the DC term and [`HARMONICS`] harmonics.
//!
//! Sampling folds the harmonics near `GRID` and above onto the ones
//! reported. For a smooth waveform that is far below the tolerance of the
//! transient itself. For one with edges much faster than `period / GRID` it
//! isn't: an edge is only placed to within a sample, which shifts harmonic k's
//! phase by up to k times 0.9 degrees and, for a square wave, changes the
//! ninth harmonic's magnitude by about 0.3%. ngspice's `.four` has exactly
//! the same error.

use crate::measure::{samples, END_SLACK};
use crate::{AnalysisResult, SimError};
use num_complex::Complex64;
use spice_netlist::measure::Fourier;
use std::f64::consts::PI;

/// Samples per period (ngspice's `fourgridsize`).
const GRID: usize = 200;
/// Harmonics computed, besides the DC term (ngspice's `nfreqs` less one).
const HARMONICS: usize = 9;

/// The result of one `.four` card.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FourierSeries {
    /// The fundamental, in Hz.
    pub frequency: f64,
    /// For each signal of the card, in order, its name and its harmonics:
    /// entry k is the component at `k * frequency`, as a complex number
    /// whose magnitude is the amplitude and whose argument is the phase of a
    /// sine: the signal is the sum of `|c[k]| sin(2 pi k f t + arg c[k])`,
    /// with t = 0 at the start of the last period. Entry 0 is the average.
    pub harmonics: Vec<(String, Vec<Complex64>)>,
}

/// The series `card` asks for, from the results of the netlist's analyses.
pub(crate) fn run(card: &Fourier, results: &[AnalysisResult]) -> Result<FourierSeries, SimError> {
    let error = |message: String| SimError::Netlist {
        line: card.line,
        message: format!(".four: {message}"),
    };
    // The parser checked that the netlist has exactly one.
    let (result, time) = results
        .iter()
        .find_map(|r| match r {
            AnalysisResult::Tran(w) if !w.time.is_empty() => Some((r, &w.time)),
            _ => None,
        })
        .ok_or_else(|| error("there is no .tran result".into()))?;
    let grid = grid(time, card.frequency).map_err(error)?;
    let mut harmonics = Vec::with_capacity(card.signals.len());
    for s in &card.signals {
        let y = samples(result, s).map_err(error)?;
        harmonics.push((s.to_string(), transform(&resample(time, &y, &grid))));
    }
    Ok(FourierSeries {
        frequency: card.frequency,
        harmonics,
    })
}

/// The sample times: the last period of `time`, without its end.
fn grid(time: &[f64], frequency: f64) -> Result<Vec<f64>, String> {
    let (start, end) = (time[0], time[time.len() - 1]);
    let period = 1.0 / frequency;
    if period - (end - start) > END_SLACK * period {
        return Err(format!(
            "a period of {frequency:e} Hz is {period:e} s, longer than the transient's {:e} s",
            end - start
        ));
    }
    let from = (end - period).max(start);
    let step = (end - from) / GRID as f64;
    Ok((0..GRID).map(|i| from + i as f64 * step).collect())
}

/// `y` at each time of `grid`, which increases and is inside `time`.
fn resample(time: &[f64], y: &[f64], grid: &[f64]) -> Vec<f64> {
    let mut i = 1;
    grid.iter()
        .map(|&t| {
            while i + 1 < time.len() && time[i] < t {
                i += 1;
            }
            let (t0, t1) = (time[i - 1], time[i]);
            if t1 > t0 {
                y[i - 1] + (t - t0) / (t1 - t0) * (y[i] - y[i - 1])
            } else {
                y[i]
            }
        })
        .collect()
}

/// The DC term and the first [`HARMONICS`] harmonics of one period.
fn transform(samples: &[f64]) -> Vec<Complex64> {
    let n = samples.len();
    let average = samples.iter().sum::<f64>() / n as f64;
    let mut out = vec![Complex64::new(average, 0.0)];
    for k in 1..=HARMONICS {
        let (mut sin, mut cos) = (0.0, 0.0);
        for (i, y) in samples.iter().enumerate() {
            // Reduced first, so the angle is never large.
            let (s, c) = (2.0 * PI * ((k * i) % n) as f64 / n as f64).sin_cos();
            sin += y * s;
            cos += y * c;
        }
        // a sin(wt) + b cos(wt) = |a + jb| sin(wt + arg(a + jb))
        out.push(Complex64::new(sin, cos) * (2.0 / n as f64));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Waveform;
    use std::collections::BTreeMap;

    fn series(
        time: Vec<f64>,
        y: impl Fn(f64) -> f64,
        card: &str,
    ) -> Result<FourierSeries, SimError> {
        let netlist =
            spice_netlist::parse(&format!("t\nV1 a 0 1\nR1 a 0 1k\n.tran 1u 1m\n{card}\n"))
                .unwrap();
        let a: Vec<f64> = time.iter().map(|&t| y(t)).collect();
        let w = Waveform {
            voltages: BTreeMap::from([("a".into(), a.clone())]),
            currents: BTreeMap::from([("v1".into(), a.iter().map(|v| 2.0 * v).collect())]),
            time,
        };
        run(&netlist.fouriers[0], &[AnalysisResult::Tran(w)])
    }

    #[test]
    fn known_harmonics_come_back() {
        // Two and a half periods, so the last one starts mid-period: its
        // start is a phase of half a period.
        let w = 2.0 * PI * 1e3;
        let time: Vec<f64> = (0..=20_000)
            .map(|i| f64::from(i) * 2.5e-3 / 20_000.0)
            .collect();
        let y = |t: f64| 0.5 + 2.0 * (w * t + 0.3).sin() + 0.1 * (3.0 * w * t).cos();
        let s = series(time, y, ".four 1k v(a) i(v1)").unwrap();
        assert_eq!(s.harmonics.len(), 2);
        for (scale, (name, h)) in [1.0, 2.0].iter().zip(&s.harmonics) {
            assert_eq!(h.len(), 10, "{name}");
            for (k, z) in h.iter().enumerate() {
                let want = match k {
                    0 => Complex64::new(0.5, 0.0),
                    1 => Complex64::from_polar(2.0, 0.3 + PI),
                    3 => Complex64::from_polar(0.1, PI / 2.0 + 3.0 * PI),
                    _ => Complex64::new(0.0, 0.0),
                } * *scale;
                assert!((z - want).norm() < 1e-6, "{name} h{k}: {z}, not {want}");
            }
        }
        assert_eq!(s.harmonics[1].0, "i(v1)");
    }

    #[test]
    fn a_transient_of_exactly_one_period_is_enough_and_less_is_an_error() {
        let time = |stop: f64| (0..=1000).map(|i| f64::from(i) / 1000.0 * stop).collect();
        let y = |t: f64| (2.0 * PI * 3e3 * t).sin();
        // 1/3000 rounds; the period is still there.
        let s = series(time(1.0 / 3e3), y, ".four 3k v(a)").unwrap();
        assert!((s.harmonics[0].1[1].re - 1.0).abs() < 1e-4);
        match series(time(0.9 / 3e3), y, ".four 3k v(a)") {
            Err(SimError::Netlist { line: 5, message }) => {
                assert!(message.contains("longer than"), "{message}")
            }
            other => panic!("{other:?}"),
        }
    }
}
