//! Transient analysis (`.tran`).
//!
//! The run starts from its own operating point, with every source at its
//! time function's value at t = 0 (its DC value only if it has no time
//! function), as ngspice's MODETRANOP does, and steps to `tstop`, which it
//! hits exactly. Each step replaces capacitors and inductors with their
//! companion models ([`spice_devices::tran`]) and solves the resulting
//! circuit with Newton-Raphson, as at the operating point but without node
//! damping (as in ngspice).
//!
//! Step control:
//! - Every source corner is a breakpoint, hit exactly. The first two steps
//!   of the run and after each breakpoint use backward Euler, whose damping
//!   keeps the trapezoidal rule from ringing on the corner; every other step
//!   is trapezoidal.
//! - After each step the local truncation error of every capacitor voltage
//!   and inductor current is estimated from divided differences of the
//!   accepted points since the last breakpoint (`h^2 |y[3 points]|` for
//!   backward Euler, `h^3 / 2 |y[4 points]|` for trapezoidal, the leading
//!   error terms). Nothing from before a breakpoint is used: a state's
//!   derivative can jump at a corner (a capacitor across a PULSE source
//!   follows the source's slope). The first step after a breakpoint has too
//!   few points for an estimate of its own, so the second step checks it
//!   too, with the same curvature estimate and the first step's length, and
//!   if it was too long the run goes back to the breakpoint and retakes it
//!   shorter. A step whose error exceeds `LTE_RELTOL` of the state's
//!   magnitude (the largest seen so far, so the tolerance is relative to the
//!   signal's scale), plus a small absolute floor, is rejected and retried
//!   with a smaller step; otherwise the next step is sized from the same
//!   estimate.
//! - The result is a list of samples that will be read by linear
//!   interpolation (as the acceptance tests and most plotting do), so a step
//!   is also accepted only if linear interpolation between its two points is
//!   accurate for every reported signal: the chord's error, `h^2 / 8 |x''|`
//!   with `x''` from the last three points of the segment, must stay within
//!   `INTERP_RELTOL` of the signal's scale. Integration error alone allows
//!   coarse steps where a non-state signal bends sharply, such as a
//!   rectifier's current as its diode turns on.
//! - Steps never exceed `tmax` (default `min(tstep, tstop / 50)`, as ngspice).
//! - A time point where Newton-Raphson doesn't converge is retried with an
//!   eighth of the step. A step that would fall below `1e-11 tmax` (ngspice's
//!   minimum), for either reason, ends the run with
//!   [`SimError::NoConvergence`] naming the time: the tolerance is never
//!   loosened to get past it.

use crate::circuit::{Circuit, Elem, Lin};
use crate::newton::{self, NewtonError};
use crate::sources::Wave;
use crate::{Options, SimError, Waveform};
use spice_devices::tran::{self as companion, Method};
use std::collections::BTreeMap;

/// Allowed local truncation error per step, relative to the state's scale.
/// The acceptance tolerance is 2e-3 of full scale for the whole waveform;
/// errors from hundreds of steps add up, so each step gets far less.
const LTE_RELTOL: f64 = 1e-5;
/// Absolute floor of the allowed error, for states that stay near zero:
/// volts for capacitors, amps for inductors.
const LTE_ABSTOL_V: f64 = 1e-9;
const LTE_ABSTOL_I: f64 = 1e-12;
/// Allowed error of linear interpolation between two accepted points,
/// relative to each reported signal's scale (its largest magnitude so far).
const INTERP_RELTOL: f64 = 1e-4;
/// Absolute floor of the allowed interpolation error: volts for node
/// voltages, amps for branch currents.
const INTERP_ABSTOL_V: f64 = 1e-9;
const INTERP_ABSTOL_I: f64 = 1e-12;
/// The smallest step, relative to the largest (ngspice's `delmin`).
const MIN_STEP_REL: f64 = 1e-11;
/// How much the step may grow after an accepted step, and shrink after a
/// rejected one.
const MAX_GROWTH: f64 = 2.0;
const MAX_SHRINK: f64 = 0.25;
/// Safety factor on the step predicted from the error estimate.
const SAFETY: f64 = 0.9;
/// The step is cut by this factor when Newton-Raphson fails at a time point.
const NEWTON_CUT: f64 = 8.0;

/// A capacitor or inductor: its state `y` is the capacitor's voltage or the
/// inductor's current, and `dy` its derivative's other half (the
/// capacitor's current, the inductor's voltage), both at the last accepted
/// time point.
#[derive(Clone)]
struct Reactive {
    a: Option<usize>,
    b: Option<usize>,
    kind: Kind,
    y: f64,
    dy: f64,
    /// The largest |y| so far.
    peak: f64,
}

#[derive(Clone, Copy)]
enum Kind {
    C,
    L { k: usize },
}

impl Reactive {
    fn voltage(&self, x: &[f64]) -> f64 {
        let v = |n: Option<usize>| n.map_or(0.0, |i| x[i]);
        v(self.a) - v(self.b)
    }

    fn state(&self, x: &[f64]) -> f64 {
        match self.kind {
            Kind::C => self.voltage(x),
            Kind::L { k } => x[k],
        }
    }

    fn abstol(&self) -> f64 {
        match self.kind {
            Kind::C => LTE_ABSTOL_V,
            Kind::L { .. } => LTE_ABSTOL_I,
        }
    }
}

/// The divided difference `y[z0, ..., zm]` of the points `(ts, ys)`, at
/// distinct times.
fn divided_difference(z: &[f64], f: &[f64]) -> f64 {
    let m = z.len();
    let mut dd: Vec<f64> = (0..m - 1)
        .map(|i| (f[i + 1] - f[i]) / (z[i + 1] - z[i]))
        .collect();
    for k in 2..m {
        dd = (0..m - k)
            .map(|i| (dd[i + 1] - dd[i]) / (z[i + k] - z[i]))
            .collect();
    }
    dd[0]
}

/// What to restore when going back to the start of a segment.
struct Snapshot {
    x: Vec<f64>,
    reactive: Vec<Reactive>,
    peak: Vec<f64>,
    /// The waveform's length there.
    len: usize,
}

fn tran_error(t: f64, detail: String) -> SimError {
    SimError::NoConvergence {
        analysis: format!("tran at t={t:e}"),
        detail,
    }
}

/// The transient run of `c` from operating point `x_op`.
pub(crate) fn run(
    c: &Circuit,
    x_op: &[f64],
    tstep: f64,
    tstop: f64,
    tmax: Option<f64>,
    options: &Options,
) -> Result<Waveform, SimError> {
    if c.u.len() == 0 {
        // Nothing but ground: nothing to report, as for an operating point.
        return Ok(Waveform {
            time: vec![0.0, tstop],
            ..Waveform::default()
        });
    }
    // Every source's waveform, by element index.
    let waves: Vec<Option<Wave>> = c
        .elems
        .iter()
        .map(|e| match *e {
            Elem::V { name, spec, .. } | Elem::I { name, spec, .. } => {
                Wave::new(name, spec, tstep, tstop).map(Some)
            }
            _ => Ok(None),
        })
        .collect::<Result<_, _>>()?;

    let mut breaks: Vec<f64> = waves
        .iter()
        .flatten()
        .flat_map(|w| w.breakpoints(tstop))
        .collect();
    breaks.push(tstop);
    breaks.sort_by(f64::total_cmp);
    let h_max = tmax.unwrap_or(tstep.min(tstop / 50.0));
    let h_min = MIN_STEP_REL * h_max;
    // Corners too close together to step between are one corner: after a
    // breakpoint the first step is a tenth of the gap to the next, which must
    // not be below the minimum step. (Corners meant to coincide can come out
    // an ulp or so apart from different sources' arithmetic.)
    breaks.dedup_by(|later, earlier| *later - *earlier < 10.0 * h_min);
    if let Some(last) = breaks.last_mut() {
        *last = tstop;
    }

    let mut reactive: Vec<Reactive> = c
        .elems
        .iter()
        .filter_map(|e| match *e {
            Elem::C { a, b, .. } => Some((a, b, Kind::C)),
            Elem::L { a, b, k, .. } => Some((a, b, Kind::L { k })),
            _ => None,
        })
        .map(|(a, b, kind)| {
            let mut r = Reactive {
                a,
                b,
                kind,
                y: 0.0,
                dy: 0.0,
                peak: 0.0,
            };
            // At the operating point capacitors carry no current and
            // inductors hold no voltage.
            r.y = r.state(x_op);
            r.peak = r.y.abs();
            r
        })
        .collect();

    let mut w = Waveform {
        time: vec![0.0],
        voltages: c
            .u
            .nodes
            .iter()
            .enumerate()
            .map(|(i, name)| (name.clone(), vec![x_op[i]]))
            .collect(),
        currents: c
            .u
            .branches
            .iter()
            .map(|(name, k)| (name.clone(), vec![x_op[*k]]))
            .collect::<BTreeMap<_, _>>(),
    };

    let mut t = 0.0;
    let mut x = x_op.to_vec();
    // Accepted points since the last breakpoint: times, and each reactive
    // element's state. The first is the breakpoint (or t = 0).
    let mut seg_t: Vec<f64> = vec![0.0];
    let mut seg_y: Vec<Vec<f64>> = vec![reactive.iter().map(|r| r.y).collect()];
    // The solutions at the segment's last two accepted points (newest last),
    // for the interpolation check, and every reported unknown's largest
    // magnitude so far.
    let mut seg_x: Vec<Vec<f64>> = vec![x.clone()];
    let reported: Vec<(usize, f64)> = (0..c.u.nodes.len())
        .map(|i| (i, INTERP_ABSTOL_V))
        .chain(c.u.branches.iter().map(|&(_, k)| (k, INTERP_ABSTOL_I)))
        .collect();
    let mut peak: Vec<f64> = x.iter().map(|v| v.abs()).collect();
    let mut next_break = 0;
    let mut h = (tstop / 100.0).min(tstep) / 10.0;
    h = h.min(0.1 * breaks[0]);
    // The state at the segment's start, to go back to if the second step
    // finds the first one was too long.
    let mut snapshot = Snapshot {
        x: x.clone(),
        reactive: reactive.clone(),
        peak: peak.clone(),
        len: 1,
    };

    while t < tstop {
        let method = if seg_t.len() < 3 {
            Method::BackwardEuler
        } else {
            Method::Trapezoidal
        };
        // Fit the step to the next breakpoint: land on it, or split the gap
        // evenly rather than leave a sliver.
        let bp = breaks[next_break];
        let mut step = h.min(h_max);
        let hits = bp - t <= step;
        if hits {
            step = bp - t;
        } else if bp - t < 2.0 * step {
            step = (bp - t) / 2.0;
        }
        if step < h_min {
            return Err(tran_error(
                t,
                format!(
                    "the time step fell to {step:e} s, below the minimum of {h_min:e} s \
                     (the local truncation error couldn't be met with a larger one)"
                ),
            ));
        }
        let t_new = if hits { bp } else { t + step };
        let step = t_new - t;

        let mut lin = Vec::with_capacity(c.elems.len() + reactive.len());
        let mut ri = 0;
        let mut companions = Vec::with_capacity(reactive.len());
        for (e, wave) in c.elems.iter().zip(&waves) {
            match *e {
                Elem::R { a, b, ohms } => lin.push(Lin::G {
                    a,
                    b,
                    g: 1.0 / ohms,
                }),
                Elem::C { a, b, farads } => {
                    let r = &reactive[ri];
                    let (g, i0) = companion::capacitor(farads, step, method, r.y, r.dy);
                    lin.push(Lin::G { a, b, g });
                    lin.push(Lin::I {
                        from: a,
                        to: b,
                        amps: i0,
                    });
                    companions.push((g, i0));
                    ri += 1;
                }
                Elem::L { a, b, k, henries } => {
                    let r = &reactive[ri];
                    let (ohms, volts) = companion::inductor(henries, step, method, r.y, r.dy);
                    lin.push(Lin::Branch {
                        pos: a,
                        neg: b,
                        k,
                        ohms,
                        volts,
                    });
                    companions.push((ohms, volts));
                    ri += 1;
                }
                Elem::V { pos, neg, k, .. } => lin.push(Lin::Branch {
                    pos,
                    neg,
                    k,
                    ohms: 0.0,
                    volts: wave.expect("sources have waves").value(t_new),
                }),
                Elem::I { pos, neg, .. } => lin.push(Lin::I {
                    from: pos,
                    to: neg,
                    amps: wave.expect("sources have waves").value(t_new),
                }),
                Elem::D(i) => {
                    let d = &c.diodes[i];
                    if d.rs > 0.0 {
                        lin.push(Lin::G {
                            a: d.anode,
                            b: d.junction,
                            g: 1.0 / d.rs,
                        });
                    }
                }
            }
        }

        let mut x_new = x.clone();
        let mut vj: Vec<f64> = c.diodes.iter().map(|d| d.vj(&x)).collect();
        let context = format!("in the transient analysis at t={t_new:e}");
        let params = newton::Params {
            max_iterations: options.tran_max_iterations,
            context: &context,
            dc_hint: false,
            damping: false,
        };
        match newton::solve(c, &lin, &mut x_new, &mut vj, &params) {
            Ok(_) => {}
            Err(NewtonError::Solve(e)) => return Err(e),
            Err(NewtonError::NoConvergence { iterations, detail }) => {
                h = step / NEWTON_CUT;
                if h < h_min {
                    return Err(tran_error(
                        t_new,
                        format!(
                            "Newton-Raphson did not converge in {iterations} iterations \
                             with a step of {step:e} s, and a smaller step would be below \
                             the minimum of {h_min:e} s; {detail}"
                        ),
                    ));
                }
                continue;
            }
        }

        // Local truncation error, as a multiple of what is allowed.
        let mut ratio: f64 = 0.0;
        let points = match method {
            Method::BackwardEuler => 3,
            Method::Trapezoidal => 4,
        };
        // The second step after a breakpoint also judges the first, whose
        // length is `first`.
        let mut first_ratio: f64 = 0.0;
        let first = (seg_t.len() == 2).then(|| seg_t[1] - seg_t[0]);
        // The newest `points - 1` points of the segment before the new one;
        // the first step after a breakpoint has only one.
        if seg_t.len() >= points - 1 {
            let mut ts: Vec<f64> = vec![t_new];
            ts.extend(seg_t.iter().rev().take(points - 1));
            for (j, r) in reactive.iter().enumerate() {
                let y_new = r.state(&x_new);
                let mut ys = vec![y_new];
                ys.extend(seg_y.iter().rev().take(points - 1).map(|y| y[j]));
                let dd = divided_difference(&ts, &ys).abs();
                let lte = match method {
                    Method::BackwardEuler => step * step * dd,
                    Method::Trapezoidal => step * step * step / 2.0 * dd,
                };
                let scale = y_new.abs().max(r.y.abs()).max(r.peak);
                let allowed = LTE_RELTOL * scale + r.abstol();
                ratio = ratio.max(lte / allowed);
                if let Some(h1) = first {
                    first_ratio = first_ratio.max(h1 * h1 * dd / allowed);
                }
            }
        }
        if first_ratio.is_nan() || first_ratio > 1.0 {
            // Back to the breakpoint, for a shorter first step.
            let h1 = first.expect("set with first_ratio");
            let back = (SAFETY * first_ratio.powf(-0.5)).clamp(MAX_SHRINK, 1.0);
            h = h1 * if back.is_nan() { MAX_SHRINK } else { back };
            x = snapshot.x.clone();
            reactive = snapshot.reactive.clone();
            peak = snapshot.peak.clone();
            w.time.truncate(snapshot.len);
            for v in w.voltages.values_mut().chain(w.currents.values_mut()) {
                v.truncate(snapshot.len);
            }
            t = seg_t[0];
            seg_t.truncate(1);
            seg_y.truncate(1);
            seg_x.truncate(1);
            continue;
        }
        let order = match method {
            Method::BackwardEuler => 1.0,
            Method::Trapezoidal => 2.0,
        };
        // The step that would have met the tolerance with the safety margin.
        let mut factor = if ratio > 0.0 {
            SAFETY * ratio.powf(-1.0 / (order + 1.0))
        } else {
            MAX_GROWTH
        };

        // Interpolation error of the new interval, from the second divided
        // difference over the last three points of the segment (none yet
        // right after a breakpoint, where a kink at a sample point is
        // represented exactly anyway).
        if seg_x.len() >= 2 {
            let (x1, x0) = (&seg_x[seg_x.len() - 1], &seg_x[seg_x.len() - 2]);
            let (t1, t0) = (seg_t[seg_t.len() - 1], seg_t[seg_t.len() - 2]);
            let mut interp: f64 = 0.0;
            for &(k, abstol) in &reported {
                let dd = divided_difference(&[t_new, t1, t0], &[x_new[k], x1[k], x0[k]]);
                // x'' = 2 dd, and the chord's largest error is h^2/8 |x''|.
                let err = step * step / 4.0 * dd.abs();
                let scale = x_new[k].abs().max(peak[k]);
                interp = interp.max(err / (INTERP_RELTOL * scale + abstol));
            }
            if interp > 0.0 {
                factor = factor.min(SAFETY * interp.powf(-0.5));
            }
            ratio = if interp.is_nan() {
                interp
            } else {
                ratio.max(interp)
            };
        }
        if ratio.is_nan() || ratio > 1.0 {
            h = step * factor.clamp(MAX_SHRINK, 1.0);
            if h.is_nan() {
                h = step * MAX_SHRINK;
            }
            continue;
        }

        // Accept.
        for (r, &(g, i0)) in reactive.iter_mut().zip(&companions) {
            r.y = r.state(&x_new);
            r.dy = match r.kind {
                // The companion's current: g v + i0.
                Kind::C => g * r.y + i0,
                Kind::L { .. } => r.voltage(&x_new),
            };
            r.peak = r.peak.max(r.y.abs());
        }
        t = t_new;
        x = x_new;
        for (p, v) in peak.iter_mut().zip(&x) {
            *p = p.max(v.abs());
        }
        w.time.push(t);
        for (i, name) in c.u.nodes.iter().enumerate() {
            w.voltages.get_mut(name).expect("every node").push(x[i]);
        }
        for (name, k) in &c.u.branches {
            w.currents.get_mut(name).expect("every branch").push(x[*k]);
        }
        h = step * factor.min(MAX_GROWTH);
        if hits {
            next_break += 1;
            seg_t = vec![t];
            seg_y = vec![reactive.iter().map(|r| r.y).collect()];
            seg_x = vec![x.clone()];
            snapshot = Snapshot {
                x: x.clone(),
                reactive: reactive.clone(),
                peak: peak.clone(),
                len: w.time.len(),
            };
            if let Some(&next) = breaks.get(next_break) {
                h = h.min(0.1 * (next - t));
            }
        } else {
            seg_t.push(t);
            seg_y.push(reactive.iter().map(|r| r.y).collect());
            // Three points (with the new one, four) are all the estimate
            // uses. Once there are more, the method is trapezoidal for good.
            if seg_t.len() > 3 {
                seg_t.remove(0);
                seg_y.remove(0);
            }
            seg_x.push(x.clone());
            if seg_x.len() > 2 {
                seg_x.remove(0);
            }
        }
    }
    Ok(w)
}
