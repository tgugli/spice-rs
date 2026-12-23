//! Independent source values: DC, AC phasor, and PULSE, SIN, EXP, SFFM and
//! PWL over time as ngspice evaluates them, with its defaults (which depend
//! on the `.tran` card). Shared by [`crate::vsource`] and
//! [`crate::isource`].
//!
//! SFFM is the one exception: it follows the standard SPICE form instead of
//! ngspice's, `vo + va sin(2π fc t + mdi sin(2π fs t))` from t = 0 on, with
//! SPICE3's defaults (`fc` and `fs` are `1 / tstop`, `mdi` is 0). ngspice
//! (since version 43) gives 0 instead of `vo` at t = 0, has other defaults
//! and silently limits `mdi` to `fc / fs`.

use crate::{Corner, DcMode, DeviceError};
use spice_netlist::{SourceSpec, TranFunction};
use std::f64::consts::PI;
use std::sync::Arc;

/// A source's time function with every default filled in.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Wave {
    Constant(f64),
    Pulse {
        v1: f64,
        v2: f64,
        td: f64,
        tr: f64,
        tf: f64,
        pw: f64,
        per: f64,
    },
    Sin {
        vo: f64,
        va: f64,
        freq: f64,
        td: f64,
        theta: f64,
        /// Radians.
        phase: f64,
    },
    Exp {
        v1: f64,
        v2: f64,
        td1: f64,
        tau1: f64,
        td2: f64,
        tau2: f64,
    },
    Sffm {
        vo: f64,
        va: f64,
        fc: f64,
        mdi: f64,
        fs: f64,
    },
    Pwl {
        points: Arc<[(f64, f64)]>,
        repeat_from: Option<usize>,
        td: f64,
    },
}

fn check_delay(name: &str, td: Option<f64>) -> Result<f64, DeviceError> {
    match td {
        Some(td) if td < 0.0 => Err(DeviceError::Unsupported(format!(
            "{name}: a negative delay ({td:e} s) is not supported"
        ))),
        td => Ok(td.unwrap_or(0.0)),
    }
}

impl Wave {
    /// The source's waveform in a transient run of `tstep` and `tstop`,
    /// with ngspice's defaults: a PULSE's `tr` and `tf` default to `tstep`
    /// (also when given as 0 or less), its `pw` to `tstop` (to 0 when
    /// exactly five parameters are given; a negative `pw` also means
    /// `tstop`), and its `per` to `tstop` (also when 0 or less); a SIN's
    /// `freq` defaults to `1 / tstop` (also when given as 0); an EXP's
    /// `td1`, `tau1` and `tau2` default to `tstep`, and its `td2` to `td1 +
    /// tstep` (each also when given as 0). A source with
    /// no time function holds its DC value (0 if it has none).
    pub fn new(name: &str, spec: &SourceSpec, tstep: f64, tstop: f64) -> Result<Wave, DeviceError> {
        let nonzero_or = |x: Option<f64>, default: f64| match x {
            Some(x) if x != 0.0 => x,
            _ => default,
        };
        Ok(match spec.tran {
            None => Wave::Constant(spec.dc.unwrap_or(0.0)),
            Some(TranFunction::Pulse {
                v1,
                v2,
                td,
                tr,
                tf,
                pw,
                per,
            }) => {
                let positive_or = |x: Option<f64>, default: f64| match x {
                    Some(x) if x > 0.0 => x,
                    _ => default,
                };
                // Five parameters given: v1 v2 td tr tf, and no pw.
                let five = tf.is_some() && pw.is_none();
                Wave::Pulse {
                    v1,
                    v2,
                    td: check_delay(name, td)?,
                    tr: positive_or(tr, tstep),
                    tf: positive_or(tf, tstep),
                    pw: match pw {
                        _ if five => 0.0,
                        Some(pw) if pw >= 0.0 => pw,
                        _ => tstop,
                    },
                    per: positive_or(per, tstop),
                }
            }
            Some(TranFunction::Sin {
                vo,
                va,
                freq,
                td,
                theta,
                phase_degrees,
            }) => Wave::Sin {
                vo,
                va,
                freq: nonzero_or(freq, 1.0 / tstop),
                td: check_delay(name, td)?,
                theta: theta.unwrap_or(0.0),
                phase: phase_degrees.unwrap_or(0.0).to_radians(),
            },
            Some(TranFunction::Exp {
                v1,
                v2,
                td1,
                tau1,
                td2,
                tau2,
            }) => {
                let td1 = nonzero_or(Some(check_delay(name, td1)?), tstep);
                let td2 = nonzero_or(Some(check_delay(name, td2)?), td1 + tstep);
                let (tau1, tau2) = (nonzero_or(tau1, tstep), nonzero_or(tau2, tstep));
                if tau1 < 0.0 || tau2 < 0.0 {
                    return Err(DeviceError::Unsupported(format!(
                        "{name}: a negative EXP time constant is not supported"
                    )));
                }
                if td2 < td1 {
                    return Err(DeviceError::Unsupported(format!(
                        "{name}: an EXP whose fall starts (td2 = {td2:e} s) before its rise \
                         (td1 = {td1:e} s) is not supported"
                    )));
                }
                Wave::Exp {
                    v1,
                    v2,
                    td1,
                    tau1,
                    td2,
                    tau2,
                }
            }
            Some(TranFunction::Sffm {
                vo,
                va,
                fc,
                mdi,
                fs,
            }) => Wave::Sffm {
                vo,
                va,
                fc: nonzero_or(fc, 1.0 / tstop),
                mdi: mdi.unwrap_or(0.0),
                fs: nonzero_or(fs, 1.0 / tstop),
            },
            Some(TranFunction::Pwl {
                ref points,
                repeat_from,
                td,
            }) => Wave::Pwl {
                points: points.clone(),
                repeat_from,
                td: check_delay(name, td)?,
            },
        })
    }

    /// The value at time `t` (ngspice's `vsrcload.c`).
    pub fn value(&self, t: f64) -> f64 {
        match *self {
            Wave::Constant(v) => v,
            Wave::Pulse {
                v1,
                v2,
                td,
                tr,
                tf,
                pw,
                per,
            } => {
                let mut time = t - td;
                if time > per {
                    time -= per * (time / per).floor();
                    if time <= wrap_tolerance(t, td, per) {
                        time = per;
                    }
                }
                if time <= 0.0 || time >= tr + pw + tf {
                    v1
                } else if time >= tr && time <= tr + pw {
                    v2
                } else if time < tr {
                    v1 + (v2 - v1) * time / tr
                } else {
                    v2 + (v1 - v2) * (time - (tr + pw)) / tf
                }
            }
            Wave::Sin {
                vo,
                va,
                freq,
                td,
                theta,
                phase,
            } => {
                let time = t - td;
                if time <= 0.0 {
                    vo + va * phase.sin()
                } else {
                    vo + va * (2.0 * PI * freq * time + phase).sin() * (-time * theta).exp()
                }
            }
            Wave::Exp {
                v1,
                v2,
                td1,
                tau1,
                td2,
                tau2,
            } => {
                // 1 - exp(-(t - td) / tau) from td on, 0 before.
                let rise = |td: f64, tau: f64| {
                    if t <= td {
                        0.0
                    } else {
                        -(-(t - td) / tau).exp_m1()
                    }
                };
                v1 + (v2 - v1) * (rise(td1, tau1) - rise(td2, tau2))
            }
            Wave::Sffm {
                vo,
                va,
                fc,
                mdi,
                fs,
            } => vo + va * (2.0 * PI * fc * t + mdi * (2.0 * PI * fs * t).sin()).sin(),
            Wave::Pwl {
                ref points,
                repeat_from,
                td,
            } => pwl_value(points, repeat_from, t, td),
        }
    }

    /// The times in `(0, tstop)` where the waveform has a corner, at which a
    /// transient run must place a time point: every PULSE corner, and the
    /// start of a delayed SIN, the starts of an EXP's rise and fall, and
    /// every PWL point, in each repetition.
    pub fn breakpoints(&self, tstop: f64) -> Vec<f64> {
        let mut out = Vec::new();
        match *self {
            Wave::Constant(_) => {}
            Wave::Pulse {
                td,
                tr,
                tf,
                pw,
                per,
                ..
            } => {
                // A corner at or past `per` is never reached: the waveform
                // restarts at `per` (itself the next period's first corner).
                let corners: Vec<f64> = [0.0, tr, tr + pw, tr + pw + tf]
                    .into_iter()
                    .filter(|&c| c < per)
                    .collect();
                let mut k = 0.0;
                loop {
                    let base = td + k * per;
                    if base >= tstop {
                        break;
                    }
                    out.extend(corners.iter().map(|c| base + c));
                    k += 1.0;
                }
            }
            Wave::Sin { td, .. } => out.push(td),
            Wave::Exp { td1, td2, .. } => out.extend([td1, td2]),
            Wave::Sffm { .. } => {}
            Wave::Pwl {
                ref points,
                repeat_from,
                td,
            } => {
                out.extend(points.iter().map(|p| td + p.0));
                if let Some(k) = repeat_from {
                    let period = points[points.len() - 1].0 - points[k].0;
                    let mut n = 1.0;
                    // Repetition n starts where the one before it ends.
                    while td + points[k].0 + n * period < tstop {
                        out.extend(points[k + 1..].iter().map(|p| td + p.0 + n * period));
                        n += 1.0;
                    }
                }
            }
        }
        out.retain(|&t| t > 0.0 && t < tstop);
        out
    }

    /// The breakpoints where the waveform jumps (a PULSE or PWL whose
    /// repetition doesn't start at the value the last one ended at) or
    /// starts to curve (a delayed SIN, an EXP's rise and fall).
    pub fn corners(&self, tstop: f64) -> Vec<Corner> {
        // The step over which the chord of a curve whose second derivative
        // is `1 / scale^2` of its amplitude is off by 1e-4 of it.
        let curve = |t: f64, scale: f64| Corner {
            t,
            jump: false,
            first_step: 8e-4f64.sqrt() * scale,
        };
        let jumps = |first: f64, period: f64| {
            (0..)
                .map(move |n| first + f64::from(n) * period)
                .take_while(|&t| t < tstop)
                .map(|t| Corner {
                    t,
                    jump: true,
                    first_step: f64::INFINITY,
                })
                .collect()
        };
        let mut out: Vec<Corner> = match *self {
            Wave::Constant(_) | Wave::Sffm { .. } => Vec::new(),
            // (A difference of rounding size is not a jump.)
            Wave::Pulse {
                v1, v2, td, per, ..
            } if (self.value(td + per) - v1).abs() > 1e-9 * (v2 - v1).abs() => jumps(td + per, per),
            Wave::Pulse { .. } => Vec::new(),
            Wave::Sin { td, freq, .. } => vec![curve(td, 1.0 / (2.0 * PI * freq.abs()))],
            Wave::Exp {
                td1,
                tau1,
                td2,
                tau2,
                ..
            } => vec![curve(td1, tau1), curve(td2, tau2)],
            Wave::Pwl {
                ref points,
                repeat_from: Some(k),
                td,
            } if points[k].1 != points[points.len() - 1].1 => {
                let end = points[points.len() - 1].0;
                jumps(td + end, end - points[k].0)
            }
            Wave::Pwl { .. } => Vec::new(),
        };
        out.retain(|c| c.t > 0.0 && c.t < tstop);
        out
    }
}

/// How far past the start of a repetition `t` may be and still count as the
/// end of the one before, which is the same instant: the rounding of `t`.
/// If the values there differ, the jump must be on the same side of the
/// breakpoint every time (see [`Corner::jump`]).
fn wrap_tolerance(t: f64, td: f64, end: f64) -> f64 {
    16.0 * f64::EPSILON * (t.abs() + td + end.abs())
}

/// A PWL's value at time `t`: linear between its points, constant before
/// the first and (without repetition) after the last. With repetition from
/// point `k`, the stretch from that point to the last one repeats forever.
fn pwl_value(points: &[(f64, f64)], repeat_from: Option<usize>, t: f64, td: f64) -> f64 {
    let (end, last) = points[points.len() - 1];
    let mut time = t - td;
    if time > end {
        let Some(k) = repeat_from else {
            return last;
        };
        let from = points[k].0;
        let period = end - from;
        time -= period * ((time - from) / period).floor();
        if time - from <= wrap_tolerance(t, td, end) {
            return last;
        }
    }
    let i = points.partition_point(|p| p.0 < time);
    if i == 0 {
        return points[0].1;
    }
    if i == points.len() {
        return last;
    }
    let ((t0, v0), (t1, v1)) = (points[i - 1], points[i]);
    v0 + (v1 - v0) * ((time - t0) / (t1 - t0))
}

/// The value a source takes in the DC operating point: its DC value if it
/// has one, otherwise its time function at t = 0 (as ngspice does), or 0.
/// At t = 0 no function depends on the `.tran` defaults (delays are
/// never negative), so this holds for a bare `.op` too.
pub(crate) fn dc_value(name: &str, spec: &SourceSpec) -> Result<f64, DeviceError> {
    // (For `.op` and the operating point of `.ac`; ngspice's MODEDCOP.)
    match spec.dc {
        Some(v) => Ok(v),
        // Any tstep and tstop give the same value at t = 0.
        None => Ok(Wave::new(name, spec, 1.0, 1.0)?.value(0.0)),
    }
}

/// The value a source takes in a transient run's own operating point
/// (ngspice's MODETRANOP): its time function at t = 0 whenever it has one,
/// even if it also has a DC value (`vsrcload.c` uses the DC value only in
/// MODEDCOP), so the run starts where its sources start. Otherwise its DC
/// value, or 0.
pub(crate) fn tran_op_value(name: &str, spec: &SourceSpec) -> Result<f64, DeviceError> {
    match spec.tran {
        // Any tstep and tstop give the same value at t = 0.
        Some(_) => Ok(Wave::new(name, spec, 1.0, 1.0)?.value(0.0)),
        None => Ok(spec.dc.unwrap_or(0.0)),
    }
}

/// The source's value in a DC solution of `mode`.
pub(crate) fn dc_mode_value(
    name: &str,
    spec: &SourceSpec,
    mode: DcMode,
) -> Result<f64, DeviceError> {
    match mode {
        DcMode::Op => dc_value(name, spec),
        DcMode::TranOp => tran_op_value(name, spec),
    }
}

/// The source's AC phasor `(re, im)`: its `AC mag phase`, or 0.
pub(crate) fn phasor(spec: &SourceSpec) -> (f64, f64) {
    match spec.ac {
        Some(a) => {
            let ph = a.phase_degrees.to_radians();
            (a.magnitude * ph.cos(), a.magnitude * ph.sin())
        }
        None => (0.0, 0.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(src: &str, tstep: f64, tstop: f64) -> Wave {
        let n = spice_netlist::parse(&format!("t\nV1 a 0 {src}\nR1 a 0 1\n.op\n.end\n")).unwrap();
        Wave::new(
            "v1",
            n.elements[0].card.source.as_ref().unwrap(),
            tstep,
            tstop,
        )
        .unwrap()
    }

    #[test]
    fn pulse_corners_and_period() {
        let w = wave("PULSE(0 5 10u 1u 2u 100u 250u)", 1e-6, 1e-3);
        for (t, v) in [
            (0.0, 0.0),
            (10e-6, 0.0),
            (10.5e-6, 2.5),
            (11e-6, 5.0),
            (111e-6, 5.0),
            (112e-6, 2.5),
            (113e-6, 0.0),
            (260.5e-6, 2.5),
            (511e-6, 5.0),
        ] {
            assert!((w.value(t) - v).abs() < 1e-9, "t={t}: {}", w.value(t));
        }
        let b = w.breakpoints(0.3e-3);
        let want = [10e-6, 11e-6, 111e-6, 113e-6, 260e-6, 261e-6];
        assert_eq!(b.len(), want.len(), "{b:?}");
        for (x, y) in b.iter().zip(want) {
            assert!((x - y).abs() < 1e-15, "{b:?}");
        }
    }

    #[test]
    fn pulse_defaults_follow_ngspice() {
        // tr, tf = tstep; pw, per = tstop.
        let w = wave("PULSE(1 2)", 1e-6, 1e-3);
        assert_eq!(
            w,
            Wave::Pulse {
                v1: 1.0,
                v2: 2.0,
                td: 0.0,
                tr: 1e-6,
                tf: 1e-6,
                pw: 1e-3,
                per: 1e-3
            }
        );
        // Exactly five parameters: pw = 0. Zero tr means tstep.
        match wave("PULSE(0 1 0 0 3u)", 1e-6, 1e-3) {
            Wave::Pulse { tr, tf, pw, .. } => assert_eq!((tr, tf, pw), (1e-6, 3e-6, 0.0)),
            w => panic!("{w:?}"),
        }
    }

    #[test]
    fn sin_values_and_defaults() {
        let w = wave("SIN(1 2 1k 1m 0 90)", 1e-6, 5e-3);
        // Before the delay: vo + va sin(phase).
        assert!((w.value(0.5e-3) - 3.0).abs() < 1e-12);
        // A quarter period after the delay, the phase has advanced 90°.
        assert!((w.value(1.25e-3) - 1.0).abs() < 1e-12);
        assert_eq!(w.breakpoints(5e-3), [1e-3]);
        // freq defaults to 1 / tstop.
        match wave("SIN(0 1)", 1e-6, 5e-3) {
            Wave::Sin { freq, .. } => assert_eq!(freq, 200.0),
            w => panic!("{w:?}"),
        }
    }

    #[test]
    fn exp_values_and_defaults() {
        let w = wave("EXP(1 3 5u 3u 30u 8u)", 1e-6, 1e-4);
        for (t, want) in [
            (0.0, 1.0),
            (5e-6, 1.0),
            (8e-6, 1.0 + 2.0 * (1.0 - (-1f64).exp())),
            (
                38e-6,
                1.0 + 2.0 * (-1f64).exp() - 2.0 * (-33f64 / 3.0).exp(),
            ),
        ] {
            assert!((w.value(t) - want).abs() < 1e-14, "t={t}: {}", w.value(t));
        }
        assert_eq!(w.breakpoints(1e-4), [5e-6, 30e-6]);
        assert_eq!(
            wave("EXP(0 1)", 1e-6, 1e-4),
            Wave::Exp {
                v1: 0.0,
                v2: 1.0,
                td1: 1e-6,
                tau1: 1e-6,
                td2: 2e-6,
                tau2: 1e-6
            }
        );
    }

    #[test]
    fn sffm_starts_at_its_offset() {
        let w = wave("SFFM(0.5 2 50k 4 5k)", 1e-6, 1e-3);
        assert_eq!(w.value(0.0), 0.5);
        let t = 13e-6;
        let phase = 2.0 * PI * 50e3 * t + 4.0 * (2.0 * PI * 5e3 * t).sin();
        assert!((w.value(t) - (0.5 + 2.0 * phase.sin())).abs() < 1e-14);
        // Standard SPICE's defaults: one unmodulated cycle over the run.
        let w = wave("SFFM(0 1)", 1e-6, 1e-3);
        assert!((w.value(0.25e-3) - 1.0).abs() < 1e-14);
    }

    #[test]
    fn pwl_values_delay_and_ends() {
        let w = wave("PWL(1u 1 3u 5 4u 0) td=1u", 1e-6, 1e-3);
        for (t, want) in [
            (0.0, 1.0),
            (2e-6, 1.0),
            (3e-6, 3.0),
            (4e-6, 5.0),
            (4.5e-6, 2.5),
            (5e-6, 0.0),
            (1e-3, 0.0),
        ] {
            assert!((w.value(t) - want).abs() < 1e-9, "t={t}: {}", w.value(t));
        }
        let b = w.breakpoints(1e-3);
        assert_eq!(b.len(), 3, "{b:?}");
        // A single point is a constant.
        assert_eq!(wave("PWL(1u 2)", 1e-6, 1e-3).value(5e-6), 2.0);
    }

    #[test]
    fn pwl_repeats_from_a_point() {
        // 0 to 1 once, then a sawtooth from 1 up to 3, every 2 us.
        let w = wave("PWL(0 0 1u 1 3u 3) r=1u", 1e-6, 10e-6);
        for (t, want) in [(0.5e-6, 0.5), (3e-6, 3.0), (3.5e-6, 1.5), (6e-6, 2.0)] {
            assert!((w.value(t) - want).abs() < 1e-9, "t={t}: {}", w.value(t));
        }
        // Every wrap is a breakpoint, where the value is the end's, and it
        // is the start's just after.
        let b = w.breakpoints(10e-6);
        assert_eq!(b.len(), 5, "{b:?}");
        for &t in &b[1..] {
            assert_eq!(w.value(t), 3.0, "t={t:e}");
            assert!((w.value(t + 1e-12) - 1.0).abs() < 1e-5, "t={t:e}");
        }
    }

    #[test]
    fn only_real_jumps_are_jumps() {
        for (src, jumps) in [
            ("PULSE(0 1 0 3.3u 7.7u 0 11u)", 0), // continuous but for rounding
            ("PULSE(0 1 0 10u 1u 5u 10u)", 9),
            ("PWL(0 0 5u 1 10u 0) r=0", 0),
            ("PWL(0 0 10u 1) r=0", 9),
            ("PWL(0 0 10u 1)", 0),
        ] {
            let c = wave(src, 1e-6, 1e-4).corners(1e-4);
            assert_eq!(c.iter().filter(|c| c.jump).count(), jumps, "{src}: {c:?}");
        }
    }

    #[test]
    fn senseless_functions_are_refused() {
        for src in [
            "EXP(0 1 -1u)",
            "EXP(0 1 1u 1u 0.5u)",
            "EXP(0 1 1u -1u)",
            "PWL(0 0 1u 1) td=-1u",
        ] {
            let n = spice_netlist::parse(&format!("t\nV1 a 0 {src}\n.end\n")).unwrap();
            let spec = n.elements[0].card.source.as_ref().unwrap();
            assert!(Wave::new("v1", spec, 1e-6, 1e-3).is_err(), "{src}");
        }
    }

    #[test]
    fn dc_value_is_the_value_at_zero() {
        let spec = |src: &str| {
            let n =
                spice_netlist::parse(&format!("t\nV1 a 0 {src}\nR1 a 0 1\n.op\n.end\n")).unwrap();
            n.elements[0].card.source.clone().unwrap()
        };
        assert_eq!(dc_value("v1", &spec("PULSE(1 2)")).unwrap(), 1.0);
        assert_eq!(dc_value("v1", &spec("DC 3 PULSE(1 2)")).unwrap(), 3.0);
        assert!((dc_value("v1", &spec("SIN(1 2 1k 0 0 30)")).unwrap() - 2.0).abs() < 1e-15);
        assert_eq!(dc_value("v1", &spec("AC 1")).unwrap(), 0.0);
        assert_eq!(dc_value("v1", &spec("PWL(0 2 1u 3)")).unwrap(), 2.0);
        assert_eq!(dc_value("v1", &spec("EXP(4 5)")).unwrap(), 4.0);
        assert_eq!(dc_value("v1", &spec("SFFM(6 1 1k)")).unwrap(), 6.0);
        // A transient's operating point uses the function even with a DC value.
        assert_eq!(tran_op_value("v1", &spec("DC 3 PULSE(1 2)")).unwrap(), 1.0);
        assert_eq!(tran_op_value("v1", &spec("DC 3 AC 1")).unwrap(), 3.0);
        assert!(matches!(
            dc_value("v1", &spec("PULSE(1 2 -1u)")),
            Err(DeviceError::Unsupported(_))
        ));
    }
}
