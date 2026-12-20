//! Independent source values: DC, AC phasor, and PULSE and SIN over time as
//! ngspice evaluates them, with its defaults (which depend on the `.tran`
//! card). Shared by [`crate::vsource`] and [`crate::isource`].

use crate::{DcMode, DeviceError};
use spice_netlist::{SourceSpec, TranFunction};

/// A source's time function with every default filled in.
#[derive(Debug, Clone, Copy, PartialEq)]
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
    /// `freq` defaults to `1 / tstop` (also when given as 0). A source with
    /// no time function holds its DC value (0 if it has none).
    pub fn new(name: &str, spec: &SourceSpec, tstep: f64, tstop: f64) -> Result<Wave, DeviceError> {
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
                freq: match freq {
                    Some(f) if f != 0.0 => f,
                    _ => 1.0 / tstop,
                },
                td: check_delay(name, td)?,
                theta: theta.unwrap_or(0.0),
                phase: phase_degrees.unwrap_or(0.0).to_radians(),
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
                    vo + va
                        * (2.0 * std::f64::consts::PI * freq * time + phase).sin()
                        * (-time * theta).exp()
                }
            }
        }
    }

    /// The times in `(0, tstop)` where the waveform has a corner, at which a
    /// transient run must place a time point: every PULSE corner, and the
    /// start of a delayed SIN.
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
        }
        out.retain(|&t| t > 0.0 && t < tstop);
        out
    }
}

/// The value a source takes in the DC operating point: its DC value if it
/// has one, otherwise its time function at t = 0 (as ngspice does), or 0.
/// At t = 0 neither function depends on the `.tran` defaults (delays are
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
        // A transient's operating point uses the function even with a DC value.
        assert_eq!(tran_op_value("v1", &spec("DC 3 PULSE(1 2)")).unwrap(), 1.0);
        assert_eq!(tran_op_value("v1", &spec("DC 3 AC 1")).unwrap(), 3.0);
        assert!(matches!(
            dc_value("v1", &spec("PULSE(1 2 -1u)")),
            Err(DeviceError::Unsupported(_))
        ));
    }
}
