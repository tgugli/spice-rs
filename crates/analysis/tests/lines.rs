//! Transmission lines against closed-form answers.

use spice_analysis::{run, AcSweep, AnalysisResult, Waveform};
use std::f64::consts::PI;

fn result(body: &str) -> AnalysisResult {
    let n = spice_netlist::parse(&format!("t\n{body}\n.end\n")).unwrap();
    let mut all = run(&n).unwrap();
    assert_eq!(all.len(), 1);
    all.remove(0)
}

fn tran(body: &str) -> Waveform {
    match result(body) {
        AnalysisResult::Tran(w) => w,
        other => panic!("{other:?}"),
    }
}

fn ac(body: &str) -> AcSweep {
    match result(body) {
        AnalysisResult::Ac(s) => s,
        other => panic!("{other:?}"),
    }
}

/// The largest difference of `signal` from `exact` over the run.
fn worst(w: &Waveform, signal: &str, exact: impl Fn(f64) -> f64) -> f64 {
    let v = &w.voltages[signal];
    let errors = w.time.iter().zip(v).map(|(t, v)| (v - exact(*t)).abs());
    errors.fold(0.0, f64::max)
}

/// A ramp from 0 to 1 over `rise`, starting at 0.
fn ramp(t: f64, rise: f64) -> f64 {
    (t / rise).clamp(0.0, 1.0)
}

#[test]
fn a_lossless_line_follows_the_lattice_diagram() {
    // A 1 V step behind 25 ohms into a 50 ohm line of 3 ns, open to 150
    // ohms: reflections of -1/3 at the source and 1/2 at the load. The rise
    // time and the delay don't share a grid with the steps.
    let line = "V1 in 0 PULSE(0 1 0 0.37n 0.37n 1 2)\nRs in a 25\nRL b 0 150\n.tran 0.1n 40n\n";
    let (gs, gl) = (-1.0 / 3.0, 0.5);
    let far = |t: f64| {
        (0..8)
            .map(|k| {
                let wave = 2.0 / 3.0 * (1.0 + gl) * f64::powi(gs * gl, k);
                wave * ramp(t - (2 * k + 1) as f64 * 3e-9, 0.37e-9)
            })
            .sum()
    };
    for element in [
        "T1 a 0 b 0 Z0=50 TD=3n",
        "T1 a 0 b 0 Z0=50 F=100meg NL=0.3",
        "O1 a 0 b 0 lc\n.model lc LTRA(L=75n C=30p LEN=2)",
    ] {
        let w = tran(&format!("{line}{element}"));
        let e = worst(&w, "b", far);
        assert!(e < 1e-6, "{element}: {e:e}");
    }
}

#[test]
fn a_line_starts_from_its_operating_point() {
    // Nothing moves, so nothing may change: 2 V across 100 + 30 + 70 ohms,
    // with the line's own resistance in the middle.
    for model in [
        "LTRA(R=30 L=100n C=40p LEN=1)",
        "LTRA(R=10 C=40p LEN=3)",
        "LTRA(R=15 L=1n C=40p LEN=2)",
    ] {
        let w = tran(&format!(
            "V1 in 0 2\nRs in a 100\nO1 a 0 b 0 m\nRL b 0 70\n.model m {model}\n.tran 0.1n 20n"
        ));
        for (node, want) in [("a", 1.0), ("b", 0.7)] {
            let e = worst(&w, node, |_| want);
            assert!(e < 1e-9, "{model} v({node}): {e:e}");
        }
    }
}

/// The largest difference of `signal` from `exact`, except within 1 fs of a
/// multiple of 0.5 ns, where jumps are.
fn worst_between_jumps(w: &Waveform, signal: &str, exact: impl Fn(f64) -> f64) -> f64 {
    let v = &w.voltages[signal];
    let errors = w.time.iter().zip(v).filter_map(|(t, v)| {
        let near = (t / 0.5e-9).round() * 0.5e-9;
        ((t - near).abs() > 1e-15).then(|| (v - exact(*t)).abs())
    });
    errors.fold(0.0, f64::max)
}

#[test]
fn a_jump_crosses_a_line_and_comes_back() {
    // A sawtooth that rises from 0 to 1 V in 4 ns and jumps back, behind 25
    // ohms into a 50 ohm line of 3 ns, open to 150 ohms.
    let saw = |t: f64| (t.max(0.0) / 4e-9).fract();
    let (gs, gl) = (-1.0 / 3.0, 0.5);
    let far = |t: f64| {
        let wave = |k: i32| {
            2.0 / 3.0 * (1.0 + gl) * f64::powi(gs * gl, k) * saw(t - (2 * k + 1) as f64 * 3e-9)
        };
        (0..8).map(wave).sum()
    };
    for element in [
        "T1 a 0 b 0 Z0=50 TD=3n",
        "O1 a 0 b 0 lc\n.model lc LTRA(L=75n C=30p LEN=2)",
    ] {
        let w = tran(&format!(
            "V1 in 0 PWL(0 0 4n 1) r=0\nRs in a 25\nRL b 0 150\n.tran 0.1n 40n\n{element}"
        ));
        let e = worst_between_jumps(&w, "b", far);
        assert!(e < 1e-6, "{element}: {e:e}");
    }
}

#[test]
fn a_line_starts_from_its_initial_conditions() {
    // At rest without voltage, with a source that is on from the start: half
    // of it enters the line at once, and arrives after 3 ns.
    for element in [
        "T1 a 0 b 0 Z0=50 TD=3n",
        "O1 a 0 b 0 lc\n.model lc LTRA(L=75n C=30p LEN=2)",
    ] {
        let w = tran(&format!(
            "V1 in 0 1\nRs in a 50\nRL b 0 50\n.tran 0.1n 10n uic\n{element}"
        ));
        let e = worst_between_jumps(&w, "a", |_| 0.5);
        assert!(e < 1e-6, "{element} v(a): {e:e}");
        let e = worst_between_jumps(&w, "b", |t| if t > 3e-9 { 0.5 } else { 0.0 });
        assert!(e < 1e-6, "{element} v(b): {e:e}");
    }
    // Held at 1 V at one end by .ic and let go at t = 0. The 20 mA that flowed
    // into the matched load make it all one forward wave, whose end takes 3 ns
    // to arrive.
    let w = tran("Rs a 0 50\nRL b 0 50\nT1 a 0 b 0 Z0=50 TD=3n\n.ic v(a)=1\n.tran 0.1n 10n");
    let e = worst_between_jumps(&w, "a", |_| 0.0);
    assert!(e < 1e-6, "v(a): {e:e}");
    let e = worst_between_jumps(&w, "b", |t| if t < 3e-9 { 1.0 } else { 0.0 });
    assert!(e < 1e-6, "v(b): {e:e}");
}

#[test]
fn a_lossy_line_takes_a_sudden_change() {
    // The current into a lossy line that is suddenly connected to a source
    // starts as a spike. A long step from there would put a huge charge into
    // the line. The far end, open but for 1 Mohm, must rise as the open line's
    // step response does (see below), and never past the source.
    let open = |t: f64, rc: f64| {
        let term = |n: i32| {
            let k = f64::from(2 * n + 1);
            f64::powi(-1.0, n) / k * (-k * k * PI * PI * t / (4.0 * rc)).exp()
        };
        if t < 5e-3 * rc {
            0.0
        } else {
            1.0 - 4.0 / PI * (0..60).map(term).sum::<f64>()
        }
    };
    let switch = "V1 in 0 1\nVc c 0 PULSE(0 1 0 1u 1u 1 2)\nS1 in a c 0 sw\nR1 a 0 1meg\n\
                  .model sw SW(VT=0.5 RON=1 ROFF=1g)\n.tran 0.1u 6u\n";
    for (circuit, model, start, rc) in [
        (switch, "LTRA(R=1k C=1n LEN=1)", 0.5e-6, 1e-6),
        // (Inductance matters only to the first few percent of the rise.)
        (switch, "LTRA(R=1k L=1u C=1n LEN=1)", 0.5e-6, 1e-6),
        (
            "V1 in 0 1\nR1 in a 1\n.tran .1u 9u uic\n",
            "LTRA(R=1k C=50p LEN=1)",
            0.0,
            50e-9,
        ),
    ] {
        let w = tran(&format!(
            "{circuit}O1 a 0 b 0 m\nRL b 0 1meg\n.model m {model}\n"
        ));
        // The source resistor and the load are each a thousandth of the line.
        let e = worst(&w, "b", |t| open(t - start, rc));
        assert!(e < 5e-3, "{model}: {e:e}");
    }
    // A source that jumps back from 1 V to 0 every 3 us.
    let w = tran(
        "V1 in 0 PULSE(0 1 0 1u 1u 5u 3u)\nR1 in a 1\nO1 a 0 b 0 m\nRL b 0 1meg\n\
         .model m LTRA(R=1k C=50p LEN=1)\n.tran .1u 9u",
    );
    for v in &w.voltages["b"] {
        assert!((-1e-6..1.0).contains(v), "{v}");
    }
    let end = *w.voltages["b"].last().unwrap();
    assert!((end - 1.0).abs() < 2e-3, "{end}");
}

#[test]
fn an_rc_line_diffuses() {
    // An open RC line driven by a step: v(end) = 1 - 4/pi sum (-1)^n / (2 n
    // + 1) exp(-(2 n + 1)^2 pi^2 t / (4 R C)). The rise time is short enough
    // to stand for a step half of it later.
    let (rc, rise) = (1e-6, 1e-10);
    let exact = |t: f64| {
        let t = t - rise / 2.0;
        if t < 1e-3 * rc {
            return 0.0;
        }
        let term = |n: i32| {
            let k = f64::from(2 * n + 1);
            f64::powi(-1.0, n) / k * (-k * k * PI * PI * t / (4.0 * rc)).exp()
        };
        1.0 - 4.0 / PI * (0..60).map(term).sum::<f64>()
    };
    let w = tran(
        "V1 a 0 PULSE(0 1 0 100p 100p 1 2)\nO1 a 0 b 0 m\nRL b 0 1t\n\
         .model m LTRA(R=1k C=1n LEN=1)\n.tran 10n 3u",
    );
    let e = worst(&w, "b", exact);
    // (The current's spike at the edge sets the scale its steps are held to,
    // and what comes out is as accurate as the current.)
    assert!(e < 5e-4, "{e:e}");
}

#[test]
fn a_lossy_front_arrives_attenuated() {
    // Matched to Z0 = 50 ohms at the source, whose half of the step enters
    // the line at once: just after T = 5 ns, exp(-R / (2 Z0)) of it leaves
    // an open end, doubled.
    let w = tran(
        "V1 in 0 PULSE(0 1 0 1p 1p 1 2)\nRs in a 50\nO1 a 0 b 0 m\nRL b 0 1t\n\
         .model m LTRA(R=40 L=250n C=100p LEN=1)\n.tran 10p 6n",
    );
    let k = w.time.iter().position(|t| *t > 5.001e-9).unwrap();
    let (v, want) = (w.voltages["b"][k], (-0.4_f64).exp());
    assert!((v - want).abs() < 2e-3, "{v} {want}");
    let before = w.time.iter().zip(&w.voltages["b"]);
    for (_, v) in before.take_while(|(t, _)| **t < 5e-9) {
        assert!(v.abs() < 1e-9, "{v}");
    }
}

#[test]
fn ac_matches_the_hyperbolic_functions() {
    // An open line passes 1 / cosh(gamma l) of the voltage that drives it.
    for (model, r, l, c) in [
        ("LTRA(R=30 L=100n C=40p LEN=2)", 60.0, 200e-9, 80e-12),
        ("LTRA(R=30 C=40p LEN=2)", 60.0, 0.0, 80e-12),
    ] {
        let s = ac(&format!(
            "V1 a 0 AC 1\nO1 a 0 b 0 m\nRL b 0 1t\n.model m {model}\n.ac dec 5 1 1g"
        ));
        for (f, v) in s.freq.iter().zip(&s.voltages["b"]) {
            let w = 2.0 * PI * f;
            let z = num_complex::Complex64::new(r, w * l);
            let y = num_complex::Complex64::new(0.0, w * c);
            let want = 1.0 / (z * y).sqrt().cosh();
            assert!((v - want).norm() < 1e-9, "{model} {f:e}: {v} {want}");
        }
    }
}

#[test]
fn a_resistive_line_is_the_same_everywhere() {
    // An RG line into 1 kohm: v2 from the exact two-port at DC.
    let (r, g, load) = (200.0_f64, 1e-3_f64, 1e3);
    let (u, z0) = ((r * g).sqrt(), (r / g).sqrt());
    let want = 1.0 / (u.cosh() + z0 / load * u.sinh());
    let body = "V1 a 0 1\nO1 a 0 b 0 m\nRL b 0 1k\n.model m LTRA(R=100 G=0.5m LEN=2)\n";
    match result(&format!("{body}.op")) {
        AnalysisResult::Op(op) => assert!((op.voltages["b"] - want).abs() < 1e-12),
        other => panic!("{other:?}"),
    }
    let w = tran(&format!("{body}.tran 1n 10n"));
    assert!(worst(&w, "b", |_| want) < 1e-12);
}
