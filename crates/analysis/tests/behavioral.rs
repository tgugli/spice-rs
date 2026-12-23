//! Behavioral sources (`B`, `VALUE`, `TABLE`, `POLY`) in whole circuits,
//! against closed-form answers.

use spice_analysis::{run, AnalysisResult, SimError, Waveform};
use spice_netlist::parse;

fn analyze(body: &str) -> Result<AnalysisResult, SimError> {
    let n = parse(&format!("t\n{body}\n.end\n")).map_err(|e| SimError::Netlist {
        line: e.line,
        message: e.message,
    })?;
    run(&n).map(|mut r| r.pop().expect("one analysis"))
}

fn op(body: &str, signal: &str) -> Result<f64, SimError> {
    let AnalysisResult::Op(p) = analyze(&format!("{body}\n.op"))? else {
        panic!("not an operating point")
    };
    let all = p.voltages.iter().chain(&p.currents);
    let v = all.clone().find(|(n, _)| *n == signal).map(|(_, v)| *v);
    Ok(v.unwrap_or_else(|| panic!("no {signal}")))
}

fn tran(body: &str) -> Waveform {
    match analyze(body) {
        Ok(AnalysisResult::Tran(w)) => w,
        other => panic!("{other:?}"),
    }
}

/// Check `v(o)` against `want` at every time point not within `margin` of
/// one of `jumps`.
fn check(w: &Waveform, want: impl Fn(f64) -> f64, jumps: &[f64], margin: f64, tol: f64) {
    for (t, v) in w.time.iter().zip(&w.voltages["o"]) {
        if jumps.iter().any(|j| (t - j).abs() < margin) {
            continue;
        }
        assert!((v - want(*t)).abs() < tol, "t={t:e}: {v} vs {}", want(*t));
    }
}

#[test]
fn a_current_leaves_the_first_node_and_a_voltage_reports_its_branch() {
    let body = "V1 a 0 3\nB1 o 0 I = 1m*v(a)\nR1 o 0 1k";
    assert!((op(body, "o").unwrap() + 3.0).abs() < 1e-12);
    // 3 V into 1k: the source delivers 3 mA, so its current is negative;
    // B2 reads it.
    let body = "V1 a 0 3\nB1 b 0 V = v(a)\nR1 b 0 1k\nB2 o 0 V = i(b1)*1k\nR2 o 0 1";
    assert!((op(body, "b1").unwrap() + 3e-3).abs() < 1e-15);
    assert!((op(body, "o").unwrap() + 3.0).abs() < 1e-12);
}

#[test]
fn hard_operating_points_converge() {
    // 1 mA into a diode law, starting from 0 V, where it hardly conducts.
    let body = "I1 0 o 1m\nB1 o 0 I = 1e-12*(exp(v(o)/0.02585) - 1)";
    let want = 0.02585 * (1e-3f64 / 1e-12 + 1.0).ln();
    assert!((op(body, "o").unwrap() - want).abs() < 1e-9);
    // x^2 = 1e12 through feedback: far from the start, and flat there.
    let body = "I1 0 o 1e6\nB1 o 0 I = 1e-6*v(o)^2 + v(o)*1e-9";
    let v = op(body, "o").unwrap();
    assert!((v / 1e6 - 1.0).abs() < 1e-3, "{v}");
    // ln and 1/x have no value at the starting guess of 0 V, and Newton's
    // first steps would leave ln's domain.
    let body = "V1 a 0 10\nR1 a o 1k\nB1 o 0 I = 1m*ln(v(o)) + 1m/v(o)";
    let v = op(body, "o").unwrap();
    assert!(((10.0 - v) - v.ln() - 1.0 / v).abs() < 1e-8, "{v}");
    // An infinite slope at the answer.
    let body = "V1 a 0 0\nR1 a 0 1\nB1 o 0 V = 1 + sqrt(v(a))\nR2 o 0 1";
    assert!((op(body, "o").unwrap() - 1.0).abs() < 1e-12);
}

#[test]
fn an_expression_with_no_value_is_an_error() {
    for e in ["1/v(a)", "ln(v(a))", "sqrt(v(a) - 1)", "(v(a) - 1)^1.5"] {
        let body = format!("V1 a 0 0\nR1 a 0 1\nB1 o 0 V = {e}\nR2 o 0 1");
        assert!(op(&body, "o").is_err(), "{e}: {:?}", op(&body, "o"));
    }
}

#[test]
fn unknown_references_are_refused() {
    for (e, why) in [
        ("i(vx)", "is not in the netlist"),
        ("i(r2)", "has no branch current"),
        ("2*gain", "\"gain\" is not defined"),
        ("temper", "\"temper\" is not supported"),
        ("foo(1)", "function foo() is not supported"),
    ] {
        let m = op(&format!("B1 o 0 V = {e}\nR2 o 0 1"), "o")
            .expect_err(e)
            .to_string();
        assert!(m.contains("line 2: b1: ") && m.contains(why), "{e}: {m}");
    }
}

#[test]
fn jumps_in_time_and_voltage_are_located() {
    // A step at 1/3 ms, which no time step lands on by itself.
    let w = tran("B1 o 0 V = time > 1m/3 ? 5 : -1\nR1 o 0 1\n.tran 10u 1m");
    let t0 = 1e-3 / 3.0;
    check(&w, |t| if t > t0 { 5.0 } else { -1.0 }, &[], 0.0, 1e-12);
    // The step's own interval is short enough to look vertical.
    let i = w.voltages["o"].iter().position(|v| *v > 0.0).unwrap();
    assert!(w.time[i] - w.time[i - 1] < 1e-10);
    // A comparator on a sine: high for half of each period, from 1/12 on.
    let w = tran("V1 a 0 SIN(0 1 1k)\nB1 o 0 V = v(a) > 0.5\nR1 o 0 1\n.tran 10u 2m");
    let high = |t: f64| {
        let x = (t * 1e3).fract();
        f64::from(u8::from(x > 1.0 / 12.0 && x < 5.0 / 12.0))
    };
    let edges = [1.0, 5.0, 13.0, 17.0].map(|k| k * 1e-3 / 12.0);
    check(&w, high, &edges, 1e-9, 1e-12);
    // Steps of a staircase, and a step function charging a capacitor.
    let w = tran("B1 o 0 V = floor(time*3k)\nR1 o 0 1\n.tran 10u 1m");
    check(
        &w,
        |t| (t * 3e3).floor(),
        &[t0, 2.0 * t0, 1e-3],
        1e-9,
        1e-12,
    );
    let w = tran("B1 0 o I = 1m*u(time - 0.25m)\nC1 o 0 1u\nR1 o 0 1g\n.tran 10u 1m");
    check(&w, |t| 1e3 * (t - 0.25e-3).max(0.0), &[], 0.0, 1e-5);
}

#[test]
fn corners_and_smooth_functions_of_time_are_followed() {
    let w = tran("B1 o 0 V = abs(sin(2*pi*1k*time))\nR1 o 0 1\n.tran 10u 2m");
    let s = |t: f64| (2.0 * std::f64::consts::PI * 1e3 * t).sin().abs();
    check(&w, s, &[], 0.0, 1e-12);
    // Between points too: linear interpolation at the midpoints.
    for (t, v) in w.time.windows(2).zip(w.voltages["o"].windows(2)) {
        let mid = s(0.5 * (t[0] + t[1]));
        assert!((0.5 * (v[0] + v[1]) - mid).abs() < 1e-3, "t={:e}", t[0]);
    }
}

#[test]
fn ac_uses_the_slope_at_the_bias() {
    let body = "V1 a 0 DC 2 AC 1\nE1 o 0 VALUE={v(a)^3}\nR1 o 0 1\n\
                G1 0 p POLY(1) a 0 0 0 1\nR2 p 0 1\n.ac dec 1 1k 1k";
    let Ok(AnalysisResult::Ac(a)) = analyze(body) else {
        panic!("no AC result")
    };
    assert!((a.voltages["o"][0].re - 12.0).abs() < 1e-9);
    assert!((a.voltages["p"][0].re - 4.0).abs() < 1e-9);
    assert_eq!(a.voltages["o"][0].im, 0.0);
    // An infinite slope is refused, not reported as a number.
    let body = "V1 a 0 DC 0 AC 1\nB1 o 0 V = sqrt(v(a))\nR1 o 0 1\n.ac dec 1 1k 1k";
    assert!(analyze(body).is_err());
}

#[test]
fn jumps_in_an_unchosen_side_are_no_events() {
    let points = |e: &str| {
        let w = tran(&format!(
            "V1 a 0 SIN(0 1 1k)\nB1 o 0 V = {e}\nR1 o 0 1\n.tran 10u 1m"
        ));
        w.time.len()
    };
    let plain = points("v(a)");
    assert_eq!(points("v(a) > -2 ? v(a) : floor(1000*v(a))"), plain);
    // floor() has no value while its side isn't chosen.
    let n = points("v(a) > 0 ? floor(3*sqrt(v(a))) : 0");
    assert!(n < 1000, "{n} points");
}

#[test]
fn large_jumps_converge() {
    for (e, want) in [
        ("V = v(a) > 0.5 ? 1e7 : 0", 1e7),
        ("V = v(a) > 0.3 ? 1e7 : 0", 1e7),
        ("V = 1e7*u(v(a)-0.5)", 1e7),
        ("V = 1e7*floor(5*v(a))", 5e7),
        ("I = v(a) > 0.5 ? -2e6 : 0", 2e6),
    ] {
        let v = op(&format!("V1 a 0 1\nB1 o 0 {e}\nR1 o 0 1"), "o").unwrap();
        assert!((v / want - 1.0).abs() < 1e-9, "{e}: {v}");
        let w = tran(&format!(
            "V1 a 0 PULSE(0 1 10u 10u 10u 1)\nB1 o 0 {e}\nR1 o 0 1\n.tran 1u 50u"
        ));
        let v = *w.voltages["o"].last().unwrap();
        assert!((v / want - 1.0).abs() < 1e-9, "{e}: {v} in the transient");
    }
}
