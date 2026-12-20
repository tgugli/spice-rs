//! End-to-end tests against hand-computable answers: netlist in, numbers out.
//!
//! Each circuit here is also a golden netlist. The `golden_*` tests hold
//! ngspice's output to the same closed form and the same tolerance, which
//! checks the formulas and the golden data before the simulator is held to
//! them. The `sim_*` tests are the simulator's acceptance criteria.

use spice_acceptance::analytic::{
    diode_series_voltage, rc_step, rlc_series_ac_vr, rlc_series_step_vc, GMIN,
};
use spice_acceptance::{
    interp, netlist_text, only_ac, only_op, only_tran, simulate, tolerances, Golden,
};
use spice_analysis::Complex64;

// Component values, matching the netlists named in each test.
const RC_TAU: f64 = 1e3 * 1e-6; // tran_rc_step: R1 = 1k, C1 = 1u
const RLC_L: f64 = 1e-3;
const RLC_C: f64 = 1e-6;
const RLC_R_UNDER: f64 = 10.0; // tran_rlc_under, ac_rlc_series
const RLC_R_OVER: f64 = 200.0; // tran_rlc_over
const PULSE_RISE: f64 = 1e-9; // every step source rises over 1 ns

// ---------------------------------------------------------------- checks

fn check_divider(v_in: f64, v_mid: f64, i_v1: f64) -> Result<(), String> {
    let rel = tolerances().analytic.dc_rel;
    // V1 = 10 V across R1 = 1k and R2 = 3k in series.
    let expected = [
        ("v(in)", v_in, 10.0),
        ("v(mid)", v_mid, 7.5),
        ("i(v1)", i_v1, -2.5e-3),
    ];
    for (name, got, want) in expected {
        if (got - want).abs() > rel * want.abs() {
            return Err(format!("{name} = {got:e}, expected {want:e}"));
        }
    }
    Ok(())
}

/// The ramp is 1 ns against microsecond-scale dynamics; shifting the closed
/// form by half the rise time makes its effect negligible.
fn shifted(t: f64) -> f64 {
    (t - PULSE_RISE / 2.0).max(0.0)
}

fn check_rc(t: &[f64], v: &[f64]) -> Result<(), String> {
    let tol = tolerances().analytic.tran_full_scale; // full scale is 1 V
    for (&ti, &vi) in t.iter().zip(v) {
        let want = rc_step(shifted(ti), RC_TAU);
        if (vi - want).abs() > tol {
            return Err(format!("v(out) at t={ti:e} is {vi}, expected {want}"));
        }
    }
    // The textbook check, stated separately: 63.2 % of final value at tau.
    let at_tau = interp(t, v, RC_TAU);
    if (at_tau - (1.0 - (-1.0_f64).exp())).abs() > tol {
        return Err(format!("v(out) at tau is {at_tau}, expected 0.632"));
    }
    Ok(())
}

fn check_rlc_step(t: &[f64], v: &[f64], r: f64) -> Result<(), String> {
    let tol = tolerances().analytic.tran_full_scale;
    let expected: Vec<f64> = t
        .iter()
        .map(|&ti| rlc_series_step_vc(shifted(ti), r, RLC_L, RLC_C))
        .collect();
    let full_scale = expected.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    for ((&ti, &vi), &want) in t.iter().zip(v).zip(&expected) {
        if (vi - want).abs() > tol * full_scale {
            return Err(format!("v(b) at t={ti:e} is {vi}, expected {want}"));
        }
    }
    Ok(())
}

/// Underdamped ringing: the first overshoot has the textbook height, and the
/// response keeps ringing (several peaks above the final value).
fn check_ringing(v: &[f64]) -> Result<(), String> {
    let tol = tolerances().analytic.tran_full_scale;
    let alpha = RLC_R_UNDER / (2.0 * RLC_L);
    let wd = (1.0 / (RLC_L * RLC_C) - alpha * alpha).sqrt();
    let overshoot = 1.0 + (-alpha * std::f64::consts::PI / wd).exp();
    let peak = v.iter().cloned().fold(f64::MIN, f64::max);
    if (peak - overshoot).abs() > tol * overshoot {
        return Err(format!("peak v(b) is {peak}, expected {overshoot}"));
    }
    let peaks = v
        .windows(3)
        .filter(|w| w[1] > w[0] && w[1] >= w[2] && w[1] > 1.0)
        .count();
    if peaks < 3 {
        return Err(format!("only {peaks} peaks above 1 V; expected ringing"));
    }
    Ok(())
}

fn check_rlc_ac(f: &[f64], z: &[Complex64]) -> Result<(), String> {
    let rel = tolerances().analytic.ac_rel;
    for (&fi, &zi) in f.iter().zip(z) {
        let want = rlc_series_ac_vr(fi, RLC_R_UNDER, RLC_L, RLC_C);
        if (zi - want).norm() > rel * want.norm() {
            return Err(format!("v(b) at f={fi:e} is {zi}, expected {want}"));
        }
    }
    // The peak sits at the sweep point closest to 1/(2 pi sqrt(LC)).
    let argmax = |xs: &[f64]| {
        (0..xs.len())
            .max_by(|&a, &b| xs[a].total_cmp(&xs[b]))
            .unwrap()
    };
    let mags: Vec<f64> = z.iter().map(|c| c.norm()).collect();
    let want: Vec<f64> = f
        .iter()
        .map(|&fi| rlc_series_ac_vr(fi, RLC_R_UNDER, RLC_L, RLC_C).norm())
        .collect();
    if argmax(&mags) != argmax(&want) {
        return Err(format!(
            "resonant peak at {:e} Hz, expected {:e} Hz",
            f[argmax(&mags)],
            f[argmax(&want)]
        ));
    }
    Ok(())
}

/// A 1k resistor from source `vs` into a default diode (IS = 1e-14, N = 1).
fn check_diode(vs: f64, v_a: f64, i_v1: f64) -> Result<(), String> {
    let tol = tolerances().analytic;
    let vd = diode_series_voltage(vs, 1e3, 1e-14, 1.0, GMIN);
    if (v_a - vd).abs() > tol.diode_v_abs {
        return Err(format!("v(a) = {v_a}, Shockley solve gives {vd}"));
    }
    let i = -(vs - vd) / 1e3; // into the source's + node
    if (i_v1 - i).abs() > tol.diode_i_rel * i.abs() {
        return Err(format!("i(v1) = {i_v1:e}, Shockley solve gives {i:e}"));
    }
    Ok(())
}

// ------------------------------------------- golden data vs closed form

#[test]
fn golden_divider_matches_hand_calculation() {
    let g = Golden::load("dc_divider");
    check_divider(
        g.column("v(in)")[0],
        g.column("v(mid)")[0],
        g.column("i(v1)")[0],
    )
    .unwrap();
}

#[test]
fn golden_rc_step_matches_closed_form() {
    let g = Golden::load("tran_rc_step");
    check_rc(&g.column("time"), &g.column("v(out)")).unwrap();
}

#[test]
fn golden_rlc_steps_match_closed_form() {
    let g = Golden::load("tran_rlc_under");
    check_rlc_step(&g.column("time"), &g.column("v(b)"), RLC_R_UNDER).unwrap();
    check_ringing(&g.column("v(b)")).unwrap();
    let g = Golden::load("tran_rlc_over");
    check_rlc_step(&g.column("time"), &g.column("v(b)"), RLC_R_OVER).unwrap();
}

#[test]
fn golden_rlc_ac_matches_closed_form() {
    let g = Golden::load("ac_rlc_series");
    let z: Vec<Complex64> = g
        .column("v(b).re")
        .into_iter()
        .zip(g.column("v(b).im"))
        .map(|(re, im)| Complex64::new(re, im))
        .collect();
    check_rlc_ac(&g.column("frequency"), &z).unwrap();
}

#[test]
fn golden_diodes_match_shockley() {
    for (name, vs) in [("diode_forward", 5.0), ("diode_reverse", -5.0)] {
        let g = Golden::load(name);
        check_diode(vs, g.column("v(a)")[0], g.column("i(v1)")[0])
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

// ------------------------------------------------- simulator acceptance

#[test]
#[ignore = "stage 1: parser and linear DC not implemented yet"]
fn sim_divider() {
    let r = simulate(&netlist_text("dc_divider"));
    let op = only_op(&r);
    check_divider(op.voltages["in"], op.voltages["mid"], op.currents["v1"]).unwrap();
}

#[test]
#[ignore = "stage 3: transient not implemented yet"]
fn sim_rc_step() {
    let r = simulate(&netlist_text("tran_rc_step"));
    let w = only_tran(&r);
    check_rc(&w.time, &w.voltages["out"]).unwrap();
}

#[test]
#[ignore = "stage 3: transient not implemented yet"]
fn sim_rlc_steps() {
    let r = simulate(&netlist_text("tran_rlc_under"));
    let w = only_tran(&r);
    check_rlc_step(&w.time, &w.voltages["b"], RLC_R_UNDER).unwrap();
    check_ringing(&w.voltages["b"]).unwrap();
    let r = simulate(&netlist_text("tran_rlc_over"));
    let w = only_tran(&r);
    check_rlc_step(&w.time, &w.voltages["b"], RLC_R_OVER).unwrap();
}

#[test]
#[ignore = "stage 4: AC not implemented yet"]
fn sim_rlc_ac_resonance() {
    let r = simulate(&netlist_text("ac_rlc_series"));
    let s = only_ac(&r);
    check_rlc_ac(&s.freq, &s.voltages["b"]).unwrap();
}

#[test]
#[ignore = "stage 2: Newton-Raphson and diode not implemented yet"]
fn sim_diodes() {
    for (name, vs) in [("diode_forward", 5.0), ("diode_reverse", -5.0)] {
        let r = simulate(&netlist_text(name));
        let op = only_op(&r);
        check_diode(vs, op.voltages["a"], op.currents["v1"])
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}
