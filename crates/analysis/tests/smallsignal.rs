//! `.tf`, `.sens`, `.noise` and `.pz` against closed forms and against the
//! other analyses, beyond what the corpus covers.

use spice_analysis::{
    run, AnalysisResult, NoiseSpectrum, PolesZeros, Sensitivities, SimError, TransferFunction,
};
use spice_devices::{BOLTZMANN, CHARGE, T_NOMINAL};

fn result(body: &str) -> Result<AnalysisResult, SimError> {
    let n = spice_netlist::parse(&format!("t\n{body}\n.end\n"))
        .unwrap_or_else(|e| panic!("{body}: {e}"));
    run(&n).map(|mut r| r.pop().expect("one analysis"))
}

fn tf(body: &str) -> TransferFunction {
    match result(body) {
        Ok(AnalysisResult::Tf(t)) => t,
        other => panic!("{body}: {other:?}"),
    }
}

fn sens(body: &str) -> Sensitivities {
    match result(body) {
        Ok(AnalysisResult::Sens(s)) => s,
        other => panic!("{body}: {other:?}"),
    }
}

fn noise(body: &str) -> NoiseSpectrum {
    match result(body) {
        Ok(AnalysisResult::Noise(n)) => n,
        other => panic!("{body}: {other:?}"),
    }
}

fn pz(body: &str) -> PolesZeros {
    match result(body) {
        Ok(AnalysisResult::Pz(p)) => p,
        other => panic!("{body}: {other:?}"),
    }
}

/// `v(node)` or `i(source)` at the operating point.
fn op(body: &str, signal: &str) -> f64 {
    match result(&format!("{body}\n.op")) {
        Ok(r @ AnalysisResult::Op(_)) => r.table().column(signal).expect(signal)[0],
        other => panic!("{body}: {other:?}"),
    }
}

fn error(body: &str, says: &str) {
    let e = result(body).expect_err(body).to_string();
    assert!(e.contains(says), "{body}: {e}");
}

#[track_caller]
fn close(got: f64, want: f64, rel: f64) {
    assert!(
        (got - want).abs() <= rel * want.abs(),
        "got {got:e}, expected {want:e}"
    );
}

#[track_caller]
fn roots(got: &Option<Vec<spice_analysis::Complex64>>, want: &[(f64, f64)]) {
    let got = got.as_ref().expect("asked for");
    assert_eq!(got.len(), want.len(), "{got:?}");
    for (g, w) in got.iter().zip(want) {
        let err = (g.re - w.0).hypot(g.im - w.1);
        assert!(err <= 1e-9 * w.0.hypot(w.1), "{got:?}, expected {want:?}");
    }
}

// ---------------------------------------------------------------------- .tf

#[test]
fn tf_output_resistance_of_a_current_is_the_resistance() {
    // The voltage in series with Vm sees R2 + R3.
    let t = tf(
        "I1 0 a 1m\nR1 a 0 2k\nVs a m 0\nR2 m 0 1k\nF1 0 o Vs 5\nRo o 0 1k\n\
                Vm o p 0\nR3 p 0 1k\n.tf i(Vm) I1",
    );
    close(t.gain, 5.0 / 3.0, 1e-14);
    close(t.input_resistance, 2e3 / 3.0, 1e-14);
    close(t.output_resistance, 2e3, 1e-14);
    // The output source is the input: both see the same.
    let t = tf("V1 a 0 1\nR1 a 0 50\n.tf i(V1) V1");
    close(t.gain, -0.02, 1e-14);
    close(t.input_resistance, 50.0, 1e-14);
    close(t.output_resistance, 50.0, 1e-14);
}

#[test]
fn tf_open_input_and_differential_output() {
    let t = tf("V1 a 0 1\nR1 b c 1k\nR2 b 0 1k\nR3 c 0 1k\nG1 0 b a 0 1m\n.tf v(b,c) V1");
    assert_eq!(t.input_resistance, 1e20);
    // 1 mA into b: v(b) = 1k || 2k = 2/3 V, v(c) half of it.
    close(t.gain, 1.0 / 3.0, 1e-14);
    // Between b and c: 1k || 2k.
    close(t.output_resistance, 2e3 / 3.0, 1e-14);
}

#[test]
fn tf_ignores_the_ac_values_and_other_sources() {
    let t = tf("V1 a 0 DC 1 AC 7\nV2 b 0 DC 5 AC 3\nR1 a o 1k\nR2 b o 1k\n.tf v(o) V1");
    close(t.gain, 0.5, 1e-14);
}

// -------------------------------------------------------------------- .sens

#[test]
fn sens_matches_differences_of_the_operating_point() {
    // Every kind of element with a value, around a nonlinear circuit, some
    // with parallel copies or a temperature.
    let values = [
        ("v1", 5.0),
        ("i1", 1e-3),
        ("r1", 1e3),
        ("r2", 2e3),
        ("r3", 700.0),
        ("e1", 2.0),
        ("g1", 1e-3),
        ("f1", 3.0),
        ("h1", 150.0),
    ];
    let body = |changed: usize, factor: f64| {
        let v: Vec<f64> = values
            .iter()
            .enumerate()
            .map(|(k, (_, v))| if k == changed { v * factor } else { *v })
            .collect();
        format!(
            "V1 in 0 {:e}\nI1 0 a {:e} m=0.5\nR1 in a {:e} m=2 tc1=1m temp=77\nD1 a b dm\nR2 b 0 {:e}\nR3 out q {:e}\n\
             E1 out 0 b 0 {:e}\nG1 q 0 a b {:e} m=2\nF1 0 q V1 {:e} m=3\nH1 z 0 V1 {:e}\nR4 z q 1k\n\
             C1 q 0 1u\n.model dm D(IS=1e-12)",
            v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]
        )
    };
    for output in ["v(q)", "i(v1)"] {
        let s = sens(&format!("{}\n.sens {output}", body(99, 1.0)));
        let names: Vec<&str> = s.values.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            ["v1", "i1", "r1", "r2", "r3", "e1", "g1", "f1", "h1", "r4"]
        );
        let largest = s
            .values
            .iter()
            .zip(&values)
            .fold(0.0_f64, |m, ((_, s), (_, v))| m.max((s * v).abs()));
        for (k, (name, v)) in values.iter().enumerate() {
            let d = 1e-5;
            let difference = (op(&body(k, 1.0 + d), output) - op(&body(k, 1.0 - d), output)) / 2.0;
            let got = s.values.iter().find(|(n, _)| n == name).unwrap().1 * v * d;
            assert!(
                (got - difference).abs() <= 1e-6 * largest * d,
                "{output} {name}: {got:e} vs {difference:e}"
            );
        }
    }
}

// ------------------------------------------------------------------- .noise

#[test]
fn noise_does_not_depend_on_the_ac_values() {
    let at = |ac: &str| {
        noise(&format!(
            "V1 a 0 0 {ac}\nR1 a b 1k\nC1 b 0 1u\nR2 b 0 3k\n.noise v(b) V1 lin 3 0 200"
        ))
    };
    let n = at("");
    assert_eq!(n, at("AC 5 30"));
    assert_eq!(n.freq, [0.0, 100.0, 200.0]);
    // 4kT times the parallel resistance, and at the input that over the gain.
    let out = (4.0 * BOLTZMANN * T_NOMINAL * 750.0).sqrt();
    close(n.output[0], out, 1e-12);
    close(n.input[0], out / 0.75, 1e-12);
}

#[test]
fn noise_referred_to_a_current_source() {
    let n = noise("I1 0 b 1m\nR1 b c 1k\nR2 c 0 1k\n.noise v(b,c) I1 dec 1 10 10");
    // Only R1's own noise is across it; the gain is R1.
    let r1 = (4.0 * BOLTZMANN * T_NOMINAL * 1e3).sqrt();
    close(n.output[0], r1, 1e-12);
    close(n.input[0], r1 / 1e3, 1e-12);
}

#[test]
fn noise_of_a_resistor_is_at_its_own_temperature() {
    let n = noise(
        "I1 0 a 1m m=2\nR1 a b 1k tc1=1m temp=77 m=2\nR2 b 0 1k dtemp=20\n.options temp=50\n\
         .noise v(b) I1 lin 1 1k 1k",
    );
    // Only R2's noise reaches b, and both copies of I1 drive it. ngspice
    // gives 4.353250e-9 and 2.176625e-12.
    let out = (4.0 * BOLTZMANN * (273.15 + 70.0) * 1e3).sqrt();
    close(n.output[0], out, 1e-12);
    close(n.input[0], out / 2e3, 1e-12);
    close(out, 4.353250e-9, 1e-6);
}

#[test]
fn noise_through_lines() {
    let kt4 = 4.0 * BOLTZMANN * (273.15 + 77.0);
    // At a low frequency the far end sees all of the resistance.
    for (line, ohms) in [
        ("U1 b c 0 um L=1m\n.model um URC(RPERL=1meg CPERL=1n)", 2e3),
        ("T1 b 0 c 0 Z0=50 TD=1n", 1e3),
        ("O1 b 0 c 0 om\n.model om LTRA(L=1u C=1n LEN=1)", 1e3),
    ] {
        let n = noise(&format!(
            "V1 a 0 1\nR1 a b 1k\n{line}\n.options temp=77\n.noise v(c) V1 lin 1 1 1"
        ));
        close(n.output[0], (kt4 * ohms).sqrt(), 1e-9);
    }
    error(
        "V1 a 0 1\nR1 a b 1k\nO1 b 0 c 0 om\n.model om LTRA(R=1 L=1u C=1n LEN=1)\n\
         .noise v(c) V1 lin 1 1 1",
        "noise of o1 is not supported",
    );
}

#[test]
fn device_noise_by_hand() {
    device_noise_at("", T_NOMINAL);
    // The parameters are the ones at 100 C, so only the noise changes.
    device_noise_at("\n.options temp=100 tnom=100", 373.15);
}

fn device_noise_at(options: &str, t: f64) {
    let kt4 = 4.0 * BOLTZMANN * t;
    // (circuit with 1k from d to the supply, noise current density besides
    // the resistor's). Each has an infinite output resistance otherwise.
    let common = "Vd vd 0 5\nRl vd d 1k\nVg g 0 DC ";
    let gm = 1e-3 * 1.0;
    let shot = |ic: f64| 2.0 * CHARGE * ic;
    for (rest, density) in [
        // Saturated NMOS, KP W/L = 1e-3, vov = 1; and the same as a PMOS.
        (
            "2\nM1 d g 0 0 m L=1u W=1u\n.model m NMOS(VTO=1 KP=1m)",
            kt4 * 2.0 / 3.0 * gm,
        ),
        // Saturated JFET, id = BETA (vgs - VTO)², gm = 2 BETA vov.
        (
            "-1\nJ1 d g 0 j\n.model j NJF(VTO=-2 BETA=0.5m)",
            kt4 * 2.0 / 3.0 * gm,
        ),
        // A closed switch, its RON in parallel with the load.
        ("1\nS1 d 0 g 0 s\n.model s SW(VT=0.5 RON=1k)", kt4 / 1e3),
    ] {
        let n = noise(&format!(
            "{common}{rest}{options}\n.noise v(d) Vd dec 1 10 10"
        ));
        let r = if rest.contains("S1") { 500.0 } else { 1e3 };
        close(n.output[0], r * (kt4 / 1e3 + density).sqrt(), 1e-6);
    }
    // A BJT with its base driven by a voltage: only collector shot noise.
    let bjt =
        format!("Vd vd 0 5\nRl vd d 1k\nVg g 0 0.65\nQ1 d g 0 q\n.model q NPN(IS=1e-14){options}");
    let ic = (5.0 - op(&bjt, "v(d)")) / 1e3;
    let n = noise(&format!("{bjt}\n.noise v(d) Vg dec 1 10 10"));
    close(n.output[0], 1e3 * (kt4 / 1e3 + shot(ic)).sqrt(), 1e-6);
}

#[test]
fn noise_without_a_path_from_the_input_is_refused() {
    error(
        "V1 a 0 1\nR1 a 0 1k\nR2 b 0 1k\n.noise v(b) V1 dec 1 1 10",
        "no effect on the output",
    );
}

// ---------------------------------------------------------------------- .pz

#[test]
fn pz_of_a_driving_point_impedance() {
    // R + (L || C): v/i at the port. Poles at ±j/sqrt(LC), zeros where the
    // tank is -R: R L C s² + L s + R = 0.
    let (r, l, c) = (1e3, 1e-3, 1e-6);
    let p = pz("I1 0 a 0 AC 1\nR1 a b 1k\nL1 b 0 1m\nC1 b 0 1u\n.pz a 0 a 0 cur pz");
    let w = 1.0 / f64::sqrt(l * c);
    roots(&p.poles, &[(0.0, w), (0.0, -w)]);
    let re = -1.0 / (2.0 * r * c);
    let im = (w * w - re * re).sqrt();
    roots(&p.zeros, &[(re, im), (re, -im)]);
}

#[test]
fn pz_reports_only_what_is_asked() {
    let body = "V1 a 0 0 AC 1\nC1 a b 1u\nR1 b 0 1k\n.pz a 0 b 0 vol ";
    let both = pz(&format!("{body}pz"));
    roots(&both.poles, &[(-1e3, 0.0)]);
    roots(&both.zeros, &[(0.0, 0.0)]);
    let poles = pz(&format!("{body}pol"));
    assert_eq!((&poles.poles, &poles.zeros), (&both.poles, &None));
    let zeros = pz(&format!("{body}zer"));
    assert_eq!((&zeros.poles, &zeros.zeros), (&None, &both.zeros));
}

#[test]
fn pz_right_half_plane_zero_and_coupled_inductors() {
    // A transconductance with a feedthrough capacitor: zero at +gm/C.
    let p = pz("V1 a 0 0 AC 1\nG1 b 0 a 0 1m\nC1 a b 1n\nR1 b 0 10k\n.pz a 0 b 0 vol pz");
    roots(&p.poles, &[(-1e5, 0.0)]);
    roots(&p.zeros, &[(1e6, 0.0)]);
    // A transformer with k = 0.5: both windings' currents are states.
    // det [R1 + sL, sM; sM, R2 + sL] = 0 with L = 1m, M = 0.5m, R = 1.
    let p = pz(
        "V1 a 0 0 AC 1\nR1 a b 1\nL1 b 0 1m\nL2 c 0 1m\nK1 L1 L2 0.5\nR2 c 0 1\n\
         .pz a 0 c 0 vol pz",
    );
    roots(&p.poles, &[(-1.0 / 1.5e-3, 0.0), (-1.0 / 0.5e-3, 0.0)]);
    roots(&p.zeros, &[(0.0, 0.0)]);
}

#[test]
fn pz_with_no_ac_value_on_the_input_source() {
    // For a voltage input the source across it is the input, AC or not.
    let p = pz("V1 a 0 1\nR1 a b 1k\nC1 b 0 1u\n.pz a 0 b 0 vol pz");
    roots(&p.poles, &[(-1e3, 0.0)]);
    roots(&p.zeros, &[]);
}

#[test]
fn pz_with_a_sensed_input_current() {
    // F1 senses the input source's current, i = -(va/R1 + sC (va - vb)), and
    // pushes 5 i into b: vb (1/R2 - 4 sC) = -va (5/R1 + 4 sC).
    let body = "R1 a 0 1k\nC1 a b 1n\nR2 b 0 1k\nF1 0 b V1 5\n";
    let p = pz(&format!("V1 a 0 0 AC 1\n{body}.pz a 0 b 0 vol pz"));
    roots(&p.poles, &[(2.5e5, 0.0)]);
    roots(&p.zeros, &[(-1.25e6, 0.0)]);
    // The other way round, V1's current and F1's sign change together.
    let turned = body.replace("F1 0 b", "F1 b 0");
    let q = pz(&format!("V1 0 a 0\n{turned}.pz a 0 b 0 vol pz"));
    assert_eq!((&q.poles, &q.zeros), (&p.poles, &p.zeros));
    // Driven by a current i into a: F1 pushes -5 i into b. The poles are the
    // circuit's with V1 open, and the zero is where v(b) = 0: va (1/R1 + sC)
    // = i and va sC = 5 i, so 1/R1 + sC = sC/5.
    let p = pz(&format!("V1 a 0 0 AC 1\n{body}.pz a 0 b 0 cur pz"));
    roots(&p.poles, &[(-5e5, 0.0)]);
    roots(&p.zeros, &[(-1.25e6, 0.0)]);
}

#[test]
fn pz_with_unequal_capacitors_has_no_false_pole() {
    let p = pz(
        "V1 1 0 0 AC 1\nR1 1 2 23.2\nR2 1 3 18.8\nR3 2 4 14k\nC1 4 2 71.5n\n\
                C2 3 4 26.9p\n.pz 1 0 2 0 vol pz",
    );
    let poles = p.poles.unwrap();
    assert_eq!(poles.len(), 2, "{poles:?}");
    assert!(
        poles
            .iter()
            .all(|z| z.im == 0.0 && z.re < 0.0 && z.re > -1e10),
        "{poles:?}"
    );
}

#[test]
fn pz_of_a_long_ladder() {
    // Twenty equal RC sections driven by a voltage and open at the end:
    // poles at -(2 - 2 cos((2k - 1) pi / 41)) / RC, from 5.9e3 to 4e6.
    let n = 20;
    let mut body = String::from("V1 n0 0 0 AC 1\n");
    for k in 1..=n {
        body += &format!("R{k} n{} n{k} 1k\nC{k} n{k} 0 1n\n", k - 1);
    }
    let p = pz(&format!("{body}.pz n0 0 n{n} 0 vol pz"));
    let want: Vec<(f64, f64)> = (1..=n)
        .map(|k| {
            let angle = f64::from(2 * k - 1) * std::f64::consts::PI / f64::from(2 * n + 1);
            (-(2.0 - 2.0 * angle.cos()) * 1e6, 0.0)
        })
        .collect();
    roots(&p.poles, &want);
    roots(&p.zeros, &[]);
}

#[test]
fn pz_refuses_a_line_however_short() {
    for line in [
        "T1 b 0 c 0 Z0=50 TD=1p",
        "O1 b 0 c 0 om\n.model om LTRA(R=1 C=1p LEN=1u)",
    ] {
        error(
            &format!("V1 a 0 AC 1\nR1 a b 1k\n{line}\nC1 c 0 1u\n.pz a 0 c 0 vol pz"),
            "is a transmission line",
        );
    }
}

/// Excess phase delays a transistor's current, by as little as 40 ps here.
#[test]
fn pz_refuses_excess_phase_and_takes_junction_capacitance() {
    let amp = |ptf: &str| {
        format!(
            "V1 in 0 0.7 AC 1\nR1 in b 1k\nVc vc 0 5\nR2 vc c 1k\nQ1 c b 0 qn\n\
             .model qn NPN(CJC=1p TF=0.5n {ptf})\n.pz in 0 c 0 vol pz"
        )
    };
    error(&amp("PTF=5"), "a BJT's PTF");
    assert_eq!(pz(&amp("")).poles.unwrap().len(), 2);
    // An unbiased diode is its CJO.
    let p = pz("V1 a 0 AC 1\nR1 a b 1\nD1 b 0 dm\n.model dm D(CJO=1u)\n.pz a 0 b 0 vol pz");
    roots(&p.poles, &[(-1e6, 0.0)]);
}

/// A base resistance that depends on the bias is as noisy as a constant one
/// of the same value.
#[test]
fn noise_of_a_bias_dependent_base_resistance() {
    let out = |rbm: &str| {
        noise(&format!(
            "V1 in 0 0.75 AC 1\nR1 in b 100\nVc vc 0 5\nR2 vc c 1k\nQ1 c b 0 qn\n\
             .model qn NPN(RB=400 VAF=50 {rbm})\n.noise v(c) V1 dec 1 1k 10k"
        ))
        .output[0]
    };
    close(out("RBM=399.99999"), out(""), 1e-6);
    // High injection at the same bias lowers it, and its noise with it.
    assert!(out("RBM=40 IRB=1u") < 0.9 * out("RBM=399.99999 IRB=1u"));
}

#[test]
fn pz_refusals() {
    error(
        "V1 a 0 1\nR1 a b 1k\nC1 b 0 1u\n.pz a 0 b 0 cur pz",
        "shorts the input",
    );
    error(
        "V1 a 0 0 AC 1\nV2 c 0 0 AC 1\nR1 a b 1k\nR2 b c 1k\nC1 b 0 1u\n.pz a 0 b 0 vol pz",
        "not across the input",
    );
    error(
        "V1 a 0 0 AC 1\nV2 0 a 0\nR1 a b 1k\nC1 b 0 1u\n.pz a 0 b 0 vol pz",
        "",
    );
    error(
        "V1 a 0 0 AC 1\nR1 a 0 1k\nR2 b 0 1k\n.pz a 0 b 0 vol pz",
        "no effect on the output",
    );
}
