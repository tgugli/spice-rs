//! Long runs of circuits that ring. The integration formula's phase lag adds
//! up over a ringing, and used to take the result far off (by 1.1% of the
//! peak at a Q of 200) without any one step being inaccurate. The expected
//! waveforms are exact.

use spice_analysis::{run, AnalysisResult, Waveform};

fn tran(body: &str) -> Waveform {
    let netlist = spice_netlist::parse(&format!("t\n{body}\n.end\n")).unwrap();
    match run(&netlist)
        .unwrap_or_else(|e| panic!("{e}\n{body}"))
        .pop()
    {
        Some(AnalysisResult::Tran(r)) => r,
        _ => panic!("not a transient result"),
    }
}

/// The voltage of a parallel RLC with 10 nF, `l` and `r`, `t` after a step
/// of 10 mA into it.
fn tank(l: f64, r: f64, t: f64) -> f64 {
    let c = 10e-9;
    let a = 1.0 / (2.0 * r * c);
    let w = (1.0 / (l * c) - a * a).sqrt();
    10e-3 / (c * w) * (-a * t).exp() * (w * t).sin()
}

/// The largest error of `v(node)`, relative to the largest voltage. The
/// step's edge takes 1 ns, which delays the response by half of that.
fn worst(w: &Waveform, node: &str, exact: impl Fn(f64) -> f64) -> f64 {
    let (mut error, mut peak) = (0.0f64, 0.0f64);
    for (&t, &v) in w.time.iter().zip(&w.voltages[node]) {
        if t > 2e-9 {
            let want = exact(t - 0.5e-9);
            error = error.max((v - want).abs());
            peak = peak.max(want.abs());
        }
    }
    error / peak
}

#[test]
fn a_tank_stays_in_phase_at_any_q() {
    for (options, allowed) in [("", 6e-4), (".options method=gear", 1.2e-3)] {
        for q in [20.0, 200.0] {
            let r = 100.0 * q;
            let w = tran(&format!(
                "{options}\nI1 0 a PULSE(0 10m 0 1n)\nL1 a 0 100u\nC1 a 0 10n\nR1 a 0 {r}\n\
                 .tran 0.1u {}",
                q * 10e-6
            ));
            let error = worst(&w, "a", |t| tank(100e-6, r, t));
            assert!(error < allowed, "Q = {q} {options}: {error:e}");
        }
    }
}

#[test]
fn coupled_tanks_ringing_at_two_frequencies_stay_in_phase() {
    // Two equal tanks with coupled inductors ring together, with an
    // inductance of L (1 + k), and against each other, with L (1 - k).
    for k in [0.02, 0.3, 0.8] {
        let r = 20e3;
        let w = tran(&format!(
            "I1 0 a PULSE(0 10m 0 1n)\nL1 a 0 100u\nC1 a 0 10n\nR1 a 0 {r}\n\
             L2 b 0 100u\nC2 b 0 10n\nR2 b 0 {r}\nK1 L1 L2 {k}\n.tran 0.1u 1.5m"
        ));
        let mode = |sign: f64, t: f64| tank(100e-6 * (1.0 + sign * k), r, t) / 2.0;
        let a = worst(&w, "a", |t| mode(1.0, t) + mode(-1.0, t));
        let b = worst(&w, "b", |t| mode(1.0, t) - mode(-1.0, t));
        assert!(a.max(b) < 2e-3, "k = {k}: {a:e}, {b:e}");
    }
}

#[test]
fn a_lossless_circuit_neither_gains_nor_loses_energy() {
    // Modes at 160 kHz, 1.6 MHz and 5 MHz, the faster ones much smaller.
    let (c, l) = ([10e-9, 100e-12, 10e-12], [100e-6, 100e-6, 100e-6]);
    let w = tran(&format!(
        "I1 0 a PULSE(0 10m 0 1u)\nC1 a 0 {}\nL1 a 0 {}\nC2 b 0 {}\nL2 a b {}\n\
         C3 c 0 {}\nL3 b c {}\n.tran 1u 400u",
        c[0], l[0], c[1], l[1], c[2], l[2]
    ));
    // Of the ringing about the final state, where L1 carries the 10 mA.
    let energy = |k: usize| {
        let v = ["a", "b", "c"].map(|n| w.voltages[n][k]);
        let i = ["l1", "l2", "l3"].map(|n| w.currents[n][k]);
        let i = [i[0] - 10e-3, i[1], i[2]];
        (0..3)
            .map(|j| (c[j] * v[j] * v[j] + l[j] * i[j] * i[j]) / 2.0)
            .sum::<f64>()
    };
    let start = w.time.iter().position(|&t| t > 2e-6).unwrap();
    let first = energy(start);
    for (k, t) in w.time.iter().enumerate().skip(start) {
        let change = energy(k) / first - 1.0;
        assert!(change.abs() < 1e-3, "t = {t:e}: {change:e}");
    }
}
