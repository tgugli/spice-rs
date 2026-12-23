//! Transient runs where a device's charge or an inductor's voltage makes the
//! step hard to take.

use spice_analysis::{run, AnalysisResult};

/// Time, and the named nodes' voltages, of a netlist's transient run.
fn tran(body: &str, signals: [&str; 2]) -> (Vec<f64>, [Vec<f64>; 2]) {
    let netlist = spice_netlist::parse(&format!("t\n{body}\n.end\n")).unwrap();
    let result = run(&netlist).unwrap_or_else(|e| panic!("{e}\n{body}"));
    let [AnalysisResult::Tran(r)] = &result[..] else {
        panic!("not a transient result")
    };
    (r.time.clone(), signals.map(|s| r.voltages[s].clone()))
}

/// With next to no secondary current, the secondary's voltage is the
/// primary's times `M / L1`, however the primary current bends. With `k` = 1
/// it is the turns ratio times it under any load. (The load and the leakage
/// inductance delay it by picoseconds, 10 mV on these edges.)
#[test]
fn coupled_inductors_keep_their_voltage_ratio() {
    for (k, load) in [
        ("0.99", "10meg"),
        ("0.5", "100meg"),
        ("1", "50"),
        ("1", "1k"),
        ("1", "1meg"),
    ] {
        let (time, [va, vb]) = tran(
            &format!(
                "V1 in 0 PULSE(0 10 1u 10n 10n 5u 12u)\nR1 in a 1\nL1 a 0 100u\nL2 b 0 400u\n\
                 K1 L1 L2 {k}\nRL b 0 {load}\n.tran 0.1u 20u"
            ),
            ["a", "b"],
        );
        let ratio = 2.0 * k.parse::<f64>().unwrap();
        for ((t, a), b) in time.iter().zip(&va).zip(&vb) {
            assert!(
                (b - ratio * a).abs() < 0.02,
                "k={k} RL={load} t={t:e}: {b} vs {}",
                ratio * a
            );
        }
        assert!(va.iter().any(|v| *v > 9.0));
    }
}

/// A diode with stored charge behind an inductor swings far past its
/// breakdown voltage in the straight-line guess for a step, where it
/// conducts so well that the matrix is singular. A shorter step gets by.
#[test]
fn a_guess_deep_in_breakdown_cuts_the_step() {
    let (_, [a, out]) = tran(
        "V1 in 0 SIN(0 10 1meg)\nL1 in a 1u\nD1 a out dm\nC1 out 0 10n\nRl out 0 500\n\
         .model dm D(IS=1e-12 RS=0.5 CJO=20p VJ=.7 M=.4 TT=20n BV=15 IBV=1m)\n.tran 5n 4u",
        ["a", "out"],
    );
    let lowest = a.iter().zip(&out).map(|(a, k)| a - k).fold(0.0, f64::min);
    assert!(lowest < -15.0 && lowest > -16.0, "{lowest}");
}
