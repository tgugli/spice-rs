//! Rectifiers that used to stop with "singular matrix", "ill-conditioned
//! matrix" or a time step below the minimum. The expected voltages are
//! ngspice-42's (method=gear, reltol=1e-4 or 1e-3, and a maximum step of a
//! fiftieth of the print step).

use spice_analysis::{run, AnalysisResult};

/// Check a netlist's transient run against `(time, v(out), v(a))`.
fn check(body: &str, expected: &[(f64, f64, f64)], tolerance: f64) {
    let netlist = spice_netlist::parse(&format!("t\n{body}\n.end\n")).unwrap();
    let result = run(&netlist).unwrap_or_else(|e| panic!("{e}\n{body}"));
    let [AnalysisResult::Tran(r)] = &result[..] else {
        panic!("not a transient result")
    };
    let at = |signal: &str, t: f64| {
        let (time, v) = (&r.time, &r.voltages[signal]);
        let i = time.partition_point(|&s| s < t).max(1);
        let f = (t - time[i - 1]) / (time[i] - time[i - 1]);
        v[i - 1] + f * (v[i] - v[i - 1])
    };
    for &(t, out, a) in expected {
        for (signal, want) in [("out", out), ("a", a)] {
            let got = at(signal, t);
            assert!(
                (got - want).abs() < tolerance,
                "v({signal}) at t={t:e}: {got} vs {want}\n{body}"
            );
        }
    }
}

/// With no input every diode is off, and the milliohms of `RS` inside the two
/// that lead to ground join nodes that only leakage holds. In `f64` their
/// conductances swallow the leakage.
#[test]
fn a_bridge_of_diodes_with_series_resistance() {
    check(
        "V1 in n SIN(0 34 1k)\nRs in a 8\nD1 a out dm\nD2 n out dm\nD3 0 a dm\nD4 0 n dm\n\
         R1 out 0 56k\n.model dm D(IS=3e-15 N=1.7 RS=0.04)\n.tran 5u 1m",
        &[
            (0.25e-3, 31.7122, 32.8538),
            (0.4e-3, 17.7499, 18.8660),
            (0.75e-3, 31.7122, -1.1417),
        ],
        5e-3,
    );
}

/// On the edge, the steps get so short that the coupling capacitor's current
/// is a small difference of very large terms.
#[test]
fn a_voltage_doubler_on_a_fast_edge() {
    check(
        "V1 in 0 PULSE(-1 1 0.1u 0.1n 5n 0.45u 1u)\nRs in a 25\nCp a p 2u\nD1 0 p dm\n\
         D2 p out dm\nC1 out 0 2u\nR1 out 0 40\n.model dm D(IS=1e-10 N=1.5)\n.tran 5n 1u",
        &[
            (0.05e-6, 0.0, -1.0),
            (0.3e-6, 4.86819e-3, -0.214267),
            (0.9e-6, 1.087883e-2, -1.0),
        ],
        1e-6,
    );
}

/// As the diode takes the last of the inductor's current, its voltage snaps
/// back within an `L / R` far below the smallest step.
#[test]
fn a_diode_that_turns_off_behind_an_inductor() {
    check(
        "V1 in 0 PULSE(-10 10 1u 0.2n 40n 4.5u 10u)\nRs in m 3.6\nLs m a 60n\nD1 a out dm\n\
         C1 out 0 0.1u\nR1 out 0 40\n.model dm D(IS=7e-15 N=1.5)\n.tran 50n 10u",
        &[
            (3e-6, 8.05261, 9.25600),
            (5.4e-6, 8.07116, 9.27358),
            (8e-6, 4.32566, -10.0),
        ],
        5e-4,
    );
}
