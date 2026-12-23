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

/// Very wide gates on a source take large charge currents in a short step,
/// which nearly cancel. Their rounding moves the source's current by more
/// than its tolerance when it passes through zero, and whatever that current
/// controls with it. It must not be taken for a solve that isn't converging:
/// that cuts the step, and a shorter step makes it worse. So the steps stay
/// near the 3,000 that the limit asks for.
#[test]
fn rounding_in_a_source_current_does_not_cut_the_step() {
    for probe in [
        "",
        "H1 s 0 VIN 1k\nRs s 0 1k\n",
        "F1 0 s VIN 10\nVs s 0 0\n",
        "B1 s 0 V=1000*i(VIN)\nRs s 0 1k\n",
    ] {
        let (time, [_, out]) = tran(
            &format!(
                "VDD vdd 0 1.8\nVIN in 0 PULSE(0 1.8 2p 50p 50p 2n 5n)\n{probe}\
                 MP o in vdd vdd pm L=.18u W=2u AD=.9p AS=.9p PD=4.9u PS=4.9u m=5000\n\
                 MN o in 0 0 nm L=.18u W=1u AD=.45p AS=.45p PD=2.9u PS=2.9u m=5000\n\
                 CL o 0 25p\n\
                 .model nm NMOS(VTO=0.45 KP=300u GAMMA=0.4 PHI=0.8 LAMBDA=0.1 TOX=4n \
                 CGSO=0.3n CGDO=0.3n CGBO=0.1n CJ=1m CJSW=0.2n MJSW=0.3)\n\
                 .model pm PMOS(VTO=-0.45 KP=100u GAMMA=0.4 PHI=0.8 LAMBDA=0.1 TOX=4n \
                 CGSO=0.3n CGDO=0.3n CGBO=0.1n CJ=1.1m CJSW=0.25n MJSW=0.3)\n\
                 .tran 5p .15n 0 .05p"
            ),
            ["in", "o"],
        );
        assert!(time.len() < 3200, "{probe}{} points", time.len());
        let last = *out.last().unwrap();
        assert!(out[0] > 1.79 && last < 0.1, "{probe}{last}");
    }
}

/// Two CMOS inverters whose drain and source resistances (`RD`, or `RSH` at
/// levels 2 and 3) are ohms and whose capacitances are femtofarads: the
/// first step after the input's corner is far shorter than what follows, and
/// the supply's current jumps there. The second output follows the input.
#[test]
fn transistors_with_series_resistance_switch() {
    for (level, more) in [
        (1, "RD=20 RS=20"),
        (2, "RSH=20 NSUB=1e16 VMAX=1e5 XJ=0.2u LD=0.05u"),
        (3, "RSH=20 NSUB=1e16 VMAX=1e5 XJ=0.2u LD=0.05u"),
    ] {
        let card = format!("LEVEL={level} GAMMA=0.5 TOX=20n CGSO=0.2n CGDO=0.2n CJ=0.4m CJSW=0.3n");
        let (time, [a, b]) = tran(
            &format!(
                "Vdd vdd 0 5\nV1 in 0 PULSE(0 5 1n 0.5n 0.5n 10n 20n)\n\
                 M1 a in 0 0 n L=1u W=4u AD=4p AS=4p PD=10u PS=10u\n\
                 M2 a in vdd vdd p L=1u W=10u AD=10p AS=10p PD=22u PS=22u\n\
                 M3 b a 0 0 n L=1u W=4u AD=4p AS=4p PD=10u PS=10u\n\
                 M4 b a vdd vdd p L=1u W=10u AD=10p AS=10p PD=22u PS=22u\n\
                 .model n NMOS({card} VTO=0.8 KP=60u {more})\n\
                 .model p PMOS({card} VTO=-0.8 KP=25u)\n.tran 20p 20n"
            ),
            ["a", "b"],
        );
        let at = |t: f64| time.partition_point(|&s| s < t);
        for (t, want) in [(0.9e-9, 5.0), (10e-9, 0.0), (20e-9, 5.0)] {
            let (a, b) = (a[at(t)], b[at(t)]);
            assert!((a - want).abs() < 1e-3, "level {level} at {t:e}: {a}");
            assert!(
                (a + b - 5.0).abs() < 1e-3,
                "level {level} at {t:e}: {a} {b}"
            );
        }
    }
}
