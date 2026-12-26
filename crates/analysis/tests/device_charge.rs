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

/// Without capacitance nothing but the branch current's own bend says how
/// long the steps after a ramp's start can be, also the first two.
#[test]
fn a_current_without_capacitance_is_resolved_from_the_corner_on() {
    // A square law and an exponential, on a falling ramp.
    for (device, i) in [
        (
            "Vd d 0 5\nM1 d a 0 0 m L=1u W=10u\n.model m NMOS(VTO=1 KP=50u)\n\
             V1 a 0 PULSE(5 0 1u 1u 1u 5u 20u)",
            (|t: f64| -2.5e-4 * (4.0 - 5.0 * t).max(0.0).powi(2)) as fn(f64) -> f64,
        ),
        (
            "Vd a x 0\nD1 x 0 d\n.model d D(IS=1e-14)\nV1 a 0 PULSE(0.8 0 1u 1u 1u 5u 20u)",
            |t: f64| 1e-14 * ((0.8 * (1.0 - t) / 0.025_864_918).exp() - 1.0),
        ),
    ] {
        let body = format!("t\n{device}\n.tran 0.5u 3u\n.end\n");
        let result = run(&spice_netlist::parse(&body).unwrap()).unwrap();
        let [AnalysisResult::Tran(r)] = &result[..] else {
            panic!("not a transient result")
        };
        let amps = &r.currents["vd"];
        let peak = i(0.0).abs();
        for (t, a) in r.time.windows(2).zip(amps.windows(2)) {
            let at = 0.5 * (t[0] + t[1]);
            if (1e-6..1.5e-6).contains(&at) {
                let (got, want) = (0.5 * (a[0] + a[1]), i(at * 1e6 - 1.0));
                assert!(
                    (got - want).abs() < 2e-3 * peak,
                    "{at:e}: {got:e}, not {want:e}\n{device}"
                );
            }
        }
    }
}

/// An edge that is a tiny part of the run is resolved as finely as any: a
/// current that follows it is steep, but doesn't jump.
#[test]
fn a_fast_edge_in_a_long_run_is_resolved() {
    let body = "t\nVd d 0 5\nM1 d g 0 0 m L=1u W=10u\n.model m NMOS(VTO=1 KP=50u)\n\
                V1 g 0 PULSE(5 0 1u 0.2n 0.2n 5u 200u)\n.tran 1u 100u\n.end\n";
    let result = run(&spice_netlist::parse(body).unwrap()).unwrap();
    let [AnalysisResult::Tran(r)] = &result[..] else {
        panic!("not a transient result")
    };
    let mut inside = 0;
    for (t, a) in r.time.windows(2).zip(r.currents["vd"].windows(2)) {
        let part = (0.5 * (t[0] + t[1]) - 1e-6) / 0.2e-9;
        if (0.0..1.0).contains(&part) {
            inside += 1;
            let want = -2.5e-4 * (4.0 - 5.0 * part).max(0.0).powi(2);
            let got = 0.5 * (a[0] + a[1]);
            assert!(
                (got - want).abs() < 2e-3 * 4e-3,
                "{part}: {got:e}, not {want:e}"
            );
        }
    }
    assert!(inside > 40, "{inside} steps on the edge");
}

/// The gate's current rings (the trapezoidal rule leaves an error in it that
/// alternates at any step length), and with it the voltages behind the
/// resistances. And a level 2 JFET's gate charge, below its threshold, is
/// the difference of much larger terms. Neither may stop the run. The drain
/// voltages are ngspice-47's, with `reltol` at 1e-5 or less.
#[test]
fn single_transistors_switch_as_in_ngspice() {
    for (body, reference) in [
        (
            "M1 d g s 0 x L=2u W=30u AD=80p AS=90p PD=40u PS=40u m=2\n\
             .model x NMOS(TOX=20n VTO=0.8 KP=80u PHI=0.8 RD=20)\nVdd dd 0 5\nRd dd d 5k\n\
             Rs s 0 1\nRg gg g 2000\nVg gg 0 PULSE(0 5 2n 1n 1n 10n 30n)\nCl d 0 10f\n\
             .tran 0.1n 30n",
            [
                (2.5, 4.030468),
                (3.0, 0.279905),
                (13.5, 0.093174),
                (14.1, 0.345480),
                (14.3, 4.457010),
            ],
        ),
        (
            "J1 d g s x 2\n.model x PJF(LEVEL=2 VTO=-0.5 BETA=3m LFGAM=0.03 LFG2=0.005 VST=0.05 \
             MXI=0.1 DELTA=0.1 PB=0.9 FC=0.3 CGS=1p CGD=1p)\nVdd dd 0 -5\nRd dd d 1k\n\
             Rs s 0 1\nRg gg g 10\nVg gg 0 PULSE(2 -0.3 2n 0.1n 1n 10n 30n)\nCl d 0 200f\n\
             .tran 0.1n 30n",
            [
                (2.05, -5.972679),
                (2.5, -6.151246),
                (5.0, -2.718227),
                (13.0, -0.821516),
                (20.0, -4.820806),
            ],
        ),
    ] {
        let (time, [d, _]) = tran(body, ["d", "g"]);
        for (t, want) in reference {
            let k = time.partition_point(|s| *s < t * 1e-9);
            let part = (t * 1e-9 - time[k - 1]) / (time[k] - time[k - 1]);
            let got = d[k - 1] + part * (d[k] - d[k - 1]);
            assert!(
                (got - want).abs() < 1e-3,
                "{t} ns: {got}, not {want}\n{body}"
            );
        }
    }
}

/// Two CMOS inverters of BSIM3 transistors and a pass transistor, whose
/// `vds` changes sign as the outputs overshoot. A capacitance jumps there,
/// and with it the supplies' currents. The voltages are ngspice-47's, with
/// `reltol` at 1e-6.
#[cfg(feature = "bsim3")]
#[test]
fn bsim3_inverters_switch_as_in_ngspice() {
    let body = ".model n nmos level=8 version=3.3 tox=4n vth0=0.4 u0=400 nch=1.7e17 rsh=7\n\
         .model p pmos level=8 version=3.3 tox=4n vth0=-0.42 u0=120 nch=1.7e17 rsh=7\n\
         Vdd vdd 0 1.8\n\
         Vin in 0 PULSE(0 1.8 0.1n 0.1n 0.1n 1n 2.4n)\n\
         M1 a in 0 0 n L=0.18u W=1u AD=0.6p AS=0.6p PD=3u PS=3u\n\
         M2 a in vdd vdd p L=0.18u W=2.5u AD=1.5p AS=1.5p PD=5u PS=5u\n\
         M3 b a 0 0 n L=0.18u W=1u AD=0.6p AS=0.6p PD=3u PS=3u\n\
         M4 b a vdd vdd p L=0.18u W=2.5u AD=1.5p AS=1.5p PD=5u PS=5u\n\
         M5 c in b 0 n L=0.18u W=1u AD=0.6p AS=0.6p PD=3u PS=3u\n\
         C1 c 0 5f\n\
         .tran 2p 2.4n";
    let points = [
        (0.16, [0.039592, 0.110096]),
        (0.25, [0.120769, 0.043767]),
        (1.0, [1.799346, 1.215141]),
        (1.27, [1.794871, 1.072297]),
        (1.35, [1.701348, 1.007064]),
        (2.2, [0.0, 1.007064]),
    ];
    assert_b_and_c(body, &points, 5e-4);
}

/// The same circuit with BSIM4 transistors, whose capacitances jump there
/// too. The voltages are ngspice-47's, with `reltol` at 1e-5.
#[test]
fn bsim4_inverters_switch_as_in_ngspice() {
    let body = ".model n nmos level=14 version=4.8 toxp=2.6n dtox=0.4n mobmod=5 uc=-0.02 \
         ud=1e13 vfb=-0.9 ados=1.1 bdos=0.9 rsh=5\n\
         .model p pmos level=14 version=4.8 vth0=-0.35 rsh=5\n\
         Vdd vdd 0 1.2\n\
         Vin in 0 PULSE(0 1.2 0.05n 0.03n 0.03n 0.4n 1n)\n\
         M1 a in 0 0 n L=0.1u W=1u min=1 geomod=10\n\
         M2 a in vdd vdd p L=0.1u W=2u\n\
         M3 b a 0 0 n L=0.1u W=1u min=1 geomod=10\n\
         M4 b a vdd vdd p L=0.1u W=2u\n\
         M5 c in b 0 n L=0.1u W=1u min=1 geomod=10\n\
         C1 c 0 3f\n\
         C2 b 0 2f\n\
         .tran 1p 1n";
    let points = [
        (0.07, [0.036191, 0.132646]),
        (0.09, [-0.054953, -0.04133]),
        (0.11, [0.246827, 0.169848]),
        (0.15, [1.160979, 0.681551]),
        (0.4, [1.199676, 0.791089]),
        (0.52, [1.312702, 0.524323]),
        (0.55, [0.469596, 0.524323]),
        (0.6, [0.000628, 0.524323]),
    ];
    assert_b_and_c(body, &points, 1e-3);
}

/// A BSIM4 card with large terms that nearly cancel in its charges. Their
/// rounding used to be more than Newton's method accepts, which stopped the
/// run where the gate starts to rise. The voltages are ngspice-47's, with
/// `reltol` at 1e-5.
#[test]
fn a_bsim4_charge_keeps_its_digits() {
    let body = "M1 b c s 0 x L=5u W=1u NF=2 m=3\n\
         .model x NMOS(LEVEL=14 NDEP=2.5e18 NGATE=2e26 VBM=-2 K3=20 LINT=5n WCGSL=-1e-13 \
         PBSWGS=0.9 MJSWD=0.2 CGDO=0.1n CGBO=0.02n)\n\
         Vdd dd 0 1.2\n\
         Rd dd b 1k\n\
         Rs s 0 1\n\
         Rg gg c 2k\n\
         Vg gg 0 PULSE(0 1.2 0.2n 0.3n 0.1n 1n 3n)\n\
         C1 b 0 50f\n\
         .tran 0.01n 3n";
    let points = [
        (0.3, [1.200385, 0.056252]),
        (0.5, [1.201339, 0.422464]),
        (1.0, [1.200378, 1.043604]),
        (1.55, [1.199652, 1.127551]),
        (1.7, [1.198439, 0.727131]),
        (2.5, [1.199863, 0.058947]),
    ];
    assert_b_and_c(body, &points, 1e-3);
}

/// Checks the voltages of nodes b and c of `body` at some times, ns.
fn assert_b_and_c(body: &str, points: &[(f64, [f64; 2])], tol: f64) {
    assert_voltages(body, ["b", "c"], points, tol);
}

/// The same for any two nodes.
fn assert_voltages(body: &str, nodes: [&str; 2], points: &[(f64, [f64; 2])], tol: f64) {
    let (time, [b, c]) = tran(body, nodes);
    for &(t, want) in points {
        let k = time.partition_point(|s| *s < t * 1e-9);
        let part = (t * 1e-9 - time[k - 1]) / (time[k] - time[k - 1]);
        for (v, want) in [&b, &c].into_iter().zip(want) {
            let got = v[k - 1] + part * (v[k] - v[k - 1]);
            assert!((got - want).abs() < tol, "{t} ns: {got}, not {want}");
        }
    }
}

/// A transistor whose gate turns off lets go of its source, whose voltage a
/// charging current held: Meyer's gate-source capacitance falls to zero, and
/// the source jumps. No step is short enough to follow that, and these runs
/// used to stop there. The voltages are ngspice-47's with `method=gear` and
/// `reltol` at 1e-6. (With the trapezoidal rule, its source's voltage rings
/// from step to step after the jump.)
#[test]
fn a_source_jumps_when_the_gate_capacitance_vanishes() {
    let circuit = |model: &str, supply: f64, rd: &str, rg: &str, rise: &str| {
        format!(
            "M1 d g s 0 x L=2u W=30u AD=80p AS=90p PD=40u PS=40u m=2\n\
             .model x {model}\n\
             Vdd dd 0 {supply}\n\
             Rd dd d {rd}\n\
             Rs s 0 200\n\
             Rg gg g {rg}\n\
             Vg gg 0 PULSE(0 {supply} 2n {rise} 1n 10n 30n)\n\
             Cl d 0 10f\n\
             .tran 0.1n 30n"
        )
    };
    let level1 = "NMOS(TOX=10n VTO=0.8 KP=80u PHI=0.5 RD=20 LAMBDA=0)";
    let level2 = "PMOS(LEVEL=2 TOX=20n VTO=-0.4 XJ=1u LD=0.05u NFS=3e11 UO=700 RSH=50 \
                  JS=1e-6 UCRIT=6e4 UEXP=0.3 NEFF=3)";
    for (body, points) in [
        (
            circuit(level1, 5.0, "1k", "10", "0.1n"),
            [
                (12.5, [1.122932, 0.332343]),
                (12.64, [2.758209, 0.208846]),
                (13.0, [4.997714, -0.250523]),
                (13.06, [4.999995, 0.0]),
                (13.12, [5.0, 0.0]),
            ],
        ),
        (
            circuit(level2, -5.0, "1k", "2k", "3n"),
            [
                (15.5, [-1.384078, -0.585610]),
                (15.86, [-1.789914, -0.459025]),
                (15.9, [-2.482766, -0.302491]),
                (16.0, [-3.928677, -0.066162]),
                (16.3, [-4.998479, 0.033569]),
            ],
        ),
    ] {
        assert_voltages(&body, ["d", "s"], &points, 5e-4);
    }
}
