//! `m=3` is three copies of an element in parallel, and so is `area=3` for a
//! transistor or diode, in every analysis.

use spice_analysis::{run, AnalysisResult};

/// Every element that takes `m=`, each loaded so that its value matters, and
/// models with every resistance and charge. `{M}` marks an element to
/// multiply, `{A}` one whose area can be multiplied instead.
const CIRCUIT: &str = "\
V1 in 0 PULSE(0.8 1.8 5n 3n 3n 40n 100n) AC 1
Vcc vcc 0 5
Vee vee 0 -5
R1 in a 1k {M}
C1 a 0 1p {M}
Rl a l 100
L1 l 0 5u {M}
G1 0 g a 0 1m {M}
Rg g 0 500
F1 0 f V1 2 {M}
Rf f 0 500
I1 0 i 1m {M}
Ri i 0 500
Rd in d 200
D1 d 0 dm {A}
Rb in b 3k
Rc vcc c 200
Q1 c b e s qm {A}
Re e 0 20
Rs s vee 1k
Rpb in pb 3k
Rpc vee pc 200
Q2 pc pb vcc qp {A}
Rmg in mg 1k
Rmd vcc md 200
M1 md mg 0 0 mn L=1u W=20u AD=20p AS=20p PD=20u PS=20u {M}
Rjg in jg 1k
Rjd vcc jd 200
J1 jd jg 0 jm {A}
.model dm D(IS=1e-14 RS=5 CJO=3p TT=1n IKF=5m ISR=1e-12)
.model qm NPN(IS=1e-15 BF=100 VAF=50 IKF=10m ISC=1e-14 RB=100 RBM=20 IRB=50u RC=5 RE=1
+ CJE=2p CJC=1p XCJC=0.6 CJS=1p MJS=0.4 TF=0.2n XTF=1 VTF=3 ITF=5m PTF=20 TR=5n)
.model qp PNP(IS=1e-15 BF=60 RB=50 CJE=2p CJC=1p CJS=1p TF=0.3n)
.model mn NMOS(VTO=0.3 KP=60u GAMMA=0.4 LAMBDA=0.03 RD=20 RS=20 TOX=20n CGSO=0.3n
+ CGDO=0.3n CGBO=0.2n CJ=0.3m CJSW=0.2n)
.model jm NJF(VTO=-2 BETA=1m LAMBDA=0.02 RD=10 RS=10 CGS=2p CGD=1p)
.op
.ac dec 3 1meg 1g
.tran 1n 100n
.noise v(d) V1 dec 1 1meg 100meg
.noise v(c) V1 dec 1 1meg 100meg
.noise v(pc) V1 dec 1 1meg 100meg
.noise v(md) V1 dec 1 1meg 100meg
.noise v(jd) V1 dec 1 1meg 100meg
.end
";

fn simulate(body: &str) -> Vec<AnalysisResult> {
    let n = spice_netlist::parse(&format!("parallel copies\n{body}")).unwrap();
    run(&n).unwrap()
}

/// The circuit with each marked element written three times; but the
/// inductor as one of a third the value, since how parallel ideal inductors
/// share a DC current isn't determined.
fn copies() -> String {
    let mut out = String::new();
    for line in CIRCUIT.lines() {
        if line.starts_with("L1") {
            out += "L1 l 0 1.6666666666666667u\n";
            continue;
        }
        if let Some(l) = line
            .strip_suffix("{M}")
            .or_else(|| line.strip_suffix("{A}"))
        {
            let (name, rest) = l.split_once(' ').unwrap();
            for k in 1..=3 {
                out += &format!("{name}_{k} {rest}\n");
            }
        } else {
            out += &format!("{line}\n");
        }
    }
    out
}

/// Interpolate waveform `y` over `t` at `at`.
fn interp(t: &[f64], y: &[f64], at: f64) -> f64 {
    let k = t.partition_point(|&v| v < at).clamp(1, t.len() - 1);
    y[k - 1] + (y[k] - y[k - 1]) * (at - t[k - 1]) / (t[k] - t[k - 1])
}

fn assert_same(want: &[AnalysisResult], got: &[AnalysisResult], what: &str) {
    assert_eq!((want.len(), got.len()), (8, 8));
    for (w, g) in want.iter().zip(got) {
        match (w, g) {
            (AnalysisResult::Op(w), AnalysisResult::Op(g)) => {
                for (node, v) in &w.voltages {
                    let d = (v - g.voltages[node]).abs();
                    // (Each copy has its own GMIN, 1e-12 S.)
                    assert!(d < 1e-7, "{what}: op v({node}) differs by {d:e}");
                }
            }
            (AnalysisResult::Ac(w), AnalysisResult::Ac(g)) => {
                for (node, v) in &w.voltages {
                    for (a, b) in v.iter().zip(&g.voltages[node]) {
                        let d = (*a - *b).norm();
                        assert!(d < 1e-6, "{what}: ac v({node}) differs by {d:e}");
                    }
                }
            }
            (AnalysisResult::Tran(w), AnalysisResult::Tran(g)) => {
                for (node, v) in &w.voltages {
                    for (&t, a) in w.time.iter().zip(v) {
                        let d = (a - interp(&g.time, &g.voltages[node], t)).abs();
                        assert!(d < 2e-3, "{what}: tran v({node}) at {t:e} differs by {d:e}");
                    }
                }
            }
            (AnalysisResult::Noise(w), AnalysisResult::Noise(g)) => {
                for (a, b) in w.output.iter().zip(&g.output) {
                    let d = (a / b - 1.0).abs();
                    assert!(d < 1e-6, "{what}: noise differs by {d:e} of {a:e}");
                }
            }
            _ => panic!("{what}: results in a different order"),
        }
    }
}

#[test]
fn m_and_area_are_parallel_copies() {
    let want = simulate(&copies());
    let m = CIRCUIT.replace("{M}", "m=3");
    assert_same(&want, &simulate(&m.replace("{A}", "m=3")), "m=3");
    assert_same(&want, &simulate(&m.replace("{A}", "area=3")), "area=3");
    // The copies matter: one of each is a different circuit.
    let one = simulate(&CIRCUIT.replace("{M}", "").replace("{A}", ""));
    let (AnalysisResult::Op(w), AnalysisResult::Op(o)) = (&want[0], &one[0]) else {
        panic!("no operating point")
    };
    for node in ["a", "g", "f", "i", "d", "c", "pc", "md", "jd"] {
        let d = (w.voltages[node] - o.voltages[node]).abs();
        assert!(d > 1e-3, "v({node}) moves by only {d:e}");
    }
}
