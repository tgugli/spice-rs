//! The fast engine against the checked one, on circuits that change what it
//! keeps from one step to the next.

use spice_analysis::{run_with, AnalysisResult, Engine, Options, Waveform};

fn tran(body: &str, engine: Engine) -> Waveform {
    let netlist = spice_netlist::parse(&format!("t\n{body}\n.end\n")).unwrap();
    let mut options = Options::default();
    options.engine = engine;
    let mut result = run_with(&netlist, &options).unwrap_or_else(|e| panic!("{e}\n{body}"));
    match result.pop() {
        Some(AnalysisResult::Tran(r)) => r,
        _ => panic!("not a transient result"),
    }
}

/// Check that both engines give every signal the same, to `within` of its
/// largest value, at 1,000 times.
fn check(body: &str, within: f64) {
    let (checked, fast) = (tran(body, Engine::Checked), tran(body, Engine::Fast));
    let end = checked.time[checked.time.len() - 1];
    assert_eq!(fast.time[fast.time.len() - 1], end);
    let at = |w: &Waveform, v: &[f64], t: f64| {
        let i = w.time.partition_point(|&s| s < t).max(1);
        let f = (t - w.time[i - 1]) / (w.time[i] - w.time[i - 1]);
        v[i - 1] + f * (v[i] - v[i - 1])
    };
    for (name, v) in &checked.voltages {
        let scale = v.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for k in 0..1000 {
            let t = end * f64::from(k) / 1000.0;
            let (want, got) = (at(&checked, v, t), at(&fast, &fast.voltages[name], t));
            assert!(
                (want - got).abs() <= within * scale,
                "v({name}) at t={t:e}: {got} vs {want}\n{body}"
            );
        }
    }
}

const MODELS: &str = ".model nm NMOS(VTO=0.45 KP=300u GAMMA=0.4 PHI=0.8 LAMBDA=0.1 RS=20 RD=20)\n\
    .model pm PMOS(VTO=-0.45 KP=100u GAMMA=0.4 PHI=0.8 LAMBDA=0.1)\n";

#[test]
fn inverters() {
    let mut body = format!("{MODELS}VDD d 0 1.8\nVIN w0 0 PULSE(0 1.8 20p 50p 50p 0.5n 1n)\n");
    for k in 0..4 {
        let n = k + 1;
        body += &format!(
            "MP{k} o{n} w{k} d d pm L=0.18u W=2u\nMN{k} o{n} w{k} 0 0 nm L=0.18u W=1u\n\
             R{k} o{n} w{n} 50\nC{k} w{n} 0 10f\n"
        );
    }
    check(&format!("{body}.tran 5p 2n"), 1e-3);
}

/// BSIM4 transistors in chains that are nearly the same, which take each other's
/// evaluations unless that is turned off. Either way the answer is the same.
#[test]
fn transistors_that_share_their_evaluations() {
    let mut body = String::from(
        ".model nm NMOS(LEVEL=14 VERSION=4.8 TOXE=2.5n VTH0=0.35 U0=0.03)\n\
         .model pm PMOS(LEVEL=14 VERSION=4.8 TOXE=2.5n VTH0=-0.35 U0=0.012)\n\
         VDD d 0 1.8\nVIN in 0 PULSE(0 1.8 20p 50p 50p 0.2n 0.5n)\n",
    );
    for chain in 0..6 {
        let mut input = "in".to_string();
        for k in 0..3 {
            let (n, farads) = (format!("{chain}_{k}"), 10.0 + 1e-4 * f64::from(chain));
            body += &format!(
                "MP{n} o{n} {input} d d pm L=0.18u W=2u\nMN{n} o{n} {input} 0 0 nm L=0.18u W=1u\n\
                 R{n} o{n} w{n} 50\nC{n} w{n} 0 {farads}f\n"
            );
            input = format!("w{n}");
        }
    }
    body += ".tran 5p 0.5n";
    check(&body, 1e-3);

    let run = |engine, share| {
        let netlist = spice_netlist::parse(&format!("t\n{body}\n.end\n")).unwrap();
        let mut options = Options::default();
        (options.engine, options.share_evaluations) = (engine, share);
        match run_with(&netlist, &options).unwrap().pop() {
            Some(AnalysisResult::Tran(r)) => (r.time, r.voltages),
            _ => panic!("not a transient result"),
        }
    };
    // They do share, and only in the fast engine.
    assert_ne!(run(Engine::Fast, true), run(Engine::Fast, false));
    assert_eq!(run(Engine::Checked, true), run(Engine::Checked, false));
}

/// The transistor's drain and source trade places twice a period, which
/// changes which terms it has.
#[test]
fn a_pass_transistor_that_conducts_both_ways() {
    check(
        &format!(
            "{MODELS}V1 a 0 SIN(0 1 1meg)\nVG g 0 3\nM1 a g b b2 nm L=1u W=10u\nVB b2 0 -2\n\
             C1 b 0 100p\nR1 b 0 10k\n.tran 10n 3u"
        ),
        1e-3,
    );
}

/// Bipolar transistors and diodes, whose currents take the most limiting, next
/// to every kind of linear device.
#[test]
fn a_rectifier_and_an_amplifier() {
    check(
        "V1 in 0 SIN(0 3 100k)\nD1 in r dm\nR1 r 0 1k\nC1 r 0 5n\nL1 r s 10u\nR2 s 0 2k\n\
         E1 e 0 r 0 0.5\nR3 e b 10k\nVCC c 0 5\nR4 c q 1k\nQ1 q b 0 qm\nC2 q 0 100p\n\
         G1 0 g q 0 1m\nR5 g 0 1k\nI1 0 g 1u\n\
         .model dm D(IS=1e-14 CJO=2p TT=1n)\n.model qm NPN(IS=1e-15 BF=100 CJE=1p TF=0.1n)\n\
         .tran 0.1u 30u",
        1e-3,
    );
}

/// MOSFETs whose gate and bulk charges, and NPN and PNP transistors whose
/// junction and substrate charges, are kept from one evaluation to the next.
#[test]
fn transistors_that_store_charge() {
    let caps = "TOX=4n CGSO=0.3n CGDO=0.3n CGBO=0.1n CJ=1m CJSW=0.2n PB=0.8";
    let models = MODELS.replace("LAMBDA=0.1", &format!("LAMBDA=0.1 {caps}"));
    let mut body = format!("{models}VDD d 0 1.8\nVIN w0 0 PULSE(0 1.8 20p 50p 50p 0.5n 1n)\n");
    let area = "AD=0.9p AS=0.9p PD=4.9u PS=4.9u";
    for k in 0..4 {
        let n = k + 1;
        body += &format!(
            "MP{k} o{n} w{k} d d pm L=0.18u W=2u {area}\nMN{k} o{n} w{k} 0 0 nm L=0.18u W=1u \
             {area}\nR{k} o{n} w{n} 50\nC{k} w{n} 0 5f\n"
        );
    }
    check(&format!("{body}.tran 5p 2n"), 1e-3);
    check(
        "VCC c 0 5\nV1 in 0 SIN(0 0.5 1meg)\nR1 in b 10k\nR2 c b 20k\nR3 b 0 10k\n\
         Q1 q b e qn\nR4 c q 1k\nR5 e 0 500\nQ2 0 q f qp\nR6 c f 1k\n\
         .model qn NPN(IS=1e-15 BF=100 VAF=50 RB=50 CJE=2p CJC=1p CJS=1p TF=0.3n PTF=20)\n\
         .model qp PNP(IS=1e-15 BF=50 VAF=30 RC=5 CJE=2p CJC=1p CJS=1p TF=0.5n TR=2n)\n\
         .tran 10n 3u",
        1e-3,
    );
}
