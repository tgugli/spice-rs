//! Circuits that flip from one state to another in no time: their transistors
//! have no capacitance. They used to stop there, with "no convergence" or an
//! "ill-conditioned matrix". The expected voltages are ngspice-47's
//! (reltol=1e-5, and a maximum step of a fifth of the print step) with 0.01 pF
//! from each base, collector, gate and drain to ground: without that, it stops
//! at the first flip too.

use spice_analysis::{run, AnalysisResult, SimError, Waveform};

fn tran(body: &str) -> Result<Waveform, SimError> {
    let netlist = spice_netlist::parse(&format!("t\n{body}\n.end\n")).unwrap();
    let mut result = run(&netlist)?;
    match result.pop() {
        Some(AnalysisResult::Tran(r)) => Ok(r),
        _ => panic!("not a transient result"),
    }
}

/// Check a netlist's transient run against `(time, v(c1), v(c2), v(b2))`, and
/// the times at which v(c2) passes `level`. Each is allowed to be off by
/// `2e-5` of the run; an extra or a missing flip fails.
fn check(body: &str, expected: &[(f64, f64, f64, f64)], level: f64, flips: &[f64]) {
    let r = tran(body).unwrap_or_else(|e| panic!("{e}\n{body}"));
    let at = |signal: &str, t: f64| {
        let (time, v) = (&r.time, &r.voltages[signal]);
        let i = time.partition_point(|&s| s < t).max(1);
        let f = (t - time[i - 1]) / (time[i] - time[i - 1]);
        v[i - 1] + f * (v[i] - v[i - 1])
    };
    for &(t, c1, c2, b2) in expected {
        for (signal, want) in [("c1", c1), ("c2", c2), ("b2", b2)] {
            let got = at(signal, t);
            assert!(
                (got - want).abs() < 2e-3,
                "v({signal}) at t={t:e}: {got} vs {want}\n{body}"
            );
        }
    }
    let (time, v) = (&r.time, &r.voltages["c2"]);
    let got: Vec<f64> = (1..v.len())
        .filter(|&i| (v[i - 1] < level) != (v[i] < level))
        .map(|i| {
            let f = (level - v[i - 1]) / (v[i] - v[i - 1]);
            time[i - 1] + f * (time[i] - time[i - 1])
        })
        .collect();
    let allowed = 2e-5 * r.time[r.time.len() - 1];
    assert!(
        got.len() == flips.len() && got.iter().zip(flips).all(|(a, b)| (a - b).abs() < allowed),
        "v(c2) passes {level} V at {got:?}, not {flips:?}\n{body}"
    );
}

/// Two transistors without series resistance. The edge of each flip is so
/// flat that rounding alone moves short steps back and forth across it.
#[test]
fn an_astable_multivibrator() {
    check(
        "VCC vcc 0 5\nR1 vcc c1 1k\nR2 vcc c2 1k\nR3 vcc b1 15k\nR4 vcc b2 20k\n\
         C1 c1 b2 10n\nC2 c2 b1 10n\nQ1 c1 b1 0 q\nQ2 c2 b2 0 q\n\
         .model q NPN(IS=1e-15 BF=100)\n.ic v(b1)=-1\n.tran 2u 1m",
        &[
            (0.1e-3, 0.08103, 4.97362, -2.04243),
            (0.3e-3, 4.99973, 0.09229, 0.75888),
            (0.5e-3, 4.94463, 0.08591, 0.76007),
            (0.7e-3, 0.08298, 4.99994, 0.32569),
            (0.95e-3, 0.08291, 4.99993, 0.10946),
        ],
        2.5,
        &[
            0.05411e-3, 0.19605e-3, 0.31315e-3, 0.45509e-3, 0.57219e-3, 0.71413e-3, 0.83123e-3,
            0.97317e-3,
        ],
    );
}

/// With series resistances, Newton-Raphson finds no solution at all past the
/// flip from where the circuit was before it.
#[test]
fn an_astable_multivibrator_with_series_resistances() {
    check(
        "VCC vcc 0 5\nR1 vcc c1 1k\nR2 vcc c2 1k\nR3 vcc b1 15k\nR4 vcc b2 20k\n\
         C1 c1 b2 10n\nC2 c2 b1 10n\nQ1 c1 b1 0 q\nQ2 c2 b2 0 q\n\
         .model q NPN(IS=1e-15 BF=100 RB=20 RE=0.1 RC=1)\n.ic v(b1)=-1\n.tran 2u 1m",
        &[
            (0.1e-3, 0.08670, 4.97140, -2.03470),
            (0.3e-3, 4.99971, 0.09784, 0.76364),
            (0.5e-3, 4.94410, 0.09167, 0.76595),
            (0.7e-3, 0.08865, 4.99993, 0.34849),
            (0.95e-3, 0.08872, 4.99992, 0.14272),
        ],
        2.5,
        &[
            0.05403e-3, 0.19586e-3, 0.31268e-3, 0.45452e-3, 0.57135e-3, 0.71318e-3, 0.83001e-3,
            0.97184e-3,
        ],
    );
}

/// MOSFETs, with diodes that keep the gates from going far below ground.
#[test]
fn a_mosfet_multivibrator() {
    check(
        "VCC vcc 0 5\nR1 vcc c1 1k\nR2 vcc c2 1k\nR3 vcc b1 47k\nR4 vcc b2 68k\n\
         C1 c1 b2 10n\nC2 c2 b1 10n\nM1 c1 b1 0 0 m L=1u W=10u\nM2 c2 b2 0 0 m L=1u W=10u\n\
         .model m NMOS(VTO=1.5 KP=5m LAMBDA=0.01)\nD1 0 b1 d\nD2 0 b2 d\n\
         .model d D(IS=1e-14)\n.ic v(b1)=0\n.tran 2u 1.5m",
        &[
            (0.15e-3, 5.0, 0.02896, 5.0),
            (0.45e-3, 0.02294, 4.86798, 1.56565),
            (0.75e-3, 0.10117, 0.12482, 2.35101),
            (1.05e-3, 0.04684, 0.05756, 3.25521),
            (1.425e-3, 0.03478, 0.04032, 3.98611),
        ],
        2.5,
        &[0.20204e-3, 0.49547e-3, 0.60153e-3, 0.63687e-3],
    );
}

/// A Schmitt trigger, on a slow ramp up and down: nothing in it stores any
/// charge, and it flips at two different levels.
#[test]
fn a_schmitt_trigger() {
    check(
        "VCC vcc 0 9\nVIN in 0 PWL(0 0 1m 9 2m 0)\nR1 in b1 1k\nR2 vcc c1 4.7k\n\
         R3 vcc c2 2.2k\nRE e 0 470\nR4 c1 b2 10k\nR5 b2 0 22k\nQ1 c1 b1 e q\nQ2 c2 b2 e q\n\
         .model q NPN(IS=1e-15 BF=100)\n.tran 10u 2m",
        &[
            (0.2e-3, 6.90630, 1.76851, 2.45163),
            (0.6e-3, 1.96539, 9.0, 1.35121),
            (1e-3, 3.02586, 9.0, 2.08028),
            (1.4e-3, 1.96539, 9.0, 1.35121),
            (1.9e-3, 6.90630, 1.76851, 2.45163),
        ],
        5.0,
        &[0.29165e-3, 1.84057e-3],
    );
}

/// This card gives the transistor a negative capacitance. Following it the
/// way a multivibrator is followed takes its nodes back and forth to a volt
/// past the supplies, without end. That is no result: the run must stop.
#[test]
fn a_negative_capacitance_is_not_followed() {
    let e = tran(
        "M1 d g s 0 x L=1u W=1u NF=3 GEOMOD=7 NRD=3 NRS=1\n\
         .model x PMOS(LEVEL=54 VERSION=4.8 TOXE=1.2n DTOX=0.3n MOBMOD=4 CAPMOD=2 TEMPMOD=3\n\
         + CVCHARGEMOD=0 PARAMCHK=1 GAMMA2=0.2 NDEP=2e+17 NSUB=2e+16 WR=0.9 AGS=1 B0=1e-07\n\
         + PDIBLC1=0.8 PDIBLC2=0 PSCBE1=200000000.0 PDITS=0.01 PDITSD=1 PDITSL=100000.0\n\
         + ALPHA0=1e-06 ETA0=0.05 DVT1=0.8 DVT2W=-0.2 DVTP4=0.5 NFACTOR=0.5 MINV=0.1 KT1=-0.2\n\
         + KT2=-0.03 AT=0.001 UA1=1e-3 UB1=-1e-3 UC1=1e-3 PRT=0.001 TETA0=0.01 UC=5e-11\n\
         + WINT=-5e-09 WVTH0=-0.002 WK1=-0.003 LCGSL=-1e-13 WAGIDL=1e-13 JSS=1e-06 JSWGS=1e-12\n\
         + IJTHSREV=0.0001 CJSWGS=4e-10 MJSWGS=0.4 PBS=0.7 PBSWS=0.8 NJTS=15 NJTSSWG=12\n\
         + JSWGD=1e-12 PBD=0.7 JTSD=0.0001 JTSSWGD=1e-10 TCJSW=0.0005 TCJSWG=0.0005\n\
         + VOFFCVL=-1e-09 MINVCV=-0.2 CGSO=2e-10 CGDO=1e-10 CGBO=2e-11)\n\
         Vdd dd 0 -1.2\n\
         Rd dd d 5k\n\
         Rs s 0 200\n\
         Rg gg g 2000\n\
         Vg gg 0 PULSE(0 -1.2 .2n 0.3n .1n 1n 3n)\n\
         Cl d 0 2f\n\
         .temp 27\n\
         .tran 0.01n 3n",
    )
    .unwrap_err();
    assert!(matches!(e, SimError::NoConvergence { .. }), "{e}");
}
