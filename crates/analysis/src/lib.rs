//! Analyses: DC operating point, transient, AC.
//!
//! [`run`] executes every analysis card in a netlist, in order, and returns
//! one [`AnalysisResult`] per card.
//!
//! Conventions, chosen to match ngspice so results compare directly:
//! - Node voltages are keyed by lowercase node name; ground is not included.
//! - Branch currents are reported for voltage sources and inductors, keyed by
//!   lowercase element name. Positive current flows into the element's first
//!   (+) node and through the element to its second node. A source delivering
//!   power therefore shows a negative current, as `i(v1)` does in ngspice.
//! - The diode model includes a conductance of `gmin` = 1e-12 S across each
//!   junction, as ngspice does by default.
//!
//! Errors are reported, never papered over: a Newton iteration that does not
//! converge, or a singular matrix, is an `Err`, not a best-effort answer.
//! So is an ill-conditioned matrix, whose answer could look right and be
//! wrong, and so is any analysis or device that isn't implemented yet: a
//! netlist is never simulated with part of it ignored.
//!
//! Implemented so far:
//! - the DC operating point (R, C as an open circuit, L as a short,
//!   independent V and I sources, diodes with `IS`, `N` and `RS`), by one
//!   linear solve for linear circuits and Newton-Raphson otherwise (see the
//!   `newton` module for damping, limiting and the convergence test). A
//!   diode's series resistance adds an internal node, which is not reported;
//! - small-signal AC (`.ac dec`), linearized at the operating point.

mod ac;
mod circuit;
mod newton;

use circuit::Circuit;
use newton::NewtonError;
use spice_netlist::{Analysis, Netlist, SourceSpec};
use std::collections::BTreeMap;
use std::fmt;

pub use num_complex::Complex64;

/// The result of one analysis card.
#[derive(Debug, Clone, PartialEq)]
pub enum AnalysisResult {
    Op(OpPoint),
    Tran(Waveform),
    Ac(AcSweep),
}

/// DC operating point (`.op`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct OpPoint {
    pub voltages: BTreeMap<String, f64>,
    pub currents: BTreeMap<String, f64>,
}

/// Transient result (`.tran`): one sample per accepted time point. `time`
/// starts at 0, is non-decreasing, and ends at the requested stop time.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Waveform {
    pub time: Vec<f64>,
    pub voltages: BTreeMap<String, Vec<f64>>,
    pub currents: BTreeMap<String, Vec<f64>>,
}

/// Small-signal AC result (`.ac`): complex phasors at each frequency, in Hz,
/// for a sweep with the same points ngspice would use.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AcSweep {
    pub freq: Vec<f64>,
    pub voltages: BTreeMap<String, Vec<Complex64>>,
    pub currents: BTreeMap<String, Vec<Complex64>>,
}

/// Why an analysis could not produce an answer.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum SimError {
    NotImplemented(&'static str),
    /// Newton iteration did not converge; `analysis` names where (for
    /// example "op" or "tran at t=1.2e-3").
    NoConvergence {
        analysis: String,
        detail: String,
    },
    SingularMatrix {
        detail: String,
    },
    /// The matrix is not singular, but too ill-conditioned for the answer
    /// to be trusted to the accuracy the simulator promises.
    IllConditioned {
        detail: String,
    },
    Unsupported(String),
}

impl fmt::Display for SimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SimError::NotImplemented(what) => write!(f, "{what} is not implemented yet"),
            SimError::NoConvergence { analysis, detail } => {
                write!(f, "no convergence in {analysis}: {detail}")
            }
            SimError::SingularMatrix { detail } => write!(f, "singular matrix: {detail}"),
            SimError::IllConditioned { detail } => write!(f, "ill-conditioned matrix: {detail}"),
            SimError::Unsupported(what) => write!(f, "unsupported: {what}"),
        }
    }
}

impl std::error::Error for SimError {}

/// Limits for the iterative parts of the analyses. The defaults are what
/// [`run`] uses; tests lower them to exercise the failure paths.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Options {
    /// Newton-Raphson iterations allowed for a DC operating point (ngspice's
    /// `itl1`).
    pub dc_max_iterations: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            dc_max_iterations: 100,
        }
    }
}

/// Run every analysis in `netlist`, in the order of its analysis cards.
/// Fails as a whole if any analysis fails.
pub fn run(netlist: &Netlist) -> Result<Vec<AnalysisResult>, SimError> {
    run_with(netlist, &Options::default())
}

/// [`run`] with explicit [`Options`].
pub fn run_with(netlist: &Netlist, options: &Options) -> Result<Vec<AnalysisResult>, SimError> {
    let circuit = Circuit::compile(netlist)?;
    netlist
        .analyses
        .iter()
        .map(|a| match *a {
            Analysis::Op => {
                let x = dc_solution(&circuit, options)?;
                Ok(AnalysisResult::Op(op_point(&circuit, &x)))
            }
            Analysis::Tran { .. } => Err(SimError::NotImplemented("transient analysis (.tran)")),
            Analysis::AcDec {
                points_per_decade,
                fstart,
                fstop,
            } => {
                let x = dc_solution(&circuit, options)?;
                let freqs = ac::decade_points(points_per_decade, fstart, fstop);
                ac::sweep(&circuit, &x, freqs).map(AnalysisResult::Ac)
            }
        })
        .collect()
}

/// The value a source takes in the DC operating point.
fn dc_value(name: &str, spec: &SourceSpec) -> Result<f64, SimError> {
    match (spec.dc, spec.tran) {
        (Some(v), _) => Ok(v),
        // AC-only (or bare) sources are 0 at DC, as in ngspice.
        (None, None) => Ok(0.0),
        // ngspice uses the function's value at t = 0. Not implemented yet,
        // so refuse rather than guess.
        (None, Some(_)) => Err(SimError::Unsupported(format!(
            "{name}: the operating-point value of a PULSE or SIN source without a DC \
             value is not implemented yet; give it a DC value"
        ))),
    }
}

/// The DC operating point, as a vector of every unknown (internal nodes
/// included). Linear circuits take one linear solve; circuits with diodes
/// use Newton-Raphson, starting every junction at `vcrit` as SPICE does.
fn dc_solution(c: &Circuit, options: &Options) -> Result<Vec<f64>, SimError> {
    let n = c.u.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let lin = c.dc_stamps(dc_value)?;
    let mut x = vec![0.0; n];
    let mut vj: Vec<f64> = c.diodes.iter().map(|d| d.model.vcrit()).collect();
    match newton::solve(
        c,
        &lin,
        &mut x,
        &mut vj,
        options.dc_max_iterations,
        "in the DC operating point",
        true,
    ) {
        Ok(_) => Ok(x),
        Err(NewtonError::Solve(e)) => Err(e),
        Err(NewtonError::NoConvergence { iterations, detail }) => Err(SimError::NoConvergence {
            analysis: "op".into(),
            detail: format!("Newton-Raphson did not converge in {iterations} iterations; {detail}"),
        }),
    }
}

/// The reported part of a DC solution.
fn op_point(c: &Circuit, x: &[f64]) -> OpPoint {
    OpPoint {
        voltages: c
            .u
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.clone(), x[i]))
            .collect(),
        currents: c
            .u
            .branches
            .iter()
            .map(|(n, k)| (n.clone(), x[*k]))
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(src: &str) -> Result<OpPoint, SimError> {
        let n = spice_netlist::parse(src).expect("parse");
        match run(&n)?.pop() {
            Some(AnalysisResult::Op(op)) => Ok(op),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn divider_and_conventions() {
        let r = op("t\nV1 in 0 DC 10\nR1 in mid 1k\nR2 mid gnd 3k\n.op\n.end\n").unwrap();
        assert_eq!(r.voltages.len(), 2, "ground is not reported");
        assert!((r.voltages["mid"] - 7.5).abs() < 1e-12);
        assert!((r.currents["v1"] + 2.5e-3).abs() < 1e-15);
    }

    #[test]
    fn singular_circuits_are_errors() {
        for (body, at) in [
            // Node b reaches ground only through a capacitor.
            ("V1 a 0 1\nR1 a 0 1k\nC1 a b 1u\nR2 b c 1k", "v("),
            // Two voltage sources in parallel.
            ("V1 a 0 1\nV2 a 0 2\nR1 a 0 1k", ""),
            // An inductor across a voltage source.
            ("V1 a 0 1\nL1 a 0 1m", ""),
            // A current source into a node with no DC path.
            ("I1 0 a 1m\nC1 a 0 1u", "v(a)"),
            // No ground at all.
            ("V1 a b 1\nR1 a b 1k", ""),
        ] {
            let e = op(&format!("t\n{body}\n.op\n.end\n")).unwrap_err();
            assert!(matches!(e, SimError::SingularMatrix { .. }), "{body}: {e}");
            assert!(e.to_string().contains(at), "{body}: {e}");
        }
    }

    #[test]
    fn low_value_shunt_between_high_impedance_nodes_is_answered() {
        // Normwise condition about 2e11, but the answer is insensitive to
        // rounding: v(a) = v(b) = 1 uA * 50 MOhm = 50 V (ngspice agrees).
        let r = op("t\nI1 0 a 1u\nR1 a b 1m\nR2 a 0 100meg\nR3 b 0 100meg\n.op\n.end\n").unwrap();
        // Exact: v(a) = I (R2 (R1 + R3)) / (R1 + R2 + R3), v(b) = v(a) R3 / (R1 + R3).
        let (i, r1, r2, r3) = (1e-6, 1e-3, 1e8, 1e8);
        let va = i * r2 * (r1 + r3) / (r1 + r2 + r3);
        let vb = va * r3 / (r1 + r3);
        assert!((r.voltages["a"] - va).abs() <= 1e-14 * va, "{r:?}");
        assert!((r.voltages["b"] - vb).abs() <= 1e-14 * vb, "{r:?}");
        // Two 1k resistors to ground joined by 1 nOhm: a 1e12 conductance
        // ratio, answered to full precision.
        let r = op("t\nI1 0 a 1m\nR1 a 0 1k\nR2 b 0 1k\nR3 a b 1n\n.op\n.end\n").unwrap();
        let (r1, r2, r3) = (1e3, 1e3, 1e-9);
        let va = 1e-3 * r1 * (r2 + r3) / (r1 + r2 + r3);
        assert!((r.voltages["a"] - va).abs() <= 1e-14 * va, "{r:?}");
    }

    #[test]
    fn rounding_sensitive_circuit_is_an_error() {
        // 1k in parallel with -1k(1 + 1e-12): the net conductance is 1e-15 S,
        // set by the 13th digit of R2, so rounding either value moves v(a)
        // by about 1e-4 relative. Refused rather than answered.
        let e = op("t\nI1 0 a 1n\nR1 a 0 1k\nR2 a 0 -1.000000000001k\n.op\n.end\n").unwrap_err();
        assert!(matches!(e, SimError::IllConditioned { .. }), "{e}");
        // The same circuit with a 1e-6 margin is answered: rounding moves
        // v(a) by about 1e-10 relative.
        let r = op("t\nI1 0 a 1n\nR1 a 0 1k\nR2 a 0 -1.000001k\n.op\n.end\n").unwrap();
        let g = 1.0 / 1e3 - 1.0 / 1.000001e3;
        assert!(
            (r.voltages["a"] - 1e-9 / g).abs() <= 1e-8 * (1e-9 / g),
            "{r:?}"
        );
    }

    #[test]
    fn unimplemented_parts_are_errors_not_omissions() {
        let pulse = "t\nV1 a 0 PULSE(1 2)\nR1 a 0 1k\n.op\n.end\n";
        assert!(matches!(op(pulse), Err(SimError::Unsupported(_))));
        let n = spice_netlist::parse("t\nV1 a 0 1\nR1 a 0 1k\n.op\n.tran 1u 1m\n.end\n").unwrap();
        assert!(matches!(run(&n), Err(SimError::NotImplemented(_))));
    }

    /// `(vs - v) / r = is (exp(v / (n vt)) - 1) + GMIN v` by bisection, which
    /// can't land on a wrong root: the left side falls and the right rises.
    fn shockley(vs: f64, r: f64, is: f64, n: f64) -> f64 {
        let vt = n * spice_devices::thermal_voltage();
        let f = |v: f64| (vs - v) / r - is * (v / vt).exp_m1() - spice_devices::GMIN * v;
        let (mut lo, mut hi) = (-vs.abs() - 1.0, vs.abs() + 1.0);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if f(mid) > 0.0 {
                lo = mid
            } else {
                hi = mid
            }
        }
        0.5 * (lo + hi)
    }

    #[test]
    fn diode_matches_shockley_forward_and_reverse() {
        for vs in [5.0, -5.0, 0.3, 0.0] {
            let r = op(&format!(
                "t\nV1 in 0 {vs}\nR1 in a 1k\nD1 a 0 dm\n.model dm D\n.op\n.end\n"
            ))
            .unwrap();
            let v = shockley(vs, 1e3, 1e-14, 1.0);
            assert!(
                (r.voltages["a"] - v).abs() <= 1e-12,
                "vs={vs}: {r:?} vs {v}"
            );
            let i = -(vs - v) / 1e3;
            assert!(
                (r.currents["v1"] - i).abs() <= 1e-9 * i.abs() + 1e-18,
                "vs={vs}: {r:?} vs {i:e}"
            );
        }
    }

    #[test]
    fn hard_forward_bias_is_limited_and_converges() {
        // 1 kV through 1 ohm: an unlimited first step would put about 600 V
        // across the junction, where exp() overflows. Limiting and damping
        // must still reach the exact answer (about 1 V, 999 A).
        let r = op("t\nV1 in 0 1k\nR1 in a 1\nD1 a 0 dm\n.model dm D\n.op\n.end\n").unwrap();
        let v = shockley(1e3, 1.0, 1e-14, 1.0);
        assert!((0.9..1.1).contains(&v), "{v}");
        assert!((r.voltages["a"] - v).abs() <= 1e-12, "{r:?} vs {v}");
        assert!((r.currents["v1"] + (1e3 - v)).abs() <= 1e-9 * 1e3, "{r:?}");
        // The reverse direction needs no limiting at all.
        let r = op("t\nV1 in 0 -1k\nR1 in a 1\nD1 a 0 dm\n.model dm D\n.op\n.end\n").unwrap();
        assert!((r.voltages["a"] - shockley(-1e3, 1.0, 1e-14, 1.0)).abs() <= 1e-9);
    }

    #[test]
    fn iteration_cap_gives_an_error_not_the_last_iterate() {
        let n =
            spice_netlist::parse("t\nV1 in 0 5\nR1 in a 1k\nD1 a 0 dm\n.model dm D\n.op\n.end\n")
                .unwrap();
        let mut o = Options::default();
        for cap in [0, 1, 2] {
            o.dc_max_iterations = cap;
            let e = run_with(&n, &o).unwrap_err();
            assert!(
                matches!(&e, SimError::NoConvergence { analysis, .. } if analysis == "op"),
                "{e}"
            );
            assert!(e.to_string().contains(&format!("{cap} iterations")), "{e}");
        }
        // The default cap is plenty, and a linear circuit needs no iteration.
        o.dc_max_iterations = 100;
        assert!(run_with(&n, &o).is_ok());
        o.dc_max_iterations = 0;
        let lin = spice_netlist::parse("t\nV1 a 0 1\nR1 a 0 1k\n.op\n.end\n").unwrap();
        assert!(run_with(&lin, &o).is_ok());
    }

    #[test]
    fn series_resistance_adds_an_unreported_internal_node() {
        let src = "t\nV1 in 0 3\nR1 in a 220\nD1 a b dx\nR2 b 0 100\n\
                   .model dx D(IS=2.52n RS=0.568 N=1.752)\n.op\n.end\n";
        let r = op(src).unwrap();
        let names: Vec<&str> = r.voltages.keys().map(String::as_str).collect();
        assert_eq!(names, ["a", "b", "in"]);
        // The current through R2 equals the source's, and the junction sees
        // v(a) - v(b) - RS i, which must satisfy the diode equation.
        let i = r.voltages["b"] / 100.0;
        assert!((r.currents["v1"] + i).abs() <= 1e-12 * i, "{r:?}");
        let vj = r.voltages["a"] - r.voltages["b"] - 0.568 * i;
        let d = spice_devices::Diode {
            is: 2.52e-9,
            n: 1.752,
        };
        assert!((d.eval(vj).0 - i).abs() <= 1e-9 * i, "{r:?}");
    }

    #[test]
    fn floating_diode_is_a_singular_matrix() {
        // Nodes b and c connect only to each other, through the diode.
        let e = op("t\nV1 a 0 1\nR1 a 0 1k\nD1 b c dm\n.model dm D\n.op\n.end\n").unwrap_err();
        assert!(matches!(e, SimError::SingularMatrix { .. }), "{e}");
    }

    fn ac(src: &str) -> Result<AcSweep, SimError> {
        let n = spice_netlist::parse(src).expect("parse");
        match run(&n)?.pop() {
            Some(AnalysisResult::Ac(a)) => Ok(a),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn ac_rc_divider_and_source_phase() {
        // 1 V at 90 degrees into R = 1k, C = 1u: v(out) = j / (1 + jwRC).
        let s =
            ac("t\nV1 in 0 AC 1 90\nR1 in out 1k\nC1 out 0 1u\n.ac dec 10 10 10k\n.end\n").unwrap();
        assert_eq!(s.freq.len(), 31);
        for (f, v) in s.freq.iter().zip(&s.voltages["out"]) {
            let w = 2.0 * std::f64::consts::PI * f;
            let want = Complex64::i() / Complex64::new(1.0, w * 1e-3);
            assert!((v - want).norm() <= 1e-12, "f={f}: {v} vs {want}");
        }
        // The source delivers the current, so i(v1) is minus the current
        // into R1: -(v(in) - v(out)) / R.
        let i = s.currents["v1"][0];
        let want = -(Complex64::i() - s.voltages["out"][0]) / 1e3;
        assert!((i - want).norm() <= 1e-15, "{i} vs {want}");
    }

    #[test]
    fn ac_inductor_and_current_source() {
        // 1 mA into R = 1k parallel L = 1m: v = 1e-3 * (R jwL) / (R + jwL).
        let s = ac("t\nI1 0 a AC 1m\nR1 a 0 1k\nL1 a 0 1m\n.ac dec 5 1k 1meg\n.end\n").unwrap();
        for (k, f) in s.freq.iter().enumerate() {
            let zl = Complex64::new(0.0, 2.0 * std::f64::consts::PI * f * 1e-3);
            let want = 1e-3 * (1e3 * zl) / (1e3 + zl);
            let got = s.voltages["a"][k];
            assert!((got - want).norm() <= 1e-12 * want.norm(), "f={f}: {got}");
            let il = s.currents["l1"][k];
            assert!((il - want / zl).norm() <= 1e-12 * il.norm(), "f={f}: {il}");
        }
    }

    #[test]
    fn ac_diode_is_its_small_signal_conductance() {
        let s = ac("t\nV1 in 0 DC 2 AC 1\nR1 in a 1k\nD1 a 0 dm\n.model dm D\n\
                    .ac dec 1 1 10\n.end\n")
        .unwrap();
        let vd = shockley(2.0, 1e3, 1e-14, 1.0);
        let gd = spice_devices::Diode { is: 1e-14, n: 1.0 }.eval(vd).1;
        let want = 1.0 / (1.0 + 1e3 * gd);
        for v in &s.voltages["a"] {
            assert!((v - want).norm() <= 1e-9 * want, "{v} vs {want}");
        }
    }

    #[test]
    fn ac_sweep_points() {
        let p = ac::decade_points(10, 1.0, 1e3);
        assert_eq!(p.len(), 31);
        assert_eq!(p[0], 1.0);
        assert!((p[30] - 1e3).abs() <= 1e-12 * 1e3, "{}", p[30]);
        // A stop frequency between points ends at the last point below it.
        let p = ac::decade_points(10, 1.0, 500.0);
        assert_eq!(p.len(), 27); // 10^(26/10) = 398 Hz is the last
        assert!(*p.last().unwrap() < 500.0);
        assert_eq!(ac::decade_points(20, 50.0, 50.0), [50.0]);
    }

    #[test]
    fn ac_fails_when_the_operating_point_does() {
        // Node b has no DC path to ground, so there is no operating point.
        let e = ac("t\nV1 a 0 AC 1\nC1 a b 1u\nC2 b 0 1u\n.ac dec 1 1 10\n.end\n").unwrap_err();
        assert!(matches!(e, SimError::SingularMatrix { .. }), "{e}");
    }

    #[test]
    fn ac_only_source_is_zero_at_dc_and_dc_wins_over_pulse() {
        let r = op("t\nV1 a 0 AC 1\nR1 a b 1k\nV2 b 0 DC 2 PULSE(0 5)\n.op\n.end\n").unwrap();
        assert_eq!(r.voltages["a"], 0.0);
        assert!((r.voltages["b"] - 2.0).abs() < 1e-15);
    }
}
