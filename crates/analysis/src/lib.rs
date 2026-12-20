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
//! Implemented so far: the DC operating point of linear circuits (R, C as an
//! open circuit, L as a short, independent V and I sources).

use spice_devices as dev;
use spice_mna::SolveError;
use spice_netlist::{Analysis, ElementKind, Netlist, SourceSpec, GROUND};
use std::collections::{BTreeMap, HashMap};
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

/// Run every analysis in `netlist`, in the order of its analysis cards.
/// Fails as a whole if any analysis fails.
pub fn run(netlist: &Netlist) -> Result<Vec<AnalysisResult>, SimError> {
    netlist
        .analyses
        .iter()
        .map(|a| match a {
            Analysis::Op => operating_point(netlist).map(AnalysisResult::Op),
            Analysis::Tran { .. } => Err(SimError::NotImplemented("transient analysis (.tran)")),
            Analysis::AcDec { .. } => Err(SimError::NotImplemented("AC analysis (.ac)")),
        })
        .collect()
}

/// Unknown indices: node voltages first, in order of first appearance, then
/// one branch current per voltage source and inductor, in netlist order.
struct Unknowns {
    nodes: Vec<String>,
    node_index: HashMap<String, usize>,
    /// (element name, unknown index)
    branches: Vec<(String, usize)>,
}

impl Unknowns {
    fn node(&self, name: &str) -> Option<usize> {
        if name == GROUND {
            None
        } else {
            Some(self.node_index[name])
        }
    }

    fn add_node(&mut self, name: &str) {
        if name != GROUND && !self.node_index.contains_key(name) {
            self.node_index.insert(name.to_owned(), self.nodes.len());
            self.nodes.push(name.to_owned());
        }
    }

    fn len(&self) -> usize {
        self.nodes.len() + self.branches.len()
    }

    /// The signal an unknown stands for, as ngspice names it.
    fn describe(&self, index: usize) -> String {
        if index < self.nodes.len() {
            format!("v({})", self.nodes[index])
        } else {
            let (name, _) = &self.branches[index - self.nodes.len()];
            format!("i({name})")
        }
    }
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

/// The DC operating point of a linear circuit.
fn operating_point(netlist: &Netlist) -> Result<OpPoint, SimError> {
    let mut u = Unknowns {
        nodes: Vec::new(),
        node_index: HashMap::new(),
        branches: Vec::new(),
    };
    for e in &netlist.elements {
        let (a, b) = match &e.kind {
            ElementKind::Resistor { a, b, .. }
            | ElementKind::Capacitor { a, b, .. }
            | ElementKind::Inductor { a, b, .. } => (a, b),
            ElementKind::VoltageSource { pos, neg, .. }
            | ElementKind::CurrentSource { pos, neg, .. } => (pos, neg),
            ElementKind::Diode { .. } => {
                return Err(SimError::Unsupported(format!(
                    "{}: diodes (nonlinear DC) are not implemented yet",
                    e.name
                )))
            }
        };
        u.add_node(a);
        u.add_node(b);
    }
    let first_branch = u.nodes.len();
    for e in &netlist.elements {
        if matches!(
            e.kind,
            ElementKind::VoltageSource { .. } | ElementKind::Inductor { .. }
        ) {
            let k = first_branch + u.branches.len();
            u.branches.push((e.name.clone(), k));
        }
    }
    let branch_of: HashMap<&str, usize> =
        u.branches.iter().map(|(n, k)| (n.as_str(), *k)).collect();

    if u.len() == 0 {
        // Nothing but ground: nothing to report.
        return Ok(OpPoint::default());
    }

    let mut sys = spice_mna::System::new(u.len());
    for e in &netlist.elements {
        match &e.kind {
            ElementKind::Resistor { a, b, ohms } => {
                dev::resistor(&mut sys, u.node(a), u.node(b), *ohms)
            }
            ElementKind::Capacitor { a, b, .. } => {
                dev::capacitor_dc(&mut sys, u.node(a), u.node(b))
            }
            ElementKind::Inductor { a, b, .. } => {
                dev::inductor_dc(&mut sys, u.node(a), u.node(b), branch_of[e.name.as_str()])
            }
            ElementKind::VoltageSource { pos, neg, spec } => dev::voltage_source(
                &mut sys,
                u.node(pos),
                u.node(neg),
                branch_of[e.name.as_str()],
                dc_value(&e.name, spec)?,
            ),
            ElementKind::CurrentSource { pos, neg, spec } => {
                dev::current_source(&mut sys, u.node(pos), u.node(neg), dc_value(&e.name, spec)?)
            }
            ElementKind::Diode { .. } => unreachable!("rejected above"),
        }
    }

    let solution = spice_mna::solve(&sys).map_err(|err| match err {
        SolveError::Singular { index } => SimError::SingularMatrix {
            detail: format!(
                "in the DC operating point, at {}. Check for a node with no DC path to \
                 ground (connected only through capacitors or current sources), a loop \
                 of voltage sources and inductors, or a circuit with no ground node",
                u.describe(index)
            ),
        },
        SolveError::IllConditioned { .. } => SimError::IllConditioned {
            detail: format!(
                "in the DC operating point: {err}, so the solver can't correct its own \
                 rounding error and no answer is given. Check for extreme component \
                 values or a nearly floating node"
            ),
        },
        SolveError::Inaccurate { .. } => SimError::IllConditioned {
            detail: format!(
                "in the DC operating point: {err}. The answer is too sensitive to \
                 rounding in the component values to be trusted, so none is given. \
                 Check for components whose effects nearly cancel"
            ),
        },
        SolveError::NonFinite { row } => SimError::Unsupported(format!(
            "a component value is too extreme to represent (in the equation for {})",
            u.describe(row)
        )),
        SolveError::Empty => unreachable!("checked above"),
    })?;

    let x = &solution.x;
    Ok(OpPoint {
        voltages: u
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.clone(), x[i]))
            .collect(),
        currents: u.branches.iter().map(|(n, k)| (n.clone(), x[*k])).collect(),
    })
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
        let diode = "t\nV1 a 0 5\nR1 a b 1k\nD1 b 0 dm\n.model dm D\n.op\n.end\n";
        assert!(matches!(op(diode), Err(SimError::Unsupported(_))));
        let pulse = "t\nV1 a 0 PULSE(1 2)\nR1 a 0 1k\n.op\n.end\n";
        assert!(matches!(op(pulse), Err(SimError::Unsupported(_))));
        for card in [".tran 1u 1m", ".ac dec 10 1 1k"] {
            let n = spice_netlist::parse(&format!("t\nV1 a 0 1\nR1 a 0 1k\n.op\n{card}\n.end\n"))
                .unwrap();
            assert!(
                matches!(run(&n), Err(SimError::NotImplemented(_))),
                "{card}"
            );
        }
    }

    #[test]
    fn ac_only_source_is_zero_at_dc_and_dc_wins_over_pulse() {
        let r = op("t\nV1 a 0 AC 1\nR1 a b 1k\nV2 b 0 DC 2 PULSE(0 5)\n.op\n.end\n").unwrap();
        assert_eq!(r.voltages["a"], 0.0);
        assert!((r.voltages["b"] - 2.0).abs() < 1e-15);
    }
}
