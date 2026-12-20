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

use spice_netlist::Netlist;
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
            SimError::Unsupported(what) => write!(f, "unsupported: {what}"),
        }
    }
}

impl std::error::Error for SimError {}

/// Run every analysis in `netlist`, in the order of its analysis cards.
pub fn run(netlist: &Netlist) -> Result<Vec<AnalysisResult>, SimError> {
    let _ = netlist;
    Err(SimError::NotImplemented("run"))
}
