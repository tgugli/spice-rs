//! What a compact transistor model is made of, for the crates that have one.
//!
//! A model reads its `.model` card ([`Params`]), and gives the currents and
//! charges of one transistor's terminals ([`Compact`]), with derivatives
//! that come with the values ([`Dual`]). `spice-devices` places it in a
//! circuit.

mod dual;
mod params;
mod size;

pub use dual::{above_zero, smooth, Dual};
pub use params::Params;
pub use size::Shrink;

use std::fmt;

/// Why a device can't be built or evaluated.
#[derive(Debug, Clone, PartialEq)]
pub enum DeviceError {
    /// The netlist asks for something the device rejects: an invalid or
    /// unsupported value, parameter, model or device, at `line`.
    Netlist { line: usize, message: String },
    /// Something the simulator doesn't support, not tied to one line.
    Unsupported(String),
}

impl DeviceError {
    /// A [`DeviceError::Netlist`] at `line`.
    pub fn at(line: usize, message: impl Into<String>) -> DeviceError {
        DeviceError::Netlist {
            line,
            message: message.into(),
        }
    }
}

impl fmt::Display for DeviceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DeviceError::Netlist { line, message } => write!(f, "line {line}: {message}"),
            DeviceError::Unsupported(what) => write!(f, "unsupported: {what}"),
        }
    }
}

impl std::error::Error for DeviceError {}

/// Channel type: an NMOS, or a PMOS (whose voltages and currents are
/// negated to evaluate it as an NMOS).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Polarity {
    N,
    P,
}

impl Polarity {
    /// ngspice's `MOS1type`: 1 for N, -1 for P.
    pub fn sign(self) -> f64 {
        match self {
            Polarity::N => 1.0,
            Polarity::P => -1.0,
        }
    }
}

/// A transistor's dimensions and own values, from its element line.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Geometry {
    /// Drawn channel length and width, m.
    pub l: f64,
    pub w: f64,
    /// Areas, m², and perimeters, m, of the drain and the source.
    pub ad: f64,
    pub as_: f64,
    pub pd: f64,
    pub ps: f64,
    /// Shift of the threshold, V, and factor on the mobility.
    pub delvto: f64,
    pub mulu0: f64,
    /// How many of it there are in parallel.
    pub m: f64,
}

/// The currents or charges of a transistor's gate, drain and bulk; the
/// source's is what makes the sum zero. In the NMOS frame, and positive into
/// the terminal, with derivatives with respect to `vgs`, `vds` and `vbs`.
pub type Terminals = [Dual; 3];

/// A `.model` card, read.
pub trait Card {
    /// The temperature its parameters were measured at, °C, if it says.
    fn tnom(&self) -> Option<f64>;

    /// The resistances in series with the drain and the source, ohms (0 for
    /// none), of a transistor whose ends are `nrd` and `nrs` squares long.
    fn series(&self, nrd: f64, nrs: f64) -> [f64; 2];

    /// The transistor with dimensions `g`, at temperature `t` with its
    /// parameters' at `tnom` (both K), with `gmin` (S) across its junctions;
    /// `Err` says why the model can't be used for it.
    fn at(&self, g: &Geometry, t: f64, tnom: f64, gmin: f64) -> Result<Box<dyn Compact>, String>;
}

/// A model with one transistor's dimensions, at its temperature. It works in
/// the NMOS frame: a PMOS's voltages and currents are negated around it.
pub trait Compact {
    /// The static currents at `v = [vgs, vds, vbs]`.
    fn currents(&self, v: [f64; 3]) -> Terminals;

    /// The charges at `v`.
    fn charges(&self, v: [f64; 3]) -> Terminals;

    /// The threshold voltage at `v`, for limiting the gate's steps.
    fn von(&self, v: [f64; 3]) -> f64;

    /// Where the DC iteration starts.
    fn dc_start(&self) -> [f64; 3];
}
