//! Netlist parser: SPICE netlist text to a circuit description, values in SI units.
//!
//! The first line of a netlist is its title. Lines starting with `*` are
//! comments. Element and node names are case-insensitive and are stored in
//! lowercase. Node `0` (alias `gnd`) is ground.
//!
//! Supported input, as exercised by `tests/netlists/`:
//! - `R`, `C`, `L` elements; `V` and `I` sources with `DC`, `AC`, `PULSE(...)`
//!   and `SIN(...)` specifications; `D` diodes with `.model <name> D(IS= N= RS=)`
//! - `.op`, `.tran tstep tstop [tstart [tmax]]`, `.ac dec n fstart fstop`, `.end`
//!
//! Every number is converted to SI by [`parse_value`] at parse time, so code
//! downstream never sees a suffix.

use std::fmt;

/// A parsed circuit and its analysis cards. Its contents are defined in
/// Phase 3 stage 1; the analysis crate is the only consumer.
#[derive(Debug, Clone, PartialEq)]
pub struct Netlist {
    _private: (),
}

/// A parse failure, with the 1-based line it occurred on (0 when the error
/// isn't tied to a line).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub line: usize,
    pub message: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

impl std::error::Error for ParseError {}

fn not_implemented(what: &str) -> ParseError {
    ParseError {
        line: 0,
        message: format!("{what} is not implemented yet"),
    }
}

/// Parse netlist text into a [`Netlist`].
pub fn parse(src: &str) -> Result<Netlist, ParseError> {
    let _ = src;
    Err(not_implemented("parse"))
}

/// Parse one SPICE number, applying its scale suffix, and return it in SI
/// units.
///
/// Suffixes are case-insensitive: `T`=1e12, `G`=1e9, `MEG`=1e6, `K`=1e3,
/// `M`=1e-3 (milli, as in SPICE), `MIL`=25.4e-6, `U`=1e-6, `N`=1e-9,
/// `P`=1e-12, `F`=1e-15. Letters after the number or suffix are ignored, so
/// `10uF`, `1kohm` and `3.3V` parse as 10e-6, 1e3 and 3.3.
pub fn parse_value(s: &str) -> Result<f64, ParseError> {
    let _ = s;
    Err(not_implemented("parse_value"))
}
