//! Device noise, for `.noise`.

use crate::{Node, CHARGE};

/// An independent noise current between two nodes. Its direction doesn't
/// matter, as only its power adds up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoiseSource {
    pub a: Node,
    pub b: Node,
    /// Spectral density at the frequency asked for, A²/Hz.
    pub density: f64,
}

/// Thermal noise of a conductance `siemens` between `a` and `b`, at the
/// temperature whose thermal voltage `kT/q` is `vt`: `4 k T g`. A negative resistance has the noise
/// of its magnitude, as a density can't be negative.
pub fn thermal(a: Node, b: Node, siemens: f64, vt: f64) -> NoiseSource {
    NoiseSource {
        a,
        b,
        density: 4.0 * CHARGE * vt * siemens.abs(),
    }
}

/// Shot noise of a junction current `amps` between `a` and `b`: `2 q |i|`.
pub fn shot(a: Node, b: Node, amps: f64) -> NoiseSource {
    NoiseSource {
        a,
        b,
        density: 2.0 * CHARGE * amps.abs(),
    }
}
