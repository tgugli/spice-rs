//! `Txxx a+ a- b+ b- Z0=ohms TD=seconds` (or `F=hertz [NL=wavelengths]`): an
//! ideal, lossless transmission line.
//!
//! Supported input: four nodes and the parameters `Z0` (or `ZO`, the
//! characteristic impedance, required) and either `TD`, the delay, or `F`
//! and `NL`, a frequency and the line's length in wavelengths at it (0.25 by
//! default), which give `TD = NL / F`. All are positive. `REL` and `ABS`,
//! which only tune ngspice's choice of time steps, are accepted and do
//! nothing. No model, other parameters or flags.
//!
//! Each port's current, into the line at its first node and out at its
//! second, is an unknown, reported as `i(txxx#i1)` and `i(txxx#i2)`. The
//! line only relates each port's voltage to its current: nothing ties one
//! port's nodes to the other's.
//!
//! - DC: `v1 = v2` and `i1 = -i2`, a pair of wires.
//! - AC: the exact line equations (see `line.rs`), with
//!   `u = j omega TD`.
//! - Transient: `v1(t) - Z0 i1(t) = v2(t - TD) + Z0 i2(t - TD)`, and the
//!   same with the ports exchanged: each port is a resistance `Z0` in
//!   series with a source that repeats what left the other port `TD` ago
//!   (interpolated between time points, see [`Past::value`]).

use crate::device::Extras;
use crate::line::Ports;
use crate::{
    Ac, Bind, Build, Dc, Delayed, Device, DeviceError, History, Lin, NoiseSource, Nonlinear, Past,
    Reactive, Step, Tran, Unknowns,
};
use num_complex::Complex64;
use spice_mna::System;
use spice_netlist::Element;

pub struct Tline {
    name: String,
    ports: Ports,
    /// Characteristic impedance, ohms.
    z0: f64,
    /// Delay, s.
    td: f64,
}

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    let refuse = |why: &str| Err(DeviceError::at(e.line, format!("{}: {why}", e.name)));
    let mut x = Extras::new(e, 0);
    let z0 = match (x.take_positive("z0")?, x.take_positive("zo")?) {
        (Some(_), Some(_)) => return refuse("z0 and zo are the same parameter, given twice"),
        (None, None) => return refuse("z0 is required"),
        (a, b) => a.or(b).expect("one of them is given"),
    };
    let td = x.take_positive("td")?;
    let (f, nl) = (x.take_positive("f")?, x.take_positive("nl")?);
    let td = match (td, f, nl) {
        (Some(td), None, None) => td,
        (None, Some(f), nl) => nl.unwrap_or(0.25) / f,
        (Some(_), ..) => return refuse("give either td, or f and nl, not both"),
        (None, None, _) => return refuse("td, or f, is required"),
    };
    x.take("rel");
    x.take("abs");
    x.finish()?;
    let node = |i: usize| b.node(&e.card.nodes[i]);
    Ok(Box::new(Tline {
        name: e.name.clone(),
        ports: Ports::new([0, 1, 2, 3].map(node)),
        z0,
        td,
    }))
}

impl Device for Tline {
    fn unknowns(&self) -> Unknowns {
        Ports::unknowns(&self.name)
    }

    fn bind(&mut self, b: &Bind) -> Result<(), DeviceError> {
        self.ports.bind(b);
        Ok(())
    }

    fn dc_linear(&self, _dc: &Dc, out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        self.ports.dc(0.0, 0.0, self.z0, out);
        Ok(())
    }

    fn nonlinear(&self) -> Option<&dyn Nonlinear> {
        None
    }

    fn load_ac(&self, sys: &mut System, ac: &Ac) {
        let u = ac.omega * self.td;
        let (z, y) = (
            Complex64::new(0.0, u * self.z0),
            Complex64::new(0.0, u / self.z0),
        );
        self.ports.ac(sys, ac.n, z, y, self.z0);
    }

    /// A lossless line makes no noise.
    fn noise(&self, _: &Ac) -> Option<Vec<NoiseSource>> {
        Some(Vec::new())
    }

    fn breakpoints(&self, _tran: &Tran) -> Result<Vec<f64>, DeviceError> {
        Ok(Vec::new())
    }

    fn tran_linear(&self, _: &Step, _: &[History], _: &mut Vec<Lin>) -> Result<(), DeviceError> {
        Err(needs_past(&self.name))
    }

    fn reactive(&self) -> Option<&dyn Reactive> {
        None
    }

    fn delayed(&self) -> Option<&dyn Delayed> {
        Some(self)
    }
}

/// The refusal of [`Device::tran_linear`] by a device that must be stamped
/// through [`Delayed`].
pub(crate) fn needs_past(name: &str) -> DeviceError {
    DeviceError::Unsupported(format!("{name}: a transient step without its past"))
}

impl Delayed for Tline {
    fn delay(&self) -> f64 {
        self.td
    }

    fn record(&self, x: &[f64], out: &mut Vec<f64>) {
        self.ports.record(x, out);
    }

    fn tran_delayed(
        &self,
        step: &Step,
        past: &Past,
        out: &mut Vec<Lin>,
    ) -> Result<(), DeviceError> {
        let z = self.z0;
        let before = step.t - self.td;
        let [v1, i1, v2, i2] = [0, 1, 2, 3].map(|j| past.value(before, j));
        self.ports.currents(out);
        self.ports
            .equation(0, [1.0, 0.0], [-z, 0.0], v2 + z * i2, out);
        self.ports
            .equation(1, [0.0, 1.0], [0.0, -z], v1 + z * i1, out);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::Build;

    #[test]
    fn invalid_lines_are_refused() {
        for (params, want) in [
            ("TD=1n", "z0 is required"),
            ("Z0=50", "td, or f, is required"),
            ("Z0=50 NL=0.5", "td, or f, is required"),
            ("Z0=50 ZO=50 TD=1n", "given twice"),
            ("Z0=50 TD=1n F=1g", "not both"),
            ("Z0=0 TD=1n", "z0 must be positive"),
            ("Z0=50 TD=-1n", "td must be positive"),
            ("Z0=50 F=0", "f must be positive"),
            ("Z0=50 TD=1n LEN=2", "parameter len is not supported"),
        ] {
            let n = spice_netlist::parse(&format!("t\nT1 a 0 b 0 {params}\n.end\n")).unwrap();
            let node = |_: &str| None;
            let e = match super::build(&n.elements[0], &Build::new(&n, &node)) {
                Ok(_) => panic!("{params}"),
                Err(e) => e.to_string(),
            };
            assert!(e.starts_with("line 2: t1: ") && e.contains(want), "{e}");
        }
    }
}
