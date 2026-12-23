//! `Vxxx n+ n- [DC] v [AC mag [phase]] [time function]`: an
//! independent voltage source.
//!
//! Supported input: two nodes and a source specification (DC value, AC
//! magnitude and phase in degrees, and a time function: one of `PULSE(v1 v2
//! [td [tr [tf [pw [per]]]]])`, `SIN(vo va [freq [td [theta [phase]]]])`,
//! `EXP(v1 v2 [td1 [tau1 [td2 [tau2]]]])`, `SFFM(vo va [fc [mdi [fs]]])` or
//! `PWL(t1 v1 [t2 v2 ...]) [r=time] [td=delay]`). It holds
//! `v(n+) - v(n-)` at its value; its current is a branch unknown, reported
//! as `i(vxxx)` (negative when the source delivers power, as in ngspice).
//!
//! - DC: its DC value; with none, its time function at t = 0 (as ngspice
//!   does), or 0. A transient run's own operating point uses the time
//!   function at t = 0 even when there is a DC value, also as in ngspice.
//! - AC: its `AC` phasor (0 without one).
//! - Transient: its time function, with ngspice's defaults (standard
//!   SPICE's for SFFM; see the `waveform` module); every corner
//!   is a breakpoint. A negative delay is refused.

use crate::device::reject_extras;
use crate::waveform::{dc_mode_value, phasor, Wave};
use crate::{
    ac, Ac, Bind, Build, Corner, Dc, Device, DeviceError, History, Lin, Node, NoiseSource,
    Nonlinear, Reactive, Step, Tran, Unknowns,
};
use spice_mna::System;
use spice_netlist::{Element, SourceSpec};

pub struct VoltageSource {
    name: String,
    pos: Node,
    neg: Node,
    /// The branch current unknown, set in `bind`.
    k: usize,
    spec: SourceSpec,
}

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    reject_extras(e, 0)?;
    Ok(Box::new(VoltageSource {
        name: e.name.clone(),
        pos: b.node(&e.card.nodes[0]),
        neg: b.node(&e.card.nodes[1]),
        k: usize::MAX,
        spec: e.card.source.clone().ok_or_else(|| {
            DeviceError::at(e.line, format!("{}: no source specification", e.name))
        })?,
    }))
}

impl VoltageSource {
    fn branch(&self, volts: f64) -> Lin {
        Lin::Branch {
            pos: self.pos,
            neg: self.neg,
            k: self.k,
            ohms: 0.0,
            volts,
        }
    }
}

impl Device for VoltageSource {
    fn unknowns(&self) -> Unknowns {
        Unknowns {
            branches: vec![self.name.clone()],
            ..Unknowns::default()
        }
    }

    fn bind(&mut self, b: &Bind) -> Result<(), DeviceError> {
        self.k = b.branches[0];
        Ok(())
    }

    fn dc_linear(&self, dc: &Dc, out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        out.push(self.branch(dc_mode_value(&self.name, &self.spec, dc.mode)?));
        Ok(())
    }

    fn nonlinear(&self) -> Option<&dyn Nonlinear> {
        None
    }

    fn load_ac(&self, sys: &mut System, ac: &Ac) {
        let (n, k) = (ac.n, self.k);
        let (re, im) = phasor(&self.spec);
        ac::branch(sys, n, self.pos, self.neg, k);
        if re != 0.0 {
            sys.add_rhs(Some(k), re);
        }
        if im != 0.0 {
            sys.add_rhs(Some(k + n), im);
        }
    }

    fn noise(&self, _: &Ac) -> Option<Vec<NoiseSource>> {
        Some(Vec::new())
    }

    fn value_derivative(&self, _: &[f64]) -> Option<Vec<(Node, f64)>> {
        Some(vec![(Some(self.k), -1.0)])
    }

    fn breakpoints(&self, tran: &Tran) -> Result<Vec<f64>, DeviceError> {
        Ok(Wave::new(&self.name, &self.spec, tran.tstep, tran.tstop)?.breakpoints(tran.tstop))
    }

    fn corners(&self, tran: &Tran) -> Result<Vec<Corner>, DeviceError> {
        Ok(Wave::new(&self.name, &self.spec, tran.tstep, tran.tstop)?.corners(tran.tstop))
    }

    fn tran_linear(
        &self,
        step: &Step,
        _: &[History],
        out: &mut Vec<Lin>,
    ) -> Result<(), DeviceError> {
        let wave = Wave::new(&self.name, &self.spec, step.tran.tstep, step.tran.tstop)?;
        out.push(self.branch(wave.value(step.t)));
        Ok(())
    }

    fn reactive(&self) -> Option<&dyn Reactive> {
        None
    }
}

#[cfg(test)]
mod tests {
    use crate::Build;

    #[test]
    fn parameters_a_source_does_not_have_are_refused() {
        for (body, what) in [
            ("V1 a 0 1 m=2", "v1: parameter m"),
            ("V1 a 0 PWL(0 0 1u 1) m=2", "v1: parameter m"),
            ("I1 a 0 PULSE(0 1) td=1u", "i1: parameter td"),
        ] {
            let n = spice_netlist::parse(&format!("t\nR1 a 0 1\n{body}\n.end\n")).unwrap();
            let node = |_: &str| Some(0);
            let (e, b) = (&n.elements[1], Build::new(&n, &node));
            let built = match body.as_bytes()[0] {
                b'V' => super::build(e, &b),
                _ => crate::isource::build(e, &b),
            };
            let e = built.err().unwrap().to_string();
            assert_eq!(e, format!("line 3: {what} is not supported"), "{body}");
        }
    }
}
