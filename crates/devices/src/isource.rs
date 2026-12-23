//! `Ixxx n+ n- [DC] i [AC mag [phase]] [time function] [m=..]`: an
//! independent current source.
//!
//! Supported input: as for [`crate::vsource`]. It drives its value from
//! `n+`, through the source, to `n-` (the SPICE convention: `I1 0 a 1m`
//! pushes 1 mA into node `a`). It has no branch unknown. `m=` is the number of
//! copies in parallel (1 by default), which multiplies the current.
//!
//! - DC, AC and transient: its value, chosen as for [`crate::vsource`].

use crate::device::Extras;
use crate::waveform::{dc_mode_value, phasor, Wave};
use crate::{
    ac, Ac, Build, Corner, Dc, Device, DeviceError, History, Lin, Node, NoiseSource, Nonlinear,
    Reactive, Step, Tran,
};
use spice_mna::System;
use spice_netlist::{Element, SourceSpec};

pub struct CurrentSource {
    name: String,
    pos: Node,
    neg: Node,
    spec: SourceSpec,
    /// The number of copies in parallel.
    m: f64,
}

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    let mut x = Extras::new(e, 0);
    let m = x.multiplier()?;
    x.finish()?;
    Ok(Box::new(CurrentSource {
        m,
        name: e.name.clone(),
        pos: b.node(&e.card.nodes[0]),
        neg: b.node(&e.card.nodes[1]),
        spec: e.card.source.clone().ok_or_else(|| {
            DeviceError::at(e.line, format!("{}: no source specification", e.name))
        })?,
    }))
}

impl CurrentSource {
    fn current(&self, amps: f64) -> Lin {
        Lin::I {
            from: self.pos,
            to: self.neg,
            amps: self.m * amps,
        }
    }
}

impl Device for CurrentSource {
    fn dc_linear(&self, dc: &Dc, out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        out.push(self.current(dc_mode_value(&self.name, &self.spec, dc.mode)?));
        Ok(())
    }

    fn nonlinear(&self) -> Option<&dyn Nonlinear> {
        None
    }

    fn load_ac(&self, sys: &mut System, ac: &Ac) {
        let (re, im) = phasor(&self.spec);
        if re != 0.0 {
            sys.current(self.pos, self.neg, self.m * re);
        }
        if im != 0.0 {
            sys.current(ac::im(ac.n, self.pos), ac::im(ac.n, self.neg), self.m * im);
        }
    }

    fn noise(&self, _: &Ac) -> Option<Vec<NoiseSource>> {
        Some(Vec::new())
    }

    fn value_derivative(&self, _: &[f64]) -> Option<Vec<(Node, f64)>> {
        Some(vec![(self.pos, self.m), (self.neg, -self.m)])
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
        out.push(self.current(wave.value(step.t)));
        Ok(())
    }

    fn reactive(&self) -> Option<&dyn Reactive> {
        None
    }
}

#[cfg(test)]
mod tests {
    use crate::testing::bench;
    use crate::{Dc, DcMode};
    use spice_mna::{solve, System};

    #[test]
    fn current_source_direction() {
        // I1 a 0 1m pulls 1 mA out of a, through 1k: v(a) = -1 V.
        let b = bench("I1 a 0 1m\nR1 a 0 1k");
        let mut s = System::new(b.n);
        let mut lin = Vec::new();
        for d in &b.devices {
            d.dc_linear(&Dc { mode: DcMode::Op }, &mut lin).unwrap();
        }
        for l in &lin {
            l.stamp(&mut s);
        }
        let x = solve(&s).unwrap().x;
        assert!((x[0] + 1.0).abs() < 1e-15);
    }
}
