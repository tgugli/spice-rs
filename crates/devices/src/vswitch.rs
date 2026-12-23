//! `Sxxx n+ n- nc+ nc- model [on|off]` with `.model name SW(VT= VH= RON=
//! ROFF=)`: a voltage-controlled switch, as ngspice-42's `sw` device.
//!
//! Supported input: four nodes, a model name and the flags `on` and `off`
//! (the last one given wins; `off` is the default). No values or
//! parameters. The model takes `VT` (threshold, V, default 0), `VH`
//! (hysteresis, V, default 0, may be negative), `RON` (default 1 ohm) and
//! `ROFF` (default `1 / GMIN`, 1e12 ohms), both positive; any other model
//! parameter is refused.
//!
//! The switch is a conductance `1 / RON` or `1 / ROFF` from n+ to n-,
//! chosen by the control voltage `v(nc+) - v(nc-)` with ngspice's state
//! machine ([`Switch`]): with `VH > 0` it turns on above `VT + VH`, off
//! below `VT - VH`, and keeps its state in between. This module also holds
//! the machinery the current-controlled switch ([`crate::cswitch`]) shares.
//!
//! - DC: the switch starts in its `on`/`off` state and is re-decided from
//!   the control at every Newton iteration; an iteration that changes the
//!   state has not converged (ngspice's `noncon`). As in ngspice, the
//!   "previous" state is "off" throughout an operating point.
//! - AC: the conductance of the state at the operating point. (ngspice-42
//!   reloads every switch from a state it never set before `.ac`, so it
//!   always uses `ROFF` there; this follows the state it means to use,
//!   which agrees with it for a switch that is off at the operating point.)
//! - Noise: thermal noise of that conductance.
//! - Transient: the state is held per accepted time point: each time point
//!   starts from the last accepted state and is re-decided at every Newton
//!   iteration, as at DC. The switch adds no truncation error of its own
//!   (ngspice's `SWtrunc` step limit is not copied). A step in which the
//!   switch turns on or off is a discrete change
//!   ([`Nonlinear::discrete_change`]): the transient retakes it shorter
//!   until the switching instant is located, and restarts integration
//!   there as at a breakpoint.
//!
//! The state Newton-Raphson converged to (its evaluation point) is what AC
//! uses ([`Ac::eval_op`]) and what the transient holds
//! ([`Nonlinear::accept`]), so they agree with the solution. One difference
//! from ngspice remains: in a DC sweep the "previous" state stays off
//! rather than becoming the first point's state.

use crate::device::voltage;
use crate::{
    ac, noise, Ac, Bind, Build, Dc, Device, DeviceError, History, Lin, Node, NoiseSource,
    Nonlinear, Quantity, Reactive, Step, Tran, GMIN,
};
use spice_mna::System;
use spice_netlist::{Element, Model};
use std::sync::atomic::{AtomicU8, Ordering};

/// ngspice's switch states, with its numbering (the values it stores).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum State {
    /// Off, with the control outside the hysteresis band.
    ReallyOff = 0,
    /// On, with the control outside the hysteresis band.
    ReallyOn = 1,
    /// Off, with the control inside the band.
    HystOff = 2,
    /// On, with the control inside the band.
    HystOn = 3,
}

impl State {
    pub(crate) fn is_on(self) -> bool {
        matches!(self, State::ReallyOn | State::HystOn)
    }

    fn code(self) -> u8 {
        self as u8
    }

    fn from_code(c: u8) -> State {
        match c {
            0 => State::ReallyOff,
            1 => State::ReallyOn,
            2 => State::HystOff,
            3 => State::HystOn,
            _ => unreachable!("switch state code {c}"),
        }
    }

    fn to_f64(self) -> f64 {
        f64::from(self.code())
    }

    /// The state stored as `to_f64` in an evaluation point or history.
    fn from_f64(v: f64) -> State {
        State::from_code(v as u8)
    }
}

/// Which ngspice device a [`Switch`] follows: `sw` (S) and `csw` (W) differ
/// in a few branches of their state machines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Flavor {
    Voltage,
    Current,
}

/// A switch's model and its `on` flag: ngspice's `SWload` / `CSWload` state
/// machine, for a control value (volts for S, amps for W).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Switch {
    pub flavor: Flavor,
    /// Threshold (`VT` or `IT`).
    pub threshold: f64,
    /// Hysteresis (`VH` or `IH`); may be negative.
    pub hysteresis: f64,
    /// Conductances when on and off, S.
    pub g_on: f64,
    pub g_off: f64,
    /// The instance's `on` flag.
    pub on: bool,
}

impl Switch {
    fn g(&self, s: State) -> f64 {
        if s.is_on() {
            self.g_on
        } else {
            self.g_off
        }
    }

    /// The band is `[lo, hi]`: above `hi` the switch is really on, below
    /// `lo` really off (both cases of the hysteresis's sign, as ngspice
    /// tests them).
    fn band(&self) -> (f64, f64) {
        let (t, h) = (self.threshold, self.hysteresis);
        if h > 0.0 {
            (t - h, t + h)
        } else {
            (t + h, t - h)
        }
    }

    /// ngspice's MODEINITJCT / MODEINITFIX decision: the `on` flag, really
    /// or in the band depending on the control.
    pub(crate) fn fix(&self, ctrl: f64) -> State {
        let (t, h) = (self.threshold, self.hysteresis);
        if self.on {
            let really = if h >= 0.0 { ctrl > t + h } else { ctrl > t - h };
            if really {
                State::ReallyOn
            } else {
                State::HystOn
            }
        } else {
            let really = if h >= 0.0 { ctrl < t - h } else { ctrl < t + h };
            if really {
                State::ReallyOff
            } else {
                State::HystOff
            }
        }
    }

    /// ngspice's MODEINITFLOAT decision, at each Newton iteration: from the
    /// control, the iteration's current state `state0` and the last
    /// accepted state `state1`.
    pub(crate) fn float(&self, ctrl: f64, state0: State, state1: State) -> State {
        let (lo, hi) = self.band();
        if ctrl > hi {
            return State::ReallyOn;
        }
        if ctrl < lo {
            return State::ReallyOff;
        }
        if self.hysteresis > 0.0 {
            return match self.flavor {
                Flavor::Voltage => state0,
                // CSWload keeps the last accepted state here, not the
                // iteration's.
                Flavor::Current => state1,
            };
        }
        // Zero or negative hysteresis, inside the band: entering it flips
        // the switch.
        match state1 {
            State::HystOff | State::HystOn => state1,
            State::ReallyOn => State::HystOff,
            State::ReallyOff => State::HystOn,
        }
    }

    /// The state at a converged operating point with control `ctrl`, when
    /// no Newton iterate left the band the answer is in: the first decision
    /// from the `on` flag, then [`Switch::float`] with the "previous" state
    /// off, as ngspice leaves it throughout an operating point.
    #[cfg(test)]
    pub(crate) fn op_state(&self, ctrl: f64) -> State {
        self.float(ctrl, self.fix(ctrl), State::ReallyOff)
    }
}

/// The model parameters both switch types share.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SwitchModel {
    pub threshold: f64,
    pub hysteresis: f64,
    pub ron: f64,
    pub roff: f64,
}

impl SwitchModel {
    /// Read `.model` `m` of type `SW` (`threshold`/`hysteresis` named `vt`,
    /// `vh`) or `CSW` (`it`, `ih`), with ngspice's defaults.
    pub(crate) fn from_model(m: &Model, flavor: Flavor) -> Result<SwitchModel, DeviceError> {
        let (t_name, h_name, kind) = match flavor {
            Flavor::Voltage => ("vt", "vh", "SW"),
            Flavor::Current => ("it", "ih", "CSW"),
        };
        let mut s = SwitchModel {
            threshold: 0.0,
            hysteresis: 0.0,
            ron: 1.0,
            roff: 1.0 / GMIN,
        };
        let bad = |msg: String| Err(DeviceError::at(m.line, msg));
        for (p, v) in &m.params {
            let v = *v;
            match p.as_str() {
                p if p == t_name => s.threshold = v,
                p if p == h_name => s.hysteresis = v,
                "ron" | "roff" if !(v > 0.0 && v.is_finite()) => {
                    return bad(format!("{p} must be positive"))
                }
                "ron" => s.ron = v,
                "roff" => s.roff = v,
                _ => {
                    return bad(format!(
                        "switch model parameter {p:?} is not supported ({} {} RON ROFF for {kind})",
                        t_name.to_ascii_uppercase(),
                        h_name.to_ascii_uppercase(),
                    ))
                }
            }
        }
        Ok(s)
    }
}

/// What controls a switch.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Control {
    /// The voltage from the first node to the second.
    Voltage(Node, Node),
    /// The branch current of the named element (`k` set in `bind`).
    Current { source: String, k: usize },
}

/// A switch instance, S or W.
pub(crate) struct SwitchDevice {
    name: String,
    line: usize,
    pos: Node,
    neg: Node,
    control: Control,
    sw: Switch,
    /// Thermal voltage at the circuit's temperature, V.
    vt: f64,
    /// The state the last [`Nonlinear::load`] stamped, for
    /// [`Nonlinear::currents`], which gets only the solution: Newton checks
    /// the residual right after the solve that used it, and an iteration
    /// that changes the state has not converged anyway.
    stamped: AtomicU8,
}

/// Build a switch instance of `flavor` for element `e`: the model check,
/// the flags, and everything else but the control, which the caller gives.
pub(crate) fn build_switch(
    e: &Element,
    b: &Build,
    flavor: Flavor,
    control: Control,
) -> Result<Box<dyn Device>, DeviceError> {
    let (kind, what) = match flavor {
        Flavor::Voltage => ("sw", "a voltage-controlled switch (SW)"),
        Flavor::Current => ("csw", "a current-controlled switch (CSW)"),
    };
    let card = &e.card;
    if let Some((k, _)) = card.params.first() {
        return Err(DeviceError::at(
            e.line,
            format!("{}: parameter {k} is not supported", e.name),
        ));
    }
    let mut on = false;
    for f in &card.flags {
        match f.as_str() {
            "on" => on = true,
            "off" => on = false,
            _ => {
                return Err(DeviceError::at(
                    e.line,
                    format!("{}: {f:?} is not supported (on, off)", e.name),
                ))
            }
        }
    }
    let (mname, m) = b
        .model(e)
        .ok_or_else(|| DeviceError::at(e.line, format!("{}: no model", e.name)))?;
    if m.kind != kind {
        return Err(DeviceError::at(
            e.line,
            format!(
                "{}: model {mname} is a {} model, not {what} model",
                e.name,
                m.kind.to_ascii_uppercase()
            ),
        ));
    }
    let mut p = SwitchModel::from_model(m, flavor)?;
    if !m.params.iter().any(|(k, _)| k == "roff") {
        // ngspice's default follows `.options gmin`.
        p.roff = 1.0 / b.gmin();
    }
    Ok(Box::new(SwitchDevice {
        name: e.name.clone(),
        line: e.line,
        pos: b.node(&card.nodes[0]),
        neg: b.node(&card.nodes[1]),
        control,
        sw: Switch {
            flavor,
            threshold: p.threshold,
            hysteresis: p.hysteresis,
            g_on: 1.0 / p.ron,
            g_off: 1.0 / p.roff,
            on,
        },
        vt: b.thermal_voltage(),
        stamped: AtomicU8::new(State::ReallyOff.code()),
    }))
}

/// Check a `.model ... SW(...)` card.
pub fn check_model(_name: &str, m: &Model) -> Result<(), DeviceError> {
    SwitchModel::from_model(m, Flavor::Voltage).map(|_| ())
}

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    let n = &e.card.nodes;
    let control = Control::Voltage(b.node(&n[2]), b.node(&n[3]));
    build_switch(e, b, Flavor::Voltage, control)
}

impl SwitchDevice {
    /// The control value in solution `x`.
    fn ctrl(&self, x: &[f64]) -> f64 {
        match self.control {
            Control::Voltage(p, n) => voltage(x, p, n),
            Control::Current { k, .. } => x[k],
        }
    }
}

/// The switch's state is carried in `History::dy` of one state variable
/// whose value (`y`) is always zero, so the transient's truncation-error
/// and step control, which look only at values, leave it alone.
const STATES: &[Quantity] = &[Quantity::Voltage];

impl Device for SwitchDevice {
    fn bind(&mut self, b: &Bind) -> Result<(), DeviceError> {
        if let Control::Current { source, k } = &mut self.control {
            *k = b.branch_of(source).ok_or_else(|| {
                let known = b.netlist.elements.iter().any(|e| &e.name == source);
                DeviceError::at(
                    self.line,
                    if known {
                        format!(
                            "{}: controlling source {source} has no branch current \
                             (use a voltage source)",
                            self.name
                        )
                    } else {
                        format!("{}: unknown controlling source {source}", self.name)
                    },
                )
            })?;
        }
        Ok(())
    }

    fn dc_linear(&self, _dc: &Dc, _out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        Ok(())
    }

    fn nonlinear(&self) -> Option<&dyn Nonlinear> {
        Some(self)
    }

    fn load_ac(&self, sys: &mut System, ac: &Ac) {
        let s = State::from_f64(ac.eval_op[0]);
        ac::conductance(sys, ac.n, self.pos, self.neg, self.sw.g(s));
    }

    fn noise(&self, ac: &Ac) -> Option<Vec<NoiseSource>> {
        let s = State::from_f64(ac.eval_op[0]);
        Some(vec![noise::thermal(
            self.pos,
            self.neg,
            self.sw.g(s),
            self.vt,
        )])
    }

    fn breakpoints(&self, _tran: &Tran) -> Result<Vec<f64>, DeviceError> {
        Ok(Vec::new())
    }

    fn tran_linear(&self, _: &Step, _: &[History], _: &mut Vec<Lin>) -> Result<(), DeviceError> {
        Ok(())
    }

    fn reactive(&self) -> Option<&dyn Reactive> {
        Some(self)
    }
}

/// Evaluation points: `[state0, state1]`, ngspice's state of the current
/// iteration and the last accepted state, each as [`State::to_f64`].
impl Nonlinear for SwitchDevice {
    fn eval_points(&self) -> usize {
        2
    }

    fn dc_start(&self, eval: &mut [f64]) {
        // ngspice's first iteration (MODEINITJCT) sees a zero solution.
        eval[0] = self.sw.fix(0.0).to_f64();
        eval[1] = State::ReallyOff.to_f64();
    }

    fn eval_from(&self, _x: &[f64], hist: &[History], eval: &mut [f64]) {
        // ngspice's MODEINITTRAN / MODEINITPRED decision is made from the
        // control at the last accepted point, where the accepted state was
        // decided (by MODEINITFLOAT) from that same control. Going through
        // SWload's and CSWload's branches, that gives the accepted state
        // back for every state and control, so it is used directly.
        let state1 = State::from_f64(hist[0].dy);
        eval[0] = state1.to_f64();
        eval[1] = state1.to_f64();
    }

    fn uic_start(&self, _x: &[f64], _hist: &[History], eval: &mut [f64]) {
        // As at an operating point: from the `on` flag.
        self.dc_start(eval);
    }

    fn limit(&self, x: &[f64], eval: &mut [f64]) -> bool {
        let (state0, state1) = (State::from_f64(eval[0]), State::from_f64(eval[1]));
        let next = self.sw.float(self.ctrl(x), state0, state1);
        eval[0] = next.to_f64();
        next != state0
    }

    fn load(&self, sys: &mut System, eval: &[f64]) {
        let s = State::from_f64(eval[0]);
        self.stamped.store(s.code(), Ordering::Relaxed);
        sys.conductance(self.pos, self.neg, self.sw.g(s));
    }

    fn accept(&self, eval: &[f64], hist: &mut [History]) {
        hist[0] = History {
            y: 0.0,
            dy: eval[0],
            ..hist[0]
        };
    }

    fn discrete_change(&self, start: &[f64], end: &[f64]) -> bool {
        State::from_f64(start[0]).is_on() != State::from_f64(end[0]).is_on()
    }

    fn currents(&self, x: &[f64], add: &mut dyn FnMut(Node, f64, f64)) {
        let v = |n: Node| n.map_or(0.0, |i| x[i]);
        let g = self
            .sw
            .g(State::from_code(self.stamped.load(Ordering::Relaxed)));
        let i = g * (v(self.pos) - v(self.neg));
        let rounding = g * (v(self.pos).abs() + v(self.neg).abs());
        add(self.pos, i, rounding);
        add(self.neg, -i, rounding);
    }
}

impl Reactive for SwitchDevice {
    fn states(&self) -> &'static [Quantity] {
        STATES
    }

    fn state(&self, _j: usize, _x: &[f64]) -> f64 {
        0.0
    }

    fn tran_accept(&self, _x: &[f64], _step: &Step, _hist: &mut [History]) {
        // The state is recorded by `Nonlinear::accept`.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::bench;

    fn sw(flavor: Flavor, hysteresis: f64, on: bool) -> Switch {
        Switch {
            flavor,
            threshold: 1.0,
            hysteresis,
            g_on: 0.1,
            g_off: 1e-6,
            on,
        }
    }

    use State::*;

    #[test]
    fn positive_hysteresis_keeps_the_state_inside_the_band() {
        for flavor in [Flavor::Voltage, Flavor::Current] {
            let s = sw(flavor, 0.5, false);
            for (ctrl, want) in [(0.4, ReallyOff), (1.6, ReallyOn)] {
                for st in [ReallyOff, ReallyOn, HystOff, HystOn] {
                    assert_eq!(s.float(ctrl, st, st), want);
                }
            }
            // Inside: S keeps the iteration's state, W the accepted one.
            let kept = s.float(1.2, ReallyOn, ReallyOff);
            match flavor {
                Flavor::Voltage => assert_eq!(kept, ReallyOn),
                Flavor::Current => assert_eq!(kept, ReallyOff),
            }
            // The band's edges belong to the band.
            assert_eq!(s.float(1.5, ReallyOff, ReallyOff), ReallyOff);
            assert_eq!(s.float(0.5, ReallyOn, ReallyOn), ReallyOn);
        }
    }

    #[test]
    fn zero_and_negative_hysteresis_flip_on_entering_the_band() {
        for flavor in [Flavor::Voltage, Flavor::Current] {
            for h in [0.0, -0.5] {
                let s = sw(flavor, h, false);
                let inside = 1.0 + h / 2.0;
                assert_eq!(s.float(1.6, ReallyOff, ReallyOff), ReallyOn);
                assert_eq!(s.float(1.0 - h.abs() - 0.1, ReallyOn, ReallyOn), ReallyOff);
                assert_eq!(s.float(inside, ReallyOff, ReallyOn), HystOff);
                assert_eq!(s.float(inside, ReallyOn, ReallyOff), HystOn);
                assert_eq!(s.float(inside, ReallyOff, HystOn), HystOn);
            }
        }
    }

    #[test]
    fn operating_point_states_follow_ngspice() {
        // Checked against ngspice-42 .op runs: in a positive band S keeps its
        // on/off flag, W always ends off (it keeps the "previous" state, off
        // throughout an operating point), and a negative band turns both on.
        let s = sw(Flavor::Voltage, 0.5, true);
        assert!(s.op_state(1.2).is_on());
        assert!(!s.op_state(0.2).is_on());
        assert!(!sw(Flavor::Voltage, 0.5, false).op_state(1.2).is_on());
        assert!(!sw(Flavor::Current, 0.5, true).op_state(1.2).is_on());
        assert!(sw(Flavor::Current, 0.5, true).op_state(1.7).is_on());
        for flavor in [Flavor::Voltage, Flavor::Current] {
            for on in [false, true] {
                assert!(sw(flavor, -0.5, on).op_state(1.2).is_on());
            }
        }
        assert_eq!(sw(Flavor::Voltage, 0.5, true).fix(2.0), ReallyOn);
        assert_eq!(sw(Flavor::Voltage, 0.5, true).fix(1.0), HystOn);
        assert_eq!(sw(Flavor::Voltage, 0.5, false).fix(0.0), ReallyOff);
        assert_eq!(sw(Flavor::Voltage, -0.5, false).fix(0.6), HystOff);
    }

    #[test]
    fn model_parameters_and_defaults() {
        let m = |p: &str| {
            spice_netlist::parse(&format!("t\n.model m {p}\n.end\n"))
                .unwrap()
                .models["m"]
                .clone()
        };
        assert_eq!(
            SwitchModel::from_model(&m("SW"), Flavor::Voltage).unwrap(),
            SwitchModel {
                threshold: 0.0,
                hysteresis: 0.0,
                ron: 1.0,
                roff: 1e12
            }
        );
        assert_eq!(
            SwitchModel::from_model(&m("SW(VT=2 VH=-0.1 RON=5 ROFF=1meg)"), Flavor::Voltage)
                .unwrap(),
            SwitchModel {
                threshold: 2.0,
                hysteresis: -0.1,
                ron: 5.0,
                roff: 1e6
            }
        );
        for p in [
            "SW(IT=1)",
            "SW(RON=0)",
            "SW(ROFF=-1)",
            "SW(GON=1)",
            "SW(VON=1)",
        ] {
            let e = SwitchModel::from_model(&m(p), Flavor::Voltage).unwrap_err();
            assert!(
                matches!(e, DeviceError::Netlist { line: 2, .. }),
                "{p}: {e}"
            );
        }
        assert!(SwitchModel::from_model(&m("CSW(VT=1)"), Flavor::Current).is_err());
    }

    #[test]
    fn instance_input_is_checked() {
        for body in [
            "S1 a 0 c 0 sm x=1\n.model sm SW",
            "S1 a 0 c 0 sm closed\n.model sm SW",
            "S1 a 0 c 0 dm\n.model dm D",
            "S1 a 0 c 0 wm\n.model wm CSW",
        ] {
            let n = spice_netlist::parse(&format!("t\n{body}\n.end\n")).unwrap();
            let node = |_: &str| Some(0);
            let b = Build::new(&n, &node);
            let e = build(&n.elements[0], &b).err().expect(body);
            assert!(
                matches!(e, DeviceError::Netlist { line: 2, .. }),
                "{body}: {e}"
            );
        }
    }

    /// The device's stamp as `(g, i)` from n+ to n-: conductance and the
    /// current at solution `x`, from a one-node system.
    fn stamp_of(d: &dyn Nonlinear, eval: &[f64], n: usize) -> f64 {
        let mut sys = System::new(n);
        d.load(&mut sys, eval);
        sys.matrix().mul(&{
            let mut e = vec![0.0; n];
            e[0] = 1.0;
            e
        })[0]
    }

    #[test]
    fn stamp_currents_and_iteration() {
        // Nodes: a (0), c (1). S1 from a to ground, controlled by v(c).
        let b = bench(
            "S1 a 0 c 0 sm on\nR1 a 0 1k\nR2 c 0 1k\n.model sm SW(VT=1 VH=0.5 RON=10 ROFF=1meg)",
        );
        let d = b.devices[0].nonlinear().unwrap();
        let mut eval = [0.0; 2];
        d.dc_start(&mut eval);
        assert_eq!(State::from_f64(eval[0]), HystOn);
        // The stamped conductance is the state's, and the currents agree.
        assert!((stamp_of(d, &eval, b.n) - 0.1).abs() < 1e-15);
        let x = [2.0, 1.2];
        let mut got = Vec::new();
        d.currents(&x, &mut |n, i, _| got.push((n, i)));
        assert_eq!(got, [(Some(0), 0.2), (None, -0.2)]);
        // Inside the band: on stays on, and the iteration has converged.
        assert!(!d.limit(&x, &mut eval));
        assert_eq!(State::from_f64(eval[0]), HystOn);
        // Below it: off, and the iteration has not converged.
        assert!(d.limit(&[2.0, 0.3], &mut eval));
        assert_eq!(State::from_f64(eval[0]), ReallyOff);
        assert!((stamp_of(d, &eval, b.n) - 1e-6).abs() < 1e-18);
        // Back into the band: stays off.
        assert!(!d.limit(&x, &mut eval));
        assert_eq!(State::from_f64(eval[0]), ReallyOff);
    }

    #[test]
    fn conductance_is_the_derivative_of_the_current_in_each_state() {
        let b = bench("S1 a b c 0 sm off on off\nR1 a 0 1k\nR2 c 0 1k\nR3 b 0 1k\n.model sm SW(VT=1 VH=0.5 RON=10 ROFF=1meg)");
        let d = b.devices[0].nonlinear().unwrap();
        let mut eval = [0.0; 2];
        // The last of the on/off flags wins.
        d.dc_start(&mut eval);
        assert_eq!(State::from_f64(eval[0]), ReallyOff);
        for (s, g) in [
            (ReallyOff, 1e-6),
            (HystOff, 1e-6),
            (ReallyOn, 0.1),
            (HystOn, 0.1),
        ] {
            let e = [s.to_f64(), ReallyOff.to_f64()];
            assert!(
                (stamp_of(d, &e, b.n) - g).abs() <= 1e-15 * g.max(1.0),
                "{s:?}"
            );
            let i = |va: f64| {
                let mut at_a = 0.0;
                d.currents(&[va, -0.3, 1.2], &mut |n, i, _| {
                    if n == Some(0) {
                        at_a += i
                    }
                });
                at_a
            };
            let dv = 1e-3;
            let fd = (i(2.0 + dv) - i(2.0 - dv)) / (2.0 * dv);
            assert!((fd - g).abs() <= 1e-9 * g, "{s:?}: {fd} vs {g}");
            assert!((i(2.0) - g * 2.3).abs() <= 1e-15, "{s:?}");
        }
    }

    #[test]
    fn transient_state_is_held_per_accepted_point() {
        let b = bench("S1 a 0 c 0 sm\nR1 a 0 1k\nR2 c 0 1k\n.model sm SW(VT=1 VH=0.5)");
        let dev = &b.devices[0];
        let r = dev.reactive().unwrap();
        let nl = dev.nonlinear().unwrap();
        let mut hist = [History::default()];
        r.tran_init(&[0.0, 1.2], &mut hist);
        nl.accept(&[HystOff.to_f64(), ReallyOff.to_f64()], &mut hist);
        assert_eq!((hist[0].y, hist[0].dy), (0.0, 2.0));
        let step = Step {
            tran: Tran {
                tstep: 1.0,
                tstop: 1.0,
            },
            t: 0.1,
            h: 0.1,
            method: crate::Method::BackwardEuler,
        };
        // Up through the band and back: on above 1.5, held in the band, off
        // below 0.5. Each point starts from the last accepted state and
        // records the one its iteration ended in.
        for (ctrl, on) in [
            (1.4, false),
            (1.6, true),
            (1.0, true),
            (0.6, true),
            (0.4, false),
            (1.4, false),
        ] {
            let x = [0.0, ctrl];
            let mut eval = [0.0; 2];
            nl.eval_from(&x, &hist, &mut eval);
            assert_eq!(eval, [hist[0].dy; 2]);
            let start = eval;
            nl.limit(&x, &mut eval);
            assert!(!nl.limit(&x, &mut eval), "{ctrl}: converged");
            r.tran_accept(&x, &step, &mut hist);
            nl.accept(&eval, &mut hist);
            assert_eq!(hist[0].dy, eval[0], "{ctrl}");
            assert_eq!(State::from_f64(eval[0]).is_on(), on, "{ctrl}");
            assert_eq!(
                nl.discrete_change(&start, &eval),
                State::from_f64(start[0]).is_on() != on,
                "{ctrl}"
            );
            assert_eq!(r.state(0, &x), 0.0);
        }
        // A switch that pulls its own control back into its band once on
        // (it converged on, with the control at 1.2 V) is held on: the
        // converged state is what is kept, not one re-derived from the
        // solution.
        let mut eval = [0.0; 2];
        nl.eval_from(&[0.0, 0.0], &hist, &mut eval);
        assert!(nl.limit(&[0.0, 2.0], &mut eval));
        assert!(!nl.limit(&[0.0, 1.2], &mut eval));
        nl.accept(&eval, &mut hist);
        assert!(State::from_f64(hist[0].dy).is_on());
        nl.eval_from(&[0.0, 1.2], &hist, &mut eval);
        assert!(!nl.limit(&[0.0, 1.2], &mut eval));
        assert!(!nl.discrete_change(&[hist[0].dy; 2], &eval));
    }

    #[test]
    fn ac_uses_the_operating_point_state() {
        let b =
            bench("S1 a 0 c 0 sm\nR1 a 0 1k\nR2 c 0 1k\n.model sm SW(VT=1 VH=0.5 RON=10 ROFF=1k)");
        // The converged state decides, whatever the control (here inside
        // the band, where either state can hold).
        for (st, g) in [
            (ReallyOn, 0.1),
            (HystOn, 0.1),
            (HystOff, 1e-3),
            (ReallyOff, 1e-3),
        ] {
            let x = [0.0, 1.0];
            let mut sys = System::new(2 * b.n);
            b.devices[0].load_ac(
                &mut sys,
                &Ac {
                    n: b.n,
                    omega: 1.0,
                    x_op: &x,
                    eval_op: &[st.to_f64(), ReallyOff.to_f64()],
                },
            );
            let mut e = vec![0.0; 2 * b.n];
            e[0] = 1.0;
            assert!((sys.matrix().mul(&e)[0] - g).abs() < 1e-15, "{st:?}");
        }
    }
}
