//! The interface every device implements, and what the analyses hand it.
//!
//! A device is built from its netlist [`Element`] by its module's `build`
//! function (see [`crate::registry`]), then:
//!
//! 1. **Setup.** [`Device::unknowns`] says which internal nodes and branch
//!    currents it needs. The circuit numbers every unknown (reported nodes,
//!    then internal nodes, then branch currents, each in netlist order) and
//!    hands the device its indices in [`Device::bind`], along with a way to
//!    look up another element's branch current by name.
//! 2. **DC.** [`Device::dc_linear`] gives the device's linear stamps as
//!    [`Lin`] terms; a device with a [`Nonlinear`] part also stamps its
//!    linearization at its own evaluation points ([`Nonlinear::load`]),
//!    limits them between Newton iterations ([`Nonlinear::limit`]) and
//!    reports its exact currents for the residual
//!    ([`Nonlinear::currents`]).
//! 3. **AC.** [`Device::load_ac`] stamps the small-signal model at the
//!    operating point.
//! 4. **Transient.** [`Device::breakpoints`], then per step
//!    [`Device::tran_linear`] (companion stamps from the device's state
//!    history) and, once a step is accepted, [`Reactive::tran_accept`].
//!    Each state variable ([`Reactive::states`]) gets local truncation
//!    error control from the analysis.
//!
//! The analyses stamp every device's linear terms first, in netlist order,
//! then every nonlinear device's linearization, in netlist order, so the
//! order in which terms are summed into each matrix entry is fixed.
//!
//! Linear stamps are terms rather than direct stamps so the Newton
//! iteration can evaluate the circuit's equations exactly at an iterate
//! (with each term's own rounding scale), not only assemble the matrix.

use crate::temperature::{kelvin, thermal_voltage_at, Temps};
use crate::{Lin, Node, NoiseSource, T_NOMINAL};
use spice_mna::System;
use spice_netlist::{layout, Element, Model, Netlist, OptionValue};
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

/// The error for an element whose device is registered but not implemented
/// yet: `what` is the device's name in the plural, such as "BJTs".
pub fn not_supported_yet(e: &Element, what: &str) -> DeviceError {
    DeviceError::at(
        e.line,
        format!(
            "{}: {what} ({}) are not supported yet",
            e.name,
            e.letter().to_ascii_uppercase()
        ),
    )
}

/// The error for a `.model` whose type is registered but not implemented
/// yet.
pub fn model_not_supported_yet(name: &str, m: &Model) -> DeviceError {
    DeviceError::at(
        m.line,
        format!(
            "model {name}: type {} is not supported yet",
            m.kind.to_ascii_uppercase()
        ),
    )
}

/// Refuse anything on `e`'s line beyond its first `values` values: further
/// optional values, `key=value` parameters and flags. A device calls this
/// (or reads what it implements through [`Extras`]) with the number of
/// values it implements, so nothing it doesn't understand is silently
/// ignored.
pub fn reject_extras(e: &Element, values: usize) -> Result<(), DeviceError> {
    Extras::new(e, values).finish()
}

/// What an element's line has after its required values: optional values,
/// `key=value` parameters and flags. A device takes the ones it implements,
/// then calls [`Extras::finish`], which refuses whatever is left.
pub struct Extras<'a> {
    e: &'a Element,
    /// How many of the line's values have been taken.
    values: usize,
    params: Vec<(&'a str, f64)>,
    flags: Vec<&'a str>,
}

impl<'a> Extras<'a> {
    /// The rest of `e`'s line after its first `values` values.
    pub fn new(e: &'a Element, values: usize) -> Extras<'a> {
        Extras {
            e,
            values,
            params: e
                .card
                .params
                .iter()
                .map(|(k, v)| (k.as_str(), *v))
                .collect(),
            flags: e.card.flags.iter().map(String::as_str).collect(),
        }
    }

    /// Take parameter `key` (lowercase), if given.
    pub fn take(&mut self, key: &str) -> Option<f64> {
        let i = self.params.iter().position(|(k, _)| *k == key)?;
        Some(self.params.remove(i).1)
    }

    /// Take parameter `key`, which must be positive if given.
    pub fn take_positive(&mut self, key: &str) -> Result<Option<f64>, DeviceError> {
        let v = self.take(key);
        self.positive(key, v)
    }

    /// Take parameter `key`, which must not be negative if given.
    pub fn take_non_negative(&mut self, key: &str) -> Result<Option<f64>, DeviceError> {
        match self.take(key) {
            Some(v) if !(v >= 0.0 && v.is_finite()) => Err(DeviceError::at(
                self.e.line,
                format!("{}: {key} must not be negative", self.e.name),
            )),
            v => Ok(v),
        }
    }

    fn positive(&self, what: &str, v: Option<f64>) -> Result<Option<f64>, DeviceError> {
        match v {
            Some(v) if !(v > 0.0 && v.is_finite()) => Err(DeviceError::at(
                self.e.line,
                format!("{}: {what} must be positive", self.e.name),
            )),
            v => Ok(v),
        }
    }

    /// Take the area factor, given as the next value or as `area=`: 1 by
    /// default, positive.
    pub fn area(&mut self) -> Result<f64, DeviceError> {
        let positional = self.e.card.values.get(self.values).copied();
        self.values += usize::from(positional.is_some());
        let named = self.take("area");
        if positional.is_some() && named.is_some() {
            return Err(DeviceError::at(
                self.e.line,
                format!("{}: area given twice", self.e.name),
            ));
        }
        Ok(self.positive("area", positional.or(named))?.unwrap_or(1.0))
    }

    /// Take `m=`, the number of copies of the element in parallel: 1 by
    /// default, positive, and not necessarily a whole number.
    pub fn multiplier(&mut self) -> Result<f64, DeviceError> {
        Ok(self.take_positive("m")?.unwrap_or(1.0))
    }

    /// Take the flag `name` (lowercase): whether it is given.
    pub fn flag(&mut self, name: &str) -> bool {
        let given = self.flags.len();
        self.flags.retain(|f| *f != name);
        self.flags.len() < given
    }

    /// Refuse anything not taken.
    pub fn finish(self) -> Result<(), DeviceError> {
        let e = self.e;
        let what = if e.card.values.len() > self.values {
            let names = layout::layout(e.letter())
                .map(|l| [l.values, l.optional_values].concat())
                .unwrap_or_default();
            names
                .get(self.values)
                .copied()
                .unwrap_or("value")
                .to_owned()
        } else if let Some((k, _)) = self.params.first() {
            format!("parameter {k}")
        } else if let Some(f) = self.flags.first() {
            format!("{f:?}")
        } else {
            return Ok(());
        };
        Err(DeviceError::at(
            e.line,
            format!("{}: {what} is not supported", e.name),
        ))
    }
}

/// What a device's `build` function gets besides its element.
pub struct Build<'a> {
    pub netlist: &'a Netlist,
    node: &'a dyn Fn(&str) -> Node,
}

impl<'a> Build<'a> {
    pub fn new(netlist: &'a Netlist, node: &'a dyn Fn(&str) -> Node) -> Build<'a> {
        Build { netlist, node }
    }

    /// The unknown index of node `name` (`None` for ground).
    pub fn node(&self, name: &str) -> Node {
        (self.node)(name)
    }

    /// The conductance across every junction, S: `.options gmin`, or
    /// [`GMIN`](crate::GMIN) without one. (The analyses refuse a netlist
    /// whose `gmin` isn't a positive number before building any device.)
    pub fn gmin(&self) -> f64 {
        match self.netlist.options.get("gmin") {
            Some(OptionValue::Number(g)) => *g,
            _ => crate::GMIN,
        }
    }

    /// Temperature option `name` (`temp`, `tnom`) in kelvin, 27 °C without
    /// one. (The analyses refuse a netlist whose value isn't a temperature
    /// before building any device.)
    fn temperature_option(&self, name: &str) -> f64 {
        match self.netlist.options.get(name) {
            Some(OptionValue::Number(c)) => kelvin(*c).unwrap_or(T_NOMINAL),
            _ => T_NOMINAL,
        }
    }

    /// Thermal voltage at the circuit's temperature, V.
    pub fn thermal_voltage(&self) -> f64 {
        thermal_voltage_at(self.temperature_option("temp"))
    }

    /// `.options tnom`, K: the temperature of the parameters of a model that
    /// doesn't say.
    pub fn tnom(&self) -> f64 {
        self.temperature_option("tnom")
    }

    /// The temperatures of the element whose line `x` reads, taking its
    /// `temp=` (°C) or `dtemp=` (the difference from the circuit's
    /// temperature, `.options temp`). Its parameters' temperature is
    /// `model_tnom` (K), its model's own, or else `.options tnom`.
    pub fn temperatures(
        &self,
        x: &mut Extras,
        model_tnom: Option<f64>,
    ) -> Result<Temps, DeviceError> {
        let circuit = self.temperature_option("temp");
        let refuse = |why: &str| Err(DeviceError::at(x.e.line, format!("{}: {why}", x.e.name)));
        let given = (x.take("temp"), x.take("dtemp"));
        let t = match given {
            (Some(_), Some(_)) => return refuse("temp and dtemp can't both be given"),
            (Some(c), None) => kelvin(c),
            (None, Some(d)) => Some(circuit + d).filter(|t| *t > 0.0 && t.is_finite()),
            (None, None) => Some(circuit),
        };
        match t {
            Some(t) => Ok(Temps {
                t,
                tnom: model_tnom.unwrap_or_else(|| self.tnom()),
            }),
            None => refuse("its temperature must be above absolute zero"),
        }
    }

    /// The model `e` names. The parser guarantees it exists.
    pub fn model(&self, e: &Element) -> Option<(&'a str, &'a Model)> {
        let name = e.card.model.as_deref()?;
        self.netlist
            .models
            .get_key_value(name)
            .map(|(k, m)| (k.as_str(), m))
    }
}

/// The unknowns a device asks for, beyond its terminal nodes.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Unknowns {
    /// One description per internal (unreported) node, for messages: "the
    /// internal node of d1 (between its series resistance and junction)".
    pub internal: Vec<String>,
    /// One name per branch current; each is reported as `i(name)`.
    pub branches: Vec<String>,
}

/// The unknown indices a device asked for, and the rest of the circuit.
pub struct Bind<'a> {
    /// The device's internal nodes, in the order it asked for them.
    pub internal: &'a [usize],
    /// The device's branch currents, in the order it asked for them.
    pub branches: &'a [usize],
    pub netlist: &'a Netlist,
    branch_of: &'a dyn Fn(&str) -> Option<usize>,
}

impl<'a> Bind<'a> {
    pub fn new(
        internal: &'a [usize],
        branches: &'a [usize],
        netlist: &'a Netlist,
        branch_of: &'a dyn Fn(&str) -> Option<usize>,
    ) -> Bind<'a> {
        Bind {
            internal,
            branches,
            netlist,
            branch_of,
        }
    }

    /// The first branch current of the element named `name`, if it has one.
    pub fn branch_of(&self, name: &str) -> Option<usize> {
        (self.branch_of)(name)
    }
}

/// Which DC solution is being computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DcMode {
    /// `.op`, and the operating point of `.ac` (ngspice's MODEDCOP).
    Op,
    /// A transient run's own operating point (ngspice's MODETRANOP).
    TranOp,
}

/// What [`Device::dc_linear`] gets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dc {
    pub mode: DcMode,
}

/// What [`Device::load_ac`] gets. The complex system of `n` unknowns is
/// stamped as a real one of `2 n` (see [`crate::ac`]).
#[derive(Debug, Clone, Copy)]
pub struct Ac<'a> {
    pub n: usize,
    /// Angular frequency, rad/s.
    pub omega: f64,
    /// The DC operating point, every unknown.
    pub x_op: &'a [f64],
    /// The device's own evaluation points at the operating point, as
    /// Newton-Raphson converged on them (empty for a linear device).
    pub eval_op: &'a [f64],
}

/// The integration formula for a transient step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Method {
    /// Backward Euler: first order, L-stable. Used for the first step
    /// and after every breakpoint, where trapezoidal would ring.
    BackwardEuler,
    /// Trapezoidal: second order, A-stable.
    Trapezoidal,
    /// Second-order Gear (BDF2) for unequal steps: second order, L-stable,
    /// so it damps the ringing the trapezoidal rule keeps. `ratio` is this
    /// step's length over the previous one's.
    Gear2 { ratio: f64 },
}

/// The `.tran` card's parameters that source defaults depend on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tran {
    pub tstep: f64,
    pub tstop: f64,
}

/// What the transient analysis must know about one of a device's
/// breakpoints beyond its time (see [`Device::corners`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Corner {
    /// The breakpoint's time.
    pub t: f64,
    /// Whether the input's value jumps there. At `t` itself it has the
    /// value from before the jump.
    pub jump: bool,
    /// The longest step to take from there, s: how fast the input curves
    /// away from the breakpoint, which no earlier point shows. Infinite
    /// where it is straight.
    pub first_step: f64,
}

/// One transient step, from the last accepted time point to `t`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Step {
    pub tran: Tran,
    /// The time point being solved for.
    pub t: f64,
    /// The step length.
    pub h: f64,
    pub method: Method,
}

impl Step {
    /// The integration formula for `f = scale dy/dt`, such as a capacitor's
    /// current from its voltage or an inductor's voltage from its current:
    /// `(a, c)` with `f = a y + c` at the new time point, from the state's
    /// history `h` (whose `dy` is `f` at the last accepted point).
    ///
    /// - Backward Euler: `f = scale (y - y0) / h`.
    /// - Trapezoidal: `(f + f0) / 2 = scale (y - y0) / h`.
    /// - Second-order Gear: `scale` times the slope at the new point of the
    ///   parabola through it and the last two accepted points. With `r` the
    ///   step ratio, `f = scale ((1 + 2 r) / (1 + r) y - (1 + r) y0 +
    ///   r^2 / (1 + r) y1) / h`.
    pub fn companion(&self, scale: f64, h: &History) -> (f64, f64) {
        match self.method {
            Method::BackwardEuler => {
                let a = scale / self.h;
                (a, -a * h.y)
            }
            Method::Trapezoidal => {
                let a = 2.0 * scale / self.h;
                (a, -a * h.y - h.dy)
            }
            Method::Gear2 { ratio: r } => {
                let s = scale / self.h;
                (
                    s * (1.0 + 2.0 * r) / (1.0 + r),
                    s * (r * r / (1.0 + r) * h.y_prev - (1.0 + r) * h.y),
                )
            }
        }
    }

    /// The integration formula, for a quantity `y` with history `h`: its
    /// time derivative at the new time point is `a y + c`, returned as
    /// `(a, c)`. Every charge a device stores is integrated with this.
    pub fn derivative(&self, h: &History) -> (f64, f64) {
        self.companion(1.0, h)
    }

    /// The history of a quantity with history `h` once this step is accepted
    /// with value `y`.
    pub fn advance(&self, h: &History, y: f64) -> History {
        let (a, c) = self.derivative(h);
        History {
            y,
            dy: a * y + c,
            ..*h
        }
    }
}

/// One state variable at the last accepted time point: `y` is the state
/// (a capacitor's voltage, an inductor's current, a junction's charge) and
/// `dy` the other half of its derivative relation (the capacitor's current,
/// the inductor's voltage, the charge's current).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct History {
    pub y: f64,
    pub dy: f64,
    /// `y` at the accepted point before that one. The transient analysis
    /// keeps it: a device leaves it alone (its own value is overwritten).
    pub y_prev: f64,
}

/// What a state variable is, for its absolute error tolerance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quantity {
    Voltage,
    Current,
    Charge,
    /// History the device keeps for itself, with no error control of its
    /// own: [`Reactive::state`] isn't meaningful for it (return 0).
    Untracked,
}

/// A circuit element as the analyses see it.
///
/// Every device states each analysis's behaviour explicitly: the methods
/// that decide what a device contributes have no default, including
/// whether it has a nonlinear part ([`Device::nonlinear`]) or transient
/// state ([`Device::reactive`]). So a device can't be half-implemented in
/// a way that silently drops part of it from an analysis.
pub trait Device {
    // ----------------------------------------------------------- setup

    /// Internal nodes and branch currents the device needs.
    fn unknowns(&self) -> Unknowns {
        Unknowns::default()
    }

    /// Receive the indices of the unknowns asked for in
    /// [`Device::unknowns`], and resolve references to other elements.
    fn bind(&mut self, _b: &Bind) -> Result<(), DeviceError> {
        Ok(())
    }

    // -------------------------------------------------------------- DC

    /// The device's linear stamps at DC.
    fn dc_linear(&self, dc: &Dc, out: &mut Vec<Lin>) -> Result<(), DeviceError>;

    /// The device's nonlinear part, solved by Newton-Raphson in DC and at
    /// every transient time point; `None` for a linear device.
    fn nonlinear(&self) -> Option<&dyn Nonlinear>;

    // -------------------------------------------------------------- AC

    /// Stamp the small-signal model at the operating point `ac.x_op`.
    fn load_ac(&self, sys: &mut System, ac: &Ac);

    /// The device's noise currents at the operating point `ac.x_op` and
    /// frequency `ac.omega`: empty for a noiseless device, and `None`, the
    /// default, for one whose noise isn't implemented, which `.noise` then
    /// refuses rather than leave out.
    fn noise(&self, _ac: &Ac) -> Option<Vec<NoiseSource>> {
        None
    }

    // ----------------------------------------------------- sensitivity

    /// How the circuit's DC equations at solution `x` change with the
    /// device's value (a resistor's ohms, a source's volts, a controlled
    /// source's gain), per unit of it: `(equation, derivative)` terms, where
    /// an equation is the current leaving a node, or a branch's voltage
    /// drop less what it should be. `None`, the default, for a device that
    /// has no single value or whose value doesn't matter at DC: `.sens`
    /// doesn't list it.
    fn value_derivative(&self, _x: &[f64]) -> Option<Vec<(Node, f64)>> {
        None
    }

    // ------------------------------------------------------- transient

    /// Times in `(0, tstop)` where the device's inputs have corners, which
    /// the run must step to exactly.
    fn breakpoints(&self, tran: &Tran) -> Result<Vec<f64>, DeviceError>;

    /// The breakpoints at which the device's input jumps or starts to curve,
    /// not only bends.
    fn corners(&self, _tran: &Tran) -> Result<Vec<Corner>, DeviceError> {
        Ok(Vec::new())
    }

    /// The device's linear stamps for `step`, from its state history at the
    /// last accepted time point (empty unless [`Device::reactive`] is
    /// `Some`).
    fn tran_linear(
        &self,
        step: &Step,
        hist: &[History],
        out: &mut Vec<Lin>,
    ) -> Result<(), DeviceError>;

    /// The device's transient state; `None` for a memoryless device.
    fn reactive(&self) -> Option<&dyn Reactive>;

    /// Complete `x`, the initial solution of a transient run with `uic`:
    /// it comes with the `.ic` voltages at their nodes and zero everywhere
    /// else, and the device sets the unknowns it added. An inductor sets
    /// its current to its `ic=`; a device with internal nodes puts each at
    /// its terminal's voltage (no current flows yet).
    ///
    /// The solution is only where [`Reactive::uic_init`] and
    /// [`Nonlinear::uic_start`] read the initial state from: it needn't
    /// satisfy the circuit's equations.
    fn uic_unknowns(&self, _x: &mut [f64]) {}

    /// The part of a device whose transient behaviour depends on its own
    /// past further back than the last time point (a transmission line).
    /// When it is `Some`, the transient analysis stamps
    /// [`Delayed::tran_delayed`] instead of [`Device::tran_linear`], which
    /// should then refuse, so that neither is dropped silently.
    fn delayed(&self) -> Option<&dyn Delayed> {
        None
    }
}

/// A device whose transient equations need its whole past.
pub trait Delayed {
    /// How long a signal takes through the device, s: what it does at `t`
    /// depends on the past only up to `t - delay()`, so a corner comes back
    /// out of it that much later. The analysis takes at least two steps
    /// within this time. 0 when there is no such delay.
    fn delay(&self) -> f64;

    /// The quantities the device wants kept from solution `x`, always the
    /// same number of them.
    fn record(&self, x: &[f64], out: &mut Vec<f64>);

    /// What one step may leave out of each recorded quantity's integral over
    /// time is judged relative to these, given the largest magnitude of each
    /// so far: how much it takes to move the device's outputs by their full
    /// scale. `None` for a device that only passes the quantities on, which
    /// doesn't add up such errors.
    fn integral_scales(&self, _peak: &[f64]) -> Option<Vec<f64>> {
        None
    }

    /// The device's linear stamps for `step`, given what it recorded at
    /// every accepted time point.
    fn tran_delayed(&self, step: &Step, past: &Past, out: &mut Vec<Lin>)
        -> Result<(), DeviceError>;
}

/// What a [`Delayed`] device recorded at each accepted time point of the run,
/// from t = 0 to the last one.
#[derive(Debug, Clone, Copy)]
pub struct Past<'a> {
    times: &'a [f64],
    /// `width` quantities for each time.
    values: &'a [f64],
    width: usize,
    /// The points where a signal may have a corner (indices, increasing):
    /// the start of the run, and every breakpoint.
    corners: &'a [usize],
}

impl<'a> Past<'a> {
    pub fn new(times: &'a [f64], values: &'a [f64], corners: &'a [usize]) -> Past<'a> {
        assert!(!times.is_empty() && values.len().is_multiple_of(times.len()));
        Past {
            times,
            values,
            width: values.len() / times.len(),
            corners,
        }
    }

    pub fn times(&self) -> &'a [f64] {
        self.times
    }

    /// Everything recorded at time point `k`.
    pub fn at(&self, k: usize) -> &'a [f64] {
        &self.values[k * self.width..(k + 1) * self.width]
    }

    /// Quantity `j` at time `t`, no later than the last time point: its
    /// value at the start of the run before that, and otherwise interpolated
    /// with a parabola through three neighbouring points that no corner
    /// separates, or a straight line if there are no such three.
    pub fn value(&self, t: f64, j: usize) -> f64 {
        let (ts, y) = (self.times, |k: usize| self.at(k)[j]);
        // The interval [k, k + 1] that holds t.
        let k = match ts.partition_point(|&p| p <= t) {
            0 => return y(0),
            n if n == ts.len() => return y(n - 1),
            n => n - 1,
        };
        let line = y(k) + (y(k + 1) - y(k)) * (t - ts[k]) / (ts[k + 1] - ts[k]);
        let corner = |k: usize| self.corners.binary_search(&k).is_ok();
        let third = if k > 0 && !corner(k) {
            k - 1
        } else if k + 2 < ts.len() && !corner(k + 1) {
            k + 2
        } else {
            return line;
        };
        let slope = |a: usize, b: usize| (y(b) - y(a)) / (ts[b] - ts[a]);
        let curvature = (slope(k + 1, third) - slope(k, k + 1)) / (ts[third] - ts[k]);
        line + curvature * (t - ts[k]) * (t - ts[k + 1])
    }
}

/// The nonlinear part of a device.
///
/// Newton-Raphson evaluates it at its own evaluation points (junction
/// voltages and the like), which the device moves from iterate to iterate
/// with its own step limiting.
pub trait Nonlinear {
    /// How many evaluation points there are (at least one).
    fn eval_points(&self) -> usize;

    /// Starting evaluation points for a DC operating point.
    fn dc_start(&self, eval: &mut [f64]);

    /// Evaluation points taken from solution `x` and the device's state
    /// history `hist`, to start a transient step's Newton iteration from the
    /// last accepted point. (A device whose behaviour depends on its own
    /// past, such as a switch with hysteresis, can carry that history
    /// through the iteration in an evaluation point that
    /// [`Nonlinear::limit`] leaves alone.)
    fn eval_from(&self, x: &[f64], hist: &[History], eval: &mut [f64]);

    /// Evaluation points to start a transient run with `uic` from: the
    /// device's `ic=` where it has one, otherwise what the initial solution
    /// `x` says (see [`Device::uic_unknowns`]). `hist` is the state history
    /// from [`Reactive::uic_init`].
    fn uic_start(&self, x: &[f64], hist: &[History], eval: &mut [f64]) {
        self.eval_from(x, hist, eval);
    }

    /// Set the next evaluation points from the new iterate `x`, starting
    /// from the previous ones in `eval` and limiting the step as the device
    /// requires (SPICE's `pnjlim` and the like). Returns whether any point
    /// was limited: an iteration that limits has not converged.
    fn limit(&self, x: &[f64], eval: &mut [f64]) -> bool;

    /// Stamp the nonlinear part linearized at evaluation points `eval`, so
    /// that its stamped currents are exact there and tangent.
    fn load(&self, sys: &mut System, eval: &[f64]);

    /// The nonlinear part's exact currents at solution `x`: for each, call
    /// `add(node, current leaving the node, rounding)`, where `rounding` is
    /// how much that current moves when its node voltages move by one
    /// relative unit (for the residual test's rounding allowance).
    fn currents(&self, x: &[f64], add: &mut dyn FnMut(Node, f64, f64));

    /// Stamp the currents of the device's nonlinear charges for a transient
    /// step, on top of [`Nonlinear::load`], linearized at evaluation points
    /// `eval`: each charge's time derivative by [`Step::derivative`] from
    /// its history in `hist`. Called only for a device with transient state
    /// ([`Device::reactive`]). Linear capacitances belong in
    /// [`Device::tran_linear`] instead.
    fn load_charges(&self, _sys: &mut System, _eval: &[f64], _step: &Step, _hist: &[History]) {}

    /// The exact currents that [`Nonlinear::load_charges`] linearizes, at
    /// solution `x`, reported as in [`Nonlinear::currents`]. A device that
    /// implements one must implement the other.
    fn charge_currents(
        &self,
        _x: &[f64],
        _step: &Step,
        _hist: &[History],
        _add: &mut dyn FnMut(Node, f64, f64),
    ) {
    }

    /// Whether a transient step that started its iteration at evaluation
    /// points `start` (from [`Nonlinear::eval_from`]) and converged at `end`
    /// went through a discrete change, such as a switch changing state. The
    /// transient then locates the change in time and restarts integration
    /// there, as at a breakpoint.
    fn discrete_change(&self, _start: &[f64], _end: &[f64]) -> bool {
        false
    }

    /// Record what the converged evaluation points `eval` say in the
    /// device's transient state history `hist` (empty unless
    /// [`Device::reactive`] is `Some`): at the transient run's operating
    /// point, after [`Reactive::tran_init`] (with `uic`, at the points of
    /// [`Nonlinear::uic_start`], after [`Reactive::uic_init`]), and once each step is
    /// accepted, after [`Reactive::tran_accept`]. For state the solution
    /// alone doesn't determine, such as a switch's with hysteresis.
    fn accept(&self, _eval: &[f64], _hist: &mut [History]) {}
}

/// The transient state of a device: state variables under local truncation
/// error control, and their history.
pub trait Reactive {
    /// What each state variable is (at least one).
    fn states(&self) -> &'static [Quantity];

    /// The value of state `j` in solution `x`.
    fn state(&self, j: usize, x: &[f64]) -> f64;

    /// The state history at the transient run's operating point `x_op`:
    /// each state at its value there, with a zero derivative (capacitors
    /// carry no current and inductors hold no voltage at DC).
    fn tran_init(&self, x_op: &[f64], hist: &mut [History]) {
        for (j, h) in hist.iter_mut().enumerate() {
            *h = History {
                y: self.state(j, x_op),
                ..History::default()
            };
        }
    }

    /// The state history a transient run with `uic` starts from: each state
    /// at the device's `ic=` if it has one, otherwise at its value in the
    /// initial solution `x` (see [`Device::uic_unknowns`]).
    fn uic_init(&self, x: &[f64], hist: &mut [History]) {
        self.tran_init(x, hist);
    }

    /// Update the state history once `step` is accepted with solution `x`.
    fn tran_accept(&self, x: &[f64], step: &Step, hist: &mut [History]);
}

/// Junction voltage limiting (`pnjlim`), for a junction with thermal
/// voltage `vt` (times its emission coefficient) and critical voltage
/// `vcrit`. A new junction voltage `vnew` proposed by a Newton step is pulled
/// back towards the previous evaluation point `vold`:
///
/// - above `vcrit`, and more than `2 vt` from `vold`: from forward bias to
///   `vold + vt ln(1 + (vnew - vold) / vt)` (or `vcrit` if that log's
///   argument is not positive); from reverse bias to `vt ln(vnew / vt)`.
///   This is the classic SPICE3 form, which Xyce uses for every device: it
///   never moves the point backwards. ngspice-42's `DEVpnjlim` uses
///   `vold + vt (2 + ln(arg - 2))` instead, which sends a step only just
///   over `2 vt` below `vold`;
/// - below zero, to no lower than `-vold - 1` from forward bias or
///   `2 vold - 1` from reverse bias, as ngspice-42 does (SPICE3 and Xyce
///   have no such floor).
///
/// When `IS` is so large that `vcrit` is negative, a step from reverse bias
/// can end in `(vcrit, 0]`, where the log above would be of a non-positive
/// voltage (NaN in ngspice and Xyce). Such a step is treated as a reverse
/// bias step instead (the second rule).
///
/// Limiting changes only the Newton path, not the converged answer.
/// Returns the limited voltage and whether it was limited (an iteration
/// that limits has not converged).
pub fn pnjlim(vnew: f64, vold: f64, vt: f64, vcrit: f64) -> (f64, bool) {
    let big_step = vnew > vcrit && (vnew - vold).abs() > vt + vt;
    if big_step && (vold > 0.0 || vnew > 0.0) {
        let limited = if vold > 0.0 {
            let arg = 1.0 + (vnew - vold) / vt;
            if arg > 0.0 {
                vold + vt * arg.ln()
            } else {
                vcrit
            }
        } else {
            vt * (vnew / vt).ln()
        };
        (limited, true)
    } else if vnew < 0.0 {
        let floor = if vold > 0.0 {
            -vold - 1.0
        } else {
            2.0 * vold - 1.0
        };
        if vnew < floor {
            (floor, true)
        } else {
            (vnew, false)
        }
    } else {
        (vnew, false)
    }
}

/// The voltage from `a` to `b` in solution `x`.
pub fn voltage(x: &[f64], a: Node, b: Node) -> f64 {
    let v = |n: Node| n.map_or(0.0, |i| x[i]);
    v(a) - v(b)
}

/// Give internal node `internal` the voltage of its terminal `terminal`, in
/// [`Device::uic_unknowns`]. The two may be the same node.
pub(crate) fn at_terminal(x: &mut [f64], internal: Node, terminal: Node) {
    if let Some(i) = internal {
        x[i] = terminal.map_or(0.0, |t| x[t]);
    }
}

/// A nonlinear current from node `from`, through the device, to node `to`,
/// linearized at one bias point: its value there and its derivative with
/// respect to each voltage that controls it.
///
/// Everything is in the device's own frame, where a p-type device's voltages
/// and currents are the circuit's times `sign` = -1.
pub struct Branch<'a> {
    pub from: Node,
    pub to: Node,
    pub sign: f64,
    pub amps: f64,
    /// Each controlling voltage: its two nodes (positive first), its value
    /// at the bias point, and the current's derivative with respect to it.
    pub controls: &'a [(Node, Node, f64, f64)],
}

impl Branch<'_> {
    /// Stamp the current so that it is exact at the bias point and tangent
    /// there.
    pub fn stamp(&self, sys: &mut System) {
        const MOST: usize = 4;
        assert!(self.controls.len() <= MOST);
        let n = 2 * self.controls.len();
        let mut out: [(Node, f64); 2 * MOST] = [(None, 0.0); 2 * MOST];
        let mut constant = self.amps;
        for (pair, &(p, q, v, g)) in out.as_chunks_mut::<2>().0.iter_mut().zip(self.controls) {
            // A p-type device's sign appears in the voltage and in the
            // current, so it cancels here.
            pair[0] = (p, g);
            pair[1] = (q, -g);
            constant -= g * v;
        }
        sys.add_group(self.from, &out[..n]);
        let into = out.map(|(k, g)| (k, -g));
        sys.add_group(self.to, &into[..n]);
        sys.current(self.from, self.to, self.sign * constant);
    }

    /// Report the current at solution `x` to `add` (see
    /// [`Nonlinear::currents`]).
    pub fn report(&self, x: &[f64], add: &mut dyn FnMut(Node, f64, f64)) {
        let v = |n: Node| n.map_or(0.0, |i| x[i].abs());
        let rounding = self
            .controls
            .iter()
            .map(|&(p, q, _, g)| g.abs() * (v(p) + v(q)))
            .sum();
        add(self.from, self.sign * self.amps, rounding);
        add(self.to, -self.sign * self.amps, rounding);
    }
}

/// The depletion charge of a pn junction and its capacitance, at the
/// junction voltage `v` (forward positive), as SPICE models it: `C = CJ (1 -
/// v / VJ)^-M` below `FC VJ`, and its tangent line above.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Depletion {
    /// Zero-bias capacitance, F.
    pub cj: f64,
    /// Junction potential, V. Positive.
    pub vj: f64,
    /// Grading coefficient, in [0, 1).
    pub m: f64,
    /// Where the tangent line takes over, relative to `vj`; in [0, 1).
    pub fc: f64,
}

impl Depletion {
    /// The charge, C (0 at `v = 0`), and the capacitance, F.
    pub fn eval(&self, v: f64) -> (f64, f64) {
        let Depletion { cj, vj, m, fc } = *self;
        if cj == 0.0 {
            return (0.0, 0.0);
        }
        let below = |v: f64| {
            // `1 - (1 - v / vj)^(1 - m)` without its cancellation near zero:
            // divided by a short time step, that rounding would be a current
            // no Newton iteration can balance.
            let ln = (-v / vj).ln_1p();
            (
                -vj * cj * ((1.0 - m) * ln).exp_m1() / (1.0 - m),
                cj * (-m * ln).exp(),
            )
        };
        let vf = fc * vj;
        if v < vf {
            return below(v);
        }
        let (q0, c0) = below(vf);
        let slope = c0 * m / (vj * (1.0 - fc));
        let dv = v - vf;
        (q0 + dv * (c0 + 0.5 * slope * dv), c0 + slope * dv)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn past_values_are_interpolated_within_a_segment() {
        // y = t^2 up to the corner at t = 2, then a line from 4 to 0.
        let t = [0.0, 0.5, 1.5, 2.0, 3.0, 4.0];
        let y: Vec<f64> = t
            .iter()
            .map(|&t: &f64| if t <= 2.0 { t * t } else { 8.0 - 2.0 * t })
            .collect();
        let p = Past::new(&t, &y, &[0, 3]);
        for (at, want) in [
            (-1.0, 0.0),
            (0.0, 0.0),
            (0.25, 0.0625),
            (1.0, 1.0),
            (1.75, 3.0625),
            (2.0, 4.0),
            (2.25, 3.5),
            (3.9, 0.2),
            (4.0, 0.0),
        ] {
            assert!((p.value(at, 0) - want).abs() < 1e-14, "{at}");
        }
        // One interval between two corners: a straight line.
        let p = Past::new(&t[..3], &y[..3], &[0, 1, 2]);
        assert_eq!(p.value(1.0, 0), 1.25);
    }

    fn element(line: &str) -> Element {
        let n = spice_netlist::parse(&format!("t\n{line}\n.model m D\n.end\n")).unwrap();
        n.elements[0].clone()
    }

    #[test]
    fn extras_are_taken_or_refused() {
        let e = element("D1 a 0 m 2 m=3 off pj=1");
        let mut x = Extras::new(&e, 0);
        assert_eq!(x.area(), Ok(2.0));
        assert_eq!(x.multiplier(), Ok(3.0));
        assert!(x.flag("off") && !x.flag("off"));
        let err = x.finish().unwrap_err().to_string();
        assert_eq!(err, "line 2: d1: parameter pj is not supported");

        let e = element("D1 a 0 m area=4");
        let mut x = Extras::new(&e, 0);
        assert_eq!((x.area(), x.multiplier()), (Ok(4.0), Ok(1.0)));
        assert_eq!(x.finish(), Ok(()));

        for (line, want) in [
            ("D1 a 0 m 2 area=4", "area given twice"),
            ("D1 a 0 m 0", "area must be positive"),
            ("D1 a 0 m area=-1", "area must be positive"),
        ] {
            let err = Extras::new(&element(line), 0).area().unwrap_err();
            assert!(err.to_string().contains(want), "{line}: {err}");
        }
        for (line, want) in [
            ("D1 a 0 m 2", "area is not supported"),
            ("D1 a 0 m off", "\"off\" is not supported"),
        ] {
            let err = reject_extras(&element(line), 0).unwrap_err();
            assert!(err.to_string().contains(want), "{line}: {err}");
        }
        let e = element("D1 a 0 m m=0");
        assert!(Extras::new(&e, 0).multiplier().is_err());
    }

    #[test]
    fn depletion_capacitance_is_the_derivative_and_continuous() {
        for (m, fc) in [(0.5, 0.5), (0.33, 0.8), (0.45, 0.0), (0.0, 0.5)] {
            let d = Depletion {
                cj: 2e-12,
                vj: 0.7,
                m,
                fc,
            };
            assert_eq!(d.eval(0.0).0, 0.0);
            assert!((d.eval(0.0).1 - 2e-12).abs() < 1e-26);
            for v in [-10.0, -1.0, -0.1, 0.2, 0.34, 0.36, 0.6, 0.8, 2.0] {
                let h = 1e-5;
                let fd = (d.eval(v + h).0 - d.eval(v - h).0) / (2.0 * h);
                let c = d.eval(v).1;
                assert!((c - fd).abs() < 1e-6 * c, "m={m} fc={fc} v={v}: {c} {fd}");
            }
            // Exact in relative terms near zero: `CJ v (1 + M v / (2 VJ))`.
            let tiny = 1e-13;
            let q = d.eval(-tiny).0;
            assert!((q / (-2e-12 * tiny) - 1.0).abs() < 1e-12, "{q:e}");
            let vf = fc * 0.7;
            let (a, b) = (d.eval(vf - 1e-12), d.eval(vf + 1e-12));
            assert!((a.0 - b.0).abs() < 1e-22 && (a.1 - b.1).abs() < 1e-21);
        }
    }

    #[test]
    fn branch_stamps_the_tangent() {
        // i = 3 + 2 (v - 1), p-type: the circuit's v(a) = -1 is v = 1.
        let b = Branch {
            from: Some(0),
            to: None,
            sign: -1.0,
            amps: 3.0,
            controls: &[(Some(0), None, 1.0, 2.0)],
        };
        let mut sys = System::new(1);
        b.stamp(&mut sys);
        let at = |x: f64| sys.matrix().get(0, 0) * x - sys.rhs()[0];
        assert_eq!((at(-1.0), at(-2.0)), (-3.0, -5.0));
        let mut got = Vec::new();
        b.report(&[-1.0], &mut |n, i, r| got.push((n, i, r)));
        assert_eq!(got, [(Some(0), -3.0, 2.0), (None, 3.0, 2.0)]);
    }

    /// Each formula is exact for the polynomials of its order, at unequal
    /// steps too, and not for the next one.
    #[test]
    fn companions_are_exact_for_their_order() {
        let (t0, h, scale) = (1.0, 0.5, 3.0);
        for (method, h_prev, order) in [
            (Method::BackwardEuler, 0.3, 1),
            (Method::Trapezoidal, 0.3, 2),
            (Method::Gear2 { ratio: 1.0 }, 0.5, 2),
            (Method::Gear2 { ratio: 2.0 }, 0.25, 2),
            (Method::Gear2 { ratio: 0.1 }, 5.0, 2),
        ] {
            for degree in 0..=3 {
                let y = |t: f64| t.powi(degree);
                let f = |t: f64| scale * f64::from(degree) * t.powi(degree - 1);
                let step = Step {
                    tran: Tran {
                        tstep: h,
                        tstop: 10.0,
                    },
                    t: t0 + h,
                    h,
                    method,
                };
                let hist = History {
                    y: y(t0),
                    dy: f(t0),
                    y_prev: y(t0 - h_prev),
                };
                let (a, c) = step.companion(scale, &hist);
                let error = (a * y(t0 + h) + c - f(t0 + h)).abs();
                if degree <= order {
                    assert!(error < 1e-12, "{method:?} t^{degree}: {error:e}");
                } else {
                    assert!(error > 1e-2, "{method:?} t^{degree}: {error:e}");
                }
            }
        }
    }
}
