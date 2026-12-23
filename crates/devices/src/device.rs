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

use crate::{Lin, Node};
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
/// with the number of values it implements, so nothing it doesn't
/// understand is silently ignored.
pub fn reject_extras(e: &Element, values: usize) -> Result<(), DeviceError> {
    let card = &e.card;
    if card.values.len() > values {
        let names = layout::layout(e.letter())
            .map(|l| [l.values, l.optional_values].concat())
            .unwrap_or_default();
        let what = names.get(values).copied().unwrap_or("value");
        return Err(DeviceError::at(
            e.line,
            format!("{}: {what} is not supported", e.name),
        ));
    }
    if let Some((k, _)) = card.params.first() {
        return Err(DeviceError::at(
            e.line,
            format!("{}: parameter {k} is not supported", e.name),
        ));
    }
    if let Some(f) = card.flags.first() {
        return Err(DeviceError::at(
            e.line,
            format!("{}: {f:?} is not supported", e.name),
        ));
    }
    Ok(())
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// Backward Euler: first order, L-stable. Used for the first step
    /// and after every breakpoint, where trapezoidal would ring.
    BackwardEuler,
    /// Trapezoidal: second order, A-stable.
    Trapezoidal,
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

/// One state variable at the last accepted time point: `y` is the state
/// (a capacitor's voltage, an inductor's current) and `dy` the other half
/// of its derivative relation (the capacitor's current, the inductor's
/// voltage).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct History {
    pub y: f64,
    pub dy: f64,
}

/// What a state variable is, for its absolute error tolerance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quantity {
    Voltage,
    Current,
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
                dy: 0.0,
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
