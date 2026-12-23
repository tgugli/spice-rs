//! `Bxxx n+ n- V = expr` or `I = expr`: a source whose value is an
//! expression, and the `VALUE={expr}`, `TABLE {expr} = (x, y) ...` and
//! `POLY(n)` forms of `E`, `F`, `G` and `H`, which the parser turns into the
//! same thing ([`spice_netlist::behavioral`]).
//!
//! Supported input: two nodes and an expression ([`spice_netlist::expr`])
//! of node voltages `v(a)`, `v(a, b)`, branch currents `i(name)` and
//! `time`. `i(name)` is the branch current of any element that has one
//! (`V`, `L`, `E`, `H`, or a voltage-output source of this kind), positive
//! into its first node. No parameters or flags; `temper`, `hertz` and
//! names the netlist doesn't define are refused.
//!
//! A voltage output holds `v(n+) - v(n-)` at the expression's value, with a
//! branch current reported as `i(name)`, like an independent voltage
//! source. A current output drives the value from `n+`, through the source,
//! to `n-`, like an independent current source.
//!
//! - DC: Newton-Raphson on the expression with its exact derivatives, at
//!   `time` = 0. The evaluation points are the quantities the expression
//!   uses. A step to where the expression has no value (`ln` of a negative
//!   voltage), or to where it is enormously larger than its linearization
//!   says (an exponential), is shortened, which only changes the path to
//!   the answer. The operating point's node damping
//!   (`spice_analysis`'s Newton iteration) limits how far a node can move
//!   within the iteration cap, so an output beyond roughly 4e5 V that the
//!   first iterations don't reach is refused as not converging.
//! - AC: the derivatives at the operating point, at `time` = 0. An infinite
//!   one (`sqrt` at 0) is refused by the solver.
//! - Noise: none, as in ngspice.
//! - Transient: the same at each time point. A comparison or step function
//!   that changes between two time points is a discrete change
//!   ([`Nonlinear::discrete_change`]), as for a switch: the transient
//!   locates it and restarts there. A corner without a jump (`abs`,
//!   `TABLE`) needs nothing special.
//!
//! Differences from ngspice-47:
//! - `TABLE` is exactly the straight lines through its points, as in Xyce;
//!   ngspice rounds the corners, by up to 2.5% of the output on the corpus's
//!   limiter;
//! - where an expression has no finite value (`1/0`, `ln(0)`, a negative
//!   number to a fractional power) there is no answer, where ngspice
//!   substitutes one (1e32, -1e99, 0).

use crate::{
    ac, Ac, Bind, Build, Dc, Device, DeviceError, History, Lin, Node, NoiseSource, Nonlinear,
    Quantity, Reactive, Step, Tran, Unknowns,
};
use spice_mna::System;
use spice_netlist::behavioral::Output;
use spice_netlist::expr::{Binding, Program, Quantity as Q};
use spice_netlist::Element;
use std::sync::atomic::{AtomicU64, Ordering};

/// A quantity of the circuit an expression uses.
#[derive(Debug, Clone, PartialEq)]
enum Var {
    Node(String),
    Branch(String),
}

pub struct Behavioral {
    name: String,
    line: usize,
    pos: Node,
    neg: Node,
    output: Output,
    /// The output's branch current unknown, for a voltage; set in `bind`.
    k: usize,
    /// The expression, of `time` and then `vars`.
    program: Program,
    vars: Vec<Var>,
    /// The unknown each of `vars` is; those of branches are set in `bind`.
    unknowns: Vec<usize>,
    /// `time` at the point being solved, as bits, for the [`Nonlinear`]
    /// methods, which aren't given it: the analyses ask for the linear
    /// stamps of a point before solving it.
    time: AtomicU64,
}

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    let fail = |m: String| DeviceError::at(e.line, format!("{}: {m}", e.name));
    let behavior = e
        .card
        .behavior
        .as_ref()
        .ok_or_else(|| fail("no expression".into()))?;
    let mut vars: Vec<Var> = Vec::new();
    let program = Program::compile(&behavior.expr, &mut |q| {
        let var = match q {
            Q::Name("time") => return Ok(Binding::Var(0)),
            Q::Name(n) => return Err(format!("{n:?} is not defined, or not supported")),
            Q::Voltage(n) => Var::Node(n.to_owned()),
            Q::Current(n) => Var::Branch(n.to_owned()),
        };
        let i = vars.iter().position(|v| *v == var).unwrap_or_else(|| {
            vars.push(var);
            vars.len() - 1
        });
        Ok(Binding::Var(1 + i))
    })
    .map_err(fail)?;
    if vars.len() + program.branch_count() > STATES.len() {
        return Err(fail(format!(
            "the expression uses more than {} quantities and comparisons",
            STATES.len()
        )));
    }
    let unknowns = vars
        .iter()
        .map(|v| match v {
            // (The parser never leaves ground, or an unknown node, here.)
            Var::Node(n) => b
                .node(n)
                .ok_or_else(|| fail(format!("{n} is not a circuit node"))),
            Var::Branch(_) => Ok(usize::MAX),
        })
        .collect::<Result<_, _>>()?;
    Ok(Box::new(Behavioral {
        name: e.name.clone(),
        line: e.line,
        pos: b.node(&e.card.nodes[0]),
        neg: b.node(&e.card.nodes[1]),
        output: behavior.output,
        k: usize::MAX,
        program,
        vars,
        unknowns,
        time: AtomicU64::new(0),
    }))
}

/// A step that makes the output this many times larger than both its last
/// value and its linearization (and than 1 V or 1 A) is shortened.
const HUGE_STEP: f64 = 1e6;
/// How many times a step may be halved.
const MAX_HALVINGS: usize = 200;

impl Behavioral {
    fn set_time(&self, t: f64) {
        self.time.store(t.to_bits(), Ordering::Relaxed);
    }

    /// The expression's variables, with the quantities at `quantities`.
    fn at(&self, quantities: impl Iterator<Item = f64>) -> Vec<f64> {
        let mut v = Vec::with_capacity(1 + self.vars.len());
        v.push(f64::from_bits(self.time.load(Ordering::Relaxed)));
        v.extend(quantities);
        v
    }

    /// The expression's variables at evaluation points `eval`.
    fn at_eval(&self, eval: &[f64]) -> Vec<f64> {
        self.at(eval[..self.vars.len()].iter().copied())
    }

    /// The expression's variables at solution `x`.
    fn at_solution(&self, x: &[f64]) -> Vec<f64> {
        self.at(self.unknowns.iter().map(|&k| x[k]))
    }

    /// Whether the value depends on nothing but `time`, without jumping:
    /// an independent source.
    fn is_independent(&self) -> bool {
        self.vars.is_empty() && self.program.branch_count() == 0
    }

    fn lin(&self, out: &mut Vec<Lin>) {
        let value = if self.is_independent() {
            self.program.value(&self.at(std::iter::empty()))
        } else {
            0.0
        };
        match self.output {
            Output::Voltage => out.push(Lin::Branch {
                pos: self.pos,
                neg: self.neg,
                k: self.k,
                ohms: 0.0,
                volts: value,
            }),
            Output::Current if self.is_independent() => out.push(Lin::I {
                from: self.pos,
                to: self.neg,
                amps: value,
            }),
            Output::Current => {}
        }
    }

    /// The equations the output appears in, and its sign on their left-hand
    /// side: its voltage's own branch row, or its nodes' KCL rows.
    fn rows(&self) -> [(Node, f64); 2] {
        match self.output {
            Output::Voltage => [(Some(self.k), -1.0), (None, 0.0)],
            Output::Current => [(self.pos, 1.0), (self.neg, -1.0)],
        }
    }

    /// Stamp the output's dependence `grad` (`time` first) on its
    /// quantities, with every unknown moved up by `half`.
    fn stamp(&self, sys: &mut System, grad: &[f64], half: usize) {
        for (row, sign) in self.rows() {
            let terms: Vec<(Node, f64)> = self
                .unknowns
                .iter()
                .zip(&grad[1..])
                .map(|(&u, g)| (Some(u + half), sign * g))
                .collect();
            sys.add_group(row.map(|r| r + half), &terms);
        }
    }

    /// Move `to`, new quantities for the expression, back towards `from`
    /// until the expression is well behaved there (see the module's notes on
    /// DC). Returns whether it moved, or crossed a jump.
    ///
    /// A large value on the far side of a jump may be the jump's own, which
    /// no shorter step makes smaller: the step is not shortened back across
    /// it, so the next one starts from the far side.
    fn shorten(&self, from: &[f64], to: &mut [f64]) -> bool {
        let full = to.to_vec();
        let old = self.at_eval(from);
        let mut grad = vec![0.0; old.len()];
        let f0 = self.program.gradient(&old, &mut grad);
        if !f0.is_finite() {
            return false;
        }
        let before = self.program.branches(&old);
        let jumped = |v: &[f64]| self.program.branches(v) != before;
        let mut part = 1.0;
        for _ in 0..=MAX_HALVINGS {
            let new = self.at_eval(to);
            let f = self.program.value(&new);
            let linear: f64 = grad[1..]
                .iter()
                .zip(new[1..].iter().zip(&old[1..]))
                .map(|(g, (n, o))| g * (n - o))
                .filter(|d| d.is_finite())
                .sum();
            let expected = (f0 + linear).abs().max(f0.abs()).max(1.0);
            if f.abs() <= HUGE_STEP * expected {
                return part < 1.0 || jumped(&new);
            }
            let here = to.to_vec();
            for (t, (a, b)) in to.iter_mut().zip(from.iter().zip(&full)) {
                *t = a + 0.5 * part * (b - a);
            }
            if f.is_finite() && jumped(&new) && !jumped(&self.at_eval(to)) {
                to.copy_from_slice(&here);
                return true;
            }
            part *= 0.5;
        }
        to.copy_from_slice(&from[..to.len()]);
        true
    }
}

impl Device for Behavioral {
    fn unknowns(&self) -> Unknowns {
        Unknowns {
            branches: match self.output {
                Output::Voltage => vec![self.name.clone()],
                Output::Current => Vec::new(),
            },
            ..Unknowns::default()
        }
    }

    fn bind(&mut self, b: &Bind) -> Result<(), DeviceError> {
        if self.output == Output::Voltage {
            self.k = b.branches[0];
        }
        for (var, u) in self.vars.iter().zip(&mut self.unknowns) {
            if let Var::Branch(name) = var {
                *u = b.branch_of(name).ok_or_else(|| {
                    let why = if b.netlist.element(name).is_some() {
                        "has no branch current (put a 0 V source in series with it)"
                    } else {
                        "is not in the netlist"
                    };
                    DeviceError::at(self.line, format!("{}: i({name}): {name} {why}", self.name))
                })?;
            }
        }
        Ok(())
    }

    fn dc_linear(&self, _: &Dc, out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        self.set_time(0.0);
        self.lin(out);
        Ok(())
    }

    fn nonlinear(&self) -> Option<&dyn Nonlinear> {
        (!self.is_independent()).then_some(self)
    }

    fn load_ac(&self, sys: &mut System, a: &Ac) {
        self.set_time(0.0);
        if self.output == Output::Voltage {
            ac::branch(sys, a.n, self.pos, self.neg, self.k);
        }
        let v = self.at_solution(a.x_op);
        let mut grad = vec![0.0; v.len()];
        self.program.gradient(&v, &mut grad);
        self.stamp(sys, &grad, 0);
        self.stamp(sys, &grad, a.n);
    }

    fn noise(&self, _: &Ac) -> Option<Vec<NoiseSource>> {
        Some(Vec::new())
    }

    fn breakpoints(&self, _: &Tran) -> Result<Vec<f64>, DeviceError> {
        Ok(Vec::new())
    }

    fn tran_linear(
        &self,
        step: &Step,
        _: &[History],
        out: &mut Vec<Lin>,
    ) -> Result<(), DeviceError> {
        self.set_time(step.t);
        self.lin(out);
        Ok(())
    }

    fn reactive(&self) -> Option<&dyn Reactive> {
        (!self.is_independent()).then_some(self)
    }
}

/// Evaluation points: the quantities the expression uses, then the value
/// each of its jumping steps ([`Program::branches`]) had at the last
/// accepted time point.
impl Nonlinear for Behavioral {
    fn eval_points(&self) -> usize {
        self.vars.len() + self.program.branch_count()
    }

    fn dc_start(&self, eval: &mut [f64]) {
        // Zero, unless the expression or its slope isn't finite there.
        let mut grad = vec![0.0; 1 + self.vars.len()];
        let start = [0.0, 1.0, 0.1, -0.1, -1.0].into_iter().find(|&v| {
            eval.fill(v);
            let f = self.program.gradient(&self.at_eval(eval), &mut grad);
            f.is_finite() && grad.iter().all(|g| g.is_finite())
        });
        eval.fill(start.unwrap_or(0.0));
    }

    fn eval_from(&self, x: &[f64], hist: &[History], eval: &mut [f64]) {
        let n = self.vars.len();
        for (e, h) in eval.iter_mut().zip(hist) {
            *e = h.dy;
        }
        let from = eval[..n].to_vec();
        for (e, &u) in eval.iter_mut().zip(&self.unknowns) {
            *e = x[u];
        }
        self.shorten(&from, &mut eval[..n]);
    }

    fn limit(&self, x: &[f64], eval: &mut [f64]) -> bool {
        let n = self.vars.len();
        let from = eval[..n].to_vec();
        for (e, &u) in eval.iter_mut().zip(&self.unknowns) {
            *e = x[u];
        }
        self.shorten(&from, &mut eval[..n])
    }

    fn load(&self, sys: &mut System, eval: &[f64]) {
        let v = self.at_eval(eval);
        let mut grad = vec![0.0; v.len()];
        let mut rest = self.program.gradient(&v, &mut grad);
        for (g, v) in grad.iter_mut().zip(&v).skip(1) {
            // An infinite slope at a finite value (sqrt at 0) can't be
            // followed; without it the iteration still settles if the
            // quantity is held by the rest of the circuit, and
            // `currents`, not this, decides whether it has.
            if !g.is_finite() {
                *g = 0.0;
            }
            rest -= *g * v;
        }
        self.stamp(sys, &grad, 0);
        for (row, sign) in self.rows() {
            sys.add_rhs(row, -sign * rest);
        }
    }

    fn currents(&self, x: &[f64], add: &mut dyn FnMut(Node, f64, f64)) {
        let v = self.at_solution(x);
        let mut grad = vec![0.0; v.len()];
        let f = self.program.gradient(&v, &mut grad);
        let rounding: f64 = grad[1..]
            .iter()
            .zip(&v[1..])
            .map(|(g, v)| (g * v).abs())
            .filter(|r| r.is_finite())
            .sum();
        for (row, sign) in self.rows() {
            add(row, sign * f, rounding);
        }
    }

    fn discrete_change(&self, _start: &[f64], end: &[f64]) -> bool {
        self.program.branches(&self.at_eval(end)) != end[self.vars.len()..]
    }

    fn accept(&self, eval: &[f64], hist: &mut [History]) {
        let (vars, branches) = hist.split_at_mut(self.vars.len());
        for (h, &v) in vars.iter_mut().zip(eval) {
            h.dy = v;
        }
        let now = self.program.branches(&self.at_eval(eval));
        for (h, v) in branches.iter_mut().zip(now) {
            h.dy = v;
        }
    }
}

/// What the evaluation points were at the last accepted time point, each in
/// `History::dy` of a state whose value (`y`) is always zero, so that the
/// transient's error control, which looks only at values, leaves it alone
/// (as in [`crate::vswitch`]).
impl Reactive for Behavioral {
    fn states(&self) -> &'static [Quantity] {
        &STATES[..self.eval_points()]
    }

    fn state(&self, _: usize, _: &[f64]) -> f64 {
        0.0
    }

    fn tran_accept(&self, _: &[f64], _: &Step, _: &mut [History]) {}
}

static STATES: [Quantity; 1024] = [Quantity::Voltage; 1024];
