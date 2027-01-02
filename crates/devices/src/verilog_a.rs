//! `Nxxx nodes... model [parameter=value ...]`, `.model name module(...)` and
//! `.hdl file`: an instance of a Verilog-A module.
//!
//! The file is compiled by OpenVAF-Reloaded, a separate program (see
//! `compiler`), to a library that gives a module's equations: for each node the
//! current that leaves it into the device and the charge whose derivative by the
//! time adds to that, and all their derivatives (see `library`).
//!
//! Supported input:
//! - `.hdl` with a Verilog-A file. Its modules are the types of `.model` cards,
//!   in any case;
//! - on `.model`, every numeric parameter of the module; on the element, those
//!   that the module marks `(* type = "instance" *)`, `m=` (`$mfactor`), and
//!   `temp=` or `dtemp=`. Names are in any case;
//! - fewer nodes than the module has terminals: the last ones are then not
//!   connected (`$port_connected`), and what they are at is the module's own
//!   matter.
//!
//! The module's own nodes and what it adds for branches with a voltage become
//! unknowns, the latter reported as `i(n1:...)`. Where its parameters make two
//! terminals one, there is an ideal short with a current between them. (ngspice
//! leaves them open.)
//!
//! - DC: Newton-Raphson on the equations. The evaluation points are the
//!   module's unknowns, the voltages it limits with `$limit`, and the variables
//!   it keeps.
//! - Transient: each equation's charge is integrated. `$abstime` is the time that
//!   is being solved for, and `$bound_step` limits the next step. A jump of the
//!   input of `transition` is located in time, and where its ramp starts and
//!   ends are breakpoints. A ramp without a duration takes a thousandth of the
//!   netlist's time step.
//! - AC: the derivatives at the operating point.
//! - Noise: `white_noise`, `flicker_noise` and `noise_table`, added to a branch as
//!   they are or times a constant. The compiler loses any other, such as noise
//!   times a voltage, in a `ddt` or in an indirect assignment (`V(x): ... == ...`),
//!   so `.noise` refuses a model with one.
//! - `analysis("dc")` holds in `.op`, `.dc`, and the operating point of the
//!   small-signal analyses; `"tran"`, `"ic"` and `"static"` in a transient's.
//!
//! A variable that is read before it is set has the value from the end of the
//! last time point (or point of a DC sweep), as the language says; ngspice
//! doesn't keep any. `$strobe` and the like write to the standard error, once for
//! each accepted time point.
//!
//! What the compiler ignores with a warning or silently is refused. Two kinds of
//! sums that released compilers get wrong can't be told from what they make, so
//! each run warns of them (see `compiler`). A model that calls `$fatal`, `$finish` or
//! `$stop` at a solution ends the run with an error. Differences from the
//! language that are left:
//! - `@(final_step)` can only write messages, and doesn't;
//! - `$discontinuity` has no effect: the step control finds a jump by itself.

mod compiler;
mod ffi;
mod library;
mod limits;
mod ramps;
mod source;

use crate::device::Extras;
use crate::{
    ac, Ac, Approval, Bind, Build, Dc, DcMode, Delayed, Device, DeviceError, History, Lin, Node,
    NoiseSource, Nonlinear, Past, Quantity, Reactive, Step, Tran, Unknowns, SETTLED, ZERO_CELSIUS,
};
use library::{
    Analysis, Evaluation, Instance, Library, Module, ParamKind, Point, Request, SetupError,
};
use limits::Limiting;
use ramps::Ramps;
use spice_mna::System;
use spice_netlist::{Element, Model as Card, Netlist, VerilogA, MODEL_TYPES};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashSet};
use std::rc::Rc;
use std::sync::Mutex;

// -------------------------------------------------------------- modules

/// A module, and what its source says.
struct Found {
    module: Rc<Module>,
    refusal: Option<String>,
    limits_itself: bool,
    loses_noise: bool,
}

/// The modules of a netlist's Verilog-A files, compiled and loaded.
#[derive(Default)]
pub struct Modules {
    /// By lowercase name. `Err` says why there is no telling which it is.
    found: BTreeMap<String, Result<Found, String>>,
}

impl Modules {
    /// Compile and load the files of `netlist`.
    pub fn load(netlist: &Netlist) -> Result<Modules, DeviceError> {
        let mut modules = Modules::default();
        if netlist.verilog_a.is_empty() {
            return Ok(modules);
        }
        let at = |f: &VerilogA, e| DeviceError::at(f.line, format!(".hdl: {e}"));
        let compiler = compiler::Compiler::find().map_err(|e| at(&netlist.verilog_a[0], e))?;
        for f in &netlist.verilog_a {
            let compiled = compiler.compile(&f.path).map_err(|e| at(f, e))?;
            let about = source::examine(&compiled.source);
            let library = Library::open(&compiled.library).map_err(|e| at(f, e))?;
            for module in library.modules {
                let name = module.name.to_ascii_lowercase();
                let about = about.get(&module.name).cloned().unwrap_or_default();
                let found = Found {
                    refusal: about.refusal,
                    limits_itself: about.limits_itself,
                    loses_noise: about.loses_noise || module.loses_noise,
                    module,
                };
                let twice = format!("there are two Verilog-A modules named {name}");
                let known = modules.found.contains_key(&name);
                let entry = if known { Err(twice) } else { Ok(found) };
                modules.found.insert(name, entry);
            }
        }
        Ok(modules)
    }

    /// Whether `kind`, a `.model` card's type, is a module, or is to be one.
    pub fn is_module(&self, kind: &str) -> bool {
        self.found.contains_key(kind) || !MODEL_TYPES.contains(&kind)
    }

    /// The module that `card`, called `name`, is of.
    fn get(&self, name: &str, card: &Card) -> Result<&Found, DeviceError> {
        let kind = &card.kind;
        let fail = |why: String| Err(DeviceError::at(card.line, format!("model {name}: {why}")));
        match self.found.get(kind) {
            Some(_) if MODEL_TYPES.contains(&kind.as_str()) => fail(format!(
                "{kind} is a built-in type and a Verilog-A module too. Rename the module"
            )),
            Some(Ok(f)) => Ok(f),
            Some(Err(why)) => fail(why.clone()),
            None => {
                let names: Vec<_> = self.found.keys().map(String::as_str).collect();
                fail(format!(
                    "{kind} is no built-in type, and the .hdl files have no such module (they \
                     have: {})",
                    names.join(", ")
                ))
            }
        }
    }
}

/// The models of a circuit's `.model` cards so far, while it is built, by where
/// the card is in the netlist.
pub(crate) type Models = RefCell<BTreeMap<*const Card, Rc<library::Model>>>;

/// Parameters by their index in the module, from `given`. `other` handles what the
/// module has no parameter for, and `of_instance` is whether they are an
/// instance's.
fn params(
    module: &Module,
    given: &[(String, f64)],
    of_instance: bool,
    mut other: impl FnMut(&str) -> Result<Option<&'static str>, String>,
) -> Result<Vec<(usize, f64)>, String> {
    let mut out: Vec<(usize, f64)> = Vec::new();
    for (name, value) in given {
        let k = match module.param(name)? {
            Some(k) => k,
            None => match other(name)? {
                Some(instead) => module
                    .param(instead)?
                    .ok_or_else(|| format!("module {} has no {instead}", module.name))?,
                None => continue,
            },
        };
        let p = &module.params[k];
        if of_instance && !p.of_instance {
            return Err(format!(
                "parameter {name} of module {} can only be set on the .model card (the module \
                 doesn't mark it as an instance's)",
                module.name
            ));
        }
        match p.kind {
            ParamKind::Real => {}
            ParamKind::Integer => {
                if value.fract() != 0.0 || value.abs() > f64::from(i32::MAX) {
                    return Err(format!("parameter {name} is an integer, not {value}"));
                }
            }
            ParamKind::Other => {
                return Err(format!(
                    "parameter {name} is a string or an array, which a netlist can't give yet"
                ))
            }
        }
        if out.iter().any(|(other, _)| *other == k) {
            return Err(format!(
                "parameter {} is given twice, by two of its names",
                p.names[0]
            ));
        }
        out.push((k, *value));
    }
    Ok(out)
}

/// What is wrong, for an error in the setup of a model or an instance.
fn setup_error(module: &Module, e: SetupError) -> String {
    match e {
        SetupError::OutOfRange(k) => match module.params.get(k) {
            Some(p) => format!(
                "parameter {} is out of the range that module {} allows",
                p.names[0], module.name
            ),
            None => format!("a parameter of module {} is out of range", module.name),
        },
        SetupError::Other(why) => format!("module {}: {why}", module.name),
    }
}

/// The model of `card`, called `name`: made now, if this is the first use.
pub fn model(name: &str, card: &Card, b: &Build) -> Result<Rc<library::Model>, DeviceError> {
    if let Some(m) = b.verilog_a_models.borrow().get(&(card as *const Card)) {
        return Ok(m.clone());
    }
    let module = &b.modules()?.get(name, card)?.module;
    let fail = |why: String| DeviceError::at(card.line, format!("model {name}: {why}"));
    let given = params(module, &card.params, false, |p| {
        Err(format!("module {} has no parameter {p}", module.name))
    })
    .map_err(fail)?;
    let settings = library::Settings::new(b.gmin(), b.tnom() - ZERO_CELSIUS);
    let made = library::Model::new(module, &given, &Rc::new(settings))
        .map_err(|e| fail(setup_error(module, e)))?;
    for &k in &made.odd_defaults {
        eprintln!(
            "warning: line {}: model {name}: the default of parameter {}, which isn't given, \
             is out of the range that module {} allows",
            card.line, module.params[k].names[0], module.name
        );
    }
    let made = Rc::new(made);
    let key = card as *const Card;
    b.verilog_a_models.borrow_mut().insert(key, made.clone());
    Ok(made)
}

// --------------------------------------------------------------- device

/// What the instance gave at one point.
struct Seen {
    /// The bits of the unknowns, the kept variables and, for a model that uses
    /// it, the time.
    at: Vec<u64>,
    /// The voltages that `$limit` gave.
    limits: Vec<u64>,
    analysis: Analysis,
    /// Whether no voltage was limited: it is what the equations give there.
    exact: bool,
    e: Evaluation,
}

/// One equation: its unknown, and for each of its derivatives its place in an
/// [`Evaluation`] and the unknown it is with respect to.
struct Row {
    unknown: usize,
    terms: Vec<(usize, usize)>,
}

pub struct VerilogADevice {
    name: String,
    line: usize,
    /// The circuit's node or branch of each of the instance's unknowns; those of
    /// its own are set in `bind`.
    nodes: Vec<Node>,
    /// The unknowns that are new nodes, and those that are branch currents.
    own_nodes: Vec<usize>,
    own_branches: Vec<usize>,
    /// The terminals it joins, and the branch current between each pair, set in
    /// `bind`.
    shorts: Vec<([Node; 2], usize)>,
    /// What it calls its new branch currents, those of `shorts` last.
    branch_names: Vec<String>,
    rows: Vec<Row>,
    /// The equations that have a charge.
    charges: Vec<usize>,
    /// The new nodes that its parameters may have left without any use: see
    /// [`VerilogADevice::idle`].
    maybe_idle: Vec<usize>,
    states: &'static [Quantity],
    /// How many voltages it limits, or 0 where they aren't.
    limits: usize,
    /// How many numbers its kept variables take, and their first values.
    kept: usize,
    first_kept: RefCell<Vec<f64>>,
    /// Whether a DC solution continues from another one, so that it isn't the
    /// first.
    resumed: Cell<bool>,
    uses_time: bool,
    /// Whether the compiler left out some of its noise.
    loses_noise: bool,
    /// The waveform of each `transition`, its value at the time point, how long a
    /// ramp takes at least, and in how many steps up to now an input jumped.
    ramps: RefCell<Vec<Ramps>>,
    ramp_values: RefCell<Vec<f64>>,
    shortest_ramp: Cell<f64>,
    jumps_in_a_row: Cell<usize>,
    /// The input, the output (unknowns) and the time of each `absdelay`.
    delays: Vec<(usize, usize, f64)>,
    instance: RefCell<Instance>,
    seen: RefCell<[Option<Seen>; 2]>,
    /// Which of `seen` was asked about last.
    newer: Cell<usize>,
    /// Whether each unknown is one that a change of [`SETTLED`] is nothing for: a
    /// voltage or a temperature. (An unknown in another unit may be of any size.)
    coarse: Vec<bool>,
    /// How far one of those may be from where the instance was evaluated for it to
    /// answer with the tangent there, and the memory for that answer.
    within: Cell<f64>,
    tangent: RefCell<Evaluation>,
    // The point being solved, for the methods that aren't given it: the analyses
    // ask for a point's linear stamps before they solve it.
    analysis: Cell<Analysis>,
    time: Cell<f64>,
    step: Cell<f64>,
    current_kept: RefCell<Vec<f64>>,
    /// The kept variables after the solution that was approved last.
    next_kept: RefCell<Vec<f64>>,
    /// Why the start of a run failed.
    problem: RefCell<Option<String>>,
}

/// `kinds`, for ever: one copy of each list there is.
fn forever(kinds: Vec<Quantity>) -> &'static [Quantity] {
    static KNOWN: Mutex<Vec<&'static [Quantity]>> = Mutex::new(Vec::new());
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(k) = known.iter().find(|k| **k == kinds) {
        return k;
    }
    let new: &'static [Quantity] = Box::leak(kinds.into_boxed_slice());
    known.push(new);
    new
}

/// A number that differs between names, for a model's random numbers.
fn seed(name: &str) -> u32 {
    // FNV-1a.
    name.bytes().fold(0x811c_9dc5, |h, b| {
        (h ^ u32::from(b)).wrapping_mul(0x0100_0193)
    })
}

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    let fail = |why: String| DeviceError::at(e.line, format!("{}: {why}", e.name));
    let (model_name, card) = b.model(e).ok_or_else(|| fail("no model".into()))?;
    if !b.modules()?.is_module(&card.kind) {
        return Err(fail(format!(
            "model {model_name} is of type {}, not a Verilog-A module",
            card.kind
        )));
    }
    let found = b.modules()?.get(model_name, card)?;
    if let Some(why) = &found.refusal {
        return Err(fail(format!("module {}: {why}", found.module.name)));
    }
    let (limits_itself, loses_noise) = (found.limits_itself, found.loses_noise);
    let model = model(model_name, card, b)?;
    let module = model.module.clone();
    let given = e.card.nodes.len();
    if given > module.terminals {
        return Err(fail(format!(
            "module {} has {} terminals, found {given} nodes",
            module.name, module.terminals
        )));
    }

    let mut x = Extras::new(e, 0);
    let mut circuits = HashSet::new();
    let own = params(&module, &e.card.params, true, |p| match p {
        "m" => Ok(Some("$mfactor")),
        "temp" | "dtemp" => {
            circuits.insert(p.to_owned());
            Ok(None)
        }
        _ => Err(format!("module {} has no parameter {p}", module.name)),
    })
    .map_err(fail)?;
    for (p, _) in &e.card.params {
        if !circuits.contains(p) {
            x.take(p);
        }
    }
    let temperature = b.temperatures(&mut x, None)?.t;
    x.finish()?;

    let setup = |temperature| {
        Instance::new(&model, &own, temperature, given, seed(&e.name))
            .map_err(|e| fail(setup_error(&module, e)))
    };
    let mut instance = setup(temperature)?;

    let n = instance.unknowns();
    let (mut nodes, mut own_nodes, mut own_branches) = (Vec::new(), Vec::new(), Vec::new());
    let mut branch_names = Vec::new();
    for k in 0..n {
        let from = instance.node(k);
        if from < given {
            nodes.push(b.node(&e.card.nodes[from]));
            continue;
        }
        nodes.push(None);
        let node = &module.nodes[from];
        if node.is_flow {
            own_branches.push(k);
            // (Such as `flow(A,B)`. A comma would end the name in a table.)
            let name = node.name.to_lowercase().replace(',', "-");
            branch_names.push(format!("{}:{name}", e.name));
        } else {
            own_nodes.push(k);
        }
    }
    let mut shorts = Vec::new();
    for pair in &instance.shorts {
        let ends = pair.map(|k| k.and_then(|k| b.node(&e.card.nodes[k])));
        // (Nothing to do between two at the same node.)
        if ends[0] != ends[1] {
            shorts.push((ends, usize::MAX));
            let name = |k: Option<usize>| k.map_or("0", |k| module.nodes[k].name.as_str());
            branch_names.push(format!("{}:{}-{}", e.name, name(pair[0]), name(pair[1])));
        }
    }

    let mut rows: Vec<Row> = Vec::new();
    for unknown in 0..n {
        let entries = instance.entries.iter().enumerate();
        let terms = entries.filter(|(_, e)| e[0] == unknown);
        rows.push(Row {
            unknown,
            terms: terms.map(|(k, e)| (k, e[1])).collect(),
        });
    }
    let charges: Vec<usize> = (0..n).filter(|&k| instance.charged[k]).collect();
    let limits = if limits_itself { 0 } else { module.limits };
    let kept = module.kept();
    let mut quantities = vec![Quantity::Charge; charges.len()];
    quantities.resize(charges.len() + kept, Quantity::Kept);
    let uses_time = module.uses_time || module.transitions() > 0;
    if uses_time && quantities.is_empty() {
        // So that no step takes over what another one has evaluated.
        quantities.push(Quantity::Kept);
    }
    let first_kept = instance.first_kept();

    let units = (0..n).map(|k| &module.nodes[instance.node(k)]);
    let coarse = units.map(|n| !n.is_flow && ["V", "K"].contains(&n.units.as_str()));
    let coarse = coarse.collect();
    let maybe_idle = {
        // At voltages that are all different, so that no conductance is 0 by chance.
        let x: Vec<f64> = (0..n).map(|k| 0.1 + 0.01 * k as f64).collect();
        let at = Point {
            x: &x,
            kept: &first_kept,
            ..Point::default()
        };
        let mut e = Evaluation::default();
        instance.eval(&at, &Request::new(Analysis::TranStart), &mut e);
        let own = own_nodes.iter().copied();
        own.filter(|&k| is_idle(k, &instance.entries, &e)).collect()
    };

    // A delay is a number that the model computes, and is known once it has.
    let mut delays = Vec::new();
    if !module.delays.is_empty() {
        let mut e = Evaluation::default();
        let at = Point {
            x: &vec![0.0; n],
            kept: &first_kept,
            ..Point::default()
        };
        instance.eval(&at, &Request::new(Analysis::TranOp), &mut e);
        for d in &module.delays {
            let slot = |k: u32| instance.slot(k as usize);
            let (Some(input), Some(output)) = (slot(d.input), slot(d.output)) else {
                return Err(fail("an absdelay has no unknown".into()));
            };
            delays.push((input, output, instance.number(d.delay_offset)));
        }
    }
    Ok(Box::new(VerilogADevice {
        name: e.name.clone(),
        line: e.line,
        nodes,
        own_nodes,
        own_branches,
        shorts,
        branch_names,
        rows,
        charges,
        maybe_idle,
        states: forever(quantities),
        limits,
        kept,
        current_kept: RefCell::new(first_kept.clone()),
        next_kept: RefCell::new(first_kept.clone()),
        first_kept: RefCell::new(first_kept),
        resumed: Cell::new(false),
        uses_time,
        loses_noise,
        ramps: RefCell::new(vec![Ramps::default(); module.transitions()]),
        ramp_values: RefCell::new(Vec::new()),
        shortest_ramp: Cell::new(0.0),
        jumps_in_a_row: Cell::new(0),
        delays,
        instance: RefCell::new(instance),
        seen: RefCell::new([None, None]),
        newer: Cell::new(0),
        coarse,
        within: Cell::new(0.0),
        tangent: RefCell::default(),
        analysis: Cell::new(Analysis::Dc),
        time: Cell::new(0.0),
        step: Cell::new(0.0),
        problem: RefCell::new(None),
    }))
}

/// Whether nothing depends on unknown `k`, nor its equation on anything.
fn is_idle(k: usize, entries: &[[usize; 2]], e: &Evaluation) -> bool {
    let mut of_k = entries.iter().enumerate().filter(|(_, e)| e.contains(&k));
    e.f[k] == 0.0 && e.q[k] == 0.0 && of_k.all(|(j, _)| e.g[j] == 0.0 && e.c[j] == 0.0)
}

impl VerilogADevice {
    /// The nodes that the device's equations at `e` say nothing about, and that
    /// play no part in them: a body resistance's, in a model that it is switched off
    /// in, but not collapsed. Any voltage solves the equation 0 = 0, so they get
    /// one: where they are.
    fn idle<'a>(&'a self, e: &'a Evaluation) -> impl Iterator<Item = usize> + 'a {
        let maybe = self.maybe_idle.iter().copied();
        maybe.filter(|&k| is_idle(k, &self.instance.borrow().entries, e))
    }

    /// The unknowns of the instance in solution `x`.
    fn unknowns_at(&self, x: &[f64]) -> Vec<f64> {
        let v = |n: &Node| n.map_or(0.0, |i| x[i]);
        self.nodes.iter().map(v).collect()
    }

    /// Evaluation points `eval` in their parts: the unknowns, the limited
    /// voltages and the kept variables.
    fn parts<'a>(&self, eval: &'a [f64]) -> (&'a [f64], &'a [f64], &'a [f64]) {
        let (x, rest) = eval.split_at(self.nodes.len());
        let (limits, kept) = rest.split_at(self.limits);
        (x, limits, kept)
    }

    /// What tells one point from another, but for the limited voltages.
    fn key<'a>(&'a self, x: &'a [f64], kept: &'a [f64]) -> impl Iterator<Item = u64> + 'a {
        let time = self.uses_time.then(|| [self.time.get(), self.step.get()]);
        let numbers = x.iter().chain(kept).copied().map(f64::to_bits);
        let ramps = self.ramp_values.borrow();
        let ramps = (0..ramps.len()).map(move |k| ramps[k].to_bits());
        numbers
            .chain(time.into_iter().flatten().map(f64::to_bits))
            .chain(ramps)
    }

    /// Evaluate the instance, and keep the result in place of the older of the
    /// two that are kept.
    fn evaluate(
        &self,
        analysis: Analysis,
        (x, limits, kept): (&[f64], &[f64], &[f64]),
        limiting: Option<Limiting>,
        starts: bool,
    ) {
        let at = Point {
            x,
            limits,
            kept,
            ramps: &self.ramp_values.borrow(),
            time: self.time.get(),
            step: self.step.get(),
        };
        let request = Request {
            analysis,
            limiting: limiting.filter(|_| self.limits > 0),
            starts,
            continues: self.resumed.get(),
        };
        let k = 1 - self.newer.get();
        let slot = &mut self.seen.borrow_mut()[k];
        let mut e = slot.take().map_or_else(Evaluation::default, |s| s.e);
        self.instance.borrow_mut().eval(&at, &request, &mut e);
        let limited = e.limited || limiting == Some(Limiting::Replay);
        *slot = Some(Seen {
            at: self.key(x, kept).collect(),
            limits: match self.limits {
                0 => Vec::new(),
                _ => e.limits.iter().map(|v| v.to_bits()).collect(),
            },
            analysis,
            exact: self.limits == 0 || !limited,
            e,
        });
        self.newer.set(k);
    }

    /// What `then` makes of the equations at unknowns `x`: linearized where the
    /// limited voltages are `limits`, or without those as they are.
    fn at<R>(
        &self,
        analysis: Analysis,
        x: &[f64],
        limits: Option<&[f64]>,
        kept: &[f64],
        then: impl FnOnce(&Evaluation) -> R,
    ) -> R {
        let is_it = |k: &usize| {
            self.seen.borrow()[*k].as_ref().is_some_and(|s| {
                let limits_agree = match limits {
                    None => s.exact,
                    Some(l) => l.iter().map(|v| v.to_bits()).eq(s.limits.iter().copied()),
                };
                limits_agree && s.analysis == analysis && self.key(x, kept).eq(s.at.iter().copied())
            })
        };
        let newer = self.newer.get();
        match [newer, 1 - newer].iter().find(|k| is_it(k)) {
            Some(k) => self.newer.set(*k),
            None => {
                if self.follow(analysis, x, limits, kept) {
                    return then(&self.tangent.borrow());
                }
                let (limits, mode) = match limits {
                    None => (&[][..], Limiting::Pass),
                    Some(l) => (l, Limiting::Replay),
                };
                self.evaluate(analysis, (x, limits, kept), Some(mode), false);
            }
        }
        let seen = self.seen.borrow();
        then(&seen[self.newer.get()].as_ref().expect("it was evaluated").e)
    }

    /// Whether unknowns `x` are close to `at`.
    fn is_near(&self, at: impl Iterator<Item = f64>, x: &[f64], within: f64) -> bool {
        let mut all = at.zip(x).zip(&self.coarse);
        all.all(|((a, b), coarse)| {
            (*coarse && (a - b).abs() <= within) || crate::device::same(&[a], &[*b])
        })
    }

    /// Set `tangent` to the equations at `x` as they are by the tangent at a point
    /// close by, if that is allowed and there is one. `limits` are the limited
    /// voltages to linearize them at, as for [`VerilogADevice::at`].
    ///
    /// A step may be so short that a charge changes by less than its tangents at
    /// two points close by disagree. So linearizing and accepting both follow the
    /// same one. Where the equations depend on the time, no tangent holds in the
    /// next step, and none is followed.
    fn follow(&self, analysis: Analysis, x: &[f64], limits: Option<&[f64]>, kept: &[f64]) -> bool {
        let within = self.within.get();
        if within == 0.0 || self.uses_time {
            return false;
        }
        let n = x.len();
        let seen = self.seen.borrow();
        let near = |s: &&Seen| {
            let at = s.at[..n].iter().map(|v| f64::from_bits(*v));
            let mut limited = limits.into_iter().flatten().zip(&s.limits);
            s.exact
                && s.analysis == analysis
                && limited.all(|(a, b)| (a - f64::from_bits(*b)).abs() <= within)
                && self.key(x, kept).skip(n).eq(s.at[n..].iter().copied())
                && self.is_near(at, x, within)
        };
        let newer = self.newer.get();
        let Some(s) = [newer, 1 - newer]
            .iter()
            .filter_map(|k| seen[*k].as_ref())
            .find(near)
        else {
            return false;
        };
        let mut t = self.tangent.borrow_mut();
        t.clone_from(&s.e);
        for row in &self.rows {
            for &(k, col) in &row.terms {
                let moved = x[col] - f64::from_bits(s.at[col]);
                t.f[row.unknown] += t.g[k] * moved;
                t.q[row.unknown] += t.c[k] * moved;
            }
        }
        true
    }

    /// The linearization at evaluation points `eval`.
    fn linearized<R>(&self, eval: &[f64], then: impl FnOnce(&[f64], &Evaluation) -> R) -> R {
        let (x, limits, kept) = self.parts(eval);
        self.at(self.analysis.get(), x, Some(limits), kept, |e| then(x, e))
    }

    /// The equations as they are at solution `x`.
    fn exact<R>(
        &self,
        analysis: Analysis,
        x: &[f64],
        then: impl FnOnce(&[f64], &Evaluation) -> R,
    ) -> R {
        let x = self.unknowns_at(x);
        let kept = self.current_kept.borrow();
        self.at(analysis, &x, None, &kept, |e| then(&x, e))
    }

    fn keep(&self, kept: &[f64]) {
        self.current_kept.borrow_mut().copy_from_slice(kept);
    }

    fn set_point(&self, analysis: Analysis, time: f64, step: f64) {
        self.analysis.set(analysis);
        self.time.set(time);
        self.step.set(step);
        let mut values = self.ramp_values.borrow_mut();
        values.clear();
        if analysis == Analysis::Tran {
            // (The step starts at `time - step` but for rounding.)
            let last = time - 0.5 * step;
            values.extend(self.ramps.borrow_mut().iter_mut().map(|r| {
                r.go_back(last);
                r.value(time)
            }));
        }
    }

    fn start_step(&self, step: &Step) {
        self.shortest_ramp.set(1e-3 * step.tran.tstep);
        self.set_point(Analysis::Tran, step.t, step.h);
    }

    /// The solution with what each `transition` asks for there, `asked`, stands:
    /// record the inputs that jumped. Returns the corners of the new ramps.
    fn record_ramps(&self, asked: &[ramps::Request]) -> Result<Vec<f64>, DeviceError> {
        /// An input that jumps at this many steps in a row doesn't jump, but
        /// moves. (Each jump is located by itself, with steps of an ordinary
        /// length between them.)
        const MOVES: usize = 20;
        let mut ramps = self.ramps.borrow_mut();
        if self.analysis.get() != Analysis::Tran {
            *ramps = asked.iter().map(|r| Ramps::new(r.input)).collect();
            self.jumps_in_a_row.set(0);
            return Ok(Vec::new());
        }
        let now = self.time.get();
        let mut corners = Vec::new();
        for (r, new) in ramps.iter_mut().zip(asked) {
            if new.input != r.input() {
                corners.extend(r.jump(now, new, self.shortest_ramp.get()));
            }
        }
        if corners.is_empty() {
            self.jumps_in_a_row.set(0);
        } else {
            self.jumps_in_a_row.set(self.jumps_in_a_row.get() + 1);
        }
        if self.jumps_in_a_row.get() == MOVES {
            return Err(self.error(&format!(
                "the input of a transition changes continuously at t = {now:e}, and it has to be \
                 constant between jumps. Use slew or a filter for a signal like that"
            )));
        }
        corners.retain(|t| *t > now);
        Ok(corners)
    }

    /// Stamp `scale` times equation `row`'s part with value `f` and derivatives
    /// `g`, linearized at `x`, and `rest` more on its left-hand side.
    fn stamp(
        &self,
        sys: &mut System,
        row: &Row,
        x: &[f64],
        (f, g, limit): (&[f64], &[f64], &[f64]),
        (scale, rest): (f64, f64),
    ) {
        let equation = self.nodes[row.unknown];
        let terms: Vec<(Node, f64)> = row
            .terms
            .iter()
            .map(|&(k, col)| (self.nodes[col], scale * g[k]))
            .collect();
        sys.add_group(equation, &terms);
        let tangent: f64 = row.terms.iter().map(|&(k, col)| g[k] * x[col]).sum();
        let k = row.unknown;
        sys.add_rhs(equation, scale * (tangent - f[k] + limit[k]) - rest);
    }

    /// How much an equation with derivatives `g` moves when each unknown moves by
    /// one relative unit. A model rounds inside too, where numbers can be large
    /// that cancel at its ends (a depletion charge at no voltage is what is left of
    /// two of its size at the built-in potential), so no unknown counts for less
    /// than a size that is ordinary for a model's numbers. That allows for as
    /// much as moving a node by 0.4 pV would do.
    fn rounding(&self, row: &Row, g: &[f64], x: &[f64]) -> f64 {
        const VOLTS: f64 = 100.0;
        const AMPS: f64 = 0.1;
        let part = |&(k, col): &(usize, usize)| {
            let least = if self.own_branches.contains(&col) {
                AMPS
            } else {
                VOLTS
            };
            g[k].abs() * x[col].abs().max(least)
        };
        row.terms.iter().map(part).sum()
    }

    fn short_stamps(&self, out: &mut Vec<Lin>) {
        out.extend(self.shorts.iter().map(|&([pos, neg], k)| Lin::Branch {
            pos,
            neg,
            k,
            ohms: 0.0,
            volts: 0.0,
        }));
    }

    /// `out = value` or, at DC, `out = in`, for each delay.
    fn delay_stamps(&self, value: impl Fn(usize) -> Option<f64>, out: &mut Vec<Lin>) {
        for (j, &(input, output, _)) in self.delays.iter().enumerate() {
            let row = self.nodes[output];
            let past = value(j);
            let from = match past {
                Some(_) => (None, 0.0),
                None => (self.nodes[input], -1.0),
            };
            out.push(Lin::Terms {
                row,
                terms: [(row, 1.0), from],
                rhs: past.unwrap_or(0.0),
            });
        }
    }

    fn error(&self, why: &str) -> DeviceError {
        DeviceError::at(self.line, format!("{}: {why}", self.name))
    }
}

impl Device for VerilogADevice {
    fn unknowns(&self) -> Unknowns {
        let instance = self.instance.borrow();
        let module = &instance.model.module;
        let internal = self.own_nodes.iter().map(|&k| {
            let node = &module.nodes[instance.node(k)].name;
            format!("the internal node {node} of {}", self.name)
        });
        Unknowns {
            internal: internal.collect(),
            branches: self.branch_names.clone(),
        }
    }

    fn bind(&mut self, b: &Bind) -> Result<(), DeviceError> {
        for (&k, &node) in self.own_nodes.iter().zip(b.internal) {
            self.nodes[k] = Some(node);
        }
        let (own, shorts) = b.branches.split_at(self.own_branches.len());
        for (&k, &branch) in self.own_branches.iter().zip(own) {
            self.nodes[k] = Some(branch);
        }
        for ((_, k), &branch) in self.shorts.iter_mut().zip(shorts) {
            *k = branch;
        }
        Ok(())
    }

    fn dc_linear(&self, dc: &Dc, out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        let analysis = match dc.mode {
            DcMode::Op => Analysis::Dc,
            DcMode::TranOp => Analysis::TranOp,
        };
        self.set_point(analysis, 0.0, 0.0);
        self.keep(&self.first_kept.borrow());
        self.short_stamps(out);
        self.delay_stamps(|_| None, out);
        Ok(())
    }

    fn nonlinear(&self) -> Option<&dyn Nonlinear> {
        Some(self)
    }

    fn load_ac(&self, sys: &mut System, a: &Ac) {
        self.set_point(Analysis::Ac, 0.0, 0.0);
        self.keep(&self.next_kept.borrow());
        for &([pos, neg], k) in &self.shorts {
            ac::branch(sys, a.n, pos, neg, k);
        }
        let im = |x: Node| ac::im(a.n, x);
        self.exact(Analysis::Ac, a.x_op, |_, e| {
            for row in &self.rows {
                let equation = self.nodes[row.unknown];
                let terms = |g: &[f64], scale: f64, half: &dyn Fn(Node) -> Node| -> Vec<_> {
                    let term = |&(k, col): &(usize, usize)| (half(self.nodes[col]), scale * g[k]);
                    row.terms.iter().map(term).collect()
                };
                let same = |x: Node| x;
                sys.add_group(equation, &terms(&e.g, 1.0, &same));
                sys.add_group(im(equation), &terms(&e.g, 1.0, &im));
                sys.add_group(equation, &terms(&e.c, -a.omega, &im));
                sys.add_group(im(equation), &terms(&e.c, a.omega, &same));
            }
            for node in self.idle(e).map(|k| self.nodes[k]) {
                sys.add(node, node, 1.0);
                sys.add(im(node), im(node), 1.0);
            }
        });
        for &(input, output, delay) in &self.delays {
            // out = in exp(-j omega delay)
            let (input, output) = (self.nodes[input], self.nodes[output]);
            let (sin, cos) = (a.omega * delay).sin_cos();
            sys.add_group(output, &[(output, 1.0), (input, -cos), (im(input), -sin)]);
            let row = [(im(output), 1.0), (im(input), -cos), (input, sin)];
            sys.add_group(im(output), &row);
        }
    }

    fn noise(&self, a: &Ac) -> Option<Vec<NoiseSource>> {
        if self.loses_noise {
            return None;
        }
        self.set_point(Analysis::Noise, 0.0, 0.0);
        let x = self.unknowns_at(a.x_op);
        let kept = self.next_kept.borrow();
        self.evaluate(
            Analysis::Noise,
            (&x, &[], &kept),
            Some(Limiting::Pass),
            false,
        );
        let frequency = a.omega / std::f64::consts::TAU;
        let sources = self.instance.borrow_mut().noise(frequency);
        let node = |k: Option<usize>| k.and_then(|k| self.nodes[k]);
        let source = |([p, q], density): ([Option<usize>; 2], f64)| NoiseSource {
            a: node(p),
            b: node(q),
            density: density.abs(),
        };
        Some(sources.into_iter().map(source).collect())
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
        self.start_step(step);
        self.short_stamps(out);
        Ok(())
    }

    fn reactive(&self) -> Option<&dyn Reactive> {
        (!self.states.is_empty()).then_some(self)
    }

    fn uic_unknowns(&self, x: &mut [f64]) {
        self.set_point(Analysis::TranOp, 0.0, 0.0);
        self.keep(&self.first_kept.borrow());
        *self.problem.borrow_mut() = self.settle(x).err();
    }

    fn delayed(&self) -> Option<&dyn Delayed> {
        (!self.delays.is_empty()).then_some(self)
    }
}

impl VerilogADevice {
    /// Set the instance's own unknowns in `x`, with its terminals where they are:
    /// a branch current that something integrates to 0, and the others to where
    /// their static equations hold (so that a node behind a resistor is at the
    /// resistor's other end, and an `idt` at its initial value).
    fn settle(&self, x: &mut [f64]) -> Result<(), String> {
        /// To hold a node that nothing else does.
        const HOLD: f64 = 1e-12;
        const ITERATIONS: usize = 200;
        let held = |k: &usize| !self.charges.contains(k);
        let own = self.own_nodes.iter();
        let own: Vec<usize> = own
            .chain(self.own_branches.iter().filter(|k| held(k)))
            .copied()
            .collect();
        if own.is_empty() {
            return Ok(());
        }
        for _ in 0..ITERATIONS {
            let mut sys = System::new(own.len());
            self.exact(Analysis::TranOp, x, |at, e| {
                for (r, &k) in own.iter().enumerate() {
                    for &(entry, col) in &self.rows[k].terms {
                        let col = own.iter().position(|o| *o == col);
                        sys.add(Some(r), col, e.g[entry]);
                    }
                    sys.add(Some(r), Some(r), HOLD);
                    sys.add_rhs(Some(r), -e.f[k] - HOLD * at[k]);
                }
            });
            let steps = spice_mna::solve_unverified(&sys)
                .map_err(|e| format!("its initial state can't be found: {e}"))?;
            let mut settled = true;
            for (&k, step) in own.iter().zip(&steps) {
                let at = &mut x[self.nodes[k].expect("its own unknowns aren't ground")];
                *at += step.clamp(-1.0, 1.0);
                settled &= step.abs() <= 1e-9 * at.abs() + 1e-12;
            }
            if settled {
                return Ok(());
            }
        }
        Err("its initial state can't be found".into())
    }
}

/// Evaluation points: see [`VerilogADevice::parts`].
impl Nonlinear for VerilogADevice {
    fn eval_points(&self) -> usize {
        self.nodes.len() + self.limits + self.kept
    }

    fn dc_start(&self, eval: &mut [f64]) {
        let n = self.nodes.len();
        let kept = self.first_kept.borrow().clone();
        self.keep(&kept);
        eval[..n].fill(0.0);
        if self.limits > 0 {
            let x = vec![0.0; n];
            let last = vec![0.0; self.limits];
            let analysis = self.analysis.get();
            self.evaluate(analysis, (&x, &last, &kept), Some(Limiting::Limit), true);
            let seen = self.seen.borrow();
            let e = &seen[self.newer.get()].as_ref().expect("just made").e;
            eval[n..n + self.limits].copy_from_slice(&e.limits);
        }
        eval[n + self.limits..].copy_from_slice(&kept);
    }

    fn eval_from(&self, x: &[f64], hist: &[History], eval: &mut [f64]) {
        let first = self.charges.len();
        let kept: Vec<f64> = hist[first..first + self.kept].iter().map(|h| h.y).collect();
        self.start_from(x, &kept, eval);
    }

    fn uic_start(&self, x: &[f64], _: &[History], eval: &mut [f64]) {
        self.start_from(x, &self.first_kept.borrow().clone(), eval);
    }

    fn uic_started(&self, hist: &[History], eval: &mut [f64]) {
        let kept = &mut eval[self.nodes.len() + self.limits..];
        for (v, h) in kept.iter_mut().zip(&hist[self.charges.len()..]) {
            *v = h.y;
        }
    }

    fn limit(&self, x: &[f64], eval: &mut [f64]) -> bool {
        let new = self.unknowns_at(x);
        let n = new.len();
        let mut limited = false;
        if self.limits > 0 {
            let (_, last, kept) = self.parts(eval);
            self.keep(kept);
            let analysis = self.analysis.get();
            self.evaluate(analysis, (&new, last, kept), Some(Limiting::Limit), false);
            let seen = self.seen.borrow();
            let e = &seen[self.newer.get()].as_ref().expect("just made").e;
            eval[n..n + self.limits].copy_from_slice(&e.limits);
            limited = e.limited;
        }
        eval[..n].copy_from_slice(&new);
        limited
    }

    fn settled(&self, at: &[f64], now: &[f64]) -> bool {
        // The kept variables are bits, not always numbers.
        let ((x0, limits0, kept0), (x, limits, kept)) = (self.parts(at), self.parts(now));
        let mut limits = limits0.iter().zip(limits);
        let mut kept = kept0.iter().zip(kept);
        self.is_near(x0.iter().copied(), x, SETTLED)
            && limits.all(|(a, b)| (a - b).abs() <= SETTLED)
            && kept.all(|(a, b)| a.to_bits() == b.to_bits())
    }

    fn moves(&self, x: &[f64], eval: &mut [f64]) -> bool {
        let new = self.unknowns_at(x);
        let (at, limits, _) = self.parts(eval);
        let near = self.is_near(at.iter().copied(), &new, SETTLED);
        // (What was limited there may go on from there.)
        let was_exact = || {
            let is_it = |s: &Seen| {
                s.exact
                    && s.at.iter().zip(at).all(|(a, b)| *a == b.to_bits())
                    && s.limits.iter().zip(limits).all(|(a, b)| *a == b.to_bits())
            };
            self.seen.borrow().iter().flatten().any(is_it)
        };
        if near && (self.limits == 0 || was_exact()) {
            return false;
        }
        let old = eval.to_vec();
        if self.limit(x, eval) || !self.settled(&old, eval) {
            return true;
        }
        eval.copy_from_slice(&old);
        false
    }

    fn allow_tangents(&self, volts: f64) {
        self.within.set(volts);
    }

    fn load(&self, sys: &mut System, eval: &[f64]) {
        self.keep(self.parts(eval).2);
        self.linearized(eval, |x, e| {
            for row in &self.rows {
                self.stamp(sys, row, x, (&e.f, &e.g, &e.limit_f), (1.0, 0.0));
            }
            for k in self.idle(e) {
                sys.add(self.nodes[k], self.nodes[k], 1.0);
                sys.add_rhs(self.nodes[k], x[k]);
            }
        });
    }

    fn currents(&self, x: &[f64], add: &mut dyn FnMut(Node, f64, f64)) {
        self.exact(self.analysis.get(), x, |x, e| {
            for row in &self.rows {
                let k = row.unknown;
                add(self.nodes[k], e.f[k], self.rounding(row, &e.g, x));
            }
        });
    }

    fn load_charges(&self, sys: &mut System, eval: &[f64], step: &Step, hist: &[History]) {
        self.linearized(eval, |x, e| {
            for (&k, h) in self.charges.iter().zip(hist) {
                let (a, c) = step.derivative(h);
                self.stamp(sys, &self.rows[k], x, (&e.q, &e.c, &e.limit_q), (a, c));
            }
        });
    }

    fn charge_currents(
        &self,
        x: &[f64],
        step: &Step,
        hist: &[History],
        add: &mut dyn FnMut(Node, f64, f64),
    ) {
        self.exact(self.analysis.get(), x, |x, e| {
            for (&k, h) in self.charges.iter().zip(hist) {
                let (a, c) = step.derivative(h);
                let rounding = a * (self.rounding(&self.rows[k], &e.c, x) + e.q[k].abs());
                add(self.nodes[k], a * e.q[k] + c, rounding);
            }
        });
    }

    fn discrete_change(&self, _: &[f64], end: &[f64]) -> bool {
        let ramps = self.ramps.borrow();
        if ramps.is_empty() {
            return false;
        }
        let (x, _, kept) = self.parts(end);
        self.at(Analysis::Tran, x, None, kept, |e| {
            let mut both = ramps.iter().zip(&e.ramps);
            both.any(|(r, new)| r.input() != new.input)
        })
    }

    fn accept(&self, eval: &[f64], hist: &mut [History]) {
        let (x, _, kept) = self.parts(eval);
        self.at(self.analysis.get(), x, None, kept, |e| {
            for (h, y) in hist[self.charges.len()..].iter_mut().zip(&e.kept) {
                h.y = *y;
            }
        });
    }

    fn resume(&self, eval: &mut [f64], first: bool) {
        if self.kept == 0 {
            return;
        }
        let (x, _, kept) = self.parts(eval);
        // As it was evaluated there: `initial_step` holds at the first point only.
        self.resumed.set(!first);
        let new = self.at(Analysis::Dc, x, None, kept, |e| e.kept.clone());
        self.resumed.set(true);
        *self.seen.borrow_mut() = [None, None];
        let first = self.nodes.len() + self.limits;
        eval[first..].copy_from_slice(&new);
        self.keep(&new);
        *self.first_kept.borrow_mut() = new;
    }

    fn approve(&self, eval: &[f64]) -> Result<Approval, DeviceError> {
        if let Some(why) = self.problem.take() {
            return Err(self.error(&why));
        }
        let (x, _, kept) = self.parts(eval);
        let analysis = self.analysis.get();
        let when = match analysis {
            Analysis::Tran => format!(" at t = {:e}", self.time.get()),
            _ => String::new(),
        };
        let (stopped, wrote, bound, asked) = self.at(analysis, x, None, kept, |e| {
            self.next_kept.borrow_mut().copy_from_slice(&e.kept);
            (e.stopped.clone(), e.wrote, e.bound_step, e.ramps.clone())
        });
        if let Some(why) = stopped {
            return Err(self.error(&format!("{why}{when}")));
        }
        if wrote {
            // Once more, for the messages.
            let at = Point {
                x,
                limits: &[],
                kept,
                ramps: &self.ramp_values.borrow(),
                time: self.time.get(),
                step: self.step.get(),
            };
            let request = Request {
                continues: self.resumed.get(),
                ..Request::new(analysis)
            };
            let mut instance = self.instance.borrow_mut();
            for m in instance.eval(&at, &request, &mut Evaluation::default()) {
                eprintln!("{}{when}: {}", self.name, m.text.trim_end());
            }
        }
        for (d, (_, _, delay)) in self
            .instance
            .borrow()
            .model
            .module
            .delays
            .iter()
            .zip(&self.delays)
        {
            let now = self.instance.borrow().number(d.delay_offset);
            if now.to_bits() != delay.to_bits() {
                return Err(self.error(&format!(
                    "the delay of an absdelay changes from {delay:e} to {now:e}{when}, which is \
                     not supported"
                )));
            }
        }
        Ok(Approval {
            // (A bound of 0 or less is none.)
            longest_step: if bound > 0.0 { bound } else { f64::INFINITY },
            breakpoints: self.record_ramps(&asked)?,
        })
    }
}

impl VerilogADevice {
    fn start_from(&self, x: &[f64], kept: &[f64], eval: &mut [f64]) {
        let n = self.nodes.len();
        let x = self.unknowns_at(x);
        self.keep(kept);
        eval[..n].copy_from_slice(&x);
        if self.limits > 0 {
            self.at(self.analysis.get(), &x, None, kept, |e| {
                eval[n..n + self.limits].copy_from_slice(&e.limits);
            });
        }
        eval[n + self.limits..].copy_from_slice(kept);
    }
}

impl VerilogADevice {
    /// The analysis that the charges are for.
    fn charging(&self) -> Analysis {
        match self.analysis.get() {
            Analysis::TranOp => Analysis::TranStart,
            _ => Analysis::Tran,
        }
    }
}

impl Reactive for VerilogADevice {
    fn states(&self) -> &'static [Quantity] {
        self.states
    }

    fn state(&self, j: usize, x: &[f64]) -> f64 {
        match self.charges.get(j) {
            Some(&k) => self.exact(self.charging(), x, |_, e| e.q[k]),
            None => 0.0,
        }
    }

    fn all_states(&self, x: &[f64], out: &mut Vec<f64>) {
        let end = out.len() + self.states.len();
        if !self.charges.is_empty() {
            self.exact(self.charging(), x, |_, e| {
                out.extend(self.charges.iter().map(|&k| e.q[k]));
            });
        }
        out.resize(end, 0.0);
    }

    fn capacitances(&self, x: &[f64], out: &mut Vec<f64>) {
        let end = out.len() + self.states.len();
        self.exact(self.charging(), x, |_, e| {
            let instance = self.instance.borrow();
            out.extend(self.charges.iter().map(|&row| {
                let entries = instance.entries.iter().zip(&e.c);
                let of_row =
                    entries.filter(|([r, c], _)| *r == row && self.coarse.get(*c) == Some(&true));
                of_row.map(|(_, c)| c.abs()).sum::<f64>()
            }));
        });
        out.resize(end, 0.0);
    }

    fn tran_accept(&self, x: &[f64], step: &Step, hist: &mut [History]) {
        self.exact(Analysis::Tran, x, |_, e| {
            for (&k, h) in self.charges.iter().zip(hist) {
                *h = step.advance(h, e.q[k]);
            }
        });
    }
}

impl Delayed for VerilogADevice {
    fn delay(&self) -> f64 {
        let delays = self.delays.iter().map(|d| d.2).filter(|d| *d > 0.0);
        delays.reduce(f64::min).unwrap_or(0.0)
    }

    fn longer_delays(&self) -> Vec<f64> {
        let shortest = self.delay();
        let delays = self.delays.iter().map(|d| d.2);
        delays.filter(|d| *d > shortest).collect()
    }

    fn record(&self, x: &[f64], out: &mut Vec<f64>) {
        let value = |d: &(usize, usize, f64)| self.nodes[d.0].map_or(0.0, |i| x[i]);
        out.extend(self.delays.iter().map(value));
    }

    fn tran_delayed(
        &self,
        step: &Step,
        past: &Past,
        out: &mut Vec<Lin>,
    ) -> Result<(), DeviceError> {
        self.start_step(step);
        self.short_stamps(out);
        self.delay_stamps(
            |j| {
                let delay = self.delays[j].2;
                (delay > 0.0).then(|| past.value(step.t - delay, j))
            },
            out,
        );
        Ok(())
    }
}
