//! Compiled models: what the compiler made of a file, loaded, and its modules
//! as safe values. Every call into compiled code is here.
//!
//! The memory of a model or an instance is a block of bytes that only the
//! compiled code knows the layout of. Its descriptor says where in it a few
//! things are.
//!
//! What this trusts: that the compiler writes what its interface says. Counts and
//! offsets are taken from the descriptor as they are.

use super::ffi::{self, Descriptor, SimInfo, SimParams};
use super::limits::{self, Limiting};
use super::ramps;
use std::cell::RefCell;
use std::ffi::{c_char, c_void, CString};
use std::path::Path;
use std::ptr;
use std::rc::Rc;

/// A file's modules.
pub struct Library {
    pub modules: Vec<Rc<Module>>,
}

/// A node of a module: one of its terminals, or an unknown of its own.
pub struct ModuleNode {
    pub name: String,
    /// Whether it is the current of a branch. Its equation is then the
    /// branch's voltage.
    pub is_flow: bool,
    /// The unit of the unknown.
    pub units: String,
}

/// A parameter.
pub struct Param {
    /// Its name, then its other names.
    pub names: Vec<String>,
    /// Whether an instance can have its own.
    pub of_instance: bool,
    pub kind: ParamKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamKind {
    Real,
    Integer,
    /// A string, or an array: a netlist has no way to give it.
    Other,
}

/// Where a 32-bit part of a variable that the model keeps from one time point to
/// the next is in an instance: its value at the last one, and the new one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Kept {
    accepted: usize,
    pending: usize,
}

pub struct Module {
    pub name: String,
    pub terminals: usize,
    pub nodes: Vec<ModuleNode>,
    pub params: Vec<Param>,
    /// Whether its equations depend on the time or the length of the step.
    pub uses_time: bool,
    /// How many voltages it limits.
    pub limits: usize,
    pub delays: Vec<ffi::DelayInfo>,
    transitions: Vec<ffi::TransitionInfo>,
    /// The nodes of each noise current.
    noise: Vec<[Option<usize>; 2]>,
    kept: Vec<Kept>,
    /// Whether the compiler left a noise source out (see [`loses_noise`]).
    pub loses_noise: bool,
    d: &'static Descriptor,
}

/// A failure to set up a model or an instance.
#[derive(Debug)]
pub enum SetupError {
    /// The parameter with this index is out of its range.
    OutOfRange(usize),
    Other(String),
}

// ------------------------------------------------------------- messages

/// A message that a model wrote, such as with `$strobe`.
pub struct Message {
    pub level: u32,
    pub text: String,
}

thread_local! {
    static MESSAGES: RefCell<Vec<Message>> = const { RefCell::new(Vec::new()) };
}

unsafe extern "C" fn log(_: *mut c_void, text: *const c_char, level: u32) {
    let text = ffi::text(text);
    let level = level & ffi::LOG_LEVEL;
    MESSAGES.with_borrow_mut(|m| m.push(Message { level, text }));
}

fn take_messages() -> Vec<Message> {
    MESSAGES.take()
}

/// What a model's fatal messages say, or any if none is.
fn reason(messages: &[Message]) -> Option<String> {
    let of = |least: u32| -> Vec<&str> {
        let bad = messages.iter().filter(|m| m.level >= least);
        bad.map(|m| m.text.trim()).collect()
    };
    let texts = [of(ffi::LOG_FATAL), of(ffi::LOG_ERROR)];
    let found = texts.iter().find(|t| !t.is_empty())?;
    Some(found.join("; "))
}

// ---------------------------------------------------------- the simulator

/// The settings of the simulator that a model can ask for with `$simparam`.
pub struct Settings {
    _names: Vec<CString>,
    /// Null at the end.
    pointers: Vec<*const c_char>,
    values: Vec<f64>,
}

impl Settings {
    /// With `gmin` in S and `tnom` in °C, as models expect it.
    pub fn new(gmin: f64, tnom: f64) -> Settings {
        let all = [
            (c"gmin", gmin),
            (c"tnom", tnom),
            (c"scale", 1.0),
            (c"sourceScaleFactor", 1.0),
        ];
        let names: Vec<CString> = all.iter().map(|(n, _)| (*n).to_owned()).collect();
        let mut pointers: Vec<_> = names.iter().map(|n| n.as_ptr()).collect();
        pointers.push(ptr::null());
        Settings {
            _names: names,
            pointers,
            values: all.map(|(_, v)| v).to_vec(),
        }
    }

    fn params(&self) -> SimParams {
        let none = &self.pointers[self.values.len()];
        SimParams {
            names: self.pointers.as_ptr(),
            values: self.values.as_ptr(),
            string_names: none,
            string_values: none,
        }
    }
}

// --------------------------------------------------------------- memory

/// A model's or an instance's memory, aligned for any number.
struct Memory {
    blocks: Vec<u128>,
}

impl Memory {
    fn new(bytes: u32) -> Memory {
        // (Never empty, so that it has an address.)
        Memory {
            blocks: vec![0; (bytes as usize).div_ceil(16) + 1],
        }
    }

    fn pointer(&mut self) -> *mut c_void {
        self.blocks.as_mut_ptr().cast()
    }

    /// The value of type `T` at `offset`: plain data, any bits of which are
    /// valid.
    fn read<T: Plain>(&self, offset: usize) -> T {
        assert!(offset + size_of::<T>() <= self.blocks.len() * 16);
        // SAFETY: it is inside the memory, which is initialized.
        unsafe {
            let at = self.blocks.as_ptr().cast::<u8>().add(offset);
            at.cast::<T>().read_unaligned()
        }
    }

    fn write<T: Plain>(&mut self, offset: usize, v: T) {
        assert!(offset + size_of::<T>() <= self.blocks.len() * 16);
        // SAFETY: as for `read`.
        unsafe {
            let at = self.blocks.as_mut_ptr().cast::<u8>().add(offset);
            at.cast::<T>().write_unaligned(v);
        }
    }
}

/// A number, any bits of which are a value.
trait Plain: Copy {}
impl Plain for u8 {}
impl Plain for u32 {}
impl Plain for f64 {}

// --------------------------------------------------------------- loading

fn node(k: u32) -> Option<usize> {
    (k != ffi::NONE).then_some(k as usize)
}

impl Library {
    /// Load the library at `path`, which the compiler made.
    pub fn open(path: &Path) -> Result<Library, String> {
        let at = |what: &str| format!("{}: {what}", path.display());
        // SAFETY: a compiled model's initialization does nothing.
        let library = unsafe { ffi::Library::open(path)? };
        let number = |name| {
            // SAFETY: these are 32-bit numbers in every version.
            library.symbol::<u32>(name).map(|p| unsafe { *p })
        };
        let version = (
            number(c"OSDI_VERSION_MAJOR").unwrap_or(0),
            number(c"OSDI_VERSION_MINOR").unwrap_or(0),
        );
        if version != ffi::VERSION {
            return Err(at(&format!(
                "the compiler's interface is OSDI {}.{}, and spice-rs needs {}.{}",
                version.0,
                version.1,
                ffi::VERSION.0,
                ffi::VERSION.1
            )));
        }
        let count = number(c"OSDI_NUM_DESCRIPTORS").ok_or_else(|| at("it has no modules"))?;
        let size = number(c"OSDI_DESCRIPTOR_SIZE").unwrap_or(0) as usize;
        if size < size_of::<Descriptor>() {
            return Err(at("its module descriptions are too short"));
        }
        let first = library
            .symbol::<u8>(c"OSDI_DESCRIPTORS")
            .ok_or_else(|| at("it has no module descriptions"))?;
        if let Some(to) = library.symbol::<ffi::Log>(c"osdi_log") {
            // SAFETY: the library has this pointer for the simulator to set.
            unsafe { *to = log };
        }
        if let (Some(table), Some(n)) = (
            library.symbol::<ffi::LimitFunction>(c"OSDI_LIM_TABLE"),
            number(c"OSDI_LIM_TABLE_LEN"),
        ) {
            for k in 0..n as usize {
                // SAFETY: the table has `n` entries, for the simulator to fill.
                let entry = unsafe { &mut *table.add(k) };
                let name = unsafe { ffi::text(entry.name) };
                let args = entry.num_args;
                entry.function = limits::function(&name, args).ok_or_else(|| {
                    format!("$limit with {name:?} and {args} more arguments is not supported")
                })?;
            }
        }
        let modules = (0..count as usize).map(|k| {
            // SAFETY: there are `count` descriptors, `size` bytes apart, of which
            // the first ones are ours, and the library is never unloaded.
            let d = unsafe { &*first.add(k * size).cast::<Descriptor>() };
            Module::new(d).map(Rc::new).map_err(|e| at(&e))
        });
        Ok(Library {
            modules: modules.collect::<Result<_, _>>()?,
        })
    }

    /// For the check of the compiler: the current and the charge of the first
    /// module, with two nodes, at 1 V.
    pub fn check_model(&self) -> Result<(f64, f64), String> {
        let wrong = |e: SetupError| format!("checking the Verilog-A compiler: {e:?}");
        let module = self.modules.first().ok_or("it compiled no module")?;
        let settings = Rc::new(Settings::new(1e-12, 27.0));
        let model = Model::new(module, &[], &settings).map_err(wrong)?;
        let mut instance = Instance::new(&Rc::new(model), &[], 300.15, 2, 0).map_err(wrong)?;
        let mut out = Evaluation::default();
        let x = [1.0, 0.0, 0.0];
        let at = Point {
            x: &x[..instance.unknowns()],
            ..Point::default()
        };
        instance.eval(&at, &Request::new(Analysis::Tran), &mut out);
        Ok((out.f[0], out.q[0]))
    }
}

impl Module {
    fn new(d: &'static Descriptor) -> Result<Module, String> {
        // SAFETY: each count is the length of the list it goes with, and the
        // library is never unloaded.
        let (nodes, params, noise, delays, transitions, name) = unsafe {
            (
                ffi::list(d.nodes, d.num_nodes),
                ffi::list(d.params, d.num_params),
                ffi::list(d.noise_sources, d.num_noise_sources),
                ffi::list(d.delays, d.num_delays),
                ffi::list(d.transitions, d.num_transitions),
                ffi::text(d.name),
            )
        };
        let params = params.iter().map(|p| Param {
            // SAFETY: a parameter has one name and `num_alias` others.
            names: unsafe {
                let names = ffi::list(p.names, p.num_alias + 1);
                names.iter().map(|n| ffi::text(*n)).collect()
            },
            of_instance: p.flags & ffi::PARAM_KIND == ffi::PARAM_INSTANCE,
            kind: match p.flags & ffi::PARAM_TYPE {
                _ if p.len > 0 => ParamKind::Other,
                ffi::PARAM_REAL => ParamKind::Real,
                ffi::PARAM_INTEGER => ParamKind::Integer,
                _ => ParamKind::Other,
            },
        });
        Ok(Module {
            terminals: d.num_terminals as usize,
            nodes: nodes
                .iter()
                .map(|n| ModuleNode {
                    // SAFETY: a node's name is a C string.
                    name: unsafe { ffi::text(n.name) },
                    // SAFETY: and so is its unit.
                    units: unsafe { ffi::text(n.units) },
                    is_flow: n.is_flow,
                })
                .collect(),
            params: params.collect(),
            uses_time: d.module_flags & ffi::USES_TIME != 0,
            limits: d.num_limits as usize,
            delays: delays.to_vec(),
            transitions: transitions.to_vec(),
            noise: noise
                .iter()
                .map(|n| [n.nodes.a, n.nodes.b].map(node))
                .collect(),
            loses_noise: loses_noise(d),
            kept: find_kept(d).map_err(|e| format!("module {name}: {e}"))?,
            name,
            d,
        })
    }

    /// How many times it uses `transition`.
    pub fn transitions(&self) -> usize {
        self.transitions.len()
    }

    /// How many numbers the variables it keeps take, two parts in each.
    pub fn kept(&self) -> usize {
        self.kept.len().div_ceil(2)
    }

    /// The index of parameter `name`, in any case.
    pub fn param(&self, name: &str) -> Result<Option<usize>, String> {
        let has = |p: &Param| p.names.iter().any(|n| n.eq_ignore_ascii_case(name));
        let mut found = (0..self.params.len()).filter(|&k| has(&self.params[k]));
        match (found.next(), found.next()) {
            (Some(a), Some(b)) => Err(format!(
                "parameter {name} could be {} or {} of module {}, which differ only in case",
                self.params[a].names[0], self.params[b].names[0], self.name
            )),
            (found, _) => Ok(found),
        }
    }
}

/// Whether a noise source of the module's is missing.
///
/// Noise that isn't just added to one branch, times a constant (but multiplied by a
/// voltage, differentiated, or used in two branches), gets an unknown that is
/// equal to it. The compiler makes the equation `0 = noise - x`, uses `x` where the
/// noise was, and forgets to list the noise. So what shows it is an unknown that
/// is held at 0: its equation has nothing but `-x` in it.
fn loses_noise(d: &Descriptor) -> bool {
    // SAFETY: each count is the length of the list it goes with, and names are C
    // strings.
    let (nodes, jacobian, noise) = unsafe {
        (
            ffi::list(d.nodes, d.num_nodes),
            ffi::list(d.jacobian_entries, d.num_jacobian_entries),
            ffi::list(d.noise_sources, d.num_noise_sources),
        )
    };
    let has_noise = |k: u32| noise.iter().any(|n| n.nodes.a == k || n.nodes.b == k);
    (0..).zip(nodes).any(|(k, n)| {
        let mut row = jacobian.iter().filter(|e| e.nodes.a == k).peekable();
        // SAFETY: as above.
        unsafe { ffi::text(n.name) }.starts_with("implicit_equation_")
            && n.react_offset == ffi::NONE
            && row.peek().is_some()
            && row.all(|e| e.nodes.b == k && e.flags & ffi::ENTRY_REACTIVE == 0)
            && !has_noise(k)
    })
}

/// Where the module keeps its variables. The interface doesn't say, but it has a
/// function that accepts the new values by copying each over the old one. So let
/// it do that in memory where every part is different, and see what was copied
/// where.
fn find_kept(d: &Descriptor) -> Result<Vec<Kept>, String> {
    let mut memory = Memory::new(d.instance_size);
    let words = d.instance_size as usize / 4;
    // As the high part of a floating-point number, too, each is an ordinary
    // number, so that comparisons work.
    let mark = |k: usize| 0x4000_0000 | k as u32;
    for k in 0..words {
        memory.write(4 * k, mark(k));
    }
    let mut model = Memory::new(d.model_size);
    let settings = Settings::new(0.0, 0.0);
    let mut info = SimInfo {
        params: settings.params(),
        time: 1.0,
        x: ptr::null(),
        limits: ptr::null(),
        next_limits: ptr::null_mut(),
        flags: 0,
        step: 1.0,
    };
    // SAFETY: the memory is as large as the module asks for, and this function
    // reads only the variables and `info.step`.
    unsafe { (d.accept)(memory.pointer(), model.pointer(), &mut info) };
    let mut kept = Vec::new();
    for k in 0..words {
        let now: u32 = memory.read(4 * k);
        if now != mark(k) {
            let from = (now ^ 0x4000_0000) as usize;
            if from >= words {
                return Err("its kept variables aren't where they are expected".into());
            }
            kept.push(Kept {
                accepted: 4 * k,
                pending: 4 * from,
            });
        }
    }
    Ok(kept)
}

// ----------------------------------------------------- models, instances

/// A module with the parameters of a `.model` card.
pub struct Model {
    pub module: Rc<Module>,
    settings: Rc<Settings>,
    memory: RefCell<Memory>,
    /// The parameters that were given.
    given: Vec<usize>,
    /// Those that weren't, and whose defaults are out of their ranges.
    pub odd_defaults: Vec<usize>,
}

/// Set parameters, each by its index, in an instance or (without one) a model.
fn set_params(
    module: &Module,
    model: &mut Memory,
    instance: Option<&mut Memory>,
    params: &[(usize, f64)],
) {
    let (instance, flags) = match instance {
        Some(i) => (i.pointer(), ffi::ACCESS_SET | ffi::ACCESS_INSTANCE),
        None => (ptr::null_mut(), ffi::ACCESS_SET),
    };
    for &(k, value) in params {
        // SAFETY: `k` is a parameter of the module, and one of the instance if
        // there is one; the memory is the module's size.
        unsafe {
            let at = (module.d.access)(instance, model.pointer(), k as u32, flags);
            assert!(!at.is_null(), "a parameter has no place");
            match module.params[k].kind {
                ParamKind::Real => at.cast::<f64>().write(value),
                ParamKind::Integer => at.cast::<i32>().write(value as i32),
                ParamKind::Other => unreachable!("such a parameter can't be given"),
            }
        }
    }
}

/// Run a setup function, and turn what it reports into an error.
///
/// The language checks the range of a parameter only when it is `given`
/// (Verilog-AMS 2023, 3.4.2), but the compiler checks its default too. This
/// returns the parameters whose defaults are out of range.
fn setup(
    flags: u32,
    seed: u32,
    given: &[usize],
    run: impl FnOnce(&mut ffi::InitInfo),
) -> Result<Vec<usize>, SetupError> {
    let mut info = ffi::InitInfo {
        flags,
        num_errors: 0,
        errors: ptr::null(),
        seed,
    };
    take_messages();
    run(&mut info);
    // SAFETY: the function wrote as many errors as it says. (They are its own
    // allocation, which nothing says how to free.)
    let errors = unsafe { ffi::list(info.errors, info.num_errors) };
    let messages = take_messages();
    let is_default =
        |e: &ffi::InitError| e.code == ffi::OUT_OF_RANGE && !given.contains(&(e.param as usize));
    let odd_defaults = errors.iter().filter(|e| is_default(e));
    let odd_defaults = odd_defaults.map(|e| e.param as usize).collect();
    match errors.iter().find(|e| !is_default(e)) {
        Some(e) if e.code == ffi::OUT_OF_RANGE => Err(SetupError::OutOfRange(e.param as usize)),
        Some(e) => Err(SetupError::Other(format!("error {} in its setup", e.code))),
        None if messages.iter().any(|m| m.level >= ffi::LOG_FATAL) => {
            Err(SetupError::Other(reason(&messages).unwrap_or_default()))
        }
        None => Ok(odd_defaults),
    }
}

impl Model {
    pub fn new(
        module: &Rc<Module>,
        params: &[(usize, f64)],
        settings: &Rc<Settings>,
    ) -> Result<Model, SetupError> {
        let d = module.d;
        let mut memory = Memory::new(d.model_size);
        set_params(module, &mut memory, None, params);
        let sim = settings.params();
        // SAFETY: the memory is the module's size, and `sim` outlives the call.
        let given: Vec<usize> = params.iter().map(|p| p.0).collect();
        let odd_defaults = setup(0, 0, &given, |info| unsafe {
            (d.setup_model)(ptr::null_mut(), memory.pointer(), &sim, info)
        })?;
        Ok(Model {
            module: module.clone(),
            settings: settings.clone(),
            memory: RefCell::new(memory),
            given,
            odd_defaults,
        })
    }
}

/// Which analysis asks for the model's equations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Analysis {
    /// A DC solution.
    Dc,
    /// A transient run's DC solution at its start.
    TranOp,
    /// The charges at that solution.
    TranStart,
    Tran,
    Ac,
    Noise,
}

/// What to evaluate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Request {
    pub analysis: Analysis,
    /// What the limiting functions do; `None` for none.
    pub limiting: Option<Limiting>,
    /// Whether the limiting starts here, without a last value.
    pub starts: bool,
    /// Whether a DC solution continues from another one, and isn't the first step.
    pub continues: bool,
}

impl Request {
    /// The equations as they are, without limiting.
    pub fn new(analysis: Analysis) -> Request {
        Request {
            analysis,
            limiting: None,
            starts: false,
            continues: false,
        }
    }
}

/// Where to evaluate.
#[derive(Debug, Clone, Copy, Default)]
pub struct Point<'a> {
    /// The instance's unknowns.
    pub x: &'a [f64],
    /// The last value of each limited voltage.
    pub limits: &'a [f64],
    /// The variables kept from the last time point.
    pub kept: &'a [f64],
    /// The value of each `transition`; none where that is its input.
    pub ramps: &'a [f64],
    pub time: f64,
    /// The length of the time step; 0 in DC.
    pub step: f64,
}

/// What an instance gave at a point. Every list of values for the unknowns has
/// one more for ground, and so has the one for the entries of the derivatives,
/// for those that ground has.
#[derive(Default, Clone)]
pub struct Evaluation {
    /// Each equation's value: for a node, the current that leaves it into the
    /// instance.
    pub f: Vec<f64>,
    /// Each equation's charge, whose derivative by the time is added to it.
    pub q: Vec<f64>,
    /// The derivatives of `f` and `q`, for the pairs of
    /// [`Instance::entries`].
    pub g: Vec<f64>,
    pub c: Vec<f64>,
    /// What limiting adds to the right-hand side of each equation, besides
    /// the derivatives times the unknowns less the value.
    pub limit_f: Vec<f64>,
    pub limit_q: Vec<f64>,
    /// The limited voltages it was evaluated at.
    pub limits: Vec<f64>,
    /// The new values of the kept variables.
    pub kept: Vec<f64>,
    /// What each `transition` asks for.
    pub ramps: Vec<ramps::Request>,
    /// Whether a voltage was limited.
    pub limited: bool,
    /// The longest next time step it allows.
    pub bound_step: f64,
    /// `$fatal`, `$finish` or `$stop`, if it called one, and why.
    pub stopped: Option<String>,
    /// Whether it wrote messages.
    pub wrote: bool,
}

/// An instance of a model.
pub struct Instance {
    pub model: Rc<Model>,
    memory: Memory,
    /// Which of the instance's unknowns each of the module's nodes is, if not
    /// ground.
    slots: Vec<Option<usize>>,
    /// The node each unknown is named for.
    unknowns: Vec<usize>,
    /// Pairs of the module's terminals (`None` for ground) that the model joins.
    pub shorts: Vec<[Option<usize>; 2]>,
    /// The equation and the unknown of each derivative.
    pub entries: Vec<[usize; 2]>,
    /// Where in `entries` each value that the module writes goes.
    resistive: Vec<usize>,
    reactive: Vec<usize>,
    /// Whether each equation has a charge.
    pub charged: Vec<bool>,
    /// The memory for the arguments and results of a call.
    x: Vec<f64>,
    values: Vec<f64>,
    old_limits: Vec<f64>,
}

impl Instance {
    /// An instance of `model` at `temperature` (K), connected at the first
    /// `connected` of its terminals.
    pub fn new(
        model: &Rc<Model>,
        params: &[(usize, f64)],
        temperature: f64,
        connected: usize,
        seed: u32,
    ) -> Result<Instance, SetupError> {
        let module = &model.module;
        let d = module.d;
        let mut memory = Memory::new(d.instance_size);
        let mut shared = model.memory.borrow_mut();
        set_params(module, &mut shared, Some(&mut memory), params);
        let sim = model.settings.params();
        let given: Vec<usize> = params.iter().map(|p| p.0).collect();
        let given = [given.as_slice(), &model.given].concat();
        setup(ffi::INIT_KEPT, seed, &given, |info| {
            // SAFETY: the memory is the module's size, and `sim` outlives the
            // call.
            unsafe {
                (d.setup_instance)(
                    ptr::null_mut(),
                    memory.pointer(),
                    shared.pointer(),
                    temperature,
                    connected as u32,
                    &sim,
                    info,
                )
            }
        })?;
        drop(shared);
        let (mut roots, shorts) = join_nodes(module, &memory, connected);
        let used = used_nodes(module, &roots);
        for root in &mut roots {
            *root = root.filter(|k| *k < connected || used[*k]);
        }
        let mut unknowns = Vec::new();
        let mut slot_of = vec![None; module.nodes.len()];
        for (k, root) in roots.iter().enumerate() {
            if *root == Some(k) {
                slot_of[k] = Some(unknowns.len());
                unknowns.push(k);
            }
        }
        let slots: Vec<Option<usize>> = roots.iter().map(|r| slot_of[(*r)?]).collect();
        let n = unknowns.len();
        for (k, slot) in slots.iter().enumerate() {
            let slot = slot.unwrap_or(n) as u32;
            memory.write(d.node_mapping_offset as usize + 4 * k, slot);
        }
        for k in 0..module.limits {
            memory.write(d.limit_index_offset as usize + 4 * k, k as u32);
        }

        // SAFETY: the count is the list's length.
        let jacobian = unsafe { ffi::list(d.jacobian_entries, d.num_jacobian_entries) };
        let mut entries: Vec<[usize; 2]> = Vec::new();
        let (mut resistive, mut reactive) = (Vec::new(), Vec::new());
        for e in jacobian {
            let pair = [e.nodes.a, e.nodes.b].map(|k| node(k).and_then(|k| slots[k]));
            let place = match pair {
                [Some(r), Some(c)] => {
                    let known = entries.iter().position(|e| *e == [r, c]);
                    known.unwrap_or_else(|| {
                        entries.push([r, c]);
                        entries.len() - 1
                    })
                }
                _ => usize::MAX,
            };
            if e.flags & ffi::ENTRY_RESISTIVE != 0 {
                resistive.push(place);
            }
            if e.flags & ffi::ENTRY_REACTIVE != 0 {
                reactive.push(place);
            }
        }
        // (The descriptor counts some that turned out to be 0, and aren't written.)
        assert!(resistive.len() <= d.num_resistive_entries as usize);
        assert!(reactive.len() <= d.num_reactive_entries as usize);
        for place in resistive.iter_mut().chain(&mut reactive) {
            *place = (*place).min(entries.len());
        }
        let mut charged = vec![false; n];
        // SAFETY: as above.
        let nodes = unsafe { ffi::list(d.nodes, d.num_nodes) };
        for (info, slot) in nodes.iter().zip(&slots) {
            if let (Some(k), true) = (slot, info.react_offset != ffi::NONE) {
                charged[*k] = true;
            }
        }
        Ok(Instance {
            values: vec![0.0; resistive.len().max(reactive.len()).max(module.noise.len())],
            old_limits: vec![0.0; module.limits],
            x: vec![0.0; n + 1],
            model: model.clone(),
            memory,
            slots,
            unknowns,
            shorts,
            entries,
            resistive,
            reactive,
            charged,
        })
    }

    /// How many unknowns it has.
    pub fn unknowns(&self) -> usize {
        self.unknowns.len()
    }

    /// The module's node that unknown `k` is named for: a terminal, if it is one.
    pub fn node(&self, k: usize) -> usize {
        self.unknowns[k]
    }

    /// Which unknown node `k` of the module is, if it isn't ground.
    pub fn slot(&self, k: usize) -> Option<usize> {
        self.slots[k]
    }

    /// The value that the kept variables have before the first time point.
    pub fn first_kept(&self) -> Vec<f64> {
        self.read_kept(|k| k.accepted)
    }

    fn read_kept(&self, at: impl Fn(&Kept) -> usize) -> Vec<f64> {
        let kept = self.model.module.kept.chunks(2);
        kept.map(|parts| {
            let part = |k: usize| parts.get(k).map_or(0, |p| self.memory.read::<u32>(at(p)));
            f64::from_bits(u64::from(part(0)) | u64::from(part(1)) << 32)
        })
        .collect()
    }

    fn write_kept(&mut self, values: &[f64]) {
        for (parts, v) in self.model.module.kept.chunks(2).zip(values) {
            let bits = v.to_bits();
            for (p, v) in parts.iter().zip([bits as u32, (bits >> 32) as u32]) {
                self.memory.write(p.accepted, v);
            }
        }
    }

    /// A number at `offset` of its memory, such as an operator's delay.
    pub fn number(&self, offset: u32) -> f64 {
        self.memory.read(offset as usize)
    }

    /// Evaluate it at `at`. Returns the messages it wrote.
    pub fn eval(&mut self, at: &Point, request: &Request, out: &mut Evaluation) -> Vec<Message> {
        let module = self.model.module.clone();
        let d = module.d;
        let n = self.unknowns.len();
        self.x[..n].copy_from_slice(at.x);
        self.write_kept(at.kept);
        for (t, v) in module.transitions.iter().zip(at.ramps) {
            self.memory.write(t.output as usize, *v);
        }
        if at.limits.len() == module.limits {
            self.old_limits.copy_from_slice(at.limits);
        }
        let reactive = !matches!(request.analysis, Analysis::Dc | Analysis::TranOp);
        let mut flags = ffi::CALC_RESISTIVE
            | match request.analysis {
                Analysis::Dc if request.continues => ffi::ANALYSIS_DC | ffi::ANALYSIS_STATIC,
                Analysis::Dc => ffi::ANALYSIS_DC | ffi::ANALYSIS_STATIC | ffi::INITIAL_STEP,
                Analysis::TranOp => {
                    ffi::ANALYSIS_TRAN | ffi::ANALYSIS_IC | ffi::ANALYSIS_STATIC | ffi::INITIAL_STEP
                }
                Analysis::TranStart => ffi::ANALYSIS_TRAN | ffi::INITIAL_STEP,
                Analysis::Tran => ffi::ANALYSIS_TRAN,
                Analysis::Ac => ffi::ANALYSIS_AC,
                Analysis::Noise => ffi::ANALYSIS_NOISE | ffi::CALC_NOISE,
            };
        if reactive {
            flags |= ffi::CALC_REACTIVE;
        }
        if request.limiting.is_some() {
            flags |= ffi::ENABLE_LIMITING;
        }
        if request.starts {
            flags |= ffi::START_LIMITING;
        }
        out.limits.clear();
        out.limits.resize(module.limits, 0.0);
        if d.bound_step_offset != ffi::NONE {
            self.memory
                .write(d.bound_step_offset as usize, f64::INFINITY);
        }
        let mut info = SimInfo {
            params: self.model.settings.params(),
            time: at.time,
            x: self.x.as_ptr(),
            limits: self.old_limits.as_ptr(),
            next_limits: out.limits.as_mut_ptr(),
            flags,
            step: at.step,
        };
        take_messages();
        let mut model = self.model.memory.borrow_mut();
        let (inst, model) = (self.memory.pointer(), model.pointer());
        let mode = request.limiting.unwrap_or(Limiting::Pass);
        let returned = limits::with(mode, || {
            // SAFETY: the memory was set up; every array has room for what
            // the module's counts say, `x` with one more for ground, whose index
            // is the one that nodes at ground have in the node mapping.
            unsafe { (d.eval)(ptr::null_mut(), inst, model, &mut info) }
        });
        let messages = take_messages();
        let zeros = |v: &mut Vec<f64>, n: usize| {
            v.clear();
            v.resize(n, 0.0);
        };
        for v in [&mut out.f, &mut out.q, &mut out.limit_f, &mut out.limit_q] {
            zeros(v, n + 1);
        }
        zeros(&mut out.g, self.entries.len() + 1);
        zeros(&mut out.c, self.entries.len() + 1);
        let limiting = request.limiting.is_some() && module.limits > 0;
        // SAFETY: these add to an array of the unknowns and ground, and write
        // an array with a place for each entry.
        unsafe {
            (d.load_residual_resist)(inst, model, out.f.as_mut_ptr());
            (d.write_jacobian_resist)(inst, model, self.values.as_mut_ptr());
            for (place, v) in self.resistive.iter().zip(&self.values) {
                out.g[*place] += v;
            }
            if limiting {
                (d.load_limit_rhs_resist)(inst, model, out.limit_f.as_mut_ptr());
            }
            if reactive {
                (d.load_residual_react)(inst, model, out.q.as_mut_ptr());
                (d.write_jacobian_react)(inst, model, self.values.as_mut_ptr());
                for (place, v) in self.reactive.iter().zip(&self.values) {
                    out.c[*place] += v;
                }
                if limiting {
                    (d.load_limit_rhs_react)(inst, model, out.limit_q.as_mut_ptr());
                }
            }
        }
        out.kept = self.read_kept(|k| k.pending);
        out.limited = returned & ffi::LIMITED != 0;
        out.bound_step = if d.bound_step_offset == ffi::NONE {
            f64::INFINITY
        } else {
            self.memory.read(d.bound_step_offset as usize)
        };
        let called = [
            (ffi::FATAL, "$fatal"),
            (ffi::FINISH, "$finish"),
            (ffi::STOP, "$stop"),
        ];
        out.stopped = called
            .iter()
            .find(|(flag, _)| returned & flag != 0)
            .map(|(_, name)| match reason(&messages) {
                Some(why) => format!("the model called {name}: {why}"),
                None => format!("the model called {name}"),
            });
        out.wrote = !messages.is_empty();
        let ramp = |t: &ffi::TransitionInfo| ramps::Request {
            input: self.number(t.pending),
            begin: self.number(t.begin),
            rise: self.number(t.rise),
            fall: self.number(t.fall),
        };
        out.ramps.clear();
        out.ramps.extend(module.transitions.iter().map(ramp));
        messages
    }

    /// Each noise current at `frequency` (Hz): its two unknowns and its density,
    /// A²/Hz. It is of the last evaluation, which has to be for
    /// [`Analysis::Noise`].
    pub fn noise(&mut self, frequency: f64) -> Vec<([Option<usize>; 2], f64)> {
        let module = self.model.module.clone();
        let mut model = self.model.memory.borrow_mut();
        // SAFETY: as in `eval`, and `values` has room for each source.
        unsafe {
            (module.d.load_noise)(
                self.memory.pointer(),
                model.pointer(),
                frequency,
                self.values.as_mut_ptr(),
            );
        }
        let sources = module.noise.iter().zip(&self.values);
        sources
            .map(|(nodes, density)| (nodes.map(|k| self.slots[k?]), *density))
            .collect()
    }
}

/// Whether each node that others are one with (`roots`) is in any equation, or has
/// one. A module may declare nodes that it doesn't use, which no solution is
/// for.
fn used_nodes(module: &Module, roots: &[Option<usize>]) -> Vec<bool> {
    let d = module.d;
    let mut used = vec![false; roots.len()];
    // SAFETY: each count is the length of the list it goes with.
    let (nodes, jacobian) = unsafe {
        (
            ffi::list(d.nodes, d.num_nodes),
            ffi::list(d.jacobian_entries, d.num_jacobian_entries),
        )
    };
    let entries = jacobian
        .iter()
        .flat_map(|e| [e.nodes.a, e.nodes.b].map(node));
    let noise = module.noise.iter().flatten().copied();
    let has_equation = |n: &ffi::NodeInfo| [n.resist_offset, n.react_offset] != [ffi::NONE; 2];
    let equations = (0..nodes.len()).filter(|&k| has_equation(&nodes[k]));
    for k in entries.chain(noise).flatten().chain(equations) {
        if let Some(root) = roots[k] {
            used[root] = true;
        }
    }
    used
}

/// Which node each node is one with, by the model's parameters: itself, one
/// before it, or ground (`None`). Terminals (the first `connected` nodes) and
/// ground are the circuit's, and stay apart: where the model joins two of them,
/// they are a short.
#[allow(clippy::type_complexity)]
fn join_nodes(
    module: &Module,
    memory: &Memory,
    connected: usize,
) -> (Vec<Option<usize>>, Vec<[Option<usize>; 2]>) {
    let d = module.d;
    let mut roots: Vec<Option<usize>> = (0..module.nodes.len()).map(Some).collect();
    let mut shorts = Vec::new();
    // SAFETY: the count is the list's length.
    let pairs = unsafe { ffi::list(d.collapsible, d.num_collapsible) };
    for (k, pair) in pairs.iter().enumerate() {
        if memory.read::<u8>(d.collapsed_offset as usize + k) == 0 {
            continue;
        }
        let [a, b] = [pair.a, pair.b].map(|k| node(k).and_then(|k| roots[k]));
        if a == b {
            continue;
        }
        let outside = |k: Option<usize>| k.is_none_or(|k| k < connected);
        if outside(a) && outside(b) {
            shorts.push([a, b]);
            continue;
        }
        // The circuit's own stays, or else the first.
        let (stays, goes) = match (a, b) {
            _ if outside(a) => (a, b),
            _ if outside(b) => (b, a),
            _ => (a.min(b), a.max(b)),
        };
        for root in &mut roots {
            if *root == goes {
                *root = stays;
            }
        }
    }
    (roots, shorts)
}
