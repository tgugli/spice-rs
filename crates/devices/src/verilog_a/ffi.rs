//! The binary interface of a compiled model: version 0.5 of OSDI, the "open
//! source device interface", as OpenVAF-Reloaded writes it, and the system's
//! dynamic loader.
//!
//! The declarations here follow the interface's description and are our own;
//! nothing of OpenVAF's is copied or linked.

use std::ffi::{c_char, c_void, CStr};
#[cfg(unix)]
use std::ffi::{c_int, CString};
use std::path::Path;

/// The interface version this module describes.
pub const VERSION: (u32, u32) = (0, 5);

/// No node (ground), offset or nature.
pub const NONE: u32 = u32::MAX;

/// A parameter's type, in [`ParamInfo::flags`].
pub const PARAM_TYPE: u32 = 3;
pub const PARAM_REAL: u32 = 0;
pub const PARAM_INTEGER: u32 = 1;
/// What a parameter belongs to.
pub const PARAM_KIND: u32 = 3 << 30;
pub const PARAM_INSTANCE: u32 = 1 << 30;

/// For `Descriptor::access`.
pub const ACCESS_SET: u32 = 1;
pub const ACCESS_INSTANCE: u32 = 4;

/// The array of values that a Jacobian entry has a place in.
pub const ENTRY_RESISTIVE: u32 = 4;
pub const ENTRY_REACTIVE: u32 = 8;

/// What to compute, and in which analysis, for `Descriptor::eval`.
pub const CALC_RESISTIVE: u32 = 1 | 4 | 64;
pub const CALC_REACTIVE: u32 = 2 | 8 | 128;
pub const CALC_NOISE: u32 = 16;
pub const ENABLE_LIMITING: u32 = 256;
pub const START_LIMITING: u32 = 512;
pub const ANALYSIS_NOISE: u32 = 1024;
pub const ANALYSIS_DC: u32 = 2048;
pub const ANALYSIS_AC: u32 = 4096;
pub const ANALYSIS_TRAN: u32 = 8192;
pub const ANALYSIS_IC: u32 = 16384;
pub const ANALYSIS_STATIC: u32 = 32768;
pub const INITIAL_STEP: u32 = 1 << 17;

/// What `Descriptor::eval` returns.
pub const LIMITED: u32 = 1;
pub const FATAL: u32 = 2;
pub const FINISH: u32 = 4;
pub const STOP: u32 = 8;

/// For [`InitInfo::flags`]: set the kept variables to their first values.
pub const INIT_KEPT: u32 = 1;
/// The one [`InitError::code`]: a parameter is out of its range.
pub const OUT_OF_RANGE: u32 = 1;

/// The level of a message, in the last argument of a [`Log`].
pub const LOG_LEVEL: u32 = 7;
pub const LOG_ERROR: u32 = 4;
pub const LOG_FATAL: u32 = 5;

/// [`Descriptor::module_flags`]: the model uses `$abstime` (or the length of
/// the time step).
pub const USES_TIME: u32 = 1;

pub type Log = unsafe extern "C" fn(*mut c_void, *const c_char, u32);

#[repr(C)]
pub struct LimitFunction {
    pub name: *const c_char,
    pub num_args: u32,
    pub function: *const c_void,
}

/// Named settings of the simulator, each list ended by a null name.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SimParams {
    pub names: *const *const c_char,
    pub values: *const f64,
    pub string_names: *const *const c_char,
    pub string_values: *const *const c_char,
}

#[repr(C)]
pub struct SimInfo {
    pub params: SimParams,
    pub time: f64,
    pub x: *const f64,
    pub limits: *const f64,
    pub next_limits: *mut f64,
    pub flags: u32,
    pub step: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct InitError {
    pub code: u32,
    pub param: u32,
}

#[repr(C)]
pub struct InitInfo {
    pub flags: u32,
    pub num_errors: u32,
    pub errors: *const InitError,
    pub seed: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NodePair {
    pub a: u32,
    pub b: u32,
}

#[repr(C)]
pub struct JacobianEntry {
    pub nodes: NodePair,
    pub react_ptr_offset: u32,
    pub flags: u32,
}

#[repr(C)]
pub struct NodeInfo {
    pub name: *const c_char,
    pub units: *const c_char,
    pub residual_units: *const c_char,
    pub resist_offset: u32,
    pub react_offset: u32,
    pub resist_limit_offset: u32,
    pub react_limit_offset: u32,
    pub is_flow: bool,
}

#[repr(C)]
pub struct ParamInfo {
    /// The name, then `num_alias` others.
    pub names: *const *const c_char,
    pub num_alias: u32,
    pub description: *const c_char,
    pub units: *const c_char,
    pub flags: u32,
    /// The number of elements of an array, or 0.
    pub len: u32,
}

#[repr(C)]
pub struct NoiseInfo {
    pub name: *const c_char,
    pub nodes: NodePair,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DelayInfo {
    pub input: u32,
    pub output: u32,
    pub delay_offset: u32,
    pub longest_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TransitionInfo {
    pub begin: u32,
    pub rise: u32,
    pub fall: u32,
    pub tolerance: u32,
    pub pending: u32,
    pub accepted: u32,
    pub output: u32,
}

/// A pointer to one of the functions that take the instance, the model and an
/// array to write to.
pub type Fill = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut f64);

/// A compiled module.
#[repr(C)]
pub struct Descriptor {
    pub name: *const c_char,
    pub num_nodes: u32,
    pub num_terminals: u32,
    pub nodes: *const NodeInfo,
    pub num_jacobian_entries: u32,
    pub jacobian_entries: *const JacobianEntry,
    pub num_collapsible: u32,
    pub collapsible: *const NodePair,
    pub collapsed_offset: u32,
    pub noise_sources: *const NoiseInfo,
    pub num_noise_sources: u32,
    pub num_params: u32,
    pub num_instance_params: u32,
    pub num_opvars: u32,
    pub params: *const ParamInfo,
    pub node_mapping_offset: u32,
    pub jacobian_ptr_offset: u32,
    pub num_limits: u32,
    pub limit_index_offset: u32,
    pub bound_step_offset: u32,
    pub instance_size: u32,
    pub model_size: u32,
    pub access: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32) -> *mut c_void,
    pub setup_model:
        unsafe extern "C" fn(*mut c_void, *mut c_void, *const SimParams, *mut InitInfo),
    pub setup_instance: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *mut c_void,
        f64,
        u32,
        *const SimParams,
        *mut InitInfo,
    ),
    pub eval: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut SimInfo) -> u32,
    pub load_noise: unsafe extern "C" fn(*mut c_void, *mut c_void, f64, *mut f64),
    pub load_residual_resist: Fill,
    pub load_residual_react: Fill,
    pub load_limit_rhs_resist: Fill,
    pub load_limit_rhs_react: Fill,
    pub load_spice_rhs_dc: *const c_void,
    pub load_spice_rhs_tran: *const c_void,
    pub load_jacobian_resist: *const c_void,
    pub load_jacobian_react: *const c_void,
    pub load_jacobian_tran: *const c_void,
    pub given_flag_model: *const c_void,
    pub given_flag_instance: *const c_void,
    pub num_resistive_entries: u32,
    pub num_reactive_entries: u32,
    pub write_jacobian_resist: Fill,
    pub write_jacobian_react: Fill,
    pub num_inputs: u32,
    pub inputs: *const NodePair,
    pub load_jacobian_with_offset_resist: *const c_void,
    pub load_jacobian_with_offset_react: *const c_void,
    pub unknown_nature: *const u32,
    pub residual_nature: *const u32,
    pub noise_source_type: *const u32,
    pub load_noise_params: *const c_void,
    pub module_flags: u32,
    pub num_delays: u32,
    pub delays: *const DelayInfo,
    pub jacobian_values: *const c_void,
    pub accept: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut SimInfo),
    pub num_transitions: u32,
    pub transitions: *const TransitionInfo,
    pub discontinuity_offset: u32,
}

#[cfg(unix)]
#[cfg_attr(target_os = "linux", link(name = "dl"))]
extern "C" {
    fn dlopen(file: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

#[cfg(unix)]
const NOW: c_int = 2;
#[cfg(target_os = "linux")]
const GLOBAL: c_int = 0x100;

/// A loaded library. It is never unloaded, so what it points to is there for as
/// long as the process.
#[derive(Clone, Copy)]
pub struct Library(*mut c_void);

impl Library {
    /// Load the library at `path`, and run its initialization.
    ///
    /// # Safety
    ///
    /// The file has to be a library whose initialization is sound to run.
    #[cfg(unix)]
    pub unsafe fn open(path: &Path) -> Result<Library, String> {
        use std::os::unix::ffi::OsStrExt;
        let name = CString::new(path.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
        // A compiled model calls the mathematical functions without naming the
        // library they are in, so they have to be visible to it.
        #[cfg(target_os = "linux")]
        dlopen(c"libm.so.6".as_ptr(), NOW | GLOBAL);
        let library = dlopen(name.as_ptr(), NOW);
        if library.is_null() {
            let why = dlerror();
            let why = if why.is_null() {
                "unknown reason".into()
            } else {
                text(why)
            };
            return Err(format!("loading {}: {why}", path.display()));
        }
        Ok(Library(library))
    }

    /// Where the library has `name`.
    #[cfg(unix)]
    pub fn symbol<T>(self, name: &CStr) -> Option<*mut T> {
        // SAFETY: the library is loaded and `name` is a C string.
        let at = unsafe { dlsym(self.0, name.as_ptr()) };
        (!at.is_null()).then_some(at.cast())
    }

    #[cfg(not(unix))]
    pub unsafe fn open(_: &Path) -> Result<Library, String> {
        Err("Verilog-A models are supported on Linux and macOS only".into())
    }

    #[cfg(not(unix))]
    pub fn symbol<T>(self, _: &CStr) -> Option<*mut T> {
        None
    }
}

/// The C string at `s`.
///
/// # Safety
///
/// `s` is null or points to a C string.
pub unsafe fn text(s: *const c_char) -> String {
    if s.is_null() {
        String::new()
    } else {
        CStr::from_ptr(s).to_string_lossy().into_owned()
    }
}

/// The `n` values at `at`.
///
/// # Safety
///
/// `n` is 0, or `at` points to as many values that stay unchanged for `'a`.
pub unsafe fn list<'a, T>(at: *const T, n: u32) -> &'a [T] {
    if n == 0 || at.is_null() {
        &[]
    } else {
        std::slice::from_raw_parts(at, n as usize)
    }
}
