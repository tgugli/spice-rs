//! The functions that `$limit(..., "name", ...)` calls: SPICE's own step
//! limiting, which shortens the path of a voltage from one Newton iteration to
//! the next.
//!
//! A model calls them in the middle of its evaluation. What they are to do is
//! set for the thread before that ([`with`]).

use crate::limiting;
use std::cell::Cell;
use std::ffi::c_void;

/// What a limiting function returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Limiting {
    /// The new value, limited from the last one.
    Limit,
    /// The new value as it is.
    Pass,
    /// The last value: to evaluate again at a point that was limited.
    Replay,
}

thread_local! {
    static MODE: Cell<Limiting> = const { Cell::new(Limiting::Pass) };
}

/// Call `f`, with the limiting functions doing what `mode` says.
pub fn with<R>(mode: Limiting, f: impl FnOnce() -> R) -> R {
    let old = MODE.replace(mode);
    let result = f();
    MODE.set(old);
    result
}

/// What a limiting function returns for the step from `old` to `new`, of which
/// `limit` says what it should be and whether that is shorter; or, if `init`,
/// `start`.
fn apply(
    init: bool,
    changed: *mut bool,
    [new, old]: [f64; 2],
    start: f64,
    limit: impl FnOnce() -> (f64, bool),
) -> f64 {
    let (value, limited) = match MODE.get() {
        Limiting::Pass => (new, false),
        Limiting::Replay => (old, false),
        Limiting::Limit if init => (start, true),
        Limiting::Limit => limit(),
    };
    if limited {
        // SAFETY: the model passes a pointer to a flag of its own.
        unsafe { *changed = true };
    }
    value
}

/// `limitlog(tolerance)`: a temperature rise, whose steps beyond the tolerance
/// count by their logarithm.
fn logarithmic(new: f64, old: f64, tolerance: f64) -> (f64, bool) {
    let beyond = (new - old).abs() - tolerance;
    if beyond > 0.0 && tolerance > 0.0 {
        let step = tolerance * (1.0 + (1.0 + beyond / tolerance).log10());
        (old + step.copysign(new - old), true)
    } else {
        (new, false)
    }
}

extern "C" fn pnjlim(i: bool, c: *mut bool, new: f64, old: f64, vt: f64, vcrit: f64) -> f64 {
    apply(i, c, [new, old], vcrit, || {
        limiting::pnjlim(new, old, vt, vcrit)
    })
}

extern "C" fn fetlim(i: bool, c: *mut bool, new: f64, old: f64, vto: f64) -> f64 {
    apply(i, c, [new, old], vto + 0.1, || {
        limiting::fetlim(new, old, vto)
    })
}

extern "C" fn limvds(i: bool, c: *mut bool, new: f64, old: f64) -> f64 {
    apply(i, c, [new, old], 0.1, || limiting::limvds(new, old))
}

extern "C" fn limitlog(i: bool, c: *mut bool, new: f64, old: f64, tolerance: f64) -> f64 {
    apply(i, c, [new, old], 0.0, || logarithmic(new, old, tolerance))
}

/// The function called `name`, if it takes `args` arguments after the voltage.
pub fn function(name: &str, args: u32) -> Option<*const c_void> {
    Some(match (name, args) {
        ("pnjlim", 2) => pnjlim as *const c_void,
        ("fetlim", 1) => fetlim as *const c_void,
        ("limvds", 0) => limvds as *const c_void,
        ("limitlog", 1) => limitlog as *const c_void,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_large_step_in_temperature_counts_by_its_logarithm() {
        assert_eq!(logarithmic(1.5, 1.0, 1.0), (1.5, false));
        let (far, limited) = logarithmic(-99.0, 1.0, 1.0);
        assert!(limited && (far + 2.0).abs() < 1e-12, "{far}");
    }

    #[test]
    fn a_limited_point_is_evaluated_again_as_it_was() {
        let mut changed = false;
        let at = |new, old, c: &mut bool| pnjlim(false, c, new, old, 0.025, 0.6);
        let v = with(Limiting::Limit, || at(5.0, 0.6, &mut changed));
        assert!(changed && v < 0.8);
        changed = false;
        assert_eq!(with(Limiting::Replay, || at(5.0, v, &mut changed)), v);
        assert_eq!(with(Limiting::Pass, || at(5.0, v, &mut changed)), 5.0);
        assert!(!changed);
    }
}
