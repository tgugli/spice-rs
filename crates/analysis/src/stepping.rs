//! DC operating points that Newton-Raphson doesn't reach directly: gmin
//! stepping, then source stepping, in ngspice's order.
//!
//! Both solve a sequence of circuits that starts at an easy one and ends at
//! the real one, each from the previous one's solution:
//!
//! - **gmin stepping** puts a conductance from every node to ground, large
//!   at first and then divided down to [`GMIN_TARGET`], and ends with a solve
//!   without it (ngspice's `dynamic_gmin`);
//! - **source stepping** scales every independent source up from zero, and
//!   ends at full scale (ngspice's `gillespie_src`).
//!
//! The step size adapts: it grows after an easy solve, and a failed one is
//! retried closer to the last that worked. Only the last solve's answer is
//! returned, and it is the real circuit's, under the same convergence test
//! and solver checks as a direct solve, so stepping never costs accuracy.
//! In a circuit with several operating points it decides which one is found.

use crate::circuit::Circuit;
use crate::{dc_newton, dc_start, Options, SimError};
use spice_devices::Lin;
use spice_timing::{self as timing, Counter};

/// The conductance the first gmin step is one factor below, S.
const GMIN_START: f64 = 1e-2;
/// The last conductance before the solve without one, S.
const GMIN_TARGET: f64 = 1e-12;
/// The largest factor between gmin steps.
const GMIN_FACTOR: f64 = 10.0;
/// Gmin stepping gives up when it can't step by even this factor.
const GMIN_MIN_FACTOR: f64 = 1.00005;
/// The first source step, and the smallest before giving up, as fractions
/// of full scale.
const SOURCE_FIRST: f64 = 1e-3;
const SOURCE_MIN: f64 = 1e-7;
/// The most steps, failed ones included, either method takes.
const MAX_STEPS: usize = 1000;

/// Newton's state: every unknown, and every evaluation point.
#[derive(Clone)]
struct Point {
    x: Vec<f64>,
    eval: Vec<f64>,
}

/// The DC solution of `c` with linear stamps `lin`. Newton-Raphson runs
/// first, from the guess `x` and evaluation points `eval` (which receive the
/// answer); if it fails and the circuit is nonlinear, each stepping method
/// that `options` allows is tried from scratch. If they fail too, the error
/// is the direct solve's, saying what else was tried.
pub(crate) fn dc_solve(
    c: &Circuit,
    lin: &[Lin],
    x: &mut [f64],
    eval: &mut [f64],
    options: &Options,
    context: &str,
    analysis: &str,
) -> Result<(), SimError> {
    let direct = match dc_newton(c, lin, x, eval, options, context, analysis) {
        Ok(_) => return Ok(()),
        Err(e) => e,
    };
    if c.nonlinear.is_empty() {
        return Err(direct);
    }
    let solve = |lin: &[Lin], p: &mut Point| {
        dc_newton(c, lin, &mut p.x, &mut p.eval, options, context, analysis).ok()
    };
    let mut tried = Vec::new();
    for (allowed, name, step) in [
        (
            options.gmin_stepping,
            "gmin stepping",
            gmin_stepping as Stepper,
        ),
        (options.source_stepping, "source stepping", source_stepping),
    ] {
        if !allowed {
            continue;
        }
        if let Some(p) = step(c, lin, options.dc_max_iterations, &solve) {
            x.copy_from_slice(&p.x);
            eval.copy_from_slice(&p.eval);
            return Ok(());
        }
        tried.push(name);
    }
    Err(match direct {
        SimError::NoConvergence { analysis, detail } if !tried.is_empty() => {
            SimError::NoConvergence {
                analysis,
                detail: format!(
                    "{detail}. No solution was found by {} either",
                    tried.join(" or ")
                ),
            }
        }
        other => other,
    })
}

/// Solves the circuit with the given linear stamps, from and into a point,
/// and says how many iterations it took; `None` if it fails (the point is
/// then unspecified).
type Solve<'a> = dyn Fn(&[Lin], &mut Point) -> Option<usize> + 'a;
type Stepper = fn(&Circuit, &[Lin], usize, &Solve) -> Option<Point>;

/// Where a DC solution from scratch starts.
fn from_scratch(c: &Circuit) -> Point {
    Point {
        x: vec![0.0; c.u.len()],
        eval: dc_start(c),
    }
}

fn gmin_stepping(c: &Circuit, lin: &[Lin], max_iterations: usize, solve: &Solve) -> Option<Point> {
    let mut stamps = lin.to_vec();
    let mut good = from_scratch(c);
    let mut good_gmin = GMIN_START;
    let mut factor = GMIN_FACTOR;
    let mut gmin = good_gmin / factor;
    for _ in 0..MAX_STEPS {
        stamps.truncate(lin.len());
        stamps.extend((0..c.u.node_count()).map(|k| Lin::G {
            a: Some(k),
            b: None,
            g: gmin,
        }));
        let mut p = good.clone();
        timing::count(Counter::GminSteps, 1);
        match solve(&stamps, &mut p) {
            Some(iterations) => {
                good = p;
                if gmin <= GMIN_TARGET {
                    return solve(lin, &mut good).map(|_| good);
                }
                if iterations <= max_iterations / 4 {
                    factor = (factor * factor.sqrt()).min(GMIN_FACTOR);
                } else if iterations > 3 * max_iterations / 4 {
                    factor = factor.sqrt().max(GMIN_MIN_FACTOR);
                }
                good_gmin = gmin;
                gmin = (gmin / factor).max(GMIN_TARGET);
            }
            None => {
                if factor < GMIN_MIN_FACTOR {
                    return None;
                }
                factor = factor.sqrt().sqrt();
                gmin = good_gmin / factor;
            }
        }
    }
    None
}

/// `lin` with every independent source at `scale` times its value. At DC
/// they are the only terms on the right-hand side.
fn scale_sources(lin: &[Lin], scale: f64) -> Vec<Lin> {
    let mut out = lin.to_vec();
    for l in &mut out {
        match l {
            Lin::I { amps: v, .. } | Lin::Branch { volts: v, .. } | Lin::Terms { rhs: v, .. } => {
                *v *= scale
            }
            Lin::G { .. } => {}
        }
    }
    out
}

fn source_stepping(
    c: &Circuit,
    lin: &[Lin],
    max_iterations: usize,
    solve: &Solve,
) -> Option<Point> {
    let off = scale_sources(lin, 0.0);
    let mut good = from_scratch(c);
    if solve(&off, &mut good).is_none() {
        good = gmin_stepping(c, &off, max_iterations, solve)?;
    }
    let (mut done, mut raise) = (0.0, SOURCE_FIRST);
    for _ in 0..MAX_STEPS {
        let scale = f64::min(done + raise, 1.0);
        let mut p = good.clone();
        timing::count(Counter::SourceSteps, 1);
        match solve(&scale_sources(lin, scale), &mut p) {
            Some(_) if scale == 1.0 => return Some(p),
            Some(iterations) => {
                good = p;
                done = scale;
                if iterations <= max_iterations / 4 {
                    raise *= 1.5;
                } else if iterations > 3 * max_iterations / 4 {
                    raise *= 0.5;
                }
            }
            None => {
                raise = (raise / 10.0).min(0.01);
                if raise < SOURCE_MIN {
                    return None;
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{run_with, AnalysisResult};
    use spice_devices::DcMode;

    const SCHMITT: &str = "Vcc vcc 0 12\nVin in 0 6\nQ1 c1 in e qn\nQ2 c2 b2 e qn\n\
        Rc1 vcc c1 1k\nRc2 vcc c2 1k\nR1 c1 b2 10k\nR2 b2 0 10k\nRe e 0 100\n\
        .model qn NPN(IS=1e-15 BF=1000 VAF=10)";

    fn circuit(body: &str) -> (Circuit, Vec<Lin>) {
        let n = spice_netlist::parse(&format!("t\n{body}\n.end\n")).unwrap();
        let c = Circuit::compile(&n, &Default::default()).unwrap();
        let lin = c.dc_stamps(DcMode::Op).unwrap();
        (c, lin)
    }

    #[test]
    fn stepping_finds_the_direct_answer() {
        // Circuits with one operating point: every way there must agree.
        let o = Options::default();
        for body in [
            "V1 in 0 5\nR1 in a 1k\nD1 a 0 dm\n.model dm D(RS=1)",
            "V1 in 0 -1k\nR1 in a 1\nD1 a b dm\nD2 b 0 dm\n.model dm D",
            "V1 c 0 12\nI1 0 b 10u\nQ1 c b e qn\nR1 e 0 1k\n.model qn NPN(VAF=50)",
            "V1 d 0 3.3\nV2 g 0 1.5\nM1 o g 0 0 nm\nM2 o g d d pm\n\
             .model nm NMOS(VTO=0.7 LAMBDA=0.02)\n.model pm PMOS(VTO=-0.7 LAMBDA=0.02)",
        ] {
            let (c, lin) = circuit(body);
            let solve = |lin: &[Lin], p: &mut Point| {
                dc_newton(&c, lin, &mut p.x, &mut p.eval, &o, "here", "op").ok()
            };
            let mut direct = from_scratch(&c);
            solve(&lin, &mut direct).expect("direct Newton converges");
            for (name, step) in [
                ("gmin", gmin_stepping as Stepper),
                ("source", source_stepping),
            ] {
                let p = step(&c, &lin, o.dc_max_iterations, &solve)
                    .unwrap_or_else(|| panic!("{body}: {name} stepping failed"));
                for (got, want) in p.x.iter().zip(&direct.x) {
                    let tol = 1e-8 * want.abs() + 1e-11;
                    assert!((got - want).abs() <= tol, "{body}: {name}: {got} {want}");
                }
            }
        }
    }

    /// `body`'s operating point with the iteration cap `cap`, by direct
    /// Newton and the stepping methods allowed.
    fn op(body: &str, cap: usize, gmin: bool, source: bool) -> Result<f64, SimError> {
        let n = spice_netlist::parse(&format!("t\n{body}\n.op\n.end\n")).unwrap();
        let o = Options {
            dc_max_iterations: cap,
            gmin_stepping: gmin,
            source_stepping: source,
            ..Options::default()
        };
        match &run_with(&n, &o)?[..] {
            [AnalysisResult::Op(op)] => Ok(op.voltages["e"]),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn each_method_rescues_a_failed_direct_solve() {
        // Twelve iterations aren't enough from scratch, but are for each step.
        let want = op(SCHMITT, 100, false, false).unwrap();
        for (gmin, source) in [(true, false), (false, true), (true, true)] {
            timing::start();
            let got = op(SCHMITT, 12, gmin, source).unwrap();
            let work = timing::stop().unwrap().total;
            // (Gmin stepping goes first, and is enough.)
            assert_eq!(work.count(Counter::GminSteps) > 0, gmin);
            assert_eq!(work.count(Counter::SourceSteps) > 0, source && !gmin);
            assert!(
                (got - want).abs() < 1e-9,
                "{gmin} {source}: {got} vs {want}"
            );
        }
        // With neither, or too few iterations for any step, it is an error
        // that says what was tried.
        let e = op(SCHMITT, 12, false, false).unwrap_err().to_string();
        assert!(
            e.contains("in 12 iterations") && !e.contains("stepping"),
            "{e}"
        );
        let e = op(SCHMITT, 2, true, true).unwrap_err().to_string();
        assert!(
            e.contains("by gmin stepping or source stepping either"),
            "{e}"
        );
    }

    #[test]
    fn held_nodes_are_reached_by_stepping_too() {
        // Holding c2 far from where it settles, direct Newton fails even at
        // the default cap.
        let want = op(SCHMITT, 100, false, false).unwrap();
        let hinted = format!("{SCHMITT}\n.nodeset v(c2)=11");
        let got = op(&hinted, 100, true, false).unwrap();
        assert!((got - want).abs() < 1e-9, "{got} vs {want}");
        let e = op(&hinted, 100, false, false).unwrap_err().to_string();
        assert!(e.contains("with the .nodeset voltages held"), "{e}");

        let start = |gmin_stepping| {
            let src = format!("t\n{SCHMITT}\n.ic v(c2)=11\n.tran 1u 2u\n.end\n");
            let o = Options {
                gmin_stepping,
                source_stepping: false,
                ..Options::default()
            };
            match &run_with(&spice_netlist::parse(&src).unwrap(), &o)?[..] {
                [AnalysisResult::Tran(w)] => Ok::<_, SimError>(w.voltages["c2"][0]),
                other => panic!("{other:?}"),
            }
        };
        assert!((start(true).unwrap() - 11.0).abs() < 1e-6);
        let e = start(false).unwrap_err().to_string();
        assert!(e.contains("with the .ic voltages held"), "{e}");
    }
}
