//! Crossing a jump of the solution that no step is short enough to follow.
//!
//! A voltage held in place by a charging current jumps where the capacitance
//! that carries the current vanishes. The gate of a transistor does this:
//! Meyer's gate-source capacitance falls to exactly zero as the channel turns
//! off, faster the closer it gets, because the source is let go and moves
//! with it. The slope of the voltage grows without bound on the way there, and
//! the error checks (rightly) ask for ever shorter steps, down to where
//! rounding takes over.
//!
//! So once the step is down to [`CROSS_RES`], the run looks a little further
//! ahead, with two backward Euler steps of different lengths from the same
//! point. Where the solution is smooth, the shorter one moves the voltages
//! less in proportion. If it moves them about as far, they jump, and the run
//! goes on from its end: the circuit's equations hold there like after any
//! other step, and every charge is what the currents made it. Nothing is
//! interpolated or extrapolated.
//!
//! How far ahead the jump is depends on what makes it. The voltage across a
//! diode that takes the last of an inductor's current runs away logarithmically
//! as the current reaches the diode's leakage, and settles only after an
//! `L / R` with the diode's own `R`, which is next to nothing. So where the
//! first look sees a slope, the run looks further, up to what is still far
//! too short to see.
//!
//! Meyer's capacitances are averages over a step, so after a jump the first
//! solution isn't the last word: the next step has no part of the old
//! capacitance in it, and the voltages may move once more. That is another
//! jump, crossed like the first.
//!
//! Where a transistor's model gives it a negative capacitance (some BSIM
//! cards do), there may be no solution nearby to go on from. Newton-Raphson
//! doesn't converge then, nothing is crossed, and the run ends in an error as
//! it would have.

use super::{Stepper, Trial};
use crate::{newton, SimError};
use spice_devices::{Method, Step};

/// The step below which a jump is looked for, relative to the gap between the
/// breakpoints around it, or to the largest step if that is shorter.
const CROSS_RES: f64 = 1e-8;
/// How far ahead to look for it, in steps of the length that failed; then
/// this many times further each time, but not past [`CROSS_RES`] of the largest
/// step.
const LOOK_AHEAD: f64 = 10.0;
/// The shorter of the two steps that tell a jump from a steep slope is this
/// many times shorter, and must move the voltages by at least `KEPT` times as
/// much. (A slope would make that `1 / SHORTER`.)
const SHORTER: f64 = 4.0;
const KEPT: f64 = 0.5;
/// How many jumps may follow each other without a step of an ordinary length
/// between them. The circuits this is for take a few dozen at most; one that
/// jumps on and on has no solution to follow.
const MOST_CROSSINGS: usize = 50;

impl Stepper<'_> {
    /// If the step has become too short to go on, and a voltage jumps just
    /// ahead, cross the jump. Returns whether it did.
    pub(super) fn cross(&mut self, next: f64) -> Result<bool, SimError> {
        // (On an edge much shorter than a step, that is close to the smallest
        // step of all, or below it.)
        let shortest = (CROSS_RES * self.scale(next)).max(LOOK_AHEAD * self.h_min);
        if self.h >= shortest || self.crossings == MOST_CROSSINGS {
            return Ok(false);
        }
        let mut long = LOOK_AHEAD * self.h.max(self.h_min);
        // (Closer than that to a breakpoint, there is nothing left to cross.)
        while next - self.now.t >= 2.0 * long {
            let Some(far) = self.leap(long)? else {
                return Ok(false);
            };
            let Some(near) = self.leap(long / SHORTER)? else {
                return Ok(false);
            };
            if self.moved(&near) > KEPT * self.moved(&far) {
                self.crossings += 1;
                self.healing = true;
                self.accept(near, shortest, false)?;
                return Ok(true);
            }
            long *= LOOK_AHEAD;
            if long > CROSS_RES * self.h_max {
                break;
            }
        }
        Ok(false)
    }

    /// A backward Euler step of length `h` from the last accepted point, with
    /// Newton-Raphson starting there, or `None` if that doesn't converge.
    fn leap(&self, h: f64) -> Result<Option<Trial>, SimError> {
        let (c, now) = (self.c, &self.now);
        let t = now.t + h;
        let step = Step {
            tran: self.tran,
            t,
            h: t - now.t,
            method: Method::BackwardEuler,
        };
        let lin = self.logs.stamps(c, &step, &now.hist)?;
        let mut x = now.x.clone();
        let mut eval = self.eval_at(&x);
        let context = format!("in the transient analysis at t={t:e}");
        // Across a jump the solution is far from the guess.
        let params = newton::Params {
            max_iterations: self.options.dc_max_iterations,
            ..self.newton_params(&step, &context)
        };
        let solved = newton::solve(c, &lin, &mut x, &mut eval, &params).is_ok();
        Ok(solved.then_some(Trial {
            step,
            hits: false,
            x,
            eval,
            event: false,
        }))
    }

    /// The furthest any node voltage moves in `trial`.
    fn moved(&self, trial: &Trial) -> f64 {
        let nodes = self.c.u.node_count();
        let moves = trial.x.iter().zip(&self.now.x).take(nodes);
        moves.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
    }
}

#[cfg(test)]
mod tests {
    use crate::circuit::Circuit;
    use crate::tran::Stepper;
    use crate::{initial, Options};
    use spice_devices::Tran;

    /// However short the step has become, a voltage that is only steep isn't
    /// crossed: this one rises by 1 V in 1 ps, a millionth of a step.
    #[test]
    fn a_steep_voltage_is_no_jump() {
        let body = "V1 in 0 PULSE(0 1 1u 1p 1p 1m 2m)\nR1 in a 1\nC1 a 0 1f\n\
                    D1 a 0 dm\n.model dm D(IS=1e-14)";
        let netlist = spice_netlist::parse(&format!("t\n{body}\n.end\n")).unwrap();
        let c = Circuit::compile(&netlist).unwrap();
        let options = Options::default();
        let tran = Tran {
            tstep: 1e-6,
            tstop: 1e-4,
        };
        let start = initial::start(&c, &options, tran, 1e-6, false).unwrap();
        let mut run = Stepper::new(&c, start, tran, 1e-6, &options).unwrap();
        while run.now.t < 1e-6 {
            let next = run.breaks.next().unwrap();
            run.step(next).unwrap();
        }
        let (next, t) = (run.breaks.next().unwrap(), run.now.t);
        assert!(next - t < 1.1e-12, "on the edge");
        for h in [1e-9, 1e-10, 1e-11] {
            run.h = h * run.scale(next);
            assert!(!run.cross(next).unwrap());
            assert_eq!(run.now.t, t);
        }
    }
}
