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
//! A circuit whose transistors feed back on each other (a multivibrator, a
//! Schmitt trigger) jumps for another reason. It flips when the state it is in
//! stops existing, with nothing nearby to go on from, and if the transistors
//! have no capacitance it flips in no time at all. Newton-Raphson, starting
//! from the old state, then has no solution to converge to, or only a far
//! one. [`Stepper::fall`] finds the new state as the circuit itself does, by
//! following it on its way there.
//!
//! Next to such a flip, rounding is all that decides which side of it a very
//! short step lands on: the solution wanders about the edge, and each look
//! ahead finds a small jump. So where one crossing doesn't get the run away,
//! the next look is further ahead (up to [`STUCK_RES`]).
//!
//! Where a transistor's model gives it a negative capacitance (some BSIM
//! cards do), there may be no solution nearby to go on from. Newton-Raphson
//! doesn't converge then. Following such a circuit leads to voltages that make
//! no sense, back and forth without end, so a fall in which a device with a
//! charge of its own moves is refused ([`Stepper::charges_held`]). Nothing is
//! crossed, and the run ends in an error as it would have.

use super::{Stepper, Trial};
use crate::{newton, SimError};
use spice_devices::{Lin, Method, Step};
use spice_timing::{self as timing, Counter};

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
/// How far ahead to look, relative to the largest step, where the run is stuck:
/// where the last crossing didn't get it away, the step is about to fall below
/// the smallest one, or there is no solution nearby at [`CROSS_RES`].
const STUCK_RES: f64 = 1e-5;
/// A fall's steps ([`Stepper::fall`]), as the conductance to ground that a
/// node's capacitance comes to in one, S: in the first step, in the stiffest
/// that is tried, and where the capacitances are dropped (a tenth of `gmin`).
const FALL_START: f64 = 1.0;
const FALL_STIFFEST: f64 = 1e6;
const FALL_END: f64 = 1e-13;
/// The furthest a node may move in one step of a fall, V. A step that moves
/// one further is cut by `FALL_CUT`; after one that moves none by half as
/// much, the next is twice as long.
const FALL_MOVE: f64 = 0.1;
const FALL_CUT: f64 = 4.0;
/// The most steps of a fall, failed ones included. (The multivibrators this
/// was tried on take up to about 300.)
const MOST_FALL_STEPS: usize = 1000;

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
        // Next to a flip, small jumps follow each other: look further each time.
        let stuck = self.crossings > 0 || self.h < LOOK_AHEAD * self.h_min;
        let mut furthest = if stuck { STUCK_RES } else { CROSS_RES } * self.h_max;
        let mut long = LOOK_AHEAD * self.h.max(self.h_min);
        for _ in 0..self.crossings {
            long = (LOOK_AHEAD * long).min(furthest.max(long));
        }
        // (Closer than that to a breakpoint, there is nothing left to cross.)
        while next - self.now.t >= 2.0 * long {
            let Some((far, fell)) = self.leap(long)? else {
                return Ok(false);
            };
            if fell {
                // The circuit flips before that: the next look ends past it.
                furthest = furthest.max(STUCK_RES * self.h_max);
            }
            let Some((near, _)) = self.leap(long / SHORTER)? else {
                return Ok(false);
            };
            if self.moved(&near) > KEPT * self.moved(&far) {
                self.crossings += 1;
                self.healing = true;
                timing::count(Counter::StepsTried, 1);
                self.accept(near, shortest, false)?;
                return Ok(true);
            }
            long *= LOOK_AHEAD;
            if long > furthest {
                break;
            }
        }
        Ok(false)
    }

    /// A backward Euler step of length `h` from the last accepted point, with
    /// Newton-Raphson starting there, and whether the circuit had to fall to
    /// its solution because that doesn't converge. `None` if it can't.
    fn leap(&self, h: f64) -> Result<Option<(Trial, bool)>, SimError> {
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
        let fell = newton::solve(c, &lin, &mut x, &mut eval, &params).is_err();
        if fell && !self.fall(&lin, &params, &mut x, &mut eval) {
            return Ok(None);
        }
        let trial = Trial {
            step,
            hits: false,
            x,
            eval,
            event: false,
        };
        Ok(Some((trial, fell)))
    }

    /// Solve the step with linear part `lin` where Newton-Raphson finds no
    /// solution from the last accepted point: let the circuit fall to one.
    /// Returns whether it got there, with the solution in `x` and `eval`.
    ///
    /// Any real circuit has some capacitance at every node, however small, and
    /// that is what its voltages follow while it flips. So each node gets one
    /// to ground, and backward Euler steps follow the voltages until they
    /// settle. The step's own companion models hold the circuit's capacitors
    /// and inductors as they are meanwhile. How large the capacitances are
    /// only sets the time scale, which nothing here depends on. No node moves
    /// by more than [`FALL_MOVE`] in a step, so that none can leap to a
    /// solution the circuit wouldn't have come to.
    ///
    /// The last step is without them, so the answer solves the circuit's own
    /// equations, to the usual tolerances.
    fn fall(
        &self,
        lin: &[Lin],
        params: &newton::Params,
        x: &mut Vec<f64>,
        eval: &mut Vec<f64>,
    ) -> bool {
        let nodes = self.c.u.node_count();
        let params = &newton::Params {
            max_iterations: self.options.tran_max_iterations,
            ..*params
        };
        let mut held = lin.to_vec();
        x.copy_from_slice(&self.now.x);
        let mut g = FALL_START;
        for _ in 0..MOST_FALL_STEPS {
            held.truncate(lin.len());
            if g > FALL_END {
                for (node, &v) in x[..nodes].iter().enumerate() {
                    held.push(Lin::G {
                        a: Some(node),
                        b: None,
                        g,
                    });
                    held.push(Lin::I {
                        from: None,
                        to: Some(node),
                        amps: g * v,
                    });
                }
            }
            let mut to = x.clone();
            let mut points = self.eval_at(x);
            let moved = match newton::solve(self.c, &held, &mut to, &mut points, params) {
                Ok(_) => furthest(&to[..nodes], x),
                Err(_) => f64::INFINITY,
            };
            if moved > FALL_MOVE {
                g *= FALL_CUT;
                if g > FALL_STIFFEST {
                    return false;
                }
                continue;
            }
            *x = to;
            if g <= FALL_END {
                *eval = points;
                return self.charges_held(eval);
            }
            if moved < FALL_MOVE / 2.0 {
                g /= 2.0;
            }
        }
        false
    }

    /// Whether every nonlinear device that stores charge is still where it was
    /// at the last accepted point, going by its evaluation points `eval`.
    ///
    /// Nothing flips faster than a charge can move, so a device that has any
    /// holds its voltages. If they move while its charge stays, its capacitance
    /// is zero or negative, and where the fall ended means nothing.
    fn charges_held(&self, eval: &[f64]) -> bool {
        let before = self.eval_at(&self.now.x);
        self.c.nonlinear().all(|(_, slot, states)| {
            self.now.hist[states].iter().all(|h| h.y == 0.0)
                || furthest(&eval[slot.clone()], &before[slot]) < FALL_MOVE
        })
    }

    /// The furthest any node voltage moves in `trial`.
    fn moved(&self, trial: &Trial) -> f64 {
        let nodes = self.c.u.node_count();
        furthest(&trial.x[..nodes], &self.now.x)
    }
}

/// The largest difference between two sets of voltages.
fn furthest(a: &[f64], b: &[f64]) -> f64 {
    let moves = a.iter().zip(b).map(|(a, b)| (a - b).abs());
    moves.fold(0.0, f64::max)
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
        let c = Circuit::compile(&netlist, &Default::default()).unwrap();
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
