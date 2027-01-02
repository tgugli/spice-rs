//! What `transition` makes of its input: a waveform that follows each jump of the
//! input after a delay, by a straight ramp of a given duration.
//!
//! A jump during an earlier ramp turns it round, or on, from where it is. As the
//! language says, a ramp that turns back has the slope that would take it from
//! the old target to the new one in the whole time, and one that goes on in the
//! same direction has the slope from where the old one started. (So it takes less
//! than the whole time, as an RC circuit's output would.) A jump whose ramp
//! starts before an earlier jump's has replaced that one.

/// A ramp.
#[derive(Debug, Clone, Copy)]
struct Ramp {
    /// When its input jumped.
    posted: f64,
    begin: f64,
    end: f64,
    /// Its value at `begin` and `end`.
    from: f64,
    to: f64,
    /// Where the slope is counted from.
    origin: f64,
}

/// What one `transition` asks for at a time point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Request {
    pub input: f64,
    /// When a ramp to `input` starts, if the input has just jumped.
    pub begin: f64,
    /// The durations of a ramp up and one down.
    pub rise: f64,
    pub fall: f64,
}

/// The waveform of one `transition`.
#[derive(Debug, Clone, Default)]
pub struct Ramps {
    first: f64,
    /// In the order of the jumps.
    ramps: Vec<Ramp>,
}

impl Ramps {
    /// The waveform of an input that has been `input` for ever.
    pub fn new(input: f64) -> Ramps {
        Ramps {
            first: input,
            ramps: Vec::new(),
        }
    }

    /// The input after the last jump.
    pub fn input(&self) -> f64 {
        self.ramps.last().map_or(self.first, |r| r.to)
    }

    /// Forget the jumps after time `t`, which the run has gone back to.
    pub fn go_back(&mut self, t: f64) {
        while self.ramps.pop_if(|r| r.posted > t).is_some() {}
    }

    /// The ramp that holds at `t`, or that ended last.
    fn at(&self, t: f64) -> Option<&Ramp> {
        self.ramps.iter().rev().find(|r| r.begin <= t)
    }

    pub fn value(&self, t: f64) -> f64 {
        match self.at(t) {
            None => self.first,
            Some(r) if t >= r.end => r.to,
            Some(r) => r.from + (r.to - r.from) * (t - r.begin) / (r.end - r.begin),
        }
    }

    /// The input jumped at `t`, as `new` says. A ramp takes at least `least`.
    /// Returns when the new one starts and ends.
    pub fn jump(&mut self, t: f64, new: &Request, least: f64) -> [f64; 2] {
        let begin = new.begin.max(t);
        let from = self.value(begin);
        let up = new.input > from;
        let origin = match self.at(begin) {
            Some(r) if begin < r.end => {
                if up == (r.to > r.from) {
                    r.origin
                } else {
                    r.to
                }
            }
            _ => from,
        };
        let whole = if up { new.rise } else { new.fall }.max(least);
        let part = (new.input - from) / (new.input - origin);
        // (Nothing is left of a ramp to where it is.)
        let part = if part.is_finite() {
            part.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let end = begin + whole * part;
        self.ramps.push(Ramp {
            posted: t,
            begin,
            end,
            from,
            to: new.input,
            origin,
        });
        [begin, end]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to(input: f64, begin: f64) -> Request {
        Request {
            input,
            begin,
            rise: 2.0,
            fall: 4.0,
        }
    }

    fn near(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-12, "{a} is not {b}");
    }

    #[test]
    fn a_ramp_starts_after_the_delay() {
        let mut r = Ramps::new(0.0);
        assert_eq!(r.jump(1.0, &to(2.0, 1.5), 0.0), [1.5, 3.5]);
        for (t, v) in [(1.0, 0.0), (1.5, 0.0), (2.5, 1.0), (3.5, 2.0), (9.0, 2.0)] {
            near(r.value(t), v);
        }
        assert_eq!(r.jump(10.0, &to(0.0, 10.0), 0.0), [10.0, 14.0]);
        near(r.value(11.0), 1.5);
    }

    #[test]
    fn a_ramp_that_turns_back_has_the_slope_of_a_whole_one() {
        let mut r = Ramps::new(0.0);
        r.jump(0.0, &to(1.0, 0.0), 0.0);
        // At 0.5 on the way to 1, back to 0: 1 in 4 s.
        assert_eq!(r.jump(1.0, &to(0.0, 1.0), 0.0), [1.0, 3.0]);
        near(r.value(2.0), 0.25);
    }

    #[test]
    fn a_ramp_that_goes_on_has_the_slope_from_its_start() {
        let mut r = Ramps::new(0.0);
        r.jump(0.0, &to(1.0, 0.0), 0.0);
        // At 0.5, on to 2: 2 in 2 s.
        assert_eq!(r.jump(1.0, &to(2.0, 1.0), 0.0), [1.0, 2.5]);
        near(r.value(2.0), 1.5);
    }

    #[test]
    fn jumps_wait_in_line_and_can_be_taken_back() {
        let mut r = Ramps::new(0.0);
        r.jump(0.0, &to(1.0, 10.0), 0.0);
        r.jump(5.0, &to(0.0, 15.0), 0.0);
        near(r.value(11.0), 0.5);
        near(r.value(15.0), 1.0);
        near(r.value(17.0), 0.5);
        r.go_back(4.0);
        near(r.value(17.0), 1.0);
        assert_eq!(r.input(), 1.0);
        // One that overtakes another replaces it.
        r.jump(6.0, &to(3.0, 8.0), 0.0);
        near(r.value(20.0), 3.0);
    }
}
