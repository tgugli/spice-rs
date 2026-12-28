//! Where a run's time goes: how long it spends in each [`Phase`], and how
//! much work it does ([`Counter`]).
//!
//! [`start`] turns recording on for the current thread and [`stop`] turns it
//! off and returns the [`Report`]. In between, code says what it is doing
//! with [`enter`]:
//!
//! ```
//! use spice_timing::{enter, Phase};
//! spice_timing::start();
//! {
//!     let _t = enter(Phase::Solve);
//!     // Time here goes to `Solve`, except inside another `enter`.
//! }
//! println!("{}", spice_timing::stop().unwrap());
//! ```
//!
//! There is always exactly one current phase, and all time goes to it, so no
//! time is counted twice and the phases add up to the total. What nothing
//! claims goes to [`Phase::Other`], where it can be seen.
//!
//! [`stop_clock`] goes on counting work without timing it, which costs next
//! to nothing: it is what every `spice-rs` run does, for [`Report::counts`].
//!
//! With recording off, which is the default, each call only tests a flag.
//! With it on, each `enter` reads the clock twice, so the phases are entered
//! once per loop over the devices or per matrix operation, never per device
//! or per matrix entry. Nothing here can change a result.

use std::cell::{Cell, RefCell};
use std::fmt;
use std::time::{Duration, Instant};

/// What a run spends time on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Reading and parsing the netlist.
    Parse,
    /// Making devices and numbering unknowns, for every point of a DC sweep.
    Build,
    /// Devices' linear parts, and capacitors' and inductors' companion models.
    LinearParts,
    /// Nonlinear devices, linearized and stamped; in small-signal analyses,
    /// every device's stamps.
    Linearize,
    /// Nonlinear devices' currents and charges at a new solution.
    Currents,
    /// Where to evaluate nonlinear devices next, with step limiting.
    EvalPoints,
    /// Assembling the matrix from its stamps, and scaling it.
    Assemble,
    /// Finding the elimination order.
    Order,
    /// Factorizations that choose their pivots.
    Factor,
    /// Factorizations that reuse the last one's pivots.
    Refactor,
    /// Triangular solves and iterative refinement.
    Solve,
    /// Checking the accuracy of an answer.
    Check,
    /// Newton-Raphson's own work, such as its convergence test.
    Newton,
    /// Transient step control.
    StepControl,
    /// Collecting, measuring and writing results.
    Results,
    /// Everything else.
    Other,
}

/// A count of work done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Counter {
    /// Points of a DC sweep.
    SweepPoints,
    /// Steps of gmin stepping, failed ones included.
    GminSteps,
    /// Steps of source stepping, failed ones included.
    SourceSteps,
    /// Newton-Raphson iterations at DC.
    DcIterations,
    /// Newton-Raphson iterations in transient steps.
    TranIterations,
    /// Newton-Raphson solves that ended without an answer.
    NewtonFailures,
    /// Time steps solved or tried.
    StepsTried,
    /// Those thrown away because they weren't accurate enough.
    StepsInaccurate,
    /// Those that Newton-Raphson didn't converge in.
    StepsUnconverged,
    /// Those retaken shorter to find when a switch changes.
    StepsSwitching,
    /// Linear systems solved.
    Systems,
    /// Elimination orders found.
    Orderings,
    /// Factorizations that chose their pivots.
    Factorizations,
    /// Factorizations that reused the last one's pivots.
    Refactorizations,
    /// Corrections computed in iterative refinement.
    Refinements,
    /// Answers whose accuracy was checked in full.
    Checks,
    /// Systems solved with more digits than an `f64` has.
    Extended,
}

/// The size of the largest system.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Size {
    Devices,
    Equations,
    /// Entries of the matrix.
    MatrixEntries,
    /// Entries of its factors `L` and `U` together (not known with the block
    /// solver).
    FactorEntries,
}

const PHASES: usize = Phase::Other as usize + 1;
const COUNTERS: usize = Counter::Extended as usize + 1;
const SIZES: usize = Size::FactorEntries as usize + 1;

/// The time and work of one analysis, or of a whole run.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Tally {
    times: [Duration; PHASES],
    counts: [u64; COUNTERS],
    sizes: [usize; SIZES],
    /// The part of `times` that is in Newton-Raphson solves.
    newton: Duration,
}

impl Tally {
    pub fn time(&self, phase: Phase) -> Duration {
        self.times[phase as usize]
    }

    pub fn count(&self, counter: Counter) -> u64 {
        self.counts[counter as usize]
    }

    pub fn size(&self, size: Size) -> usize {
        self.sizes[size as usize]
    }

    /// The time of every phase together.
    pub fn total(&self) -> Duration {
        self.times.iter().sum()
    }

    fn add(&mut self, other: &Tally) {
        for (a, b) in self.times.iter_mut().zip(&other.times) {
            *a += *b;
        }
        for (a, b) in self.counts.iter_mut().zip(&other.counts) {
            *a += b;
        }
        for (a, b) in self.sizes.iter_mut().zip(&other.sizes) {
            *a = (*a).max(*b);
        }
        self.newton += other.newton;
    }

    /// The time in Newton-Raphson solves ([`newton`]), whatever the phase.
    pub fn newton_time(&self) -> Duration {
        self.newton
    }

    fn sum(&self, phases: &[Phase]) -> Duration {
        phases.iter().map(|&p| self.time(p)).sum()
    }

    fn iterations(&self) -> u64 {
        self.count(Counter::DcIterations) + self.count(Counter::TranIterations)
    }

    /// Time steps that were kept.
    fn steps_kept(&self) -> u64 {
        let lost = [
            Counter::StepsInaccurate,
            Counter::StepsUnconverged,
            Counter::StepsSwitching,
        ];
        let lost = lost.iter().map(|&c| self.count(c)).sum();
        self.count(Counter::StepsTried).saturating_sub(lost)
    }
}

/// What [`stop`] returns. Its `Display` is the table that
/// `spice-rs --timing` prints.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// Each analysis, by its card's name, in order.
    pub analyses: Vec<(String, Tally)>,
    /// The whole run, with what is outside the analyses too.
    pub total: Tally,
}

struct Recorder {
    phase: Phase,
    /// When `phase` was last charged.
    since: Instant,
    analyses: Vec<(String, Tally)>,
    /// Whether the last of `analyses` is running.
    in_analysis: bool,
    /// Whether a Newton-Raphson solve is running.
    in_newton: bool,
    outside: Tally,
}

impl Recorder {
    fn tally(&mut self) -> &mut Tally {
        match self.analyses.last_mut() {
            Some((_, tally)) if self.in_analysis => tally,
            _ => &mut self.outside,
        }
    }

    /// Charge the time since the last call to the current phase.
    fn charge(&mut self) {
        if !CLOCK.get() {
            return;
        }
        let now = Instant::now();
        let time = now - self.since;
        self.since = now;
        let phase = self.phase as usize;
        let in_newton = self.in_newton;
        let tally = self.tally();
        tally.times[phase] += time;
        if in_newton {
            tally.newton += time;
        }
    }
}

thread_local! {
    /// Whether work is counted, and whether time is taken too.
    static ON: Cell<bool> = const { Cell::new(false) };
    static CLOCK: Cell<bool> = const { Cell::new(false) };
    static RECORDER: RefCell<Option<Recorder>> = const { RefCell::new(None) };
}

#[cold]
fn with(f: impl FnOnce(&mut Recorder)) {
    RECORDER.with(|r| {
        if let Some(r) = r.borrow_mut().as_mut() {
            f(r);
        }
    });
}

/// Start recording on this thread, forgetting any recording in progress.
pub fn start() {
    RECORDER.set(Some(Recorder {
        phase: Phase::Other,
        since: Instant::now(),
        analyses: Vec::new(),
        in_analysis: false,
        in_newton: false,
        outside: Tally::default(),
    }));
    ON.set(true);
    CLOCK.set(true);
}

/// Go on counting work, but not time. Call it outside every phase.
pub fn stop_clock() {
    CLOCK.set(false);
}

/// Stop recording on this thread: what it recorded, or `None` if it wasn't.
pub fn stop() -> Option<Report> {
    ON.set(false);
    let mut r = RECORDER.take()?;
    r.charge();
    CLOCK.set(false);
    let mut total = r.outside;
    for (_, tally) in &r.analyses {
        total.add(tally);
    }
    Some(Report {
        analyses: r.analyses,
        total,
    })
}

/// Ends a phase when dropped: the one before goes on.
#[must_use = "the phase ends when this is dropped"]
pub struct InPhase(Option<Phase>);

/// Charge time to `phase` until the result is dropped.
#[inline]
pub fn enter(phase: Phase) -> InPhase {
    let mut before = None;
    if CLOCK.get() {
        with(|r| {
            r.charge();
            before = Some(std::mem::replace(&mut r.phase, phase));
        });
    }
    InPhase(before)
}

impl Drop for InPhase {
    #[inline]
    fn drop(&mut self) {
        if let Some(before) = self.0 {
            with(|r| {
                r.charge();
                r.phase = before;
            });
        }
    }
}

/// Ends a Newton-Raphson solve when dropped.
#[must_use = "the solve ends when this is dropped"]
pub struct InNewton(InPhase);

/// Enter [`Phase::Newton`], and count all time until the result is dropped,
/// in whichever phase, as a Newton-Raphson solve's. (They don't nest.)
pub fn newton() -> InNewton {
    let phase = enter(Phase::Newton);
    if CLOCK.get() {
        with(|r| r.in_newton = true);
    }
    InNewton(phase)
}

impl Drop for InNewton {
    fn drop(&mut self) {
        if self.0 .0.is_some() {
            with(|r| {
                r.charge();
                r.in_newton = false;
            });
        }
    }
}

/// Ends an analysis when dropped.
#[must_use = "the analysis ends when this is dropped"]
pub struct InAnalysis(());

/// Record what happens until the result is dropped as part of the analysis
/// `name`. (They don't nest.)
pub fn analysis(name: &str) -> InAnalysis {
    if ON.get() {
        with(|r| {
            r.charge();
            r.analyses.push((name.to_owned(), Tally::default()));
            r.in_analysis = true;
        });
    }
    InAnalysis(())
}

impl Drop for InAnalysis {
    fn drop(&mut self) {
        if ON.get() {
            with(|r| {
                r.charge();
                r.in_analysis = false;
            });
        }
    }
}

/// Add `n` to `counter`.
#[inline]
pub fn count(counter: Counter, n: u64) {
    if ON.get() {
        with(|r| r.tally().counts[counter as usize] += n);
    }
}

/// Note a system whose `size` is `n`: the largest is kept.
#[inline]
pub fn size(size: Size, n: usize) {
    if ON.get() {
        with(|r| {
            let largest = &mut r.tally().sizes[size as usize];
            *largest = (*largest).max(n);
        });
    }
}

/// The rows of the time table: a phase on its own, or a group and its parts.
const ROWS: &[(&str, &[(&str, Phase)])] = &[
    ("Read netlist", &[("", Phase::Parse)]),
    ("Build circuit", &[("", Phase::Build)]),
    (
        "Devices",
        &[
            ("linear parts", Phase::LinearParts),
            ("linearize and stamp", Phase::Linearize),
            ("currents and charges", Phase::Currents),
            ("limiting", Phase::EvalPoints),
        ],
    ),
    (
        "Matrix",
        &[
            ("assemble and scale", Phase::Assemble),
            ("order", Phase::Order),
            ("factor, new pivots", Phase::Factor),
            ("factor, same pivots", Phase::Refactor),
            ("solve and refine", Phase::Solve),
        ],
    ),
    ("Accuracy checks", &[("", Phase::Check)]),
    ("Newton-Raphson", &[("", Phase::Newton)]),
    ("Step control", &[("", Phase::StepControl)]),
    ("Results", &[("", Phase::Results)]),
    ("Everything else", &[("", Phase::Other)]),
];

type Count = fn(&Tally) -> u64;

/// The rows of the work table.
const WORK: &[(&str, Count)] = &[
    ("Devices", |t| t.size(Size::Devices) as u64),
    ("Equations", |t| t.size(Size::Equations) as u64),
    ("Matrix entries", |t| t.size(Size::MatrixEntries) as u64),
    ("Factor entries", |t| t.size(Size::FactorEntries) as u64),
    ("Time steps kept", Tally::steps_kept),
    ("  redone, inaccurate", |t| {
        t.count(Counter::StepsInaccurate)
    }),
    ("  redone, unconverged", |t| {
        t.count(Counter::StepsUnconverged)
    }),
    ("  redone, switching", |t| t.count(Counter::StepsSwitching)),
    ("DC sweep points", |t| t.count(Counter::SweepPoints)),
    ("Gmin steps", |t| t.count(Counter::GminSteps)),
    ("Source steps", |t| t.count(Counter::SourceSteps)),
    ("Newton iterations, DC", |t| t.count(Counter::DcIterations)),
    ("Newton iterations, tran", |t| {
        t.count(Counter::TranIterations)
    }),
    ("Newton failures", |t| t.count(Counter::NewtonFailures)),
    ("Systems solved", |t| t.count(Counter::Systems)),
    ("  orderings", |t| t.count(Counter::Orderings)),
    ("  factored, new pivots", |t| {
        t.count(Counter::Factorizations)
    }),
    ("  factored, same pivots", |t| {
        t.count(Counter::Refactorizations)
    }),
    ("  refinement steps", |t| t.count(Counter::Refinements)),
    ("  with more digits", |t| t.count(Counter::Extended)),
    ("Answers checked", |t| t.count(Counter::Checks)),
];

const LABEL: usize = 26;
const COLUMN: usize = 12;

/// `n` of `what`, a plural in `s`: "1 step", "2 steps".
fn number(n: u64, what: &str) -> String {
    let what = match n {
        1 => what.strip_suffix('s').unwrap_or(what),
        _ => what,
    };
    format!("{n} {what}")
}

impl Tally {
    /// The work at DC, and in a transient's steps if there are any.
    fn work(&self) -> String {
        let some = |counter, what| match self.count(counter) {
            0 => None,
            n => Some(number(n, what)),
        };
        let mut parts: Vec<String> = [
            some(Counter::SweepPoints, "sweep points"),
            some(Counter::GminSteps, "gmin steps"),
            some(Counter::SourceSteps, "source steps"),
        ]
        .into_iter()
        .flatten()
        .collect();
        parts.push(number(
            self.count(Counter::DcIterations),
            "Newton iterations",
        ));
        let dc = parts.join(", ");
        if self.count(Counter::TranIterations) == 0 {
            return dc;
        }
        let mut steps = number(self.steps_kept(), "time steps");
        let redone: Vec<String> = [
            (Counter::StepsInaccurate, "inaccurate"),
            (Counter::StepsUnconverged, "unconverged"),
            (Counter::StepsSwitching, "switching"),
        ]
        .into_iter()
        .filter(|&(counter, _)| self.count(counter) > 0)
        .map(|(counter, why)| format!("{} {why}", self.count(counter)))
        .collect();
        if !redone.is_empty() {
            steps += &format!(" (redone: {})", redone.join(", "));
        }
        let iterations = number(self.count(Counter::TranIterations), "Newton iterations");
        format!("{steps}, {iterations}; DC start: {dc}")
    }
}

impl Report {
    /// The steps and iterations each analysis took, a line for each.
    pub fn counts(&self) -> String {
        self.analyses
            .iter()
            .map(|(name, t)| format!("{name}: {}\n", t.work()))
            .collect()
    }
}

impl fmt::Display for Report {
    /// The times, then the work. There is a column for each analysis if there
    /// are several, and one for the whole run. Rows of zeros are left out.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut columns: Vec<(&str, &Tally)> = Vec::new();
        if self.analyses.len() > 1 {
            columns.extend(self.analyses.iter().map(|(name, t)| (name.as_str(), t)));
        }
        columns.push(("total", &self.total));
        let total = self.total.total();
        let (unit, per_second) = if total >= Duration::from_secs(1) {
            ("s", 1.0)
        } else {
            ("ms", 1e3)
        };

        let header = |f: &mut fmt::Formatter, title: &str| {
            write!(f, "{title:LABEL$}")?;
            for (name, _) in &columns {
                write!(f, "{name:>COLUMN$}")?;
            }
            Ok(())
        };
        let times = |f: &mut fmt::Formatter, label: &str, phases: &[Phase]| {
            let all = self.total.sum(phases);
            if all.is_zero() {
                return Ok(());
            }
            write!(f, "{label:LABEL$}")?;
            for (_, t) in &columns {
                let time = t.sum(phases).as_secs_f64() * per_second;
                write!(f, "{time:>COLUMN$.3}")?;
            }
            let share = 100.0 * all.as_secs_f64() / total.as_secs_f64();
            writeln!(f, "{share:>7.1}%")
        };

        header(f, &format!("Time ({unit})"))?;
        writeln!(f, "{:>8}", "share")?;
        let mut every = Vec::new();
        for (label, parts) in ROWS {
            let phases: Vec<Phase> = parts.iter().map(|&(_, p)| p).collect();
            times(f, label, &phases)?;
            if parts.len() > 1 {
                for (part, phase) in *parts {
                    times(f, &format!("  {part}"), &[*phase])?;
                }
            }
            every.extend(phases);
        }
        times(f, "Total", &every)?;

        writeln!(f)?;
        header(f, "Work")?;
        writeln!(f)?;
        for (label, count) in WORK {
            if count(&self.total) == 0 {
                continue;
            }
            write!(f, "{label:LABEL$}")?;
            for (_, t) in &columns {
                write!(f, "{:>COLUMN$}", count(t))?;
            }
            writeln!(f)?;
        }
        if self.total.iterations() > 0 {
            write!(f, "{:LABEL$}", "Time per iteration (us)")?;
            for (_, t) in &columns {
                let time = t.newton_time().as_secs_f64() * 1e6;
                match t.iterations() {
                    0 => write!(f, "{:>COLUMN$}", "-")?,
                    n => write!(f, "{:>COLUMN$.3}", time / n as f64)?,
                }
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread::sleep;

    const TICK: Duration = Duration::from_millis(5);

    #[test]
    fn nothing_is_recorded_until_it_is_started() {
        let _t = enter(Phase::Solve);
        count(Counter::Systems, 1);
        assert_eq!(stop(), None);
    }

    #[test]
    fn time_goes_to_the_innermost_phase_only() {
        let run = Instant::now();
        start();
        {
            let _outer = enter(Phase::StepControl);
            sleep(TICK);
            {
                let _inner = enter(Phase::Solve);
                sleep(4 * TICK);
            }
            sleep(TICK);
        }
        let report = stop().unwrap();
        let wall = run.elapsed();
        let t = &report.total;
        // (A sleep can be longer than asked for, never shorter.)
        assert!(t.time(Phase::Solve) >= 4 * TICK);
        assert!(t.time(Phase::StepControl) >= 2 * TICK);
        assert!(t.total() <= wall, "nothing is counted twice");
        assert_eq!(
            t.total(),
            t.time(Phase::Solve) + t.time(Phase::StepControl) + t.time(Phase::Other)
        );
    }

    #[test]
    fn a_newton_solve_has_every_phase_inside_it() {
        start();
        {
            let _t = enter(Phase::Solve);
            sleep(TICK);
        }
        {
            let _n = newton();
            let _t = enter(Phase::Solve);
            sleep(TICK);
        }
        sleep(TICK);
        let t = stop().unwrap().total;
        assert!(t.newton_time() >= TICK);
        assert!(t.newton_time() <= t.time(Phase::Solve) + t.time(Phase::Newton) - TICK);
    }

    #[test]
    fn the_total_is_the_analyses_and_what_is_around_them() {
        start();
        count(Counter::Systems, 1);
        for (name, n) in [(".op", 2), (".tran", 4)] {
            let _a = analysis(name);
            let _t = enter(Phase::Solve);
            count(Counter::Systems, n);
            size(Size::Equations, n as usize);
            size(Size::Equations, 1);
        }
        let report = stop().unwrap();
        let systems: Vec<_> = report
            .analyses
            .iter()
            .map(|(name, t)| (name.as_str(), t.count(Counter::Systems)))
            .collect();
        assert_eq!(systems, [(".op", 2), (".tran", 4)]);
        assert_eq!(report.total.count(Counter::Systems), 7);
        assert_eq!(report.total.size(Size::Equations), 4);
    }

    #[test]
    fn without_the_clock_only_work_is_recorded() {
        start();
        stop_clock();
        {
            let _a = analysis(".op");
            let _n = newton();
            count(Counter::DcIterations, 1);
            sleep(TICK);
        }
        let report = stop().unwrap();
        assert_eq!(report.total.total(), Duration::ZERO);
        assert_eq!(report.counts(), ".op: 1 Newton iteration\n");
    }

    #[test]
    fn counts_have_a_line_for_each_analysis() {
        start();
        {
            let _a = analysis(".dc");
            count(Counter::SweepPoints, 11);
            count(Counter::GminSteps, 5);
            count(Counter::DcIterations, 40);
        }
        {
            let _a = analysis(".tran");
            count(Counter::DcIterations, 9);
            count(Counter::StepsTried, 100);
            count(Counter::StepsInaccurate, 7);
            count(Counter::StepsSwitching, 1);
            count(Counter::TranIterations, 300);
        }
        assert_eq!(
            stop().unwrap().counts(),
            ".dc: 11 sweep points, 5 gmin steps, 40 Newton iterations\n\
             .tran: 92 time steps (redone: 7 inaccurate, 1 switching), 300 Newton iterations; \
             DC start: 9 Newton iterations\n"
        );
    }

    #[test]
    fn every_phase_has_a_row() {
        let mut rows: Vec<usize> = ROWS
            .iter()
            .flat_map(|(_, parts)| parts.iter().map(|&(_, p)| p as usize))
            .collect();
        rows.sort();
        assert_eq!(rows, (0..PHASES).collect::<Vec<_>>());
    }

    #[test]
    fn the_report_reads_as_a_table() {
        let mut op = Tally::default();
        op.times[Phase::Linearize as usize] = Duration::from_micros(1500);
        op.newton = Duration::from_micros(1200);
        op.counts[Counter::DcIterations as usize] = 3;
        let mut tran = Tally::default();
        tran.times[Phase::Linearize as usize] = Duration::from_millis(4);
        tran.times[Phase::Solve as usize] = Duration::from_micros(2500);
        tran.counts[Counter::StepsTried as usize] = 10;
        tran.counts[Counter::StepsInaccurate as usize] = 2;
        let mut total = Tally::default();
        total.times[Phase::Parse as usize] = Duration::from_millis(2);
        total.add(&op);
        total.add(&tran);
        let analyses = vec![(".op".into(), op), (".tran".into(), tran)];
        let report = Report { analyses, total };
        let want = "\
Time (ms)                          .op       .tran       total   share
Read netlist                     0.000       0.000       2.000   20.0%
Devices                          1.500       4.000       5.500   55.0%
  linearize and stamp            1.500       4.000       5.500   55.0%
Matrix                           0.000       2.500       2.500   25.0%
  solve and refine               0.000       2.500       2.500   25.0%
Total                            1.500       6.500      10.000  100.0%

Work                               .op       .tran       total
Time steps kept                      0           8           8
  redone, inaccurate                 0           2           2
Newton iterations, DC                3           0           3
Time per iteration (us)        400.000           -     400.000
";
        assert_eq!(report.to_string(), want);
    }
}
