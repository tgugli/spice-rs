//! Analyses: DC operating point, DC sweep, transient, AC, transfer function,
//! sensitivity, noise, poles and zeros.
//!
//! [`run`] executes every analysis card in a netlist, in order, and returns
//! one [`AnalysisResult`] per card. After those come the numbers computed from
//! them: one result with every `.meas` card's value (see the `measure`
//! module), if there are any, then one per `.four` card (see `four`).
//!
//! Conventions, chosen to match ngspice so results compare directly:
//! - Node voltages are keyed by lowercase node name; ground is not included.
//! - Branch currents are reported for voltage sources and inductors, keyed by
//!   lowercase element name. Positive current flows into the element's first
//!   (+) node and through the element to its second node. A source delivering
//!   power therefore shows a negative current, as `i(v1)` does in ngspice.
//!
//! Errors are reported, never papered over: a Newton iteration that does not
//! converge, or a singular matrix, is an `Err`, not a best-effort answer.
//! So is an ill-conditioned matrix, whose answer could look right and be
//! wrong, and so is any analysis or device that isn't implemented yet: a
//! netlist is never simulated with part of it ignored.
//!
//! A netlist's `.options` are honored, known to be harmless, or refused: see
//! the `options` module.
//!
//! The analyses know no device by name: each element is a
//! [`spice_devices::Device`], and what each device supports in each
//! analysis is documented in its module in `spice-devices`. Implemented so
//! far:
//! - the DC operating point, by one linear solve for linear circuits and
//!   Newton-Raphson otherwise (see the `newton` module for damping,
//!   limiting and the convergence test), with gmin stepping and then source
//!   stepping where that fails (the `stepping` module). Internal nodes that
//!   devices add are not reported;
//! - the DC sweep (`.dc`) of an independent source, a resistor or the
//!   temperature, or of two of them nested, one operating point per sweep
//!   value, each started from the previous one (see the `sweep` module);
//! - small-signal AC (`.ac`), linearized at the operating point, and on the
//!   same linearized circuit the DC transfer function (`.tf`), DC
//!   sensitivity (`.sens`), noise (`.noise`) and poles and zeros (`.pz`),
//!   each in the module of its name;
//! - transient (`.tran`), backward Euler after each breakpoint and
//!   trapezoidal or second-order Gear otherwise, under local truncation
//!   error and interpolation error step control (see the `tran` module);
//! - `.nodeset`, `.ic` and `uic` (see the `initial` module).

mod ac;
mod circuit;
mod four;
mod initial;
mod linear;
mod measure;
mod newton;
mod noise;
mod options;
mod past;
mod pz;
mod sens;
mod stepping;
mod sweep;
mod table;
mod tf;
mod tran;

pub use four::FourierSeries;
pub use measure::Measurements;
pub use table::Table;

use circuit::Circuit;
use linear::Linearized;
use newton::NewtonError;
use spice_devices::verilog_a::Modules;
use spice_devices::{DcMode, DeviceError, Tran};
use spice_netlist::{Analysis, Netlist};
use spice_timing::{self as timing, Phase, Size};
use std::collections::BTreeMap;
use std::fmt;

pub use num_complex::Complex64;
pub use spice_mna::LinearSolver;

/// The result of one analysis card, or of the cards that measure one.
#[derive(Debug, Clone, PartialEq)]
pub enum AnalysisResult {
    Op(OpPoint),
    Dc(DcSweep),
    Tran(Waveform),
    Ac(AcSweep),
    /// Every `.meas` card's value.
    Meas(Measurements),
    /// One `.four` card's harmonics.
    Four(FourierSeries),
    Tf(TransferFunction),
    Sens(Sensitivities),
    Noise(NoiseSpectrum),
    Pz(PolesZeros),
}

/// DC operating point (`.op`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct OpPoint {
    pub voltages: BTreeMap<String, f64>,
    pub currents: BTreeMap<String, f64>,
}

/// DC sweep result (`.dc`): one operating point per sweep value. `values`
/// are the swept element's values, or the temperatures in °C, exactly as
/// ngspice steps them (see
/// [`spice_netlist::DcSweep::points`]), and every signal has one entry per
/// value. For a nested sweep, `source` and `values` are the inner sweep's,
/// repeated for each value of the outer one, as ngspice reports them.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DcSweep {
    /// Lowercase name of the swept element (`v1`, `i1`, `r1`), or `temp`.
    pub source: String,
    pub values: Vec<f64>,
    pub voltages: BTreeMap<String, Vec<f64>>,
    pub currents: BTreeMap<String, Vec<f64>>,
}

impl DcSweep {
    /// The name ngspice gives the sweep's scale: `v-sweep` for a voltage
    /// source, `i-sweep` for a current source, `res-sweep` for a resistor,
    /// `temp-sweep` for the temperature.
    pub fn scale_name(&self) -> String {
        if self.source == spice_netlist::SWEEP_TEMPERATURE {
            return "temp-sweep".into();
        }
        match self.source.chars().next() {
            Some('r') => "res-sweep".into(),
            letter => format!("{}-sweep", letter.unwrap_or('v')),
        }
    }
}

/// Transient result (`.tran`): one sample per accepted time point. `time`
/// starts at the `.tran` card's `tstart` (0 by default), is non-decreasing,
/// and ends at the requested stop time.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Waveform {
    pub time: Vec<f64>,
    pub voltages: BTreeMap<String, Vec<f64>>,
    pub currents: BTreeMap<String, Vec<f64>>,
}

/// Small-signal AC result (`.ac`): complex phasors at each frequency, in Hz,
/// for a sweep with the same points ngspice would use.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AcSweep {
    pub freq: Vec<f64>,
    pub voltages: BTreeMap<String, Vec<Complex64>>,
    pub currents: BTreeMap<String, Vec<Complex64>>,
}

/// DC transfer function (`.tf`): the small-signal gain from a source to an
/// output, in the output's unit per the source's, and the resistances seen
/// at the two, in ohms (1e20 for an open circuit).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TransferFunction {
    pub gain: f64,
    pub output_resistance: f64,
    pub input_resistance: f64,
}

/// DC sensitivities (`.sens`): per element, by lowercase name in netlist
/// order, the output's change per unit of the element's value.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Sensitivities {
    pub values: Vec<(String, f64)>,
}

/// Noise spectral densities (`.noise`) at each frequency, in Hz.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NoiseSpectrum {
    pub freq: Vec<f64>,
    /// At the output, V/√Hz.
    pub output: Vec<f64>,
    /// Referred to the input source, V/√Hz or A/√Hz.
    pub input: Vec<f64>,
}

/// Poles and zeros (`.pz`), in rad/s, each by increasing magnitude, a
/// complex pair with its positive imaginary part first. The one not asked
/// for is `None`; one that is empty was asked for, and there are none.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PolesZeros {
    pub poles: Option<Vec<Complex64>>,
    pub zeros: Option<Vec<Complex64>>,
}

/// Why an analysis could not produce an answer.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum SimError {
    NotImplemented(&'static str),
    /// Newton iteration did not converge; `analysis` names where (for
    /// example "op", "dc sweep at v1 = 1.5e0" or "tran at t=1.2e-3").
    NoConvergence {
        analysis: String,
        detail: String,
    },
    SingularMatrix {
        detail: String,
    },
    /// The matrix is not singular, but too ill-conditioned for the answer
    /// to be trusted to the accuracy the simulator promises.
    IllConditioned {
        detail: String,
    },
    Unsupported(String),
    /// A device refused its netlist line: an invalid or unsupported value,
    /// parameter, model or device.
    Netlist {
        line: usize,
        message: String,
    },
}

impl From<DeviceError> for SimError {
    fn from(e: DeviceError) -> SimError {
        match e {
            DeviceError::Netlist { line, message } => SimError::Netlist { line, message },
            DeviceError::Unsupported(what) => SimError::Unsupported(what),
        }
    }
}

impl fmt::Display for SimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SimError::NotImplemented(what) => write!(f, "{what} is not implemented yet"),
            SimError::NoConvergence { analysis, detail } => {
                write!(f, "no convergence in {analysis}: {detail}")
            }
            SimError::SingularMatrix { detail } => write!(f, "singular matrix: {detail}"),
            SimError::IllConditioned { detail } => write!(f, "ill-conditioned matrix: {detail}"),
            SimError::Unsupported(what) => write!(f, "unsupported: {what}"),
            SimError::Netlist { line, message } => write!(f, "line {line}: {message}"),
        }
    }
}

impl std::error::Error for SimError {}

/// Limits for the iterative parts of the analyses, and the linear solver.
/// The defaults are what [`run`] uses; tests lower them to exercise the
/// failure paths.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Options {
    /// Newton-Raphson iterations allowed for a DC operating point (ngspice's
    /// `itl1`), including each point of a DC sweep.
    pub dc_max_iterations: usize,
    /// Newton-Raphson iterations allowed at one transient time point before
    /// the step is cut (ngspice's `itl4` is 10; the convergence test here is
    /// much tighter).
    pub tran_max_iterations: usize,
    /// The relative tolerance the netlist asks for (`.options reltol`).
    /// Like the two below, it only ever tightens a built-in tolerance:
    /// Newton-Raphson's (1e-9) and the transient's local truncation error's
    /// (1e-6). The default asks for nothing.
    pub reltol: f64,
    /// The absolute voltage tolerance asked for (`.options vntol`), V.
    pub vntol: f64,
    /// The absolute current tolerance asked for (`.options abstol`), A.
    pub abstol: f64,
    /// Whether a DC operating point that Newton-Raphson doesn't reach
    /// directly is looked for by gmin stepping (`gminsteps` above 0).
    pub gmin_stepping: bool,
    /// Whether it is then looked for by source stepping (`srcsteps` above
    /// 0).
    pub source_stepping: bool,
    /// The transient's second-order formula (`method`).
    pub method: Integration,
    /// The highest order the transient integrates at (`maxord`); orders
    /// above 2 aren't used.
    pub max_order: usize,
    /// The upper edge of the lowest bin of voltages in transient step
    /// control, in volts. Voltages are binned by their largest magnitude so
    /// far, and judged against the largest in their bin; above this one the
    /// bins end at 1, 2 and 5 times powers of ten. Lower it for circuits
    /// where voltages well below the default of 0.5 V matter next to others
    /// near it; 0 judges every voltage against its own size. The netlist's
    /// `.options vrefmin` replaces it, in either direction.
    pub vrefmin: f64,
    /// The linear solver. The default suits most circuits; the block solver
    /// is faster on large meshes and supply grids.
    pub solver: LinearSolver,
    /// How transient steps are solved.
    pub engine: Engine,
    /// Whether [`Engine::Fast`] may take what one BSIM4 transistor was evaluated
    /// to for another with the same model and dimensions whose voltages are all
    /// within 10 uV, with the tangent from there. ([`Engine::Checked`] never
    /// does.)
    pub share_evaluations: bool,
}

/// How the time points of a transient run are solved. (Everything else is
/// always checked.)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Engine {
    /// Every solution is refined, its error is bounded, and the devices'
    /// currents are evaluated at it to see that they balance. An answer that
    /// can't be vouched for is refused.
    #[default]
    Checked,
    /// Every system is solved once, and the iteration ends when no device is
    /// far from where it was linearized, much as in ngspice. Faster, and as
    /// accurate for most circuits, but an ill-conditioned one can give a wrong
    /// answer without an error. A time point it can't solve is left to
    /// [`Engine::Checked`].
    Fast,
}

/// A transient integration method, as `.options method=` names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Integration {
    Trapezoidal,
    Gear,
}

impl Options {
    /// Newton-Raphson's tolerances: the built-in ones, or tighter if asked.
    fn newton_tolerances(&self) -> newton::Tolerances {
        let t = newton::Tolerances::default();
        newton::Tolerances {
            reltol: t.reltol.min(self.reltol),
            vntol: t.vntol.min(self.vntol),
            abstol: t.abstol.min(self.abstol),
        }
    }
}

impl Default for Options {
    fn default() -> Self {
        Options {
            dc_max_iterations: 100,
            tran_max_iterations: 20,
            reltol: f64::INFINITY,
            vntol: f64::INFINITY,
            abstol: f64::INFINITY,
            gmin_stepping: true,
            source_stepping: true,
            method: Integration::Trapezoidal,
            max_order: 2,
            vrefmin: 0.5,
            solver: LinearSolver::Sparse,
            engine: Engine::Checked,
            share_evaluations: true,
        }
    }
}

/// Run every analysis in `netlist`, in the order of its analysis cards, and
/// then its `.meas` and `.four` cards. Fails as a whole if any of them fails,
/// including a measurement with no answer.
pub fn run(netlist: &Netlist) -> Result<Vec<AnalysisResult>, SimError> {
    run_with(netlist, &Options::default())
}

/// [`run`] with explicit [`Options`], which the netlist's own `.options` can
/// tighten or extend but not loosen, except `vrefmin`, which they replace.
pub fn run_with(netlist: &Netlist, options: &Options) -> Result<Vec<AnalysisResult>, SimError> {
    run_all(netlist, options).map_err(|e| match e {
        SimError::Netlist { line, message } => {
            let (line, message) = netlist.place(line, message);
            SimError::Netlist { line, message }
        }
        e => e,
    })
}

fn run_all(netlist: &Netlist, options: &Options) -> Result<Vec<AnalysisResult>, SimError> {
    let options = &options::apply(&netlist.options, options)?;
    let modules = Modules::load(netlist)?;
    let circuit = Circuit::compile(netlist, &modules)?;
    measure::check_signals(netlist, &circuit.u)?;
    let mut results = netlist
        .analyses
        .iter()
        .map(|a| {
            let _t = timing::analysis(card_name(a));
            timing::size(Size::Devices, circuit.devices.len());
            match *a {
                Analysis::Op => {
                    let (x, eval) = dc_solution(&circuit, options, DcMode::Op)?;
                    circuit.approve(&eval)?;
                    Ok(AnalysisResult::Op(op_point(&circuit, &x)))
                }
                Analysis::Dc(ref sweep) => {
                    sweep::run(netlist, sweep, options, &modules).map(AnalysisResult::Dc)
                }
                Analysis::Tran {
                    tstep,
                    tstop,
                    tstart,
                    tmax,
                    uic,
                } => {
                    let tran = Tran { tstep, tstop };
                    let h_max = tran::largest_step(&circuit, &tran, tstart, tmax);
                    let start = initial::start(&circuit, options, tran, h_max, uic)?;
                    tran::run(&circuit, start, tran, tstart, h_max, options)
                        .map(AnalysisResult::Tran)
                }
                Analysis::Ac(ref sweep) => {
                    Linearized::at_op(&circuit, options, |l| ac::sweep(l, sweep.frequencies()))
                        .map(AnalysisResult::Ac)
                }
                Analysis::Tf(ref card) => {
                    Linearized::at_op(&circuit, options, |l| tf::run(netlist, l, card))
                        .map(AnalysisResult::Tf)
                }
                Analysis::Sens(ref card) => {
                    Linearized::at_op(&circuit, options, |l| sens::run(netlist, l, card))
                        .map(AnalysisResult::Sens)
                }
                Analysis::Noise(ref card) => {
                    Linearized::at_op(&circuit, options, |l| noise::run(netlist, l, card))
                        .map(AnalysisResult::Noise)
                }
                Analysis::Pz(ref card) => {
                    Linearized::at_op(&circuit, options, |l| pz::run(netlist, l, card))
                        .map(AnalysisResult::Pz)
                }
            }
        })
        .collect::<Result<Vec<_>, SimError>>()?;
    let _t = timing::enter(Phase::Results);
    let measured = (!netlist.measures.is_empty())
        .then(|| measure::run(netlist, &results).map(AnalysisResult::Meas))
        .transpose()?;
    let series = netlist
        .fouriers
        .iter()
        .map(|card| four::run(card, &results).map(AnalysisResult::Four))
        .collect::<Result<Vec<_>, SimError>>()?;
    results.extend(measured);
    results.extend(series);
    Ok(results)
}

/// The name of an analysis's card.
fn card_name(a: &Analysis) -> &'static str {
    match a {
        Analysis::Op => ".op",
        Analysis::Dc(_) => ".dc",
        Analysis::Tran { .. } => ".tran",
        Analysis::Ac(_) => ".ac",
        Analysis::Tf(_) => ".tf",
        Analysis::Sens(_) => ".sens",
        Analysis::Noise(_) => ".noise",
        Analysis::Pz(_) => ".pz",
    }
}

/// The DC operating point, as a vector of every unknown (internal nodes
/// included), and every nonlinear device's evaluation points there, in DC
/// mode `mode`. Linear circuits take one linear solve;
/// circuits with nonlinear devices use Newton-Raphson, starting from each
/// device's own starting evaluation points (`vcrit` for a pn junction, as
/// SPICE does) and following any `.nodeset`.
pub(crate) fn dc_solution(
    c: &Circuit,
    options: &Options,
    mode: DcMode,
) -> Result<(Vec<f64>, Vec<f64>), SimError> {
    let n = c.u.len();
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let lin = c.dc_stamps(mode)?;
    initial::dc_from_scratch(c, &lin, options, "in the DC operating point", "op")
}

/// Every nonlinear device's starting evaluation points for a DC solution
/// from scratch.
pub(crate) fn dc_start(c: &Circuit) -> Vec<f64> {
    let _t = timing::enter(Phase::EvalPoints);
    let mut eval = vec![0.0; c.eval_len];
    for (d, slot, _) in c.nonlinear() {
        d.dc_start(&mut eval[slot]);
    }
    eval
}

/// One DC Newton solve of the circuit with linear stamps `lin`, from the
/// guess `x` and evaluation points `eval`, which receive the answer, with no
/// fallback (see [`stepping::dc_solve`]). Returns the iterations it took. A
/// failure names `context` (for solver errors, "in the DC operating point")
/// and `analysis` (for non-convergence, "op").
pub(crate) fn dc_newton(
    c: &Circuit,
    lin: &[spice_devices::Lin],
    x: &mut [f64],
    eval: &mut [f64],
    options: &Options,
    context: &str,
    analysis: &str,
) -> Result<usize, SimError> {
    let params = newton::Params {
        max_iterations: options.dc_max_iterations,
        context,
        dc_hint: true,
        tol: options.newton_tolerances(),
        damping: true,
        charges: None,
        solver: options.solver,
    };
    match newton::solve(c, lin, x, eval, &params) {
        Ok(iterations) => Ok(iterations),
        Err(NewtonError::Solve(e)) => Err(e),
        Err(NewtonError::NoConvergence { iterations, detail }) => Err(SimError::NoConvergence {
            analysis: analysis.into(),
            detail: format!("Newton-Raphson did not converge in {iterations} iterations; {detail}"),
        }),
    }
}

/// The reported part of a DC solution.
fn op_point(c: &Circuit, x: &[f64]) -> OpPoint {
    let _t = timing::enter(Phase::Results);
    OpPoint {
        voltages: c
            .u
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.clone(), x[i]))
            .collect(),
        currents: c
            .u
            .branches
            .iter()
            .map(|(n, k)| (n.clone(), x[*k]))
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(src: &str) -> Result<OpPoint, SimError> {
        let n = spice_netlist::parse(src).expect("parse");
        match run(&n)?.pop() {
            Some(AnalysisResult::Op(op)) => Ok(op),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn divider_and_conventions() {
        let r = op("t\nV1 in 0 DC 10\nR1 in mid 1k\nR2 mid gnd 3k\n.op\n.end\n").unwrap();
        assert_eq!(r.voltages.len(), 2, "ground is not reported");
        assert!((r.voltages["mid"] - 7.5).abs() < 1e-12);
        assert!((r.currents["v1"] + 2.5e-3).abs() < 1e-15);
    }

    #[test]
    fn singular_circuits_are_errors() {
        for (body, at) in [
            // Node b reaches ground only through a capacitor.
            ("V1 a 0 1\nR1 a 0 1k\nC1 a b 1u\nR2 b c 1k", "v("),
            // Two voltage sources in parallel.
            ("V1 a 0 1\nV2 a 0 2\nR1 a 0 1k", ""),
            // An inductor across a voltage source.
            ("V1 a 0 1\nL1 a 0 1m", ""),
            // A current source into a node with no DC path.
            ("I1 0 a 1m\nC1 a 0 1u", "v(a)"),
            // Three floating nodes, one with a resistor (then a closed
            // switch) from the node to itself.
            (
                "R1 a c 9478449\nR2 c b 19334.15\nI1 c a 1\nR3 a a 0.00047217534",
                "v(",
            ),
            (
                "R1 a c 9478449\nR2 c b 19334.15\nI1 c a 1\nV1 g 0 1.8\n\
                 S1 a a g 0 sm\n.model sm SW(VT=0.5 RON=0.00047)",
                "v(",
            ),
            // No ground at all.
            ("V1 a b 1\nR1 a b 1k", ""),
        ] {
            let e = op(&format!("t\n{body}\n.op\n.end\n")).unwrap_err();
            assert!(matches!(e, SimError::SingularMatrix { .. }), "{body}: {e}");
            assert!(e.to_string().contains(at), "{body}: {e}");
        }
    }

    /// Randomly wired CMOS inverters on one ideal supply, each driving later
    /// ones through a wire resistance. The supply's current used to be
    /// eliminated last, through a chain of small pivots that made it look
    /// like zero, and valid circuits of about 400 nodes and up were refused
    /// as singular.
    #[test]
    fn random_logic_on_one_supply_is_not_singular() {
        for seed in 1..=8_u64 {
            let mut state = seed;
            let mut below = |n: usize| {
                // The MMIX linear congruential generator's high bits.
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 33) as usize % n
            };
            let inverters = 300;
            let mut src = String::from(
                "t\nVDD vdd 0 1.8\nVIN in 0 0\n\
                 .model nm NMOS(VTO=0.45 KP=300u GAMMA=0.4 PHI=0.8 LAMBDA=0.1)\n\
                 .model pm PMOS(VTO=-0.45 KP=100u GAMMA=0.4 PHI=0.8 LAMBDA=0.1)\n",
            );
            let mut driver = Vec::new();
            for i in 0..inverters {
                let from = (i >= 8).then(|| i - 1 - below(i.min(40)));
                let gate = from.map_or("in".to_owned(), |k| format!("w{k}"));
                src += &format!(
                    "MP{i} o{i} {gate} vdd vdd pm L=0.18u W=2u\n\
                     MN{i} o{i} {gate} 0 0 nm L=0.18u W=1u\n\
                     R{i} o{i} w{i} 50\n"
                );
                driver.push(from);
            }
            src += ".op\n.end\n";
            let r = op(&src).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
            let mut high: Vec<bool> = Vec::new();
            for (i, from) in driver.iter().enumerate() {
                high.push(from.is_none_or(|k| !high[k]));
                let (v, want) = (
                    r.voltages[&format!("o{i}")],
                    if high[i] { 1.8 } else { 0.0 },
                );
                assert!((v - want).abs() < 1e-3, "seed {seed}, o{i}: {v}");
            }
            // The inverters are all off one way or the other.
            assert!(r.currents["vdd"].abs() < 1e-6, "{}", r.currents["vdd"]);
        }
    }

    #[test]
    fn low_value_shunt_between_high_impedance_nodes_is_answered() {
        // Normwise condition about 2e11, but the answer is insensitive to
        // rounding: v(a) = v(b) = 1 uA * 50 MOhm = 50 V (ngspice agrees).
        let r = op("t\nI1 0 a 1u\nR1 a b 1m\nR2 a 0 100meg\nR3 b 0 100meg\n.op\n.end\n").unwrap();
        // Exact: v(a) = I (R2 (R1 + R3)) / (R1 + R2 + R3), v(b) = v(a) R3 / (R1 + R3).
        let (i, r1, r2, r3) = (1e-6, 1e-3, 1e8, 1e8);
        let va = i * r2 * (r1 + r3) / (r1 + r2 + r3);
        let vb = va * r3 / (r1 + r3);
        assert!((r.voltages["a"] - va).abs() <= 1e-14 * va, "{r:?}");
        assert!((r.voltages["b"] - vb).abs() <= 1e-14 * vb, "{r:?}");
        // Two 1k resistors to ground joined by 1 nOhm: a 1e12 conductance
        // ratio, answered to full precision.
        let r = op("t\nI1 0 a 1m\nR1 a 0 1k\nR2 b 0 1k\nR3 a b 1n\n.op\n.end\n").unwrap();
        let (r1, r2, r3) = (1e3, 1e3, 1e-9);
        let va = 1e-3 * r1 * (r2 + r3) / (r1 + r2 + r3);
        assert!((r.voltages["a"] - va).abs() <= 1e-14 * va, "{r:?}");
    }

    #[test]
    fn an_answer_equal_to_the_starting_guess_is_found() {
        // Everything is 0, as the first guess is, but the diodes start out
        // linearized at vcrit, where their large equal and opposite currents
        // make that system's answer look like rounding error alone.
        let r = op("t\nV1 in 0 0\nR1 in out 1k\nD1 out 0 dd\nD2 0 out dd\n\
                    .model dd D(IS=1e-14)\n.op\n.end\n")
        .unwrap();
        assert_eq!((r.voltages["out"], r.currents["v1"]), (0.0, 0.0), "{r:?}");
    }

    #[test]
    fn rounding_sensitive_circuit_is_an_error() {
        // 1k in parallel with -1k(1 + 1e-12): the net conductance is 1e-15 S,
        // set by the 13th digit of R2, so rounding either value moves v(a)
        // by about 1e-4 relative. Refused rather than answered.
        let e = op("t\nI1 0 a 1n\nR1 a 0 1k\nR2 a 0 -1.000000000001k\n.op\n.end\n").unwrap_err();
        assert!(matches!(e, SimError::IllConditioned { .. }), "{e}");
        // The same circuit with a 1e-6 margin is answered: rounding moves
        // v(a) by about 1e-10 relative.
        let r = op("t\nI1 0 a 1n\nR1 a 0 1k\nR2 a 0 -1.000001k\n.op\n.end\n").unwrap();
        let g = 1.0 / 1e3 - 1.0 / 1.000001e3;
        assert!(
            (r.voltages["a"] - 1e-9 / g).abs() <= 1e-8 * (1e-9 / g),
            "{r:?}"
        );
    }

    #[test]
    fn unsupported_parts_are_errors_not_omissions() {
        let run_src = |src: &str| run(&spice_netlist::parse(src).unwrap());
        // A negative delay.
        let e = run_src("t\nV1 a 0 PULSE(0 1 -1u)\nR1 a 0 1k\n.op\n.end\n").unwrap_err();
        assert!(matches!(e, SimError::Unsupported(_)), "{e}");
    }

    #[test]
    fn device_refusals_are_line_numbered_errors() {
        // A device's refusal reaches the caller as a line-numbered error from
        // each place a device can refuse: building it, checking a model
        // (used or not) and binding it to another element. What each device
        // refuses is tested in its own module, so this list names no device
        // that is still being implemented.
        for (body, line) in [
            ("R1 a 0 0", 2),                          // build
            ("D1 a 0 dm\n.model dm D(IS=0)", 3),      // model check
            ("R2 a 0 1k\n.model unused D(RS=-1)", 3), // unused but invalid model
            ("F1 a 0 vx 2", 2),                       // bind: unknown controlling source
        ] {
            let src = format!("t\n{body}\nV1 a 0 1\nR9 a 0 1k\n.op\n.end\n");
            let n = spice_netlist::parse(&src).unwrap_or_else(|e| panic!("{body}: {e}"));
            match run(&n) {
                Err(SimError::Netlist { line: l, .. }) if l == line => {}
                other => panic!("{body}: {other:?}"),
            }
        }
    }

    #[test]
    fn source_without_dc_value_uses_its_value_at_zero() {
        let r = op(
            "t\nV1 a 0 SIN(1 2 1k 0 0 30)\nR1 a b 1k\nI1 0 b PULSE(1m 2m)\nR2 b 0 1k\n\
                    .op\n.end\n",
        )
        .unwrap();
        assert!((r.voltages["a"] - 2.0).abs() < 1e-15, "{r:?}");
        // v(b) = (v(a)/R1 + 1 mA) / (1/R1 + 1/R2) = 1.5 V.
        assert!((r.voltages["b"] - 1.5).abs() < 1e-12, "{r:?}");
    }

    /// `(vs - v) / r = is (exp(v / (n vt)) - 1) + GMIN v` by bisection, which
    /// can't land on a wrong root: the left side falls and the right rises.
    /// Below `-3 n vt` the junction follows ngspice's reverse formula,
    /// `-is (1 + (3 n vt / (e v))^3)`, instead of the exponential.
    fn shockley(vs: f64, r: f64, is: f64, n: f64) -> f64 {
        let vt = n * spice_devices::thermal_voltage();
        let junction = |v: f64| {
            if v >= -3.0 * vt {
                is * (v / vt).exp_m1()
            } else {
                -is * (1.0 + (3.0 * vt / (v * std::f64::consts::E)).powi(3))
            }
        };
        let f = |v: f64| (vs - v) / r - junction(v) - spice_devices::GMIN * v;
        let (mut lo, mut hi) = (-vs.abs() - 1.0, vs.abs() + 1.0);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if f(mid) > 0.0 {
                lo = mid
            } else {
                hi = mid
            }
        }
        0.5 * (lo + hi)
    }

    #[test]
    fn diode_matches_shockley_forward_and_reverse() {
        for vs in [5.0, -5.0, 0.3, 0.0] {
            let r = op(&format!(
                "t\nV1 in 0 {vs}\nR1 in a 1k\nD1 a 0 dm\n.model dm D\n.op\n.end\n"
            ))
            .unwrap();
            let v = shockley(vs, 1e3, 1e-14, 1.0);
            assert!(
                (r.voltages["a"] - v).abs() <= 1e-12,
                "vs={vs}: {r:?} vs {v}"
            );
            let i = -(vs - v) / 1e3;
            assert!(
                (r.currents["v1"] - i).abs() <= 1e-9 * i.abs() + 1e-18,
                "vs={vs}: {r:?} vs {i:e}"
            );
        }
    }

    #[test]
    fn hard_forward_bias_is_limited_and_converges() {
        // 1 kV through 1 ohm: an unlimited first step would put about 600 V
        // across the junction, where exp() overflows. Limiting and damping
        // must still reach the exact answer (about 1 V, 999 A).
        let r = op("t\nV1 in 0 1k\nR1 in a 1\nD1 a 0 dm\n.model dm D\n.op\n.end\n").unwrap();
        let v = shockley(1e3, 1.0, 1e-14, 1.0);
        assert!((0.9..1.1).contains(&v), "{v}");
        assert!((r.voltages["a"] - v).abs() <= 1e-12, "{r:?} vs {v}");
        assert!((r.currents["v1"] + (1e3 - v)).abs() <= 1e-9 * 1e3, "{r:?}");
        // The reverse direction needs no limiting at all.
        let r = op("t\nV1 in 0 -1k\nR1 in a 1\nD1 a 0 dm\n.model dm D\n.op\n.end\n").unwrap();
        assert!((r.voltages["a"] - shockley(-1e3, 1.0, 1e-14, 1.0)).abs() <= 1e-9);
    }

    #[test]
    fn iteration_cap_gives_an_error_not_the_last_iterate() {
        let n =
            spice_netlist::parse("t\nV1 in 0 5\nR1 in a 1k\nD1 a 0 dm\n.model dm D\n.op\n.end\n")
                .unwrap();
        let mut o = Options::default();
        for cap in [0, 1, 2] {
            o.dc_max_iterations = cap;
            let e = run_with(&n, &o).unwrap_err();
            assert!(
                matches!(&e, SimError::NoConvergence { analysis, .. } if analysis == "op"),
                "{e}"
            );
            assert!(e.to_string().contains(&format!("{cap} iterations")), "{e}");
        }
        // The default cap is plenty, and a linear circuit needs no iteration.
        o.dc_max_iterations = 100;
        assert!(run_with(&n, &o).is_ok());
        o.dc_max_iterations = 0;
        let lin = spice_netlist::parse("t\nV1 a 0 1\nR1 a 0 1k\n.op\n.end\n").unwrap();
        assert!(run_with(&lin, &o).is_ok());
    }

    #[test]
    fn series_resistance_adds_an_unreported_internal_node() {
        let src = "t\nV1 in 0 3\nR1 in a 220\nD1 a b dx\nR2 b 0 100\n\
                   .model dx D(IS=2.52n RS=0.568 N=1.752)\n.op\n.end\n";
        let r = op(src).unwrap();
        let names: Vec<&str> = r.voltages.keys().map(String::as_str).collect();
        assert_eq!(names, ["a", "b", "in"]);
        // The current through R2 equals the source's, and the junction sees
        // v(a) - v(b) - RS i, which must satisfy the diode equation.
        let i = r.voltages["b"] / 100.0;
        assert!((r.currents["v1"] + i).abs() <= 1e-12 * i, "{r:?}");
        let vj = r.voltages["a"] - r.voltages["b"] - 0.568 * i;
        let d = spice_devices::Diode::new(2.52e-9, 1.752);
        assert!((d.eval(vj).0 - i).abs() <= 1e-9 * i, "{r:?}");
    }

    #[test]
    fn floating_diode_is_a_singular_matrix() {
        // Nodes b and c connect only to each other, through the diode.
        let e = op("t\nV1 a 0 1\nR1 a 0 1k\nD1 b c dm\n.model dm D\n.op\n.end\n").unwrap_err();
        assert!(matches!(e, SimError::SingularMatrix { .. }), "{e}");
    }

    fn dc(src: &str, options: &Options) -> Result<DcSweep, SimError> {
        let n = spice_netlist::parse(src).expect("parse");
        match run_with(&n, options)?.pop() {
            Some(AnalysisResult::Dc(s)) => Ok(s),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn dc_sweep_of_a_divider_through_zero() {
        let s = dc(
            "t\nV1 in 0 DC 7\nR1 in mid 1k\nR2 mid 0 3k\n.dc v1 -1 1 0.1\n.end\n",
            &Options::default(),
        )
        .unwrap();
        assert_eq!(s.source, "v1");
        assert_eq!(s.scale_name(), "v-sweep");
        let points = spice_netlist::DcSweep {
            source: "v1".into(),
            start: -1.0,
            stop: 1.0,
            incr: 0.1,
            outer: None,
            line: 1,
        }
        .points()
        .unwrap();
        assert_eq!(s.values, points, "the sweep values are ngspice's");
        for (k, &v) in s.values.iter().enumerate() {
            assert_eq!(s.voltages["in"][k], v);
            assert!((s.voltages["mid"][k] - 0.75 * v).abs() <= 1e-15, "{v}");
            assert!((s.currents["v1"][k] + v / 4e3).abs() <= 1e-18, "{v}");
        }
    }

    #[test]
    fn dc_sweep_of_a_current_source_in_reverse() {
        let s = dc(
            "t\nI1 0 a 5m\nR1 a 0 1k\nV1 b 0 2\nR2 b a 1k\n.dc I1 1m -1m -0.5m\n.end\n",
            &Options::default(),
        )
        .unwrap();
        assert_eq!(s.scale_name(), "i-sweep");
        assert_eq!(s.values, [1e-3, 0.5e-3, 0.0, -0.5e-3, -1e-3]);
        for (k, &i) in s.values.iter().enumerate() {
            // v(a) = (i + 2 V / 1k) * 500 ohm.
            let want = (i + 2e-3) * 500.0;
            assert!((s.voltages["a"][k] - want).abs() <= 1e-14, "{i}");
            assert_eq!(s.voltages["b"][k], 2.0);
        }
    }

    #[test]
    fn dc_sweep_points_are_each_the_operating_point_at_that_value() {
        // A diode through reverse, the knee and hard forward bias: each point,
        // reached by continuation, is the operating point solved from
        // scratch, and the Shockley solution.
        let s = dc(
            "t\nV1 in 0 0\nR1 in a 100\nD1 a 0 dm\n.model dm D\n.dc v1 -2 10 0.25\n.end\n",
            &Options::default(),
        )
        .unwrap();
        assert_eq!(s.values.len(), 49);
        for (k, &vs) in s.values.iter().enumerate() {
            let alone = op(&format!(
                "t\nV1 in 0 {vs:e}\nR1 in a 100\nD1 a 0 dm\n.model dm D\n.op\n.end\n"
            ))
            .unwrap();
            assert!(
                (s.voltages["a"][k] - alone.voltages["a"]).abs() <= 1e-12,
                "vs={vs}"
            );
            assert!(
                (s.currents["v1"][k] - alone.currents["v1"]).abs()
                    <= 1e-9 * alone.currents["v1"].abs() + 1e-18,
                "vs={vs}"
            );
            let v = shockley(vs, 100.0, 1e-14, 1.0);
            assert!((s.voltages["a"][k] - v).abs() <= 1e-12, "vs={vs}");
        }
    }

    #[test]
    fn dc_sweep_replaces_only_the_swept_sources_dc_value() {
        // V1 has only a SIN, whose value at t = 0 an .op would use; the sweep
        // value replaces it. V2's PULSE still gives the .op value, 1 V, and a
        // later .op sees V1 as written again.
        let n = spice_netlist::parse(
            "t\nV1 a 0 SIN(3 1 1k)\nR1 a b 1k\nV2 b 0 PULSE(1 2)\n.dc v1 0 2 1\n.op\n.end\n",
        )
        .unwrap();
        let r = run(&n).unwrap();
        match &r[..] {
            [AnalysisResult::Dc(s), AnalysisResult::Op(op)] => {
                assert_eq!(s.voltages["a"], [0.0, 1.0, 2.0]);
                assert_eq!(s.voltages["b"], [1.0, 1.0, 1.0]);
                assert!((s.currents["v2"][0] + 1e-3).abs() <= 1e-15, "{s:?}");
                assert_eq!(op.voltages["a"], 3.0);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn dc_sweep_failures_name_the_sweep_value() {
        let e = dc(
            "t\nV1 a 0 0\nV2 a 0 1\nR1 a 0 1k\n.dc v1 0 1 0.5\n.end\n",
            &Options::default(),
        )
        .unwrap_err();
        assert!(matches!(e, SimError::SingularMatrix { .. }), "{e}");
        assert!(e.to_string().contains("in the DC sweep at v1 = 0e0"), "{e}");

        // With too few iterations, the reverse-biased start converges and the
        // jump to 1 kV through 1 ohm doesn't, from the previous point or from
        // scratch.
        let src = "t\nV1 in 0 0\nR1 in a 1\nD1 a 0 dm\n.model dm D\n.dc v1 -1 1k 1001\n.end\n";
        assert!(dc(src, &Options::default()).is_ok());
        let o = Options {
            dc_max_iterations: 4,
            ..Options::default()
        };
        let e = dc(src, &o).unwrap_err();
        assert!(
            matches!(&e, SimError::NoConvergence { analysis, .. } if analysis == "dc sweep at v1 = 1e3"),
            "{e}"
        );
        assert!(e.to_string().contains("4 iterations"), "{e}");
    }

    #[test]
    fn dc_sweep_of_a_circuit_with_no_unknowns_reports_only_the_values() {
        let s = dc(
            "t\nI1 0 0 1m\n.dc i1 0 1m 0.5m\n.end\n",
            &Options::default(),
        )
        .unwrap();
        assert_eq!(s.values, [0.0, 0.5e-3, 1e-3]);
        assert!(s.voltages.is_empty() && s.currents.is_empty());
    }

    fn ac(src: &str) -> Result<AcSweep, SimError> {
        let n = spice_netlist::parse(src).expect("parse");
        match run(&n)?.pop() {
            Some(AnalysisResult::Ac(a)) => Ok(a),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn ac_rc_divider_and_source_phase() {
        // 1 V at 90 degrees into R = 1k, C = 1u: v(out) = j / (1 + jwRC).
        let s =
            ac("t\nV1 in 0 AC 1 90\nR1 in out 1k\nC1 out 0 1u\n.ac dec 10 10 10k\n.end\n").unwrap();
        assert_eq!(s.freq.len(), 31);
        for (f, v) in s.freq.iter().zip(&s.voltages["out"]) {
            let w = 2.0 * std::f64::consts::PI * f;
            let want = Complex64::i() / Complex64::new(1.0, w * 1e-3);
            assert!((v - want).norm() <= 1e-12, "f={f}: {v} vs {want}");
        }
        // The source delivers the current, so i(v1) is minus the current
        // into R1: -(v(in) - v(out)) / R.
        let i = s.currents["v1"][0];
        let want = -(Complex64::i() - s.voltages["out"][0]) / 1e3;
        assert!((i - want).norm() <= 1e-15, "{i} vs {want}");
    }

    #[test]
    fn ac_inductor_and_current_source() {
        // 1 mA into R = 1k parallel L = 1m: v = 1e-3 * (R jwL) / (R + jwL).
        let s = ac("t\nI1 0 a AC 1m\nR1 a 0 1k\nL1 a 0 1m\n.ac dec 5 1k 1meg\n.end\n").unwrap();
        for (k, f) in s.freq.iter().enumerate() {
            let zl = Complex64::new(0.0, 2.0 * std::f64::consts::PI * f * 1e-3);
            let want = 1e-3 * (1e3 * zl) / (1e3 + zl);
            let got = s.voltages["a"][k];
            assert!((got - want).norm() <= 1e-12 * want.norm(), "f={f}: {got}");
            let il = s.currents["l1"][k];
            assert!((il - want / zl).norm() <= 1e-12 * il.norm(), "f={f}: {il}");
        }
    }

    #[test]
    fn ac_diode_is_its_small_signal_conductance() {
        let s = ac("t\nV1 in 0 DC 2 AC 1\nR1 in a 1k\nD1 a 0 dm\n.model dm D\n\
                    .ac dec 1 1 10\n.end\n")
        .unwrap();
        let vd = shockley(2.0, 1e3, 1e-14, 1.0);
        let gd = spice_devices::Diode::new(1e-14, 1.0).eval(vd).1;
        let want = 1.0 / (1.0 + 1e3 * gd);
        for v in &s.voltages["a"] {
            assert!((v - want).norm() <= 1e-9 * want, "{v} vs {want}");
        }
    }

    #[test]
    fn ac_fails_when_the_operating_point_does() {
        // Node b has no DC path to ground, so there is no operating point.
        let e = ac("t\nV1 a 0 AC 1\nC1 a b 1u\nC2 b 0 1u\n.ac dec 1 1 10\n.end\n").unwrap_err();
        assert!(matches!(e, SimError::SingularMatrix { .. }), "{e}");
    }

    #[test]
    fn ac_only_source_is_zero_at_dc_and_dc_wins_over_pulse() {
        let r = op("t\nV1 a 0 AC 1\nR1 a b 1k\nV2 b 0 DC 2 PULSE(0 5)\n.op\n.end\n").unwrap();
        assert_eq!(r.voltages["a"], 0.0);
        assert!((r.voltages["b"] - 2.0).abs() < 1e-15);
    }

    fn tran(src: &str, options: &Options) -> Result<Waveform, SimError> {
        let n = spice_netlist::parse(src).expect("parse");
        match run_with(&n, options)?.pop() {
            Some(AnalysisResult::Tran(w)) => Ok(w),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn tran_rc_step_hits_breakpoints_and_tstop() {
        let w = tran(
            "t\nV1 in 0 PULSE(0 1 0.1m 1u 1u 1m)\nR1 in out 1k\nC1 out 0 1u\n.tran 10u 3m\n.end\n",
            &Options::default(),
        )
        .unwrap();
        assert_eq!(w.time[0], 0.0);
        assert_eq!(*w.time.last().unwrap(), 3e-3);
        assert!(w.time.windows(2).all(|p| p[1] > p[0]));
        for v in w.voltages.values().chain(w.currents.values()) {
            assert_eq!(v.len(), w.time.len());
        }
        // Every corner is a time point, so the ramp is resolved exactly.
        for corner in [0.1e-3, 0.101e-3, 1.101e-3, 1.102e-3] {
            assert!(
                w.time.iter().any(|&t| (t - corner).abs() <= 1e-18),
                "no time point at {corner:e}"
            );
        }
        // No step exceeds tmax = min(tstep, tstop / 50).
        assert!(w
            .time
            .windows(2)
            .all(|p| p[1] - p[0] <= 10e-6 * (1.0 + 1e-12)));
        // The output follows the closed form within 1e-5 of full scale while
        // the pulse is high, and before it (an RC charging from 0.1005 ms,
        // the middle of the 1 us ramp).
        for (t, v) in w.time.iter().zip(&w.voltages["out"]) {
            let want = if *t <= 0.1e-3 {
                0.0
            } else if *t >= 0.102e-3 && *t <= 1.1e-3 {
                1.0 - (-(t - 0.1005e-3) / 1e-3).exp()
            } else {
                continue;
            };
            assert!((v - want).abs() <= 1e-5, "t={t:e}: {v} vs {want}");
        }
    }

    #[test]
    fn tran_rl_current_and_source_current() {
        // 1 V step into R = 10 in series with L = 1m: i = 0.1 (1 - exp(-t R/L)).
        let w = tran(
            "t\nV1 in 0 PULSE(0 1 0 1n)\nR1 in a 10\nL1 a 0 1m\n.tran 1u 500u\n.end\n",
            &Options::default(),
        )
        .unwrap();
        for k in 0..w.time.len() {
            let t = w.time[k];
            if t < 2e-9 {
                continue;
            }
            let want = 0.1 * (1.0 - (-(t - 0.5e-9) * 1e4).exp());
            assert!((w.currents["l1"][k] - want).abs() <= 1e-5 * 0.1, "t={t:e}");
            // The source delivers the inductor's current.
            assert!((w.currents["v1"][k] + w.currents["l1"][k]).abs() <= 1e-15);
        }
    }

    #[test]
    fn tran_lc_tank_keeps_its_amplitude() {
        // A lossless LC tank started by a current step rings with constant
        // amplitude; the trapezoidal rule conserves it, so 20 periods later
        // the peak is unchanged to the step-control tolerance.
        let w = tran(
            "t\nI1 0 a PULSE(0 1m 0 1n)\nL1 a 0 1m\nC1 a 0 1u\n.tran 1u 4m\n.end\n",
            &Options::default(),
        )
        .unwrap();
        let v = &w.voltages["a"];
        let early = v[..v.len() / 10].iter().cloned().fold(0.0, f64::max);
        let late = v[v.len() * 9 / 10..].iter().cloned().fold(0.0, f64::max);
        // Peak of 1 mA * sqrt(L/C) = 31.6 mV.
        assert!((early - 31.62e-3).abs() < 0.2e-3, "{early}");
        assert!((late - early).abs() < 1e-3 * early, "{early} -> {late}");
    }

    #[test]
    fn tran_damped_tank_stays_in_phase() {
        // A current step into a parallel RLC (Q = 20) rings down as
        // I / (C wd) exp(-a t) sin(wd t). The trapezoidal rule's phase lag
        // would add up over the ringing, which the amplitude alone doesn't
        // show. The worst error is 4.0e-4 of the peak (1.04e-3 if the lag isn't
        // corrected).
        let w = tran(
            "t\nI1 0 a PULSE(0 10m 0 1n)\nL1 a 0 100u\nC1 a 0 10n\nR1 a 0 2k\n\
             .tran 0.1u 200u\n.end\n",
            &Options::default(),
        )
        .unwrap();
        let a: f64 = 1.0 / (2.0 * 2e3 * 10e-9);
        let wd = (1.0 / (100e-6 * 10e-9) - a * a).sqrt();
        let peak = 10e-3 / (10e-9 * wd);
        for (&t, v) in w.time.iter().zip(&w.voltages["a"]) {
            // The step's 1 ns ramp delays the response by half its length.
            let s = t - 0.5e-9;
            if s < 0.5e-9 {
                continue;
            }
            let want = peak * (-a * s).exp() * (wd * s).sin();
            assert!((v - want).abs() <= 5e-4 * peak, "t={t:e}: {v} vs {want}");
        }
    }

    #[test]
    fn tran_methods_agree_and_maxord_1_is_first_order() {
        // An underdamped RLC step under each method: the same waveform
        // within the error control, by different steps.
        let run = |options: &str| {
            let src = format!(
                "t\n{options}\nV1 in 0 PULSE(0 1 10u 1u 1u 1 2)\nR1 in a 10\n\
                 L1 a b 1m\nC1 b 0 1u\n.tran 0.5u 1m\n.end\n"
            );
            tran(&src, &Options::default()).unwrap()
        };
        let (trap, gear) = (run(""), run(".options method=gear"));
        assert_ne!(trap.time, gear.time);
        let first = run(".options method=gear maxord=1");
        assert_eq!(first.time, run(".options maxord=1").time);
        assert_eq!(gear.time, run(".options method=gear maxord=5").time);
        // The exact response to a step at the middle of the edge.
        let (alpha, w0) = (10.0 / 2e-3, 1.0 / (1e-3f64 * 1e-6).sqrt());
        let wd = (w0 * w0 - alpha * alpha).sqrt();
        // First order gathers more error from the same bound on each step.
        for (name, w, tol) in [
            ("trap", &trap, 1e-3),
            ("gear", &gear, 1e-3),
            ("euler", &first, 1e-2),
        ] {
            for (t, v) in w.time.iter().zip(&w.voltages["b"]) {
                let t = t - 10.5e-6;
                if t < 1e-6 {
                    continue;
                }
                let ring = (wd * t).cos() + alpha / wd * (wd * t).sin();
                let want = 1.0 - (-alpha * t).exp() * ring;
                assert!((v - want).abs() < tol, "{name} at {t:e}: {v} vs {want}");
            }
        }
    }

    #[test]
    fn a_slow_control_switches_at_its_threshold_crossing() {
        // The control ramps through the switch's thresholds in the middle of
        // a time step, with no breakpoint there: up through VT + VH = 1.213 V
        // at 13.0325 us and down through VT - VH = 0.787 V at 38.0325 us (off
        // the 0.1 us grid of the largest steps). The capacitor
        // then follows the closed form of an RC switched at those instants.
        // (ngspice only approaches this as its largest step shrinks: it
        // closes the switch for the whole step that contains the crossing.)
        let w = tran(
            "t\nV1 in 0 5\nVC c 0 PULSE(0 2 10u 5u 5u 20u)\nS1 in out c 0 smod\n\
             C1 out 0 10n\nR1 out 0 10k\n\
             .model smod SW(VT=1 VH=0.213 RON=100 ROFF=1meg)\n.tran 0.1u 100u\n.end\n",
            &Options::default(),
        )
        .unwrap();
        let (t_on, t_off) = (13.0325e-6, 38.0325e-6);
        // The final value and time constant with the switch at `rs`.
        let rc = |rs: f64| (5.0 * 10e3 / (10e3 + rs), 10e-9 * 10e3 * rs / (10e3 + rs));
        let ((v_on, tau_on), (v_off, tau_off)) = (rc(100.0), rc(1e6));
        let charged = |t: f64| v_on + (v_off - v_on) * (-(t - t_on) / tau_on).exp();
        for (&t, v) in w.time.iter().zip(&w.voltages["out"]) {
            let want = if t <= t_on {
                v_off
            } else if t <= t_off {
                charged(t)
            } else {
                v_off + (charged(t_off) - v_off) * (-(t - t_off) / tau_off).exp()
            };
            assert!((v - want).abs() <= 1.5e-4, "t={t:e}: {v} vs {want}");
        }
    }

    #[test]
    fn source_parameters_are_refused_where_they_mean_nothing() {
        for (source, param) in [
            ("V1 a 0 PWL(0 0 1u 1) m=2", "parameter m "),
            ("V1 a 0 PULSE(0 1) td=1u", "parameter td "),
            ("I1 a 0 PULSE(0 1) td=1u", "parameter td "),
        ] {
            let e = op(&format!("t\n{source}\nR1 a 0 1k\n.op\n.end\n")).unwrap_err();
            let e = e.to_string();
            assert!(e.contains(param) && e.contains("line 2"), "{source}: {e}");
        }
    }

    #[test]
    fn dc_sweep_nests_the_temperature() {
        // 1 mA through R (1 + 0.001 (T - 27)), with T as either sweep.
        let src = |sweeps: &str| format!("t\nI1 0 a 1m\nR1 a 0 1k tc1=1m\n.dc {sweeps}\n.end\n");
        for (sweeps, scale, want) in [
            (
                "r1 1k 2k 1k temp 27 127 100",
                "res-sweep",
                [1.0, 2.0, 1.1, 2.2],
            ),
            (
                "temp 27 127 100 r1 1k 2k 1k",
                "temp-sweep",
                [1.0, 1.1, 2.0, 2.2],
            ),
        ] {
            let s = dc(&src(sweeps), &Options::default()).unwrap();
            assert_eq!(s.scale_name(), scale);
            assert_eq!(s.voltages["a"].len(), 4);
            for (got, want) in s.voltages["a"].iter().zip(want) {
                assert!((got - want).abs() < 1e-12, "{sweeps}: {s:?}");
            }
        }
        let e = dc(&src("r1 1k 2k 1k temp -300 0 100"), &Options::default()).unwrap_err();
        assert!(e.to_string().contains("not above absolute zero"), "{e}");
    }

    #[test]
    fn dc_sweep_of_the_temperature() {
        // R2 rises by 0.1 %/K from 27 C, R3's own temperature doesn't move,
        // and the .op that follows is back at the circuit's temperature.
        let n = spice_netlist::parse(
            "t\n.temp 127\nI1 0 a 1m\nR2 a 0 1k tc1=1m\nI2 0 b 1m\n\
             R3 b 0 1k tc1=1m temp=77\n.dc temp -73 127 100\n.op\n.end\n",
        )
        .unwrap();
        match &run(&n).unwrap()[..] {
            [AnalysisResult::Dc(s), AnalysisResult::Op(op)] => {
                assert_eq!(s.scale_name(), "temp-sweep");
                assert_eq!(s.values, [-73.0, 27.0, 127.0]);
                for (got, want) in s.voltages["a"].iter().zip([0.9, 1.0, 1.1]) {
                    assert!((got - want).abs() < 1e-12, "{s:?}");
                }
                for got in &s.voltages["b"] {
                    assert!((got - 1.05).abs() < 1e-12, "{s:?}");
                }
                assert!((op.voltages["a"] - 1.1).abs() < 1e-12, "{op:?}");
            }
            other => panic!("{other:?}"),
        }
        let e = dc(
            "t\nI1 0 a 1m\nR1 a 0 1k\n.dc temp -300 0 100\n.end\n",
            &Options::default(),
        )
        .unwrap_err();
        assert!(e.to_string().contains("not above absolute zero"), "{e}");
    }

    #[test]
    fn tran_newton_failure_is_an_error_naming_the_time() {
        let src = "t\nV1 in 0 SIN(0 5 1k)\nD1 in out dm\nR1 out 0 1k\nC1 out 0 10u\n\
                   .model dm D\n.tran 2u 1m\n.end\n";
        assert!(tran(src, &Options::default()).is_ok());
        // No iterations at all: with one, a short enough step converges at
        // once from the predicted starting point.
        let o = Options {
            tran_max_iterations: 0,
            ..Options::default()
        };
        let e = tran(src, &o).unwrap_err();
        match &e {
            SimError::NoConvergence { analysis, detail } => {
                assert!(analysis.starts_with("tran at t="), "{e}");
                assert!(detail.contains("below the minimum"), "{e}");
            }
            _ => panic!("{e}"),
        }
    }

    #[test]
    fn tran_starts_from_the_sources_value_at_zero() {
        // As in ngspice, the transient's operating point takes the PULSE at
        // t = 0 (1 V), not the DC value (0 V), which only a plain .op uses.
        let src = "t\nV1 in 0 DC 0 PULSE(1 2 1u 1u)\nR1 in out 1k\nC1 out 0 1n\n\
                   .op\n.tran 1u 20u\n.end\n";
        let n = spice_netlist::parse(src).unwrap();
        let r = run(&n).unwrap();
        match (&r[0], &r[1]) {
            (AnalysisResult::Op(op), AnalysisResult::Tran(w)) => {
                assert_eq!(op.voltages["out"], 0.0);
                assert_eq!(w.voltages["out"][0], 1.0);
                // No jump on the first step: still 1 V until the pulse rises.
                let k = w.time.iter().position(|&t| t >= 0.5e-6).unwrap();
                assert!((w.voltages["out"][k] - 1.0).abs() < 1e-12);
                assert!((w.voltages["out"].last().unwrap() - 2.0).abs() < 1e-6);
            }
            other => panic!("{other:?}"),
        }
    }

    fn tran_ok(src: &str) -> Waveform {
        tran(src, &Options::default()).unwrap_or_else(|e| panic!("{src}{e}"))
    }

    #[test]
    fn uic_starts_from_element_initial_conditions() {
        // RC discharge: from 5 V at t = 0, not from the operating point.
        let w = tran_ok("t\nC1 a 0 1u IC=5\nR1 a 0 1k\n.tran 10u 3m uic\n.end\n");
        assert_eq!(w.time[0], 0.0);
        for (t, v) in w.time.iter().zip(&w.voltages["a"]) {
            assert!((v - 5.0 * (-t / 1e-3).exp()).abs() < 5e-5, "t={t:e}: {v}");
        }
        // Without uic, ic= has no effect (as in SPICE).
        let w = tran_ok("t\nC1 a 0 1u IC=5\nR1 a 0 1k\n.tran 10u 3m\n.end\n");
        assert!(w.voltages["a"].iter().all(|v| *v == 0.0));
        // RL decay from 10 mA, flowing through the inductor from a to 0.
        let w = tran_ok("t\nL1 a 0 1m IC=10m\nR1 a 0 1k\n.tran 10n 3u uic\n.end\n");
        for (k, t) in w.time.iter().enumerate() {
            let i = 10e-3 * (-t / 1e-6).exp();
            assert!((w.currents["l1"][k] - i).abs() < 1e-7, "t={t:e}");
            assert!((w.voltages["a"][k] + 1e3 * i).abs() < 1e-4, "t={t:e}");
        }
    }

    #[test]
    fn uic_reaches_coupled_inductors() {
        // Perfectly symmetric pair, each loop 10 ohm: with equal currents the
        // pair decays as L + M = 1.5 mH.
        let w = tran_ok(
            "t\nL1 a 0 1m ic=1\nL2 b 0 1m ic=1\nK1 L1 L2 0.5\nR1 a 0 10\nR2 b 0 10\n\
             .tran 1u 300u uic\n.end\n",
        );
        for (k, t) in w.time.iter().enumerate() {
            let i = (-t / 150e-6).exp();
            for l in ["l1", "l2"] {
                assert!((w.currents[l][k] - i).abs() < 1e-4, "{l} t={t:e}");
            }
        }
    }

    #[test]
    fn dot_ic_voltages_set_capacitors_with_uic() {
        // C1's own ic= wins over .ic; C2, between two .ic nodes, starts at
        // their difference.
        let w = tran_ok(
            "t\nC1 a 0 1u ic=1\nR1 a 0 1k\nC2 b c 1u\nR2 b 0 1k\nR3 c 0 1k\n\
             .ic v(a)=3 v(b)=2 v(c)=0.5\n.tran 10u 1m uic\n.end\n",
        );
        assert!((w.voltages["a"][0] - 1.0).abs() < 1e-6, "{w:?}");
        let v = w.voltages["b"][0] - w.voltages["c"][0];
        assert!((v - 1.5).abs() < 1e-6, "{v}");
        // The loop is symmetric, so b and c swing about ground.
        assert!((w.voltages["b"][0] - 0.75).abs() < 1e-6);
    }

    #[test]
    fn uic_impulses_are_not_reported() {
        // A discharged capacitor across a 2 V source is charged at once;
        // the source's current is then only R1's, from the first sample on.
        let w = tran_ok("t\nV1 a 0 2\nC1 a 0 1u\nR1 a 0 1k\n.tran 10u 1m uic\n.end\n");
        for i in &w.currents["v1"] {
            assert!((i + 2e-3).abs() < 1e-9, "{i:e}");
        }
        // Likewise an inductor with no initial current in series with a
        // current source.
        let w = tran_ok("t\nI1 0 a 1m\nL1 a b 1m\nR1 b 0 1k\n.tran 10n 1u uic\n.end\n");
        for v in &w.voltages["a"] {
            assert!((v - 1.0).abs() < 1e-6, "{v:e}");
        }
    }

    #[test]
    fn dot_ic_holds_the_operating_point_and_lets_go() {
        // out is held at 3 V, which mid follows; then C1 discharges towards
        // the divider's 10/12 V.
        let src = "t\nV1 in 0 1\nR1 in mid 1k\nR2 mid out 1k\nR3 out 0 10k\nC1 out 0 1u\n\
                   .ic v(out)=3\n";
        let w = tran_ok(&format!("{src}.tran 5u 5m\n.end\n"));
        let end = 10.0 / 12.0;
        let tau = 1e-6 / (1.0 / 2e3 + 1.0 / 10e3);
        assert!((w.voltages["mid"][0] - 2.0).abs() < 1e-9);
        for (t, v) in w.time.iter().zip(&w.voltages["out"]) {
            let want = end + (3.0 - end) * (-t / tau).exp();
            assert!((v - want).abs() < 1e-4, "t={t:e}: {v} vs {want}");
        }
        // Only the transient's own operating point uses .ic.
        let r = op(&format!("{src}.op\n.end\n")).unwrap();
        assert!((r.voltages["out"] - end).abs() < 1e-12);
    }

    #[test]
    fn dot_ic_on_a_node_without_storage_lasts_only_at_zero() {
        // Nothing keeps mid at 5 V once it is let go: it is reported there
        // at t = 0, as in ngspice, and back at 1 V right after.
        let w =
            tran_ok("t\nV1 in 0 2\nR1 in mid 1k\nR2 mid 0 1k\n.ic v(mid)=5\n.tran 1u 100u\n.end\n");
        let v = &w.voltages["mid"];
        assert!((v[0] - 5.0).abs() < 1e-9);
        assert!(v[1..].iter().all(|v| (v - 1.0).abs() < 1e-12), "{v:?}");
    }

    #[test]
    fn dot_ic_that_cannot_hold_is_an_error() {
        let body = "V1 a 0 2\nL1 a b 1m\nR1 b 0 1k\nC1 b 0 1u\n";
        for (ic, ok) in [
            ("v(a)=2", true),
            ("v(a)=1", false),
            ("v(b)=0", false), // through the inductor, a short at DC
        ] {
            let r = tran(
                &format!("t\n{body}.ic {ic}\n.tran 1u 100u\n.end\n"),
                &Options::default(),
            );
            match r {
                Ok(_) => assert!(ok, "{ic}"),
                Err(SimError::Netlist { line: 6, message }) => {
                    assert!(!ok && message.contains("can't hold"), "{ic}: {message}")
                }
                Err(e) => panic!("{ic}: {e}"),
            }
        }
    }

    const LATCH: &str = "t\nVcc vcc 0 5\nRc1 vcc c1 1k\nRc2 vcc c2 1k\nRb1 c2 b1 10k\n\
                         Rb2 c1 b2 10k\nQ1 c1 b1 0 qn\nQ2 c2 b2 0 qn\n\
                         .model qn NPN(IS=1e-15 BF=100)\n";

    #[test]
    fn nodeset_picks_a_latch_state_in_every_analysis() {
        for (hint, high, low) in [
            ("v(c1)=4.9 v(c2)=0.1", "c1", "c2"),
            ("v(c1)=0.1 v(c2)=4.9", "c2", "c1"),
        ] {
            let n = spice_netlist::parse(&format!(
                "{LATCH}.nodeset {hint}\n.op\n.tran 1u 10u\n.dc vcc 5 5.2 0.1\n.end\n"
            ))
            .unwrap();
            for r in run(&n).unwrap() {
                let t = r.table();
                let v = |n: &str| t.column(&format!("v({n})")).unwrap();
                assert!(v(high).iter().all(|v| *v > 4.0), "{hint}: {t:?}");
                assert!(v(low).iter().all(|v| *v < 0.3), "{hint}: {t:?}");
            }
        }
    }

    #[test]
    fn nodeset_does_not_change_a_unique_answer() {
        let src = "t\nV1 in 0 5\nR1 in a 1k\nD1 a 0 dm\n.model dm D(RS=1)\n";
        let want = op(&format!("{src}.op\n.end\n")).unwrap();
        for hint in ["v(a)=0.6", "v(a)=-3", "v(in)=1"] {
            let got = op(&format!("{src}.nodeset {hint}\n.op\n.end\n")).unwrap();
            for (k, v) in &want.voltages {
                assert!((got.voltages[k] - v).abs() < 1e-11, "{hint} {k}");
            }
        }
    }

    #[test]
    fn device_initial_conditions_pick_a_latch_state_with_uic() {
        // No capacitors: the state is decided by where Newton-Raphson
        // starts, which is each transistor's ic=.
        for (ic1, ic2, high) in [
            ("ic=0,5", "ic=0.7,0.1", "c1"),
            ("ic=0.7,0.1", "ic=0,5", "c2"),
        ] {
            let src = LATCH
                .replace("0 qn\nQ2", &format!("0 qn {ic1}\nQ2"))
                .replace("0 qn\n.model", &format!("0 qn {ic2}\n.model"));
            let w = tran_ok(&format!("{src}.tran 1u 10u uic\n.end\n"));
            assert!(w.voltages[high].iter().all(|v| *v > 4.0), "{ic1}: {w:?}");
        }
    }

    #[test]
    fn tstart_drops_what_comes_before_it() {
        let src = "t\nV1 in 0 SIN(0 1 1k)\nR1 in out 1k\nC1 out 0 100n\n";
        let w = tran_ok(&format!("{src}.tran 5u 3m 1.1m 5u\n.end\n"));
        let full = tran_ok(&format!("{src}.tran 5u 3m 0 5u\n.end\n"));
        assert_eq!(w.time[0], 1.1e-3);
        assert_eq!(*w.time.last().unwrap(), 3e-3);
        for (name, v) in w.voltages.iter().chain(&w.currents) {
            assert_eq!(v.len(), w.time.len(), "{name}");
        }
        // The rest of the run is the same, sample for sample.
        let skip = full.time.len() - w.time.len() + 1;
        assert_eq!(w.time[1..], full.time[skip..]);
        assert_eq!(w.voltages["out"][1..], full.voltages["out"][skip..]);
        let want = (2.0 * std::f64::consts::PI * 1e3 * 1.1e-3).sin();
        assert!((w.voltages["in"][0] - want).abs() < 1e-4);
        // A tstart that is a sample already starts there.
        let w = tran_ok("t\nV1 a 0 PULSE(0 1 0.5m 1u 1u 1)\nR1 a 0 1k\n.tran 10u 1m 0.5m\n.end\n");
        assert_eq!((w.time[0], w.voltages["a"][0]), (0.5e-3, 0.0));
    }

    /// `w` at time `t`, read by linear interpolation.
    fn at(w: &Waveform, ys: &[f64], t: f64) -> f64 {
        let k = w.time.partition_point(|&s| s < t).max(1);
        let (t0, t1) = (w.time[k - 1], w.time[k]);
        ys[k - 1] + (ys[k] - ys[k - 1]) * (t - t0) / (t1 - t0)
    }

    #[test]
    fn source_jumps_are_reported_as_jumps() {
        // A sawtooth, and a PULSE cut off by its period, 0.5 to 1 V up.
        for src in ["PWL(0 0 10u 1) r=0", "PULSE(0 1 0 10u 1u 5u 10u)"] {
            let w = tran_ok(&format!(
                "t\nV1 in 0 {src}\nR1 in 0 1k\n.tran 1u 100u\n.end\n"
            ));
            for k in 0..4000 {
                let t = (f64::from(k) + 0.5) * 25e-9;
                let v = at(&w, &w.voltages["in"], t);
                let want = (t / 10e-6).fract();
                assert!((v - want).abs() < 1e-4, "{src} t={t:e}: {v} vs {want}");
            }
        }
    }

    #[test]
    fn states_tied_to_a_jumping_source_jump_with_it() {
        let saw = "PWL(0 0 10u 1) r=0";
        // i(v1) between jumps: C dv/dt and v / R, with no impulse left.
        let w = tran_ok(&format!(
            "t\nV1 in 0 {saw}\nC1 in 0 1n\nR1 in 0 1k\n.tran 0.1u 45u\n.end\n"
        ));
        for k in 0..450 {
            let t = (f64::from(k) + 0.5) * 1e-7;
            let v = (t / 10e-6).fract();
            assert!((at(&w, &w.voltages["in"], t) - v).abs() < 1e-4, "t={t:e}");
            let i = -(1e-9 * 1e5 + v / 1e3);
            // (The very first step ramps the current up from 0.)
            if k > 0 {
                assert!((at(&w, &w.currents["v1"], t) - i).abs() < 1e-6, "t={t:e}");
            }
        }
        // Two capacitors in series, and the dual: an inductor in series
        // with a current source.
        let w = tran_ok(&format!(
            "t\nV1 in 0 {saw}\nC1 in m 1n\nC2 m 0 1n\nR1 m 0 1g\n.tran 0.1u 45u\n.end\n"
        ));
        assert!((at(&w, &w.voltages["m"], 35e-6) - 0.25).abs() < 1e-3);
        let w = tran_ok(&format!(
            "t\nI1 0 a {saw}\nL1 a b 1m\nR1 b 0 1k\n.tran 0.1u 45u\n.end\n"
        ));
        assert!((at(&w, &w.voltages["b"], 35e-6) - 500.0).abs() < 0.1);
        // A state that isn't tied keeps its value across the jump.
        let w = tran_ok(&format!(
            "t\nV1 in 0 {saw}\nR1 in out 10k\nC1 out 0 1n\n.tran 0.1u 45u\n.end\n"
        ));
        let out = &w.voltages["out"];
        assert!((at(&w, out, 10e-6) - at(&w, out, 10.01e-6)).abs() < 1e-3);
    }

    #[test]
    fn a_switch_keeps_its_state_across_a_jump() {
        // The switch turns on in the very step that lands on the jump,
        // which then drops its control into the hysteresis band (0.3 to
        // 0.7 A), where it stays on (as in ngspice).
        let w = tran_ok(
            "t\nI1 0 in PWL(0 0.5 10u 0.700000001) r=0\nVm in 0 0\nVs s 0 5\nR1 s o 1k\n\
             W1 o 0 Vm sw\n.model sw CSW(IT=0.5 IH=0.2 RON=1 ROFF=1meg)\n.tran 1u 45u\n.end\n",
        );
        let o = &w.voltages["o"];
        assert!(at(&w, o, 5e-6) > 4.9);
        for t in [10.1e-6, 15e-6, 25e-6, 45e-6] {
            assert!((at(&w, o, t) - 5.0 / 1001.0).abs() < 1e-6, "t={t:e}");
        }
    }

    #[test]
    fn curved_source_onsets_are_resolved() {
        let w = tran_ok("t\nV1 a 0 EXP(0 1 10u 10n 50u 10n)\nR1 a 0 1k\n.tran 1u 100u\n.end\n");
        for k in 0..100 {
            let dt = f64::from(k) * 1e-9;
            let rise = 1.0 - (-dt / 10e-9).exp();
            for (t0, want) in [(10e-6, rise), (50e-6, 1.0 - rise)] {
                let v = at(&w, &w.voltages["a"], t0 + dt);
                assert!((v - want).abs() < 3e-4, "{t0:e} + {dt:e}: {v} vs {want}");
            }
        }
    }

    #[test]
    fn dc_sweep_of_a_resistor_sized_by_its_model() {
        // Without a value of its own; the swept one replaces it.
        let n = spice_netlist::parse(
            "t\nI1 0 a 1m\nR1 a 0 rm l=10u w=1u\n.model rm R(RSH=100)\n.dc R1 100 300 100\n.end\n",
        )
        .unwrap();
        let results = run(&n).unwrap();
        let [AnalysisResult::Dc(s)] = &results[..] else {
            panic!("{results:?}")
        };
        for (v, want) in s.voltages["a"].iter().zip([0.1, 0.2, 0.3]) {
            assert!((v - want).abs() < 1e-12, "{v} {want}");
        }
        assert_eq!(s.voltages["a"].len(), 3);
    }

    #[test]
    fn dc_sweep_of_a_resistor() {
        let s = dc(
            "t\nV1 in 0 10\nR1 in mid 1k\nR2 mid 0 1k\n.dc R2 1k 9k 4k\n.end\n",
            &Options::default(),
        )
        .unwrap();
        assert_eq!(
            (s.source.as_str(), s.scale_name().as_str()),
            ("r2", "res-sweep")
        );
        for (r, v) in s.values.iter().zip(&s.voltages["mid"]) {
            assert!((v - 10.0 * r / (r + 1e3)).abs() < 1e-12, "{r}: {v}");
        }
        // Through zero: refused at the resistor's line, like any zero.
        let e = dc(
            "t\nV1 in 0 10\nR1 in 0 1k\n.dc R1 -1k 1k 1k\n.end\n",
            &Options::default(),
        )
        .unwrap_err();
        assert!(e.to_string().contains("zero resistance"), "{e}");
    }

    #[test]
    fn nested_dc_sweep_repeats_the_inner_one() {
        let s = dc(
            "t\nV1 a 0 7\nR1 a b 1k\nI1 0 b 7m\nR2 b 0 1k\n.dc V1 0 2 1 I1 1m 2m 1m\n.end\n",
            &Options::default(),
        )
        .unwrap();
        assert_eq!(s.source, "v1");
        assert_eq!(s.values, [0.0, 1.0, 2.0, 0.0, 1.0, 2.0]);
        let want = [0.5, 1.0, 1.5, 1.0, 1.5, 2.0];
        for (v, want) in s.voltages["b"].iter().zip(want) {
            assert!((v - want).abs() < 1e-12, "{s:?}");
        }
    }

    #[test]
    fn ac_linear_sweep_from_zero() {
        let s = ac("t\nV1 in 0 AC 1\nR1 in out 1k\nC1 out 0 1u\n.ac lin 3 0 200\n.end\n").unwrap();
        assert_eq!(s.freq, [0.0, 100.0, 200.0]);
        assert!((s.voltages["out"][0] - 1.0).norm() < 1e-15);
    }

    #[test]
    fn ground_only_circuit_reports_nothing_in_every_analysis() {
        let n =
            spice_netlist::parse("t\nR1 0 0 1k\n.op\n.tran 1u 1m\n.ac dec 1 1 10\n.end\n").unwrap();
        let r = run(&n).unwrap();
        assert_eq!(r[0], AnalysisResult::Op(OpPoint::default()));
        match &r[1] {
            AnalysisResult::Tran(w) => {
                assert_eq!(w.time, [0.0, 1e-3]);
                assert!(w.voltages.is_empty() && w.currents.is_empty());
            }
            other => panic!("{other:?}"),
        }
        match &r[2] {
            AnalysisResult::Ac(a) => assert_eq!(a.freq.len(), 2),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn capacitor_pinned_by_a_pulse_source_follows_its_corners() {
        // The capacitor's slope jumps from 0 to 5e9 V/s at the 10 us corner.
        // That must not drive the step below the minimum.
        let w = tran(
            "t\nV1 in 0 PULSE(0 5 10u 1n 1n 1m)\nC1 in 0 1n\nR1 in 0 1k\n.tran 1u 1m\n.end\n",
            &Options::default(),
        )
        .unwrap();
        // PULSE(0 5 10u 1n 1n 1m) over 1 ms: 0, a 1 ns ramp at 10 us, then 5.
        let wave = |t: f64| {
            let time = t - 10e-6;
            if time <= 0.0 {
                0.0
            } else if time < 1e-9 {
                5.0 * time / 1e-9
            } else {
                5.0
            }
        };
        for (t, v) in w.time.iter().zip(&w.voltages["in"]) {
            assert!((v - wave(*t)).abs() < 1e-12, "t={t:e}");
        }
        // The source supplies the capacitor's current on the 1 ns ramp:
        // C dv/dt = 5 A, plus the resistor's.
        let k = w.time.iter().position(|&t| t > 10.0005e-6).unwrap();
        let i = -w.currents["v1"][k];
        let want = 1e-9 * 5e9 + w.voltages["in"][k] / 1e3;
        assert!((i - want).abs() < 1e-3 * want, "{i} vs {want}");
    }

    #[test]
    fn nearly_coincident_corners_are_one_breakpoint() {
        // Two corners 3e-19 s apart, three times the minimum step of
        // 1e-11 * 10 ns: closer than ten minimum steps, so they merge.
        let w = tran(
            "t\nV1 a 0 PULSE(0 1 0.3m 1u)\nR1 a 0 1k\nV2 b 0 PULSE(0 1 0.0003000000000000003 1u)\n\
             R2 b 0 1k\nC1 a b 1n\n.tran 10n 0.4m\n.end\n",
            &Options::default(),
        )
        .unwrap();
        assert_eq!(*w.time.last().unwrap(), 0.4e-3);
    }

    #[test]
    fn huge_saturation_current_diode_in_a_transient() {
        // IS = 0.1 A puts vcrit below 0; limiting must stay finite.
        let w = tran(
            "t\nV1 in 0 SIN(0 1 1k)\nR1 in a 10\nD1 a 0 big\n.model big D(IS=0.1)\n\
             .tran 2u 2m\n.end\n",
            &Options::default(),
        )
        .unwrap();
        assert!(w.voltages["a"].iter().all(|v| v.is_finite()));
    }

    #[test]
    fn a_switch_holds_the_state_it_converged_to() {
        // S1 clamps its own control: once on (above 1.5 V) it pulls v(c) to
        // v(in) / 2, back inside its band, where it stays on. Each time
        // point must keep the state Newton converged to; re-deriving it from
        // the solution gave "off", so every step was a new switching event
        // and the run crawled at the event resolution.
        let w = tran(
            "t\nV1 in 0 PULSE(0 5 0 1m 1m 1m 4m)\nR1 in c 1k\nS1 c 0 c 0 smod\n\
             .model smod SW(VT=1 VH=0.5 RON=1k ROFF=1meg)\n.tran 10u 3m\n.end\n",
            &Options::default(),
        )
        .unwrap();
        assert!(w.time.len() < 2000, "{} time points", w.time.len());
        let (vin, vc) = (&w.voltages["in"], &w.voltages["c"]);
        for (k, &t) in w.time.iter().enumerate() {
            // On from v(in) = 1.5 V on the rise until v(c) = v(in) / 2 falls
            // below 0.5 V, at 2.8 ms; off (ROFF against R1) before and after.
            let want = if (0.31e-3..2.79e-3).contains(&t) {
                vin[k] * 1e3 / 2e3
            } else if t < 0.29e-3 || t > 2.81e-3 {
                vin[k] * 1e6 / (1e6 + 1e3)
            } else {
                continue;
            };
            assert!((vc[k] - want).abs() < 1e-9, "t={t:e}: {} vs {want}", vc[k]);
        }
    }

    /// A 1.8 V ramp through `n` RC sections, whose far nodes barely move.
    fn rc_chain(n: usize, card: &str) -> String {
        let mut s = String::from("t\nV0 n0 0 PULSE(0 1.8 10p 50p 50p 1n)\n");
        for k in 1..=n {
            s += &format!("R{k} n{} n{k} 1k\nC{k} n{k} 0 10f\n", k - 1);
        }
        s + card + "\n.tran 10p 1n\n.end\n"
    }

    #[test]
    fn quiet_nodes_do_not_set_the_transient_step() {
        let points = |n, card| {
            tran(&rc_chain(n, card), &Options::default())
                .unwrap()
                .time
                .len()
        };
        // Judged against its own size, every further node adds steps as its
        // first microvolts arrive; with a minimum reference it doesn't.
        let (own, binned) = (points(60, ".options vrefmin=0"), points(60, ""));
        assert!(2 * binned < own, "{binned} points, {own} without bins");
        assert!(binned <= points(10, "") * 11 / 10, "grows with size");
    }

    #[test]
    fn small_signals_are_judged_with_others_in_their_bin() {
        // A step of `big` volts divided down to 1 mV, then an RC of 0.1 ms
        // (as long as the largest step allowed): the closed form is
        // 1 - exp(-t/RC). The source's current, which has its own reference,
        // is nearly all the divider's, so it doesn't see the RC.
        let error = |big: f64, card: &str, options: &Options| {
            let src = format!(
                "t\nV1 in 0 PULSE(0 {big} 0 1n)\nR1 in mid {}\nR2 mid 0 1\n\
                 R3 mid out 1meg\nC1 out 0 100p\n{card}\n\
                 .tran 0.1m 5m\n.end\n",
                big / 1e-3 - 1.0
            );
            let w = tran(&src, options).unwrap();
            w.time
                .iter()
                .zip(&w.voltages["out"])
                .filter(|(t, _)| **t > 1e-9)
                .map(|(t, v)| (v / 1e-3 - (1.0 - (-(t - 0.5e-9) / 1e-4).exp())).abs())
                .fold(0.0, f64::max)
        };
        let default = Options::default();
        // 1 V is in another bin, so 1 mV is judged against itself.
        assert!(error(1.0, "", &default) < 1e-4);
        // 0.4 V shares the lowest bin with it, until vrefmin parts them.
        let shared = error(0.4, "", &default);
        let parted = error(0.4, ".options vrefmin=1m", &default);
        assert!(parted < 1e-4 && shared > 3.0 * parted, "{shared}, {parted}");
        // The API sets the same thing, and the netlist's card replaces it.
        let o = Options {
            vrefmin: 1e-3,
            ..Options::default()
        };
        assert_eq!(error(0.4, "", &o), parted);
        assert_eq!(error(0.4, ".options vrefmin=0.5", &o), shared);
    }
}
