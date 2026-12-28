//! Command-line entry point: run a netlist and write CSV.
//!
//! `spice-rs <file.cir>` runs every analysis card and writes each result to
//! stdout as CSV in the `tests/golden` format. Every block starts with a
//! header row; values are written as ngspice's `wrdata` writes them, with 15
//! digits. Signals are node voltages `v(node)` first, then branch currents
//! `i(element)`, each sorted by name.
//!
//! - `.op`: the signals, then one row of values.
//! - `.dc`: the sweep scale as ngspice names it (`v-sweep`, `i-sweep`,
//!   `res-sweep` or `temp-sweep`), then the signals, then one row per sweep
//!   value.
//! - `.tran`: `time`, then the signals, then one row per time point.
//! - `.ac`: `frequency`, then `<signal>.re` and `<signal>.im` for each
//!   signal, then one row per frequency.
//! - `.noise`: `frequency,onoise_spectrum,inoise_spectrum`, then one row per
//!   frequency.
//! - `.tf`: `transfer_function,output_impedance,input_impedance`, then one row.
//! - `.sens`: the elements' names, then one row of sensitivities.
//! - `.pz`: `pole(k).re,pole(k).im` for each pole, then `zero(k).re`,
//!   `zero(k).im` for each zero, then one row, in rad/s. If there are none
//!   at all, `poles` and `zeros` (those asked for), then a row of zeros.
//! - `.meas`: every measurement's name, then one row of values.
//! - `.four`: `frequency`, then `<signal>.mag` and `<signal>.phase` (in
//!   degrees, of a sine, as ngspice prints it) for each signal, then one row
//!   per harmonic, starting with the DC term at 0 Hz.
//!
//! Several analysis cards give several CSV blocks, in card order, separated
//! by a blank line. The `.meas` block follows them, then one block per `.four`
//! card.
//!
//! `--solver block` solves the matrices with a block LU factorization, which
//! is faster on large resistor meshes and supply grids and slower on most
//! other circuits. The default is `--solver sparse`.
//!
//! `--engine fast` solves transient steps about as ngspice does, without the
//! checks on every solution: three to four times faster on transistor circuits,
//! but a badly conditioned one can give a wrong answer without an error. The
//! default is `--engine checked`. See [`spice_analysis::Engine`].
//!
//! With `--engine fast`, a BSIM4 transistor reuses what another with the same
//! model and dimensions was evaluated to at voltages within 10 uV, where enough
//! of them match for that to save time. `--device-cache off` turns that off. The
//! default is `--device-cache on`, which changes nothing in the checked engine.
//!
//! Every run, even a failed one, writes how many steps and iterations each
//! analysis took to stderr, a line for each. `.options noacct` in the netlist
//! turns that off. `--timing`, or `.options acct`, writes a table of where the
//! time went and how much work was done instead: see [`spice_timing`].
//!
//! Any parse or simulation error goes to stderr with a non-zero exit status
//! and nothing on stdout, so a failed run can't be mistaken for a result. A
//! result the CSV can't represent faithfully is an error too: a signal whose
//! length differs from the sweep, time or frequency axis (it is never padded or
//! truncated), an empty sweep, a non-finite value, or time going backwards.

mod number;

use spice_analysis::{
    AcSweep, AnalysisResult, Complex64, DcSweep, Engine, FourierSeries, LinearSolver, Measurements,
    OpPoint, Options, PolesZeros, Table, Waveform,
};
use spice_netlist::{Netlist, OptionValue};
use spice_timing::Phase;
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::process::ExitCode;

/// `x` as ngspice's `wrdata` writes it with 15 digits: `1.000000000000000e+01`.
#[cfg(test)]
fn format_value(x: f64) -> String {
    let mut out = Vec::new();
    number::write(x, &mut out);
    String::from_utf8(out).unwrap()
}

/// The signals of a result in output order: voltages, then currents, each
/// sorted by name (the maps are `BTreeMap`s).
fn signals<'a, T>(
    voltages: &'a BTreeMap<String, T>,
    currents: &'a BTreeMap<String, T>,
) -> Vec<(String, &'a T)> {
    voltages
        .iter()
        .map(|(n, v)| (format!("v({n})"), v))
        .chain(currents.iter().map(|(n, i)| (format!("i({n})"), i)))
        .collect()
}

/// How many bytes of CSV are handed on at a time, at least.
const BUFFERED: usize = 1 << 16;

/// Where CSV goes: a dry run, which only checks that every value can be
/// written, or a writer. Every block is written twice over the same code:
/// once dry, so that an error is found before anything reaches stdout, and
/// once for real, so the output is streamed instead of being built up in
/// memory as one string.
struct Csv<W: Write> {
    out: W,
    dry: bool,
    /// The first write error, reported once the block is done.
    io: io::Result<()>,
    /// What hasn't been handed to `out` yet.
    buf: Vec<u8>,
}

impl<W: Write> Csv<W> {
    fn new(out: W, dry: bool) -> Csv<W> {
        Csv {
            out,
            dry,
            io: Ok(()),
            buf: Vec::new(),
        }
    }

    fn text(&mut self, s: &str) {
        if !self.dry && self.io.is_ok() {
            self.buf.extend_from_slice(s.as_bytes());
        }
    }

    /// The separator of two values.
    fn comma(&mut self) {
        if !self.dry {
            self.buf.push(b',');
        }
    }

    /// Hand everything so far to `out`.
    fn flush(&mut self) {
        if self.io.is_ok() {
            self.io = self.out.write_all(&self.buf);
        }
        self.buf.clear();
    }

    /// [`format_value`], refusing NaN and infinities: the simulator should
    /// never produce one, and printing it would hand the reader a broken
    /// result.
    fn value(&mut self, x: f64, what: impl FnOnce() -> String) -> Result<(), String> {
        if !x.is_finite() {
            return Err(format!("{} is {x}, not a finite number", what()));
        }
        if !self.dry && self.io.is_ok() {
            number::write(x, &mut self.buf);
            if self.buf.len() >= BUFFERED {
                self.flush();
            }
        }
        Ok(())
    }
}

fn op_csv<W: Write>(op: &OpPoint, out: &mut Csv<W>) -> Result<(), String> {
    let columns = signals(&op.voltages, &op.currents);
    let header: Vec<&str> = columns.iter().map(|(n, _)| n.as_str()).collect();
    out.text(&header.join(","));
    out.text("\n");
    for (k, (n, v)) in columns.iter().enumerate() {
        if k > 0 {
            out.comma();
        }
        out.value(**v, || format!(".op: {n}"))?;
    }
    out.text("\n");
    Ok(())
}

/// Checks that every signal has exactly one sample per axis point.
fn check_lengths<T>(
    analysis: &str,
    axis: &str,
    n: usize,
    columns: &[(String, &Vec<T>)],
) -> Result<(), String> {
    if n == 0 {
        return Err(format!("{analysis} result has no {axis} points"));
    }
    for (name, ys) in columns {
        if ys.len() != n {
            return Err(format!(
                "{analysis} result: {name} has {} points, {axis} has {n}",
                ys.len()
            ));
        }
    }
    Ok(())
}

fn dc_csv<W: Write>(s: &DcSweep, out: &mut Csv<W>) -> Result<(), String> {
    let columns = signals(&s.voltages, &s.currents);
    check_lengths(".dc", "sweep", s.values.len(), &columns)?;
    let scale = s.scale_name();
    out.text(&scale);
    for (name, _) in &columns {
        out.comma();
        out.text(name);
    }
    out.text("\n");
    for (k, &v) in s.values.iter().enumerate() {
        out.value(v, || format!(".dc: {scale} point {k}"))?;
        for (name, ys) in &columns {
            out.comma();
            out.value(ys[k], || format!(".dc: {name} at {}={v:e}", s.source))?;
        }
        out.text("\n");
    }
    Ok(())
}

fn tran_csv<W: Write>(w: &Waveform, out: &mut Csv<W>) -> Result<(), String> {
    let columns = signals(&w.voltages, &w.currents);
    check_lengths(".tran", "time", w.time.len(), &columns)?;
    if let Some(k) = w.time.windows(2).position(|p| p[1] < p[0]) {
        return Err(format!(
            ".tran result: time decreases at point {}: {:e} -> {:e}",
            k + 1,
            w.time[k],
            w.time[k + 1]
        ));
    }
    out.text("time");
    for (name, _) in &columns {
        out.comma();
        out.text(name);
    }
    out.text("\n");
    // Each signal's values are together in memory, and a row takes one of each. So
    // that a large circuit's don't all come from far away, a few rows at a time
    // are gathered first.
    const ROWS: usize = 32;
    let mut rows = vec![0.0; ROWS * columns.len()];
    for (block, times) in w.time.chunks(ROWS).enumerate() {
        let start = block * ROWS;
        for (i, (_, ys)) in columns.iter().enumerate() {
            for (row, y) in ys[start..start + times.len()].iter().enumerate() {
                rows[row * columns.len() + i] = *y;
            }
        }
        for (row, &t) in times.iter().enumerate() {
            out.value(t, || format!(".tran: time point {}", start + row))?;
            let values = &rows[row * columns.len()..][..columns.len()];
            for ((name, _), &y) in columns.iter().zip(values) {
                out.comma();
                out.value(y, || format!(".tran: {name} at t={t:e}"))?;
            }
            out.text("\n");
        }
    }
    Ok(())
}

fn ac_csv<W: Write>(s: &AcSweep, out: &mut Csv<W>) -> Result<(), String> {
    let columns = signals(&s.voltages, &s.currents);
    check_lengths(".ac", "frequency", s.freq.len(), &columns)?;
    out.text("frequency");
    for (name, _) in &columns {
        out.text(&format!(",{name}.re,{name}.im"));
    }
    out.text("\n");
    for (k, &f) in s.freq.iter().enumerate() {
        out.value(f, || format!(".ac: frequency point {k}"))?;
        for (name, zs) in &columns {
            let z: Complex64 = zs[k];
            let at = |part: &str| format!(".ac: {name}.{part} at f={f:e}");
            out.comma();
            out.value(z.re, || at("re"))?;
            out.comma();
            out.value(z.im, || at("im"))?;
        }
        out.text("\n");
    }
    Ok(())
}

fn meas_csv<W: Write>(m: &Measurements, out: &mut Csv<W>) -> Result<(), String> {
    let names: Vec<&str> = m.values.iter().map(|(n, _)| n.as_str()).collect();
    out.text(&names.join(","));
    out.text("\n");
    for (k, (name, v)) in m.values.iter().enumerate() {
        if k > 0 {
            out.comma();
        }
        out.value(*v, || format!(".meas: {name}"))?;
    }
    out.text("\n");
    Ok(())
}

fn four_csv<W: Write>(f: &FourierSeries, out: &mut Csv<W>) -> Result<(), String> {
    let n = f.harmonics.iter().map(|(_, h)| h.len()).max().unwrap_or(0);
    let columns: Vec<(String, &Vec<Complex64>)> = f
        .harmonics
        .iter()
        .map(|(name, h)| (name.clone(), h))
        .collect();
    check_lengths(".four", "harmonic", n, &columns)?;
    out.text("frequency");
    for (name, _) in &columns {
        out.text(&format!(",{name}.mag,{name}.phase"));
    }
    out.text("\n");
    for k in 0..n {
        out.value(k as f64 * f.frequency, || format!(".four: harmonic {k}"))?;
        for (name, h) in &columns {
            // The DC term is a signed value, not an amplitude and a phase.
            let (mag, phase) = if k == 0 {
                (h[k].re, 0.0)
            } else {
                (h[k].norm(), h[k].arg().to_degrees())
            };
            out.comma();
            out.value(mag, || format!(".four: {name}.mag of harmonic {k}"))?;
            out.comma();
            out.value(phase, || format!(".four: {name}.phase of harmonic {k}"))?;
        }
        out.text("\n");
    }
    Ok(())
}

/// Any result as its [`Table`]: the column names, then the rows.
fn table_csv<W: Write>(t: &Table, out: &mut Csv<W>) -> Result<(), String> {
    let rows = t.data.first().map_or(0, Vec::len);
    if rows == 0 {
        return Err(format!(".{} has nothing to report", t.analysis));
    }
    out.text(&t.columns.join(","));
    out.text("\n");
    for k in 0..rows {
        for (i, (name, values)) in t.columns.iter().zip(&t.data).enumerate() {
            if i > 0 {
                out.comma();
            }
            out.value(values[k], || {
                format!(".{}: {name}, row {}", t.analysis, k + 1)
            })?;
        }
        out.text("\n");
    }
    Ok(())
}

/// The poles and zeros, or, when there are none of either, how many there
/// are of each that was asked for (0), as a row with no columns can't be
/// told from no result.
fn pz_csv<W: Write>(p: &PolesZeros, out: &mut Csv<W>) -> Result<(), String> {
    let t = AnalysisResult::Pz(p.clone()).table();
    if !t.columns.is_empty() {
        return table_csv(&t, out);
    }
    let asked = [("poles", &p.poles), ("zeros", &p.zeros)]
        .into_iter()
        .filter(|(_, roots)| roots.is_some());
    let (columns, data) = asked.map(|(name, _)| (name.to_owned(), vec![0.0])).unzip();
    table_csv(&Table { columns, data, ..t }, out)
}

/// The CSV for `results`: one block per analysis, separated by blank lines.
fn results_csv<W: Write>(results: &[AnalysisResult], out: &mut Csv<W>) -> Result<(), String> {
    for (k, r) in results.iter().enumerate() {
        if k > 0 {
            out.text("\n");
        }
        match r {
            AnalysisResult::Op(op) => op_csv(op, out),
            AnalysisResult::Dc(s) => dc_csv(s, out),
            AnalysisResult::Tran(w) => tran_csv(w, out),
            AnalysisResult::Ac(s) => ac_csv(s, out),
            AnalysisResult::Meas(m) => meas_csv(m, out),
            AnalysisResult::Four(f) => four_csv(f, out),
            AnalysisResult::Tf(_) | AnalysisResult::Sens(_) | AnalysisResult::Noise(_) => {
                table_csv(&r.table(), out)
            }
            AnalysisResult::Pz(p) => pz_csv(p, out),
        }?;
    }
    Ok(())
}

/// Write the CSV for `results` to `out`. Any block that can't be written
/// fails the whole output, and then nothing is written: every value is
/// checked before the first byte goes out.
fn write_results(results: &[AnalysisResult], out: impl Write) -> Result<(), String> {
    let _t = spice_timing::enter(Phase::Results);
    results_csv(results, &mut Csv::new(io::sink(), true))?;
    let mut csv = Csv::new(out, false);
    results_csv(results, &mut csv)?;
    csv.flush();
    csv.io
        .and_then(|()| csv.out.flush())
        .map_err(|e| format!("writing the output: {e}"))
}

/// What to write about the run to stderr.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Account {
    Nothing,
    /// Steps and iterations.
    Counts,
    /// Those, and the time everything took.
    Timing,
}

/// What the netlist asks for, with ngspice's options.
fn account(netlist: &Netlist) -> Account {
    let on = |name| match netlist.options.get(name) {
        None => false,
        Some(value) => !matches!(value, OptionValue::Number(n) if *n == 0.0),
    };
    match (on("acct"), on("noacct")) {
        (_, true) => Account::Nothing,
        (true, false) => Account::Timing,
        (false, false) => Account::Counts,
    }
}

/// Run the netlist at `path`. `wanted` is what to write about it, or `None` to
/// go by the netlist, and receives what that asks for.
fn run(path: &str, options: &Options, wanted: &mut Option<Account>) -> Result<(), String> {
    let parsing = spice_timing::enter(Phase::Parse);
    let netlist = spice_netlist::parse_file(path.as_ref()).map_err(|e| match e.line {
        0 => e.message,
        _ => format!("{path}:{e}"),
    })?;
    drop(parsing);
    if *wanted.get_or_insert_with(|| account(&netlist)) != Account::Timing {
        spice_timing::stop_clock();
    }
    if netlist.analyses.is_empty() {
        eprintln!("spice-rs: {path}: no analysis cards (.op, .dc, .tran, .ac); nothing to do");
    }
    let results =
        spice_analysis::run_with(&netlist, options).map_err(|e| format!("{path}: {e}"))?;
    write_results(&results, io::stdout().lock()).map_err(|e| format!("{path}: {e}"))
}

/// The command line.
struct Args {
    path: String,
    options: Options,
    timing: bool,
}

/// The command line, `None` if it isn't one netlist and options that exist.
fn parse_args(args: impl Iterator<Item = String>) -> Option<Args> {
    let mut args = args;
    let mut path = None;
    let mut timing = false;
    let mut options = Options::default();
    while let Some(arg) = args.next() {
        if arg == "--solver" {
            options.solver = match args.next()?.as_str() {
                "sparse" => LinearSolver::Sparse,
                "block" => LinearSolver::Block,
                _ => return None,
            };
        } else if arg == "--engine" {
            options.engine = match args.next()?.as_str() {
                "checked" => Engine::Checked,
                "fast" => Engine::Fast,
                _ => return None,
            };
        } else if arg == "--device-cache" {
            options.share_evaluations = match args.next()?.as_str() {
                "on" => true,
                "off" => false,
                _ => return None,
            };
        } else if arg == "--timing" {
            timing = true;
        } else if arg.starts_with("--") || path.replace(arg).is_some() {
            return None;
        }
    }
    Some(Args {
        path: path?,
        options,
        timing,
    })
}

fn main() -> ExitCode {
    let Some(args) = parse_args(std::env::args().skip(1)) else {
        eprintln!(
            "usage: spice-rs [--engine checked|fast] [--device-cache on|off] [--solver sparse|block] \
             [--timing] <file.cir>"
        );
        return ExitCode::from(2);
    };
    // The netlist has a say too, but only once it has been read.
    let mut wanted = args.timing.then_some(Account::Timing);
    spice_timing::start();
    let result = run(&args.path, &args.options, &mut wanted);
    if let Some(report) = spice_timing::stop() {
        match wanted {
            Some(Account::Timing) => eprint!("{report}"),
            Some(Account::Counts) => eprint!("{}", report.counts()),
            Some(Account::Nothing) | None => {}
        }
    }
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("spice-rs: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A block's CSV as a string, through both passes, as `main` writes it.
    fn render<T: ?Sized>(
        x: &T,
        dry: fn(&T, &mut Csv<io::Sink>) -> Result<(), String>,
        write: fn(&T, &mut Csv<Vec<u8>>) -> Result<(), String>,
    ) -> Result<String, String> {
        dry(x, &mut Csv::new(io::sink(), true))?;
        let mut csv = Csv::new(Vec::new(), false);
        write(x, &mut csv).expect("the dry run passed");
        csv.flush();
        csv.io.expect("writing to a Vec");
        Ok(String::from_utf8(csv.out).expect("CSV is UTF-8"))
    }

    fn op_csv(op: &OpPoint) -> Result<String, String> {
        render(op, super::op_csv::<io::Sink>, super::op_csv::<Vec<u8>>)
    }

    fn dc_csv(s: &DcSweep) -> Result<String, String> {
        render(s, super::dc_csv::<io::Sink>, super::dc_csv::<Vec<u8>>)
    }

    fn tran_csv(w: &Waveform) -> Result<String, String> {
        render(w, super::tran_csv::<io::Sink>, super::tran_csv::<Vec<u8>>)
    }

    fn ac_csv(s: &AcSweep) -> Result<String, String> {
        render(s, super::ac_csv::<io::Sink>, super::ac_csv::<Vec<u8>>)
    }

    fn results_csv(results: &[AnalysisResult]) -> Result<String, String> {
        let mut bytes = Vec::new();
        write_results(results, &mut bytes)?;
        Ok(String::from_utf8(bytes).expect("CSV is UTF-8"))
    }

    fn c(re: f64, im: f64) -> Complex64 {
        Complex64::new(re, im)
    }

    fn rc_waveform() -> Waveform {
        Waveform {
            time: vec![0.0, 1e-3, 2e-3],
            voltages: BTreeMap::from([
                ("out".into(), vec![0.0, 0.5, 0.75]),
                ("in".into(), vec![1.0, 1.0, 1.0]),
            ]),
            currents: BTreeMap::from([("v1".into(), vec![-1e-3, -5e-4, -2.5e-4])]),
        }
    }

    fn rc_sweep() -> AcSweep {
        AcSweep {
            freq: vec![10.0, 100.0],
            voltages: BTreeMap::from([("out".into(), vec![c(1.0, -0.01), c(0.5, -0.5)])]),
            currents: BTreeMap::from([("v1".into(), vec![c(-1e-6, 0.0), c(-2e-3, 1e-3)])]),
        }
    }

    #[test]
    fn values_match_the_golden_format() {
        assert_eq!(format_value(10.0), "1.000000000000000e+01");
        assert_eq!(format_value(-2.5e-3), "-2.500000000000000e-03");
        assert_eq!(format_value(0.0), "0.000000000000000e+00");
        assert_eq!(format_value(1.5e-123), "1.500000000000000e-123");
        let x = 9.144521504017234;
        assert_eq!(format_value(x).parse::<f64>().unwrap(), x, "round trip");
    }

    #[test]
    fn voltages_then_currents() {
        let op = OpPoint {
            voltages: BTreeMap::from([("mid".into(), 7.5), ("in".into(), 10.0)]),
            currents: BTreeMap::from([("v1".into(), -2.5e-3)]),
        };
        assert_eq!(
            op_csv(&op).unwrap(),
            "v(in),v(mid),i(v1)\n1.000000000000000e+01,7.500000000000000e+00,-2.500000000000000e-03\n"
        );
    }

    fn divider_sweep() -> DcSweep {
        DcSweep {
            source: "v1".into(),
            values: vec![-1.0, 0.0, 1.0],
            voltages: BTreeMap::from([("mid".into(), vec![-0.75, 0.0, 0.75])]),
            currents: BTreeMap::from([("v1".into(), vec![2.5e-4, 0.0, -2.5e-4])]),
        }
    }

    #[test]
    fn dc_has_the_sweep_scale_then_voltages_then_currents() {
        assert_eq!(
            dc_csv(&divider_sweep()).unwrap(),
            "v-sweep,v(mid),i(v1)\n\
             -1.000000000000000e+00,-7.500000000000000e-01,2.500000000000000e-04\n\
             0.000000000000000e+00,0.000000000000000e+00,0.000000000000000e+00\n\
             1.000000000000000e+00,7.500000000000000e-01,-2.500000000000000e-04\n"
        );
        let mut s = divider_sweep();
        s.source = "i1".into();
        assert!(dc_csv(&s).unwrap().starts_with("i-sweep,"));
    }

    #[test]
    fn dc_refuses_mismatched_lengths_empty_sweeps_and_non_finite_values() {
        let mut s = divider_sweep();
        s.currents.get_mut("v1").unwrap().pop();
        let err = dc_csv(&s).unwrap_err();
        assert!(err.contains("i(v1) has 2 points, sweep has 3"), "{err}");
        assert!(dc_csv(&DcSweep::default()).is_err());
        let mut s = divider_sweep();
        s.voltages.get_mut("mid").unwrap()[2] = f64::NAN;
        let err = dc_csv(&s).unwrap_err();
        assert!(err.contains("v(mid) at v1=1e0"), "{err}");
    }

    #[test]
    fn tran_has_time_then_voltages_then_currents() {
        assert_eq!(
            tran_csv(&rc_waveform()).unwrap(),
            "time,v(in),v(out),i(v1)\n\
             0.000000000000000e+00,1.000000000000000e+00,0.000000000000000e+00,-1.000000000000000e-03\n\
             1.000000000000000e-03,1.000000000000000e+00,5.000000000000000e-01,-5.000000000000000e-04\n\
             2.000000000000000e-03,1.000000000000000e+00,7.500000000000000e-01,-2.500000000000000e-04\n"
        );
    }

    #[test]
    fn ac_has_frequency_then_re_and_im_per_signal() {
        assert_eq!(
            ac_csv(&rc_sweep()).unwrap(),
            "frequency,v(out).re,v(out).im,i(v1).re,i(v1).im\n\
             1.000000000000000e+01,1.000000000000000e+00,-1.000000000000000e-02,-1.000000000000000e-06,0.000000000000000e+00\n\
             1.000000000000000e+02,5.000000000000000e-01,-5.000000000000000e-01,-2.000000000000000e-03,1.000000000000000e-03\n"
        );
    }

    #[test]
    fn values_round_trip_to_16_significant_digits() {
        let t = [0.0, std::f64::consts::PI * 1e-9, 1.0 / 3.0];
        let v = [-1.0 / 7.0, 2.0f64.sqrt(), 1e-300];
        let w = Waveform {
            time: t.to_vec(),
            voltages: BTreeMap::from([("a".into(), v.to_vec())]),
            ..Default::default()
        };
        let csv = tran_csv(&w).unwrap();
        for (k, line) in csv.lines().skip(1).enumerate() {
            let row: Vec<f64> = line.split(',').map(|x| x.parse().unwrap()).collect();
            for (got, want) in row.iter().zip([t[k], v[k]]) {
                assert!(
                    (got - want).abs() <= 5e-16 * want.abs(),
                    "{got:e} read back for {want:e}"
                );
            }
        }
    }

    #[test]
    fn mismatched_lengths_are_errors_not_padded_or_truncated() {
        // One point short and one point long, for a voltage and a current.
        for n in [2, 4] {
            let mut w = rc_waveform();
            w.voltages.get_mut("out").unwrap().resize(n, 0.0);
            let err = tran_csv(&w).unwrap_err();
            assert!(
                err.contains(&format!("v(out) has {n} points, time has 3")),
                "{err}"
            );

            let mut w = rc_waveform();
            w.currents.get_mut("v1").unwrap().resize(n, 0.0);
            assert!(tran_csv(&w).unwrap_err().contains("i(v1)"));
        }
        for n in [1, 3] {
            let mut s = rc_sweep();
            s.voltages.get_mut("out").unwrap().resize(n, c(0.0, 0.0));
            let err = ac_csv(&s).unwrap_err();
            assert!(
                err.contains(&format!("v(out) has {n} points, frequency has 2")),
                "{err}"
            );

            let mut s = rc_sweep();
            s.currents.get_mut("v1").unwrap().resize(n, c(0.0, 0.0));
            assert!(ac_csv(&s).unwrap_err().contains("i(v1)"));
        }
    }

    #[test]
    fn arguments() {
        let parse = |args: &[&str]| {
            parse_args(args.iter().map(|a| a.to_string()))
                .map(|a| (a.path, a.options.solver, a.timing))
        };
        let ok = |solver| Some(("a.cir".to_string(), solver, false));
        assert_eq!(parse(&["a.cir"]), ok(LinearSolver::Sparse));
        assert_eq!(
            parse(&["--solver", "sparse", "a.cir"]),
            ok(LinearSolver::Sparse)
        );
        assert_eq!(
            parse(&["--solver", "block", "a.cir"]),
            ok(LinearSolver::Block)
        );
        assert_eq!(
            parse(&["a.cir", "--solver", "block"]),
            ok(LinearSolver::Block)
        );
        assert_eq!(
            parse(&["--timing", "a.cir"]),
            Some(("a.cir".to_string(), LinearSolver::Sparse, true))
        );
        for bad in [
            &[][..],
            &["a.cir", "b.cir"],
            &["--solver", "block"],
            &["a.cir", "--solver"],
            &["--solver", "fast", "a.cir"],
            &["--sovler", "block", "a.cir"],
            &["a.cir", "--engine"],
            &["--engine", "block", "a.cir"],
            &["--device-cache", "a.cir"],
        ] {
            assert_eq!(parse(bad), None, "{bad:?}");
        }

        let engine = |args: &[&str]| {
            let args = parse_args(args.iter().map(|a| a.to_string()));
            args.map(|a| a.options.engine)
        };
        assert_eq!(engine(&["a.cir"]), Some(Engine::Checked));
        let checked = ["--engine", "checked", "a.cir"];
        assert_eq!(engine(&checked), Some(Engine::Checked));
        assert_eq!(engine(&["a.cir", "--engine", "fast"]), Some(Engine::Fast));

        let shares = |args: &[&str]| {
            let args = parse_args(args.iter().map(|a| a.to_string()));
            args.map(|a| a.options.share_evaluations)
        };
        assert_eq!(shares(&["a.cir"]), Some(true));
        assert_eq!(shares(&["--device-cache", "on", "a.cir"]), Some(true));
        assert_eq!(shares(&["a.cir", "--device-cache", "off"]), Some(false));
    }

    #[test]
    fn empty_results_are_errors() {
        assert!(tran_csv(&Waveform::default()).is_err());
        assert!(ac_csv(&AcSweep::default()).is_err());
        // An axis with no signals is fine: it's still the full result.
        let w = Waveform {
            time: vec![0.0, 1.0],
            ..Default::default()
        };
        assert_eq!(
            tran_csv(&w).unwrap(),
            "time\n0.000000000000000e+00\n1.000000000000000e+00\n"
        );
    }

    #[test]
    fn non_finite_values_are_errors() {
        let mut w = rc_waveform();
        w.voltages.get_mut("out").unwrap()[1] = f64::NAN;
        let err = tran_csv(&w).unwrap_err();
        assert!(err.contains("v(out) at t=1e-3"), "{err}");

        let mut w = rc_waveform();
        w.time[2] = f64::INFINITY;
        assert!(tran_csv(&w).is_err());

        let mut s = rc_sweep();
        s.currents.get_mut("v1").unwrap()[0] = c(0.0, f64::NEG_INFINITY);
        let err = ac_csv(&s).unwrap_err();
        assert!(err.contains("i(v1).im at f=1e1"), "{err}");

        let mut s = rc_sweep();
        s.freq[0] = f64::NAN;
        assert!(ac_csv(&s).is_err());

        let op = OpPoint {
            voltages: BTreeMap::from([("a".into(), f64::NAN)]),
            ..Default::default()
        };
        assert!(op_csv(&op).is_err());
    }

    #[test]
    fn decreasing_time_is_an_error() {
        let mut w = rc_waveform();
        w.time.swap(1, 2);
        let err = tran_csv(&w).unwrap_err();
        assert!(err.contains("time decreases at point 2"), "{err}");
        // Equal consecutive times (a breakpoint) are allowed.
        let mut w = rc_waveform();
        w.time[2] = w.time[1];
        tran_csv(&w).unwrap();
    }

    #[test]
    fn blocks_in_card_order_separated_by_a_blank_line() {
        let op = OpPoint {
            voltages: BTreeMap::from([("a".into(), 1.0)]),
            ..Default::default()
        };
        let results = [
            AnalysisResult::Op(op.clone()),
            AnalysisResult::Ac(rc_sweep()),
            AnalysisResult::Tran(rc_waveform()),
            AnalysisResult::Dc(divider_sweep()),
        ];
        let want = format!(
            "{}\n{}\n{}\n{}",
            op_csv(&op).unwrap(),
            ac_csv(&rc_sweep()).unwrap(),
            tran_csv(&rc_waveform()).unwrap(),
            dc_csv(&divider_sweep()).unwrap()
        );
        assert_eq!(results_csv(&results).unwrap(), want);
        let blocks: Vec<&str> = want.split("\n\n").collect();
        assert_eq!(blocks.len(), 4);
        assert!(blocks[1].starts_with("frequency,"));
        assert!(blocks[2].starts_with("time,"));
        assert!(blocks[3].starts_with("v-sweep,"));
    }

    #[test]
    fn one_bad_block_fails_the_whole_output() {
        let mut bad = rc_waveform();
        bad.time.pop();
        let results = [AnalysisResult::Ac(rc_sweep()), AnalysisResult::Tran(bad)];
        assert!(results_csv(&results).is_err());
    }

    #[test]
    fn small_signal_results_are_their_tables() {
        let run = |cards: &str| {
            let src = format!("t\nV1 a 0 1\nR1 a b 1k\nR2 b 0 1k\n{cards}\n.end\n");
            let n = spice_netlist::parse(&src).unwrap();
            results_csv(&spice_analysis::run(&n).unwrap())
        };
        assert_eq!(
            run(".tf v(b) V1").unwrap(),
            "transfer_function,output_impedance,input_impedance\n\
             5.000000000000000e-01,5.000000000000000e+02,2.000000000000000e+03\n"
        );
        assert_eq!(
            run(".sens v(b)").unwrap(),
            "v1,r1,r2\n5.000000000000000e-01,-2.500000000000000e-04,2.500000000000000e-04\n"
        );
        let noise = run(".noise v(b) V1 dec 1 1 10").unwrap();
        assert!(noise.starts_with("frequency,onoise_spectrum,inoise_spectrum\n1.0"));
        assert_eq!(noise.lines().count(), 3);
        // No roots is an answer too, and other results are still written.
        assert_eq!(
            run(".pz a 0 b 0 vol pz").unwrap(),
            "poles,zeros\n0.000000000000000e+00,0.000000000000000e+00\n"
        );
        let two = run(".op\n.pz a 0 b 0 vol zer").unwrap();
        assert!(two.ends_with("\n\nzeros\n0.000000000000000e+00\n"), "{two}");
    }
}
