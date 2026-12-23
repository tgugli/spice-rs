//! Shared helpers for the acceptance suite: loading netlists, golden CSVs and
//! tolerances, closed-form answers, and comparing simulator output against a
//! reference.
//!
//! The comparison helpers have their own tests at the bottom of this file. A
//! comparator that silently accepts everything would make every acceptance
//! test pass, so those tests check that it rejects bad data.

use serde::Deserialize;
use spice_analysis::{AcSweep, AnalysisResult, Complex64, DcSweep, OpPoint, Waveform};
use std::fmt::Write as _;
use std::path::PathBuf;

pub mod analytic;
pub mod corpus;

/// A path relative to the repository root.
pub fn repo_path(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

fn read(rel: &str) -> String {
    let path = repo_path(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()))
}

/// The text of `tests/netlists/<name>.cir`.
pub fn netlist_text(name: &str) -> String {
    read(&format!("tests/netlists/{name}.cir"))
}

/// The vectors a netlist's `* golden:` line names, in order.
pub fn golden_vectors(netlist: &str) -> Vec<String> {
    netlist
        .lines()
        .find_map(|l| l.strip_prefix("* golden:"))
        .map(|rest| rest.split_whitespace().map(str::to_owned).collect())
        .unwrap_or_default()
}

/// Parse and run a netlist, panicking with the netlist text on any error.
pub fn simulate(src: &str) -> Vec<AnalysisResult> {
    let netlist = spice_netlist::parse(src)
        .unwrap_or_else(|e| panic!("parse failed: {e}\n--- netlist ---\n{src}"));
    spice_analysis::run(&netlist)
        .unwrap_or_else(|e| panic!("simulation failed: {e}\n--- netlist ---\n{src}"))
}

/// The single operating point in `results`.
pub fn only_op(results: &[AnalysisResult]) -> &OpPoint {
    let ops: Vec<_> = results
        .iter()
        .filter_map(|r| match r {
            AnalysisResult::Op(op) => Some(op),
            _ => None,
        })
        .collect();
    assert_eq!(ops.len(), 1, "expected exactly one .op result");
    ops[0]
}

/// The single DC sweep result in `results`.
pub fn only_dc(results: &[AnalysisResult]) -> &DcSweep {
    let s: Vec<_> = results
        .iter()
        .filter_map(|r| match r {
            AnalysisResult::Dc(s) => Some(s),
            _ => None,
        })
        .collect();
    assert_eq!(s.len(), 1, "expected exactly one .dc result");
    s[0]
}

/// The single transient result in `results`.
pub fn only_tran(results: &[AnalysisResult]) -> &Waveform {
    let w: Vec<_> = results
        .iter()
        .filter_map(|r| match r {
            AnalysisResult::Tran(w) => Some(w),
            _ => None,
        })
        .collect();
    assert_eq!(w.len(), 1, "expected exactly one .tran result");
    w[0]
}

/// The single AC result in `results`.
pub fn only_ac(results: &[AnalysisResult]) -> &AcSweep {
    let a: Vec<_> = results
        .iter()
        .filter_map(|r| match r {
            AnalysisResult::Ac(a) => Some(a),
            _ => None,
        })
        .collect();
    assert_eq!(a.len(), 1, "expected exactly one .ac result");
    a[0]
}

// ---------------------------------------------------------------- tolerances

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tolerances {
    pub dc: DcTol,
    pub ac: AcTol,
    pub tran: TranTol,
    pub analytic: AnalyticTol,
    pub properties: PropertyTol,
    pub parser: ParserTol,
    /// Corpus block kinds beyond op, dc, ac and tran, which use the
    /// sections above.
    pub corpus: std::collections::BTreeMap<String, KindTol>,
}

/// `rel` and `abs` for one corpus block kind.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KindTol {
    pub rel: f64,
    pub abs: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DcTol {
    pub rel: f64,
    pub abs_v: f64,
    pub abs_i: f64,
    pub sweep_rel: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AcTol {
    pub rel: f64,
    pub abs: f64,
    pub freq_rel: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TranTol {
    pub rel: f64,
    pub abs: f64,
    pub time_rel: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnalyticTol {
    pub dc_rel: f64,
    pub diode_v_abs: f64,
    pub diode_i_rel: f64,
    pub tran_full_scale: f64,
    pub ac_rel: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PropertyTol {
    pub kcl_rel: f64,
    pub kvl_rel: f64,
    pub superposition_rel: f64,
    pub tellegen_rel: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParserTol {
    pub value_rel: f64,
}

/// `tests/acceptance/tolerances.toml`.
pub fn tolerances() -> Tolerances {
    toml::from_str(&read("tests/acceptance/tolerances.toml"))
        .unwrap_or_else(|e| panic!("tolerances.toml: {e}"))
}

// ------------------------------------------------------------- golden data

/// A golden CSV: a header row of column names, then rows of numbers.
#[derive(Debug, Clone, PartialEq)]
pub struct Golden {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<f64>>,
}

/// What kind of analysis a golden file holds, from its first column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GoldenKind {
    Op,
    /// A `.dc` sweep: first column `v-sweep` or `i-sweep`.
    DcSweep,
    Tran,
    Ac,
}

impl Golden {
    pub fn parse(text: &str) -> Result<Golden, String> {
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let header = lines.next().ok_or("empty file")?;
        let columns: Vec<String> = header.split(',').map(|c| c.trim().to_owned()).collect();
        let mut rows = Vec::new();
        for (i, line) in lines.enumerate() {
            let row = line
                .split(',')
                .map(|v| v.trim().parse::<f64>())
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("row {}: {e}", i + 1))?;
            if row.len() != columns.len() {
                return Err(format!(
                    "row {} has {} values, header has {}",
                    i + 1,
                    row.len(),
                    columns.len()
                ));
            }
            if row.iter().any(|v| !v.is_finite()) {
                return Err(format!("row {} has a non-finite value", i + 1));
            }
            rows.push(row);
        }
        if rows.is_empty() {
            return Err("no data rows".into());
        }
        Ok(Golden { columns, rows })
    }

    /// `tests/golden/<name>.csv`.
    pub fn load(name: &str) -> Golden {
        Golden::parse(&read(&format!("tests/golden/{name}.csv")))
            .unwrap_or_else(|e| panic!("tests/golden/{name}.csv: {e}"))
    }

    pub fn kind(&self) -> GoldenKind {
        match self.columns[0].as_str() {
            "v-sweep" | "i-sweep" => GoldenKind::DcSweep,
            "time" => GoldenKind::Tran,
            "frequency" => GoldenKind::Ac,
            _ => GoldenKind::Op,
        }
    }

    pub fn column(&self, name: &str) -> Vec<f64> {
        let i = self
            .columns
            .iter()
            .position(|c| c == name)
            .unwrap_or_else(|| panic!("golden data has no column {name}"));
        self.rows.iter().map(|r| r[i]).collect()
    }

    /// The signal names recorded, without the scale column or `.re`/`.im`.
    pub fn signals(&self) -> Vec<String> {
        let skip = usize::from(self.kind() != GoldenKind::Op);
        let mut out: Vec<String> = Vec::new();
        for c in &self.columns[skip..] {
            let base = c
                .strip_suffix(".re")
                .or_else(|| c.strip_suffix(".im"))
                .unwrap_or(c);
            if !out.iter().any(|o| o == base) {
                out.push(base.to_owned());
            }
        }
        out
    }
}

// --------------------------------------------------------------- comparison

/// `v(node)` or `i(element)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Signal<'a> {
    V(&'a str),
    I(&'a str),
}

pub fn parse_signal(name: &str) -> Result<Signal<'_>, String> {
    let inner = |p: &str| name.strip_prefix(p).and_then(|r| r.strip_suffix(')'));
    if let Some(n) = inner("v(") {
        Ok(Signal::V(n))
    } else if let Some(n) = inner("i(") {
        Ok(Signal::I(n))
    } else {
        Err(format!("unrecognized signal name {name}"))
    }
}

fn lookup<'m, T>(
    v: &'m std::collections::BTreeMap<String, T>,
    i: &'m std::collections::BTreeMap<String, T>,
    name: &str,
) -> Result<&'m T, String> {
    match parse_signal(name)? {
        Signal::V(n) => v
            .get(n)
            .ok_or_else(|| format!("simulator reported no voltage {name}")),
        Signal::I(n) => i
            .get(n)
            .ok_or_else(|| format!("simulator reported no current {name}")),
    }
}

/// `|actual - expected| <= abs + rel * scale`.
pub fn within(actual: f64, expected: f64, abs: f64, rel: f64, scale: f64) -> bool {
    // Written so that NaN fails.
    (actual - expected).abs() <= abs + rel * scale.abs()
}

/// Collects mismatches and reports the worst few with the total count.
#[derive(Default)]
struct Mismatches {
    lines: Vec<(f64, String)>,
}

impl Mismatches {
    fn add(&mut self, excess: f64, msg: String) {
        self.lines.push((excess, msg));
    }
    fn finish(mut self, what: &str) -> Result<(), String> {
        if self.lines.is_empty() {
            return Ok(());
        }
        self.lines.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut out = format!(
            "{what}: {} values out of tolerance; worst:\n",
            self.lines.len()
        );
        for (_, m) in self.lines.iter().take(8) {
            let _ = writeln!(out, "  {m}");
        }
        Err(out)
    }
}

/// Linear interpolation of `(xs, ys)` at `x`. `xs` must be non-decreasing and
/// `x` inside `[xs[0], xs[last]]`.
pub fn interp(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    assert_eq!(xs.len(), ys.len());
    assert!(!xs.is_empty());
    assert!(
        x >= xs[0] && x <= xs[xs.len() - 1],
        "x = {x} outside [{}, {}]",
        xs[0],
        xs[xs.len() - 1]
    );
    let hi = xs.partition_point(|&t| t < x).min(xs.len() - 1);
    if xs[hi] == x || hi == 0 {
        return ys[hi];
    }
    let lo = hi - 1;
    let w = (x - xs[lo]) / (xs[hi] - xs[lo]);
    ys[lo] + w * (ys[hi] - ys[lo])
}

pub fn compare_op(op: &OpPoint, golden: &Golden, tol: &DcTol) -> Result<(), String> {
    let mut bad = Mismatches::default();
    for name in golden.signals() {
        let expected = golden.column(&name)[0];
        let actual = *lookup(&op.voltages, &op.currents, &name)?;
        let abs = match parse_signal(&name)? {
            Signal::V(_) => tol.abs_v,
            Signal::I(_) => tol.abs_i,
        };
        if !within(actual, expected, abs, tol.rel, expected) {
            let excess = (actual - expected).abs() / (abs + tol.rel * expected.abs());
            bad.add(
                excess,
                format!("{name}: got {actual:e}, expected {expected:e}"),
            );
        }
    }
    bad.finish("operating point")
}

/// Every point of a DC sweep against [`compare_op`]'s bounds, after
/// checking that the sweep values are ngspice's: the same count, the same
/// scale (`v-sweep` or `i-sweep`), and each value within `sweep_rel` of the
/// sweep's largest magnitude.
pub fn compare_dc_sweep(s: &DcSweep, golden: &Golden, tol: &DcTol) -> Result<(), String> {
    let scale = &golden.columns[0];
    if &s.scale_name() != scale {
        return Err(format!(
            "simulator swept {} ({}), ngspice's scale is {scale}",
            s.source,
            s.scale_name()
        ));
    }
    let gv = golden.column(scale);
    if s.values.len() != gv.len() {
        return Err(format!(
            "simulator used {} sweep values, ngspice used {}",
            s.values.len(),
            gv.len()
        ));
    }
    let full_scale = gv.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (i, (&a, &e)) in s.values.iter().zip(&gv).enumerate() {
        if !within(a, e, 0.0, tol.sweep_rel, full_scale) {
            return Err(format!("sweep value {i} is {a:e}, ngspice used {e:e}"));
        }
    }
    let mut bad = Mismatches::default();
    for name in golden.signals() {
        let ys = lookup(&s.voltages, &s.currents, &name)?;
        if ys.len() != gv.len() {
            return Err(format!(
                "{name} has {} points, sweep has {}",
                ys.len(),
                gv.len()
            ));
        }
        let abs = match parse_signal(&name)? {
            Signal::V(_) => tol.abs_v,
            Signal::I(_) => tol.abs_i,
        };
        for ((&v, &a), &e) in gv.iter().zip(ys).zip(&golden.column(&name)) {
            if !within(a, e, abs, tol.rel, e) {
                let excess = (a - e).abs() / (abs + tol.rel * e.abs());
                bad.add(
                    excess,
                    format!("{name} at {scale}={v:e}: got {a:e}, expected {e:e}"),
                );
            }
        }
    }
    bad.finish("DC sweep")
}

pub fn compare_tran(w: &Waveform, golden: &Golden, tol: &TranTol) -> Result<(), String> {
    let t = &w.time;
    if t.is_empty() {
        return Err("transient result has no time points".into());
    }
    if let Some(i) = t
        .windows(2)
        .position(|p| p[1] < p[0] || p[0].is_nan() || p[1].is_nan())
    {
        return Err(format!(
            "time decreases at index {}: {} -> {}",
            i,
            t[i],
            t[i + 1]
        ));
    }
    let gt = golden.column("time");
    let (g0, g1) = (gt[0], gt[gt.len() - 1]);
    let slack = tol.time_rel * g1.abs();
    if t[0] > g0 + slack || t[t.len() - 1] < g1 - slack {
        return Err(format!(
            "simulated time [{}, {}] doesn't cover [{g0}, {g1}]",
            t[0],
            t[t.len() - 1]
        ));
    }
    let mut bad = Mismatches::default();
    for name in golden.signals() {
        let ys = lookup(&w.voltages, &w.currents, &name)?;
        if ys.len() != t.len() {
            return Err(format!(
                "{name} has {} samples, time has {}",
                ys.len(),
                t.len()
            ));
        }
        let expected = golden.column(&name);
        let full_scale = expected.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for (&tg, &e) in gt.iter().zip(&expected) {
            let tc = tg.clamp(t[0], t[t.len() - 1]);
            let a = interp(t, ys, tc);
            if !within(a, e, tol.abs, tol.rel, full_scale) {
                let excess = (a - e).abs() / (tol.abs + tol.rel * full_scale);
                bad.add(
                    excess,
                    format!("{name} at t={tg:e}: got {a:e}, expected {e:e}"),
                );
            }
        }
    }
    bad.finish("transient")
}

pub fn compare_ac(s: &AcSweep, golden: &Golden, tol: &AcTol) -> Result<(), String> {
    let gf = golden.column("frequency");
    if s.freq.len() != gf.len() {
        return Err(format!(
            "simulator used {} frequencies, ngspice used {}",
            s.freq.len(),
            gf.len()
        ));
    }
    for (i, (&a, &e)) in s.freq.iter().zip(&gf).enumerate() {
        if !within(a, e, 0.0, tol.freq_rel, e) {
            return Err(format!("frequency {i} is {a:e}, ngspice used {e:e}"));
        }
    }
    let mut bad = Mismatches::default();
    for name in golden.signals() {
        let zs = lookup(&s.voltages, &s.currents, &name)?;
        if zs.len() != gf.len() {
            return Err(format!(
                "{name} has {} points, sweep has {}",
                zs.len(),
                gf.len()
            ));
        }
        let re = golden.column(&format!("{name}.re"));
        let im = golden.column(&format!("{name}.im"));
        for (i, (&f, &a)) in gf.iter().zip(zs.iter()).enumerate() {
            let e = Complex64::new(re[i], im[i]);
            let err = (a - e).norm();
            let limit = tol.abs + tol.rel * e.norm();
            if err.is_nan() || err > limit {
                bad.add(
                    err / limit,
                    format!("{name} at f={f:e}: got {a}, expected {e}"),
                );
            }
        }
    }
    bad.finish("AC")
}

/// Simulate `tests/netlists/<name>.cir` and compare it with
/// `tests/golden/<name>.csv`, panicking with a report on any mismatch.
pub fn check_against_golden(name: &str) {
    let src = netlist_text(name);
    let golden = Golden::load(name);
    let tol = tolerances();
    let results = simulate(&src);
    let outcome = match golden.kind() {
        GoldenKind::Op => compare_op(only_op(&results), &golden, &tol.dc),
        GoldenKind::DcSweep => compare_dc_sweep(only_dc(&results), &golden, &tol.dc),
        GoldenKind::Tran => compare_tran(only_tran(&results), &golden, &tol.tran),
        GoldenKind::Ac => compare_ac(only_ac(&results), &golden, &tol.ac),
    };
    if let Err(report) = outcome {
        panic!("{name} differs from ngspice:\n{report}");
    }
}

// ------------------------------------------------- tests of the helpers

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn tran_tol() -> TranTol {
        TranTol {
            rel: 1e-3,
            abs: 1e-9,
            time_rel: 1e-9,
        }
    }

    fn sine_golden(n: usize, phase: f64) -> Golden {
        let rows = (0..n)
            .map(|k| {
                let t = k as f64 / (n - 1) as f64 * 1e-3;
                vec![t, (2.0 * std::f64::consts::PI * 1e3 * t + phase).sin()]
            })
            .collect();
        Golden {
            columns: vec!["time".into(), "v(out)".into()],
            rows,
        }
    }

    fn sine_wave(n: usize) -> Waveform {
        let time: Vec<f64> = (0..n).map(|k| k as f64 / (n - 1) as f64 * 1e-3).collect();
        let v = time
            .iter()
            .map(|t| (2.0 * std::f64::consts::PI * 1e3 * t).sin())
            .collect();
        Waveform {
            voltages: BTreeMap::from([("out".to_owned(), v)]),
            time,
            ..Default::default()
        }
    }

    #[test]
    fn within_rejects_outside_and_nan() {
        assert!(within(1.0 + 1e-7, 1.0, 0.0, 1e-6, 1.0));
        assert!(!within(1.0 + 1e-5, 1.0, 0.0, 1e-6, 1.0));
        assert!(!within(f64::NAN, 1.0, 1.0, 1.0, 1.0));
    }

    #[test]
    fn interp_is_exact_on_a_line_and_at_samples() {
        let xs = [0.0, 1.0, 3.0];
        let ys = [1.0, 3.0, 7.0]; // y = 2x + 1
        for x in [0.0, 0.25, 1.0, 2.0, 3.0] {
            assert_eq!(interp(&xs, &ys, x), 2.0 * x + 1.0);
        }
    }

    #[test]
    fn tran_accepts_a_matching_waveform() {
        // A dense, exact simulation on a different grid passes.
        compare_tran(&sine_wave(20_001), &sine_golden(377, 0.0), &tran_tol()).unwrap();
    }

    #[test]
    fn tran_rejects_a_single_bad_point() {
        let mut w = sine_wave(20_001);
        w.voltages.get_mut("out").unwrap()[10_000] += 0.05;
        let golden = Golden {
            columns: vec!["time".into(), "v(out)".into()],
            rows: vec![vec![0.0, 0.0], vec![0.5e-3, 0.0], vec![1e-3, 0.0]],
        };
        // 0.5 ms is sample 10_000; sin is 0 there.
        let err = compare_tran(&w, &golden, &tran_tol()).unwrap_err();
        assert!(err.contains("1 values out of tolerance"), "{err}");
    }

    #[test]
    fn tran_rejects_a_phase_shift_and_a_short_run() {
        let small_shift = sine_golden(377, 0.01);
        assert!(compare_tran(&sine_wave(20_001), &small_shift, &tran_tol()).is_err());

        let mut short = sine_wave(20_001);
        short.time.truncate(19_000);
        short.voltages.get_mut("out").unwrap().truncate(19_000);
        let err = compare_tran(&short, &sine_golden(377, 0.0), &tran_tol()).unwrap_err();
        assert!(err.contains("doesn't cover"), "{err}");
    }

    #[test]
    fn tran_rejects_missing_signal_and_decreasing_time() {
        let mut w = sine_wave(101);
        w.voltages.clear();
        assert!(compare_tran(&w, &sine_golden(11, 0.0), &tran_tol()).is_err());

        let mut w = sine_wave(101);
        w.time.swap(3, 4);
        assert!(compare_tran(&w, &sine_golden(11, 0.0), &tran_tol()).is_err());
    }

    fn dc_tol() -> DcTol {
        DcTol {
            rel: 1e-6,
            abs_v: 1e-9,
            abs_i: 1e-12,
            sweep_rel: 1e-9,
        }
    }

    #[test]
    fn dc_sweep_checks_values_scale_and_signals() {
        let golden =
            Golden::parse("v-sweep,v(mid),i(v1)\n-1,-0.75,2.5e-4\n0,0,0\n1,0.75,-2.5e-4\n")
                .unwrap();
        assert_eq!(golden.kind(), GoldenKind::DcSweep);
        assert_eq!(golden.signals(), ["v(mid)", "i(v1)"]);
        let good = DcSweep {
            source: "v1".into(),
            values: vec![-1.0, 0.0, 1.0],
            voltages: BTreeMap::from([("mid".to_owned(), vec![-0.75, 0.0, 0.75])]),
            currents: BTreeMap::from([("v1".to_owned(), vec![2.5e-4, 0.0, -2.5e-4])]),
        };
        compare_dc_sweep(&good, &golden, &dc_tol()).unwrap();
        // Rounding in the last printed digit of a sweep value is fine.
        let mut s = good.clone();
        s.values[1] = 1e-17;
        compare_dc_sweep(&s, &golden, &dc_tol()).unwrap();

        let mut s = good.clone();
        s.values[2] = 1.001;
        assert!(
            compare_dc_sweep(&s, &golden, &dc_tol()).is_err(),
            "shifted value"
        );
        let mut s = good.clone();
        s.values.pop();
        s.voltages.get_mut("mid").unwrap().pop();
        s.currents.get_mut("v1").unwrap().pop();
        assert!(
            compare_dc_sweep(&s, &golden, &dc_tol()).is_err(),
            "short sweep"
        );
        let mut s = good.clone();
        s.source = "i1".into();
        assert!(
            compare_dc_sweep(&s, &golden, &dc_tol()).is_err(),
            "wrong scale"
        );
        let mut s = good.clone();
        s.currents.get_mut("v1").unwrap()[0] = -2.5e-4;
        let err = compare_dc_sweep(&s, &golden, &dc_tol()).unwrap_err();
        assert!(err.contains("i(v1) at v-sweep=-1e0"), "{err}");
        let mut s = good.clone();
        s.voltages.get_mut("mid").unwrap()[1] = f64::NAN;
        assert!(compare_dc_sweep(&s, &golden, &dc_tol()).is_err(), "NaN");
        let mut s = good;
        s.voltages.get_mut("mid").unwrap().pop();
        assert!(
            compare_dc_sweep(&s, &golden, &dc_tol()).is_err(),
            "short signal"
        );
    }

    #[test]
    fn op_checks_sign_and_presence() {
        let golden = Golden::parse("v(mid),i(v1)\n7.5,-2.5e-3\n").unwrap();
        let tol = dc_tol();
        let mut op = OpPoint {
            voltages: BTreeMap::from([("mid".to_owned(), 7.5)]),
            currents: BTreeMap::from([("v1".to_owned(), -2.5e-3)]),
        };
        compare_op(&op, &golden, &tol).unwrap();
        op.currents.insert("v1".into(), 2.5e-3); // wrong sign convention
        assert!(compare_op(&op, &golden, &tol).is_err());
        op.currents.clear();
        assert!(compare_op(&op, &golden, &tol).is_err());
    }

    #[test]
    fn ac_checks_frequencies_and_phase() {
        let golden =
            Golden::parse("frequency,v(b).re,v(b).im\n100,0.5,0.5\n1000,0.1,-0.2\n").unwrap();
        let tol = AcTol {
            rel: 1e-6,
            abs: 1e-12,
            freq_rel: 1e-9,
        };
        let good = vec![Complex64::new(0.5, 0.5), Complex64::new(0.1, -0.2)];
        let mut s = AcSweep {
            freq: vec![100.0, 1000.0],
            voltages: BTreeMap::from([("b".to_owned(), good.clone())]),
            ..Default::default()
        };
        compare_ac(&s, &golden, &tol).unwrap();
        s.voltages
            .insert("b".into(), good.iter().map(|z| z.conj()).collect());
        assert!(
            compare_ac(&s, &golden, &tol).is_err(),
            "conjugate must fail"
        );
        s.voltages.insert("b".into(), good);
        s.freq[1] = 1001.0;
        assert!(
            compare_ac(&s, &golden, &tol).is_err(),
            "shifted grid must fail"
        );
    }

    #[test]
    fn golden_parse_rejects_bad_files() {
        assert!(Golden::parse("").is_err());
        assert!(Golden::parse("v(a)\n").is_err());
        assert!(Golden::parse("v(a),v(b)\n1\n").is_err());
        assert!(Golden::parse("v(a)\nNaN\n").is_err());
        assert!(Golden::parse("v(a)\nx\n").is_err());
    }

    #[test]
    fn tolerances_load_and_stay_tight() {
        // Ceilings an order of magnitude or so above today's values. Raising
        // a tolerance past one of these is a decision for the owner, not a
        // fix for a failing test.
        let t = tolerances();
        let checks = [
            ("dc.rel", t.dc.rel, 1e-5),
            ("dc.abs_v", t.dc.abs_v, 1e-8),
            ("dc.abs_i", t.dc.abs_i, 1e-11),
            ("dc.sweep_rel", t.dc.sweep_rel, 1e-8),
            ("ac.rel", t.ac.rel, 1e-5),
            ("ac.abs", t.ac.abs, 1e-11),
            ("ac.freq_rel", t.ac.freq_rel, 1e-8),
            ("tran.rel", t.tran.rel, 1e-2),
            ("tran.abs", t.tran.abs, 1e-8),
            ("tran.time_rel", t.tran.time_rel, 1e-8),
            ("analytic.dc_rel", t.analytic.dc_rel, 1e-8),
            ("analytic.diode_v_abs", t.analytic.diode_v_abs, 1e-5),
            ("analytic.diode_i_rel", t.analytic.diode_i_rel, 1e-5),
            ("analytic.tran_full_scale", t.analytic.tran_full_scale, 1e-2),
            ("analytic.ac_rel", t.analytic.ac_rel, 1e-5),
            ("properties.kcl_rel", t.properties.kcl_rel, 1e-8),
            ("properties.kvl_rel", t.properties.kvl_rel, 1e-8),
            (
                "properties.superposition_rel",
                t.properties.superposition_rel,
                1e-8,
            ),
            ("properties.tellegen_rel", t.properties.tellegen_rel, 1e-8),
            ("parser.value_rel", t.parser.value_rel, 1e-12),
        ];
        for (name, value, ceiling) in checks {
            assert!(
                value > 0.0 && value <= ceiling,
                "{name} = {value} is outside (0, {ceiling}]"
            );
        }
        // Every corpus kind has a ceiling, so a new kind needs one here.
        let corpus_ceilings = [
            ("tf", 1e-5, 1e-11),
            ("noise", 1e-4, 1e-20),
            ("pz", 1e-5, 1e-8),
            ("sens", 1e-2, 1e-11),
            ("meas", 1e-2, 1e-8),
            ("four", 1e-2, 1e-8),
        ];
        for (kind, k) in &t.corpus {
            let &(_, rel_max, abs_max) = corpus_ceilings
                .iter()
                .find(|c| c.0 == kind)
                .unwrap_or_else(|| panic!("corpus.{kind} has no ceiling in this test"));
            assert!(
                k.rel > 0.0 && k.rel <= rel_max && k.abs >= 0.0 && k.abs <= abs_max,
                "corpus.{kind} = {k:?} is outside (0, {rel_max}] / [0, {abs_max}]"
            );
        }
    }

    #[test]
    fn every_netlist_has_matching_golden_data() {
        let mut names: Vec<String> = std::fs::read_dir(repo_path("tests/netlists"))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter_map(|f| f.strip_suffix(".cir").map(str::to_owned))
            .collect();
        names.sort();
        assert!(names.len() >= 20, "only {} netlists", names.len());
        for name in &names {
            let vecs = golden_vectors(&netlist_text(name));
            assert!(!vecs.is_empty(), "{name}.cir has no '* golden:' line");
            assert_eq!(Golden::load(name).signals(), vecs, "{name}: golden columns");
        }
        let goldens = std::fs::read_dir(repo_path("tests/golden"))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|f| f.ends_with(".csv"))
            .count();
        assert_eq!(goldens, names.len(), "golden CSVs without a netlist");
    }
}
