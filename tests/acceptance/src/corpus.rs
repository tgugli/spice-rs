//! The test corpus in `tests/golden/corpus/`: netlists tagged with the
//! features they use, grouped into implementation phases, each with
//! reference results from ngspice and, where it runs the netlist, Xyce.
//!
//! See `tests/golden/corpus/README.md` for the layout and file formats. In
//! short:
//! - `features.toml` lists every feature with its phase and the patterns
//!   that detect it in a netlist;
//! - `p<N>/<name>.cir` is a netlist of phase N. Its `* features:` line names
//!   every feature it uses, and its `* golden:` lines name the vectors
//!   recorded;
//! - `p<N>/<name>.<simulator>.csv` is that simulator's result, one block per
//!   analysis, each headed by `# analysis: <kind>`;
//! - `tests/corpus/enabled.txt` (not owner-only) lists the features the
//!   simulator supports. A corpus test runs once every feature it uses is
//!   listed there, and is ignored until then.
//!
//! A test passes when the simulator matches any one of its references within
//! `tolerances.toml`. Where ngspice and Xyce agree, that holds the simulator
//! to both; where they disagree (listed in `xcheck.csv`), it may match
//! either.

use crate::{interp, repo_path, tolerances, within, Mismatches, Tolerances};
use serde::Deserialize;
use spice_analysis::Table;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The corpus directory, `tests/golden/corpus`.
pub fn dir() -> PathBuf {
    repo_path("tests/golden/corpus")
}

/// The simulators whose results are references, in the order they're tried.
pub const SIMULATORS: [&str; 2] = ["ngspice", "xyce"];

// ------------------------------------------------------------ features.toml

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Features {
    pub phase: BTreeMap<String, Phase>,
    pub feature: BTreeMap<String, Feature>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Phase {
    pub title: String,
    pub summary: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Feature {
    pub phase: u32,
    pub summary: String,
    /// Regular expressions, any of which marks a netlist as using the
    /// feature. Matched against each logical line (see [`logical_lines`]).
    #[serde(default)]
    pub detect: Vec<String>,
}

/// `tests/golden/corpus/features.toml`.
pub fn features() -> Features {
    let path = dir().join("features.toml");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{e}"));
    toml::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The features listed in `tests/corpus/enabled.txt`.
pub fn enabled() -> Vec<String> {
    let path = repo_path("tests/corpus/enabled.txt");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{e}"));
    text.lines()
        .map(|l| l.split('#').next().unwrap_or("").trim())
        .filter(|l| !l.is_empty())
        .map(str::to_owned)
        .collect()
}

// ----------------------------------------------------------------- netlists

/// One corpus netlist.
#[derive(Debug, Clone)]
pub struct CorpusNetlist {
    pub name: String,
    /// The phase directory's number, from `p<N>`.
    pub phase: u32,
    pub path: PathBuf,
    pub text: String,
    /// From the `* features:` line.
    pub features: Vec<String>,
}

impl CorpusNetlist {
    /// `<dir>/<name>.<simulator>.csv`, whether or not it exists.
    pub fn reference_path(&self, simulator: &str) -> PathBuf {
        self.path
            .with_file_name(format!("{}.{simulator}.csv", self.name))
    }

    /// The references that exist, by simulator.
    pub fn references(&self) -> Vec<(&'static str, Reference)> {
        SIMULATORS
            .iter()
            .filter_map(|&sim| {
                let p = self.reference_path(sim);
                p.is_file().then(|| (sim, Reference::load(&p)))
            })
            .collect()
    }
}

/// Every corpus netlist, sorted by name.
pub fn netlists() -> Vec<CorpusNetlist> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir()).expect("reading tests/golden/corpus") {
        let entry = entry.unwrap();
        let fname = entry.file_name().into_string().unwrap();
        let Some(phase) = fname.strip_prefix('p').and_then(|n| n.parse().ok()) else {
            continue;
        };
        for f in std::fs::read_dir(entry.path()).unwrap() {
            let path = f.unwrap().path();
            if path.extension().is_some_and(|e| e == "cir") {
                out.push(load_netlist(&path, phase));
            }
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

fn load_netlist(path: &Path, phase: u32) -> CorpusNetlist {
    let text = std::fs::read_to_string(path).unwrap();
    let name = path.file_stem().unwrap().to_str().unwrap().to_owned();
    let features = directive(&text, "features")
        .into_iter()
        .flat_map(|l| l.split_whitespace().map(str::to_owned).collect::<Vec<_>>())
        .collect();
    CorpusNetlist {
        name,
        phase,
        path: path.to_owned(),
        text,
        features,
    }
}

/// The corpus netlist called `name`.
pub fn netlist(name: &str) -> CorpusNetlist {
    netlists()
        .into_iter()
        .find(|n| n.name == name)
        .unwrap_or_else(|| panic!("no corpus netlist {name}"))
}

/// The rest of each `* <key>:` comment line, in order.
pub fn directive<'a>(text: &'a str, key: &str) -> Vec<&'a str> {
    let prefix = format!("* {key}:");
    text.lines()
        .filter_map(|l| l.strip_prefix(prefix.as_str()))
        .map(str::trim)
        .collect()
}

/// The netlist's statements as feature detection sees them: the title line
/// and `*` comment lines dropped, `+` continuations joined to their line,
/// whitespace collapsed, lowercased. Inline comments are kept.
pub fn logical_lines(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for line in text.lines().skip(1) {
        let t = line.trim();
        if t.is_empty() || t.starts_with('*') {
            continue;
        }
        let t = t.to_lowercase();
        if let Some(rest) = t.strip_prefix('+') {
            if let Some(last) = out.last_mut() {
                last.push(' ');
                last.push_str(rest.trim());
                continue;
            }
        }
        out.push(t);
    }
    out.into_iter()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect()
}

/// The analysis kinds the netlist's cards produce, in card order: one per
/// `.op`, `.dc`, `.tran`, `.ac`, `.noise`, `.tf`, `.sens`, `.pz` and
/// `.disto`, then one `meas` block if it has `.meas` cards and one `four`
/// block per `.four` card.
pub fn expected_kinds(text: &str) -> Vec<String> {
    let mut kinds = Vec::new();
    let mut meas = false;
    let mut four = 0;
    for l in logical_lines(text) {
        let card = l.split_whitespace().next().unwrap_or("");
        match card {
            ".op" | ".dc" | ".tran" | ".ac" | ".noise" | ".tf" | ".sens" | ".pz" | ".disto" => {
                kinds.push(card[1..].to_owned())
            }
            ".meas" | ".measure" => meas = true,
            ".four" | ".fourier" => four += 1,
            ".end" => break,
            _ => {}
        }
    }
    if meas {
        kinds.push("meas".into());
    }
    kinds.extend(std::iter::repeat_n("four".to_owned(), four));
    kinds
}

// --------------------------------------------------------------- references

/// A reference file: one [`Table`] per analysis block.
#[derive(Debug, Clone, PartialEq)]
pub struct Reference {
    pub blocks: Vec<Table>,
}

impl Reference {
    pub fn parse(text: &str) -> Result<Reference, String> {
        let mut blocks: Vec<Table> = Vec::new();
        let mut header_next = false;
        let mut rows: Vec<Vec<f64>> = Vec::new();
        let flush = |blocks: &mut Vec<Table>, rows: &mut Vec<Vec<f64>>| {
            if let Some(b) = blocks.last_mut() {
                b.data = (0..b.columns.len())
                    .map(|c| rows.iter().map(|r| r[c]).collect())
                    .collect();
            }
            rows.clear();
        };
        for (i, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(kind) = line.strip_prefix("# analysis:") {
                flush(&mut blocks, &mut rows);
                blocks.push(Table {
                    analysis: kind.trim().to_owned(),
                    ..Table::default()
                });
                header_next = true;
                continue;
            }
            let Some(block) = blocks.last_mut() else {
                return Err(format!("line {}: data before `# analysis:`", i + 1));
            };
            if header_next {
                block.columns = line.split(',').map(|c| c.trim().to_owned()).collect();
                header_next = false;
                continue;
            }
            let row = line
                .split(',')
                .map(|v| v.trim().parse::<f64>())
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("line {}: {e}", i + 1))?;
            if row.len() != block.columns.len() {
                return Err(format!(
                    "line {}: {} values, header has {}",
                    i + 1,
                    row.len(),
                    block.columns.len()
                ));
            }
            if row.iter().any(|v| !v.is_finite()) {
                return Err(format!("line {}: non-finite value", i + 1));
            }
            rows.push(row);
        }
        flush(&mut blocks, &mut rows);
        if blocks.is_empty() {
            return Err("no `# analysis:` blocks".into());
        }
        for b in &blocks {
            if b.columns.is_empty() || b.data.first().is_none_or(|c| c.is_empty()) {
                return Err(format!("the {} block has no data", b.analysis));
            }
        }
        Ok(Reference { blocks })
    }

    pub fn load(path: &Path) -> Reference {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{e}"));
        Reference::parse(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    }
}

// --------------------------------------------------------------- comparison

/// How a kind of block is compared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    /// One row of named values (`op`, `tf`, `sens`, `meas`, `four`).
    Scalars,
    /// Rows at scale values that must match the reference's (`dc`, `ac`,
    /// `noise`, `disto`).
    Swept,
    /// Rows at time points; the simulator is interpolated onto the
    /// reference's (`tran`).
    Timed,
    /// Complex poles and zeros, compared as sets (`pz`).
    Roots,
}

pub fn shape(kind: &str) -> Shape {
    match kind {
        "tran" => Shape::Timed,
        "dc" | "ac" | "noise" | "disto" => Shape::Swept,
        "pz" => Shape::Roots,
        _ => Shape::Scalars,
    }
}

/// `(rel, abs)` for one column of a block of `kind`.
fn bounds(tol: &Tolerances, kind: &str, column: &str) -> (f64, f64) {
    let is_current = column.starts_with("i(");
    match kind {
        "op" | "dc" => (
            tol.dc.rel,
            if is_current {
                tol.dc.abs_i
            } else {
                tol.dc.abs_v
            },
        ),
        "ac" => (tol.ac.rel, tol.ac.abs),
        "tran" => (tol.tran.rel, tol.tran.abs),
        other => {
            let k = tol
                .corpus
                .get(other)
                .unwrap_or_else(|| panic!("tolerances.toml has no [corpus.{other}]"));
            (k.rel, k.abs)
        }
    }
}

/// Compare the simulator's tables with one reference: the k-th block of
/// each kind against the simulator's k-th table of that kind.
pub fn compare(sim: &[Table], reference: &Reference, tol: &Tolerances) -> Result<(), String> {
    let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
    let mut errors = Vec::new();
    for block in &reference.blocks {
        let k = seen.entry(&block.analysis).or_default();
        let Some(actual) = sim.iter().filter(|t| t.analysis == block.analysis).nth(*k) else {
            errors.push(format!(
                "the simulator produced no {} result #{}",
                block.analysis,
                *k + 1
            ));
            continue;
        };
        *k += 1;
        if let Err(e) = compare_block(actual, block, tol) {
            errors.push(format!("{}: {e}", block.analysis));
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("\n"))
    }
}

/// The column `name` of the simulator's table, or an error naming it.
fn sim_column<'t>(t: &'t Table, name: &str) -> Result<&'t [f64], String> {
    t.column(name)
        .ok_or_else(|| format!("simulator reported no {name}"))
}

/// Maps a simulator column onto the reference's rows.
type Resample = Box<dyn Fn(&[f64]) -> Vec<f64>>;

/// Compare one block. Complex values (`x.re`, `x.im` column pairs) are
/// compared as one number, against `rel` times their magnitude.
pub fn compare_block(actual: &Table, expected: &Table, tol: &Tolerances) -> Result<(), String> {
    let kind = expected.analysis.as_str();
    let shape = shape(kind);
    if shape == Shape::Roots {
        return compare_roots(actual, expected, tol);
    }
    let first = usize::from(shape != Shape::Scalars);
    let n = expected.data[0].len();
    let mut bad = Mismatches::default();

    // Where the simulator's columns are sampled to line up with the reference's.
    let resample: Resample = match shape {
        Shape::Scalars => {
            if n != 1 {
                return Err(format!("reference has {n} rows, expected 1"));
            }
            Box::new(|ys: &[f64]| ys.to_vec())
        }
        Shape::Swept => {
            let scale = &expected.columns[0];
            let want = &expected.data[0];
            let got = sim_column(actual, scale)?;
            if got.len() != want.len() {
                return Err(format!(
                    "{} {scale} points, reference has {}",
                    got.len(),
                    want.len()
                ));
            }
            let full = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let scale_rel = if kind == "dc" {
                tol.dc.sweep_rel
            } else {
                tol.ac.freq_rel
            };
            for (i, (&a, &e)) in got.iter().zip(want).enumerate() {
                if !within(a, e, 0.0, scale_rel, full) {
                    return Err(format!("{scale} point {i} is {a:e}, reference has {e:e}"));
                }
            }
            Box::new(|ys: &[f64]| ys.to_vec())
        }
        Shape::Timed => {
            let want = expected.data[0].clone();
            let t = sim_column(actual, "time")?.to_vec();
            let (t0, t1) = (want[0], want[n - 1]);
            let span = (t1 - t0).abs().max(f64::MIN_POSITIVE);
            if t.is_empty()
                || t.windows(2).any(|w| w[1] < w[0])
                || t[0] > t0 + tol.tran.time_rel * span
                || t[t.len() - 1] < t1 - tol.tran.time_rel * span
            {
                return Err(format!(
                    "simulated time must be non-decreasing and cover [{t0:e}, {t1:e}]"
                ));
            }
            Box::new(move |ys: &[f64]| {
                want.iter()
                    .map(|&x| interp(&t, ys, x.clamp(t[0], t[t.len() - 1])))
                    .collect()
            })
        }
        Shape::Roots => unreachable!(),
    };

    let mut c = first;
    while c < expected.columns.len() {
        let name = &expected.columns[c];
        if let Some(base) = name.strip_suffix(".re") {
            let im_name = format!("{base}.im");
            if expected.columns.get(c + 1) != Some(&im_name) {
                return Err(format!("{name} is not followed by {im_name}"));
            }
            let re = resample(sim_column(actual, name)?);
            let im = resample(sim_column(actual, &im_name)?);
            let (rel, abs) = bounds(tol, kind, base);
            for i in 0..n {
                let (er, ei) = (expected.data[c][i], expected.data[c + 1][i]);
                let mag = er.hypot(ei);
                let err = (re[i] - er).hypot(im[i] - ei);
                // Written so that NaN fails.
                let ok = err <= abs + rel * mag;
                if !ok {
                    bad.add(
                        err / (abs + rel * mag),
                        format!(
                            "{base} at {}: got {:e}{:+e}j, expected {er:e}{ei:+e}j",
                            row_label(expected, shape, i),
                            re[i],
                            im[i]
                        ),
                    );
                }
            }
            c += 2;
            continue;
        }
        let got = resample(sim_column(actual, name)?);
        let want = &expected.data[c];
        let (rel, abs) = bounds(tol, kind, name);
        let full = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for i in 0..n {
            let scale = if shape == Shape::Timed { full } else { want[i] };
            if !within(got[i], want[i], abs, rel, scale) {
                bad.add(
                    (got[i] - want[i]).abs() / (abs + rel * scale.abs()),
                    format!(
                        "{name} at {}: got {:e}, expected {:e}",
                        row_label(expected, shape, i),
                        got[i],
                        want[i]
                    ),
                );
            }
        }
        c += 1;
    }
    bad.finish(kind)
}

fn row_label(t: &Table, shape: Shape, i: usize) -> String {
    match shape {
        Shape::Scalars | Shape::Roots => "the operating point".into(),
        _ => format!("{}={:e}", t.columns[0], t.data[0][i]),
    }
}

/// Poles and zeros: for each prefix (`pole`, `zero`) the reference's
/// `<prefix>(k).re`/`.im` columns and the simulator's are sorted by real then
/// imaginary part and compared pairwise, against `rel` times the root's
/// magnitude.
fn compare_roots(actual: &Table, expected: &Table, tol: &Tolerances) -> Result<(), String> {
    let (rel, abs) = bounds(tol, "pz", "");
    let roots = |t: &Table, prefix: &str| -> Vec<(f64, f64)> {
        let mut v: Vec<(f64, f64)> = t
            .columns
            .iter()
            .enumerate()
            .filter(|(_, c)| c.starts_with(&format!("{prefix}(")) && c.ends_with(".re"))
            .map(|(i, c)| {
                let im = t.column(&c.replace(".re", ".im")).map_or(0.0, |v| v[0]);
                (t.data[i][0], im)
            })
            .collect();
        v.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        v
    };
    let mut bad = Mismatches::default();
    for prefix in ["pole", "zero"] {
        let (got, want) = (roots(actual, prefix), roots(expected, prefix));
        if got.len() != want.len() {
            return Err(format!(
                "{} {prefix}s, reference has {}",
                got.len(),
                want.len()
            ));
        }
        for (k, (g, w)) in got.iter().zip(&want).enumerate() {
            let mag = w.0.hypot(w.1);
            let err = (g.0 - w.0).hypot(g.1 - w.1);
            let ok = err <= abs + rel * mag;
            if !ok {
                bad.add(
                    err / (abs + rel * mag),
                    format!(
                        "{prefix} {k}: got {:e}{:+e}j, expected {:e}{:+e}j",
                        g.0, g.1, w.0, w.1
                    ),
                );
            }
        }
    }
    bad.finish("pz")
}

/// Simulate the corpus netlist `name` and compare it with its references,
/// panicking with every reference's report unless one of them matches.
pub fn check_corpus(name: &str) {
    let n = netlist(name);
    let refs = n.references();
    assert!(!refs.is_empty(), "{name} has no reference results");
    let netlist =
        spice_netlist::parse_file(&n.path).unwrap_or_else(|e| panic!("{name}: parse failed: {e}"));
    let results =
        spice_analysis::run(&netlist).unwrap_or_else(|e| panic!("{name}: simulation failed: {e}"));
    let tables: Vec<Table> = results.iter().map(|r| r.table()).collect();
    let tol = tolerances();
    let mut reports = Vec::new();
    for (sim, reference) in &refs {
        match compare(&tables, reference, &tol) {
            Ok(()) => return,
            Err(e) => reports.push(format!("--- against {sim}:\n{e}")),
        }
    }
    panic!(
        "{name} matches none of its references:\n{}",
        reports.join("\n")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(kind: &str, cols: &[&str], data: Vec<Vec<f64>>) -> Table {
        Table {
            analysis: kind.into(),
            columns: cols.iter().map(|c| c.to_string()).collect(),
            data,
        }
    }

    #[test]
    fn reference_parses_blocks_and_rejects_bad_files() {
        let r = Reference::parse(
            "# analysis: tran\ntime,v(a)\n0,1\n1,2\n\n# analysis: meas\ntrise\n3e-6\n",
        )
        .unwrap();
        assert_eq!(r.blocks.len(), 2);
        assert_eq!(r.blocks[0].data, [vec![0.0, 1.0], vec![1.0, 2.0]]);
        assert_eq!(r.blocks[1].columns, ["trise"]);
        assert!(Reference::parse("time,v(a)\n0,1\n").is_err());
        assert!(Reference::parse("# analysis: op\nv(a),v(b)\n1\n").is_err());
        assert!(Reference::parse("# analysis: op\nv(a)\nnan\n").is_err());
        assert!(Reference::parse("# analysis: op\nv(a)\n").is_err());
    }

    #[test]
    fn scalars_and_missing_results() {
        let tol = tolerances();
        let r = Reference::parse("# analysis: op\nv(a),i(v1)\n1.0,-1e-3\n").unwrap();
        let good = table("op", &["v(a)", "i(v1)"], vec![vec![1.0], vec![-1e-3]]);
        assert!(compare(std::slice::from_ref(&good), &r, &tol).is_ok());
        let off = table("op", &["v(a)", "i(v1)"], vec![vec![1.001], vec![-1e-3]]);
        assert!(compare(&[off], &r, &tol).is_err());
        let nan = table("op", &["v(a)", "i(v1)"], vec![vec![f64::NAN], vec![-1e-3]]);
        assert!(compare(&[nan], &r, &tol).is_err());
        let wrong_kind = Table {
            analysis: "dc".into(),
            ..good
        };
        assert!(compare(&[wrong_kind], &r, &tol).is_err());
    }

    #[test]
    fn swept_scale_must_match() {
        let tol = tolerances();
        let r = Reference::parse("# analysis: dc\nv-sweep,v(a)\n0,0\n1,2\n").unwrap();
        let good = table(
            "dc",
            &["v-sweep", "v(a)"],
            vec![vec![0.0, 1.0], vec![0.0, 2.0]],
        );
        assert!(compare(&[good], &r, &tol).is_ok());
        let shifted = table(
            "dc",
            &["v-sweep", "v(a)"],
            vec![vec![0.0, 1.1], vec![0.0, 2.0]],
        );
        assert!(compare(&[shifted], &r, &tol).is_err());
        let short = table("dc", &["v-sweep", "v(a)"], vec![vec![0.0], vec![0.0]]);
        assert!(compare(&[short], &r, &tol).is_err());
    }

    #[test]
    fn complex_values_compare_as_one_number() {
        let tol = tolerances();
        let r = Reference::parse("# analysis: ac\nfrequency,v(a).re,v(a).im\n10,0,1\n").unwrap();
        let good = table(
            "ac",
            &["frequency", "v(a).re", "v(a).im"],
            vec![vec![10.0], vec![1e-9], vec![1.0]],
        );
        assert!(compare(&[good], &r, &tol).is_ok());
        let conj = table(
            "ac",
            &["frequency", "v(a).re", "v(a).im"],
            vec![vec![10.0], vec![0.0], vec![-1.0]],
        );
        assert!(compare(&[conj], &r, &tol).is_err());
    }

    #[test]
    fn timed_interpolates_and_needs_the_whole_span() {
        let tol = tolerances();
        let r = Reference::parse("# analysis: tran\ntime,v(a)\n0,0\n0.5,0.5\n1,1\n").unwrap();
        let line = table(
            "tran",
            &["time", "v(a)"],
            vec![vec![0.0, 1.0], vec![0.0, 1.0]],
        );
        assert!(compare(&[line], &r, &tol).is_ok());
        let short = table(
            "tran",
            &["time", "v(a)"],
            vec![vec![0.0, 0.9], vec![0.0, 0.9]],
        );
        assert!(compare(&[short], &r, &tol).is_err());
        let bent = table(
            "tran",
            &["time", "v(a)"],
            vec![vec![0.0, 0.5, 1.0], vec![0.0, 0.6, 1.0]],
        );
        assert!(compare(&[bent], &r, &tol).is_err());
    }

    #[test]
    fn roots_compare_as_sets() {
        let tol = tolerances();
        let r = Reference::parse(
            "# analysis: pz\npole(1).re,pole(1).im,pole(2).re,pole(2).im\n-1,0,-2,0\n",
        )
        .unwrap();
        let cols = ["pole(1).re", "pole(1).im", "pole(2).re", "pole(2).im"];
        let swapped = table(
            "pz",
            &cols,
            vec![vec![-2.0], vec![0.0], vec![-1.0], vec![0.0]],
        );
        assert!(compare(&[swapped], &r, &tol).is_ok());
        let wrong = table(
            "pz",
            &cols,
            vec![vec![-2.0], vec![0.0], vec![-1.1], vec![0.0]],
        );
        assert!(compare(&[wrong], &r, &tol).is_err());
        let one = table("pz", &cols[..2], vec![vec![-1.0], vec![0.0]]);
        assert!(compare(&[one], &r, &tol).is_err());
    }

    #[test]
    fn kinds_follow_the_analysis_cards() {
        let text = "t\n.tran 1u 1m\n.meas tran a max v(x)\n.meas tran b min v(x)\n.four 1k v(x)\n.op\n.end\n.ac dec 1 1 1\n";
        assert_eq!(expected_kinds(text), ["tran", "op", "meas", "four"]);
    }

    #[test]
    fn logical_lines_join_continuations_and_drop_comments() {
        let text = "Title .param\n* .param x=1\nR1 a b\n+ 1K ; note\n\n.TRAN 1u  1m\n";
        assert_eq!(logical_lines(text), ["r1 a b 1k ; note", ".tran 1u 1m"]);
    }
}
