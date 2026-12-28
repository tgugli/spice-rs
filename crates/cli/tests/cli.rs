//! The binary against the golden data. Every operating-point netlist's
//! output has the golden columns with matching values, and every DC sweep,
//! transient and AC netlist's output matches ngspice within
//! `tests/acceptance/tolerances.toml`, through the acceptance suite's own
//! comparators. The netlists are found from the golden files by `build.rs`.

use spice_acceptance::{
    compare_ac, compare_dc_sweep, compare_tran, parse_signal, tolerances, Golden, GoldenKind,
    Signal,
};
use spice_analysis::{AcSweep, Complex64, DcSweep, Waveform};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;

fn repo(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

fn spice_rs(arg: &str) -> std::process::Output {
    spice_rs_with(&[arg])
}

fn spice_rs_with(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_spice-rs"))
        .args(args)
        .output()
        .expect("running spice-rs")
}

fn csv(text: &str) -> (Vec<String>, Vec<f64>) {
    let mut lines = text.lines();
    let header = lines
        .next()
        .expect("header")
        .split(',')
        .map(String::from)
        .collect();
    let values = lines
        .next()
        .expect("values")
        .split(',')
        .map(|v| v.parse().expect("number"))
        .collect();
    assert!(lines.next().is_none(), "one row expected:\n{text}");
    (header, values)
}

/// The arguments that turn the block solver on.
const BLOCK: &[&str] = &["--solver", "block"];

/// Run `tests/netlists/<name>.cir` with `options`.
fn run_netlist(name: &str, options: &[&str]) -> std::process::Output {
    let path = repo(&format!("tests/netlists/{name}.cir"));
    spice_rs_with(&[options, &[path.to_str().unwrap()]].concat())
}

#[test]
fn dc_netlists_print_the_golden_values() {
    check_dc_netlists(&[]);
}

#[test]
fn dc_netlists_print_the_golden_values_with_the_block_solver() {
    check_dc_netlists(BLOCK);
}

fn check_dc_netlists(options: &[&str]) {
    assert!(!OP.is_empty());
    for name in OP {
        let out = run_netlist(name, options);
        assert!(
            out.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let (cols, vals) = csv(&String::from_utf8(out.stdout).unwrap());
        let golden = std::fs::read_to_string(repo(&format!("tests/golden/{name}.csv"))).unwrap();
        let (gcols, gvals) = csv(&golden);
        for (gc, gv) in gcols.iter().zip(&gvals) {
            let i = cols
                .iter()
                .position(|c| c == gc)
                .unwrap_or_else(|| panic!("{name}: no column {gc} in {cols:?}"));
            // The same bound as tolerances.toml [dc].
            let abs = if gc.starts_with("v(") { 1e-9 } else { 1e-12 };
            assert!(
                (vals[i] - gv).abs() <= abs + 1e-6 * gv.abs(),
                "{name}: {gc} = {}, golden {gv}",
                vals[i]
            );
        }
    }
}

/// A netlist written to a fresh temporary file, removed on drop.
struct TempNetlist(PathBuf);

impl TempNetlist {
    fn new(name: &str, text: &str) -> TempNetlist {
        let path = std::env::temp_dir().join(format!(
            "spice-rs-cli-test-{}-{name}.cir",
            std::process::id()
        ));
        std::fs::write(&path, text).expect("writing temporary netlist");
        TempNetlist(path)
    }
}

impl Drop for TempNetlist {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn included_files_are_found_from_the_netlists_directory() {
    let out = spice_rs(
        repo("tests/golden/corpus/p1/p1_include_models.cir")
            .to_str()
            .unwrap(),
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    let (columns, _) = csv(&String::from_utf8(out.stdout).unwrap());
    assert!(columns.contains(&"v(e)".to_owned()), "{columns:?}");
}

#[test]
fn a_device_error_in_an_included_file_names_the_file() {
    let models = TempNetlist::new("models", "* models\n.model dm D(IS=-1)\n");
    let main = TempNetlist::new(
        "includes",
        &format!(
            "t\nV1 a 0 1\nD1 a 0 dm\n.include '{}'\n.op\n.end\n",
            models.0.display()
        ),
    );
    let out = spice_rs(main.0.to_str().unwrap());
    let stderr = String::from_utf8_lossy(&out.stderr);
    let want = format!("line 4: {} line 2: is must be positive", models.0.display());
    assert!(!out.status.success() && stderr.contains(&want), "{stderr}");
}

#[test]
fn errors_go_to_stderr_with_nothing_on_stdout() {
    // Circuits that must fail at every stage, so this test doesn't depend on
    // what isn't implemented yet.
    let malformed = TempNetlist::new(
        "malformed",
        "bad value\nV1 a 0 DC 1.2.3\nR1 a 0 1k\n.op\n.end\n",
    );
    let singular = TempNetlist::new(
        "singular",
        "two sources in parallel\nV1 a 0 DC 1\nV2 a 0 DC 2\nR1 a 0 1k\n.op\n.end\n",
    );
    let singular_tran = TempNetlist::new(
        "singular_tran",
        "an .op that fails before a .tran\nV1 a 0 DC 1\nV2 a 0 DC 2\nR1 a 0 1k\n.op\n.tran 1u 10u\n.end\n",
    );
    for path in [
        malformed.0.clone(),
        singular.0.clone(),
        singular_tran.0.clone(),
        repo("tests/netlists/does_not_exist.cir"),
    ] {
        let out = spice_rs(path.to_str().unwrap());
        assert!(!out.status.success(), "{}", path.display());
        assert!(out.stdout.is_empty(), "{}", path.display());
        assert!(!out.stderr.is_empty(), "{}", path.display());
    }
    // The block solver reports the same errors.
    for circuit in [&singular, &singular_tran] {
        let path = circuit.0.to_str().unwrap();
        let (default, block) = (spice_rs(path), spice_rs_with(&[BLOCK, &[path]].concat()));
        assert!(!block.status.success());
        assert_eq!(default.stderr, block.stderr);
        assert!(block.stdout.is_empty());
    }
    let out = spice_rs_with(&[]);
    assert_eq!(out.status.code(), Some(2), "no arguments is a usage error");
}

#[test]
fn measurements_and_harmonics_follow_the_analyses() {
    let deck = |card: &str| {
        format!(
            "a sine\n.meas tran peak max v(a)\nV1 a 0 SIN(0.5 2 1k)\nR1 a 0 1k\n\
             .four 1k v(a) i(v1)\n{card}\n.op\n.tran 1u 2m\n.end\n"
        )
    };
    let good = TempNetlist::new("measured", &deck(".meas tran t when v(a)=0.5 fall=1"));
    let out = spice_rs(good.0.to_str().unwrap());
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    let blocks: Vec<&str> = text.split("\n\n").collect();
    assert_eq!(blocks.len(), 4, "op, tran, meas and four:\n{text}");
    let (names, values) = csv(blocks[2]);
    assert_eq!(names, ["peak", "t"]);
    assert!((values[0] - 2.5).abs() < 1e-3, "{values:?}");
    assert!((values[1] - 0.5e-3).abs() < 1e-7, "{values:?}");
    let four = Golden::parse(blocks[3]).unwrap();
    assert_eq!(
        four.columns,
        [
            "frequency",
            "v(a).mag",
            "v(a).phase",
            "i(v1).mag",
            "i(v1).phase"
        ]
    );
    assert_eq!(four.rows.len(), 10);
    assert_eq!((four.rows[0][0], four.rows[3][0]), (0.0, 3e3));
    assert!((four.rows[0][1] - 0.5).abs() < 1e-3, "{:?}", four.rows[0]);
    assert!((four.rows[1][1] - 2.0).abs() < 1e-3, "{:?}", four.rows[1]);
    assert!(four.rows[1][2].abs() < 0.1, "{:?}", four.rows[1]);

    // A measurement with no answer fails the run, naming its line.
    let bad = TempNetlist::new("unmeasured", &deck(".meas tran t when v(a)=9"));
    let out = spice_rs(bad.0.to_str().unwrap());
    assert!(!out.status.success() && out.stdout.is_empty());
    let e = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        e.contains("line 6") && e.contains("v(a) crosses 9e0 0 times"),
        "{e}"
    );
}

// ------------------------------------------- DC sweep, transient and AC output

/// The CLI's CSV for one `.dc`, `.tran` or `.ac` card, read back into the
/// result type the acceptance comparators take. Fails on anything but
/// exactly one well-formed block with the expected scale column.
enum Read {
    Dc(DcSweep),
    Tran(Waveform),
    Ac(AcSweep),
}

fn read_cli_csv(text: &str) -> Result<Read, String> {
    if text.contains("\n\n") {
        return Err(format!("expected one CSV block, got several:\n{text}"));
    }
    let g = Golden::parse(text)?;
    match g.kind() {
        GoldenKind::Op => Err(format!(
            "expected a sweep, time or frequency column, got {:?}",
            g.columns
        )),
        GoldenKind::DcSweep => {
            let mut voltages = BTreeMap::new();
            let mut currents = BTreeMap::new();
            for name in g.signals() {
                let ys = g.column(&name);
                match parse_signal(&name)? {
                    Signal::V(n) => voltages.insert(n.to_owned(), ys),
                    Signal::I(n) => currents.insert(n.to_owned(), ys),
                };
            }
            // The CSV names only the kind of source swept, which is all
            // the comparator checks of the name.
            let source = if g.columns[0] == "i-sweep" { "i" } else { "v" };
            Ok(Read::Dc(DcSweep {
                source: source.to_owned(),
                values: g.column(&g.columns[0]),
                voltages,
                currents,
            }))
        }
        GoldenKind::Tran => {
            let mut voltages = BTreeMap::new();
            let mut currents = BTreeMap::new();
            for name in g.signals() {
                let ys = g.column(&name);
                match parse_signal(&name)? {
                    Signal::V(n) => voltages.insert(n.to_owned(), ys),
                    Signal::I(n) => currents.insert(n.to_owned(), ys),
                };
            }
            Ok(Read::Tran(Waveform {
                time: g.column("time"),
                voltages,
                currents,
            }))
        }
        GoldenKind::Ac => {
            let mut voltages = BTreeMap::new();
            let mut currents = BTreeMap::new();
            for name in g.signals() {
                let re = g.column(&format!("{name}.re"));
                let im = g.column(&format!("{name}.im"));
                let zs: Vec<Complex64> = re
                    .iter()
                    .zip(&im)
                    .map(|(&r, &i)| Complex64::new(r, i))
                    .collect();
                match parse_signal(&name)? {
                    Signal::V(n) => voltages.insert(n.to_owned(), zs),
                    Signal::I(n) => currents.insert(n.to_owned(), zs),
                };
            }
            Ok(Read::Ac(AcSweep {
                freq: g.column("frequency"),
                voltages,
                currents,
            }))
        }
    }
}

/// `text`, as the CLI would print it for `name`, against
/// `tests/golden/<name>.csv` within tolerances.toml.
fn compare_with_golden(name: &str, text: &str) -> Result<(), String> {
    let golden = Golden::load(name);
    let tol = tolerances();
    match (golden.kind(), read_cli_csv(text)?) {
        (GoldenKind::DcSweep, Read::Dc(s)) => compare_dc_sweep(&s, &golden, &tol.dc),
        (GoldenKind::Tran, Read::Tran(w)) => compare_tran(&w, &golden, &tol.tran),
        (GoldenKind::Ac, Read::Ac(s)) => compare_ac(&s, &golden, &tol.ac),
        (kind, _) => Err(format!("{name}: golden data is {kind:?}, CLI output isn't")),
    }
}

fn check_cli_against_golden(name: &str) {
    check_against_golden(name, &[]);
}

/// Every sweep, transient and AC netlist matches ngspice with the block
/// solver too.
#[test]
fn block_solver_matches_the_golden_data() {
    assert!(!DC_TRAN_AND_AC.is_empty());
    for name in DC_TRAN_AND_AC {
        check_against_golden(name, BLOCK);
    }
}

/// And with the fast engine, which only transient runs use.
#[test]
fn fast_engine_matches_the_golden_data() {
    let runs = DC_TRAN_AND_AC.iter().filter(|n| n.contains("tran"));
    assert!(runs.clone().count() > 5);
    for name in runs {
        check_against_golden(name, &["--engine", "fast"]);
    }
}

fn check_against_golden(name: &str, options: &[&str]) {
    let out = run_netlist(name, options);
    assert!(
        out.status.success(),
        "{name}: spice-rs failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).expect("UTF-8 output");
    if let Err(report) = compare_with_golden(name, &text) {
        panic!("{name}: CLI output differs from ngspice:\n{report}");
    }
}

/// The harness itself: each golden file, fed through it as if the CLI had
/// printed it, passes, and a copy with one value nudged out of tolerance
/// fails. So the ignored tests below can't pass by accepting everything.
#[test]
fn harness_accepts_golden_data_and_rejects_a_bad_value() {
    assert!(!DC_TRAN_AND_AC.is_empty());
    for name in DC_TRAN_AND_AC {
        let text = std::fs::read_to_string(repo(&format!("tests/golden/{name}.csv"))).unwrap();
        compare_with_golden(name, &text).unwrap_or_else(|e| panic!("{name}: {e}"));

        // Nudge the last column of the middle row by 1% of the column's full
        // scale: well outside every tolerance in tolerances.toml.
        let g = Golden::parse(&text).unwrap();
        let mid = g.rows.len() / 2;
        let col = g.columns.len() - 1;
        let full_scale = g.rows.iter().fold(0.0_f64, |m, r| m.max(r[col].abs()));
        let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
        let mut row: Vec<f64> = g.rows[mid].clone();
        row[col] += 0.01 * full_scale.max(1e-6);
        lines[mid + 1] = row
            .iter()
            .map(|v| format!("{v:e}"))
            .collect::<Vec<_>>()
            .join(",");
        let bad = lines.join("\n");
        assert!(
            compare_with_golden(name, &bad).is_err(),
            "{name}: a nudged value was accepted"
        );

        // Two blocks, or a missing signal, are rejected too.
        assert!(compare_with_golden(name, &format!("{text}\n{text}")).is_err());
        let first_col_only: String = text
            .lines()
            .map(|l| l.split(',').next().unwrap())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(compare_with_golden(name, &first_col_only).is_err());
    }
}

// DC_TRAN_AND_AC, OP and one `cli_<name>` test per DC sweep, transient and
// AC netlist,
// generated by build.rs from tests/golden/.
include!(concat!(env!("OUT_DIR"), "/cli_golden_tests.rs"));

/// Where the waveforms are smooth, the fast engine takes fewer steps than it
/// writes points.
#[test]
fn fast_engine_adds_points_inside_its_steps() {
    let deck = "a filter\nV1 a 0 SIN(0 1 1meg)\nR1 a b 1k\nR2 b 0 1k\n.tran 0.1u 5u\n.end\n";
    let deck = TempNetlist::new("fast-points", deck);
    let run = |engine| {
        let out = spice_rs_with(&["--engine", engine, deck.0.to_str().unwrap()]);
        assert!(out.status.success());
        let counts = String::from_utf8(out.stderr).unwrap();
        let steps = counts.split_whitespace().nth(1).unwrap();
        let points = String::from_utf8(out.stdout).unwrap().lines().count() - 2;
        (steps.parse::<usize>().unwrap(), points)
    };
    let (steps, points) = run("checked");
    assert_eq!(steps, points);
    let (steps, points) = run("fast");
    assert!(3 * steps < 2 * points, "{steps} steps, {points} points");
}

#[test]
fn timing_goes_to_stderr_and_leaves_the_output_alone() {
    let deck = |options: &str| {
        format!(
            "a rectifier\n{options}\nV1 a 0 SIN(0 5 1k)\nD1 a b dm\nR1 b 0 1k\nC1 b 0 1u\n\
             .model dm D(IS=1e-14)\n.op\n.tran 10u 2m\n.end\n"
        )
    };
    let plain = TempNetlist::new("timing-plain", &deck(""));
    let acct = TempNetlist::new("timing-acct", &deck(".options acct"));
    let noacct = TempNetlist::new("timing-noacct", &deck(".options acct noacct"));
    let path = |n: &TempNetlist| n.0.to_str().unwrap().to_owned();

    let quiet = spice_rs(&path(&plain));
    assert!(quiet.status.success());
    // Every run says how many steps and iterations it took.
    let counts = String::from_utf8(quiet.stderr).unwrap();
    let lines: Vec<&str> = counts.lines().collect();
    assert_eq!(lines.len(), 2, "{counts}");
    assert!(lines[0].starts_with(".op: ") && lines[0].ends_with(" Newton iterations"));
    assert!(lines[1].starts_with(".tran: ") && lines[1].contains(" time steps"));
    let silent = spice_rs(&path(&noacct));
    assert!(silent.stderr.is_empty() && silent.stdout == quiet.stdout);

    for out in [
        spice_rs_with(&["--timing", &path(&plain)]),
        spice_rs(&path(&acct)),
    ] {
        assert!(out.status.success());
        assert_eq!(out.stdout, quiet.stdout, "the results are the same");
        let report = String::from_utf8(out.stderr).unwrap();
        let row = |label: &str| -> Vec<f64> {
            let line = report.lines().find_map(|l| l.strip_prefix(label));
            let line = line.unwrap_or_else(|| panic!("no {label:?} in\n{report}"));
            line.split_whitespace()
                .map(|v| v.trim_end_matches('%').parse().unwrap())
                .collect()
        };
        // The operating point, the transient, and both.
        let iterations = row("Newton iterations, DC");
        assert!(iterations[0] > 1.0, "{report}");
        assert_eq!(iterations[2], iterations[0] + iterations[1], "{report}");
        let steps = row("Time steps kept");
        let said = format!(".tran: {} time steps", steps[1]);
        assert!(counts.contains(&said), "{counts}\n{report}");
        assert!(steps[0] == 0.0 && steps[1] > 100.0, "{report}");
        assert!(row("Newton iterations, tran")[1] >= steps[1], "{report}");
        assert!(row("Devices")[2] > 0.0, "{report}");
        assert_eq!(row("Total")[3], 100.0, "{report}");
    }
}

#[test]
fn a_failed_run_reports_its_timing_before_the_error() {
    let singular = TempNetlist::new(
        "timing-singular",
        "two sources in parallel\nV1 a 0 DC 1\nV2 a 0 DC 2\nR1 a 0 1k\n.op\n.end\n",
    );
    let out = spice_rs_with(&["--timing", singular.0.to_str().unwrap()]);
    assert!(!out.status.success() && out.stdout.is_empty());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.starts_with("Time ("), "{stderr}");
    let last = stderr.lines().last().unwrap();
    assert!(last.starts_with("spice-rs: "), "{stderr}");
}
