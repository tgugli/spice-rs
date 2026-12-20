//! The binary against the golden data. Every DC netlist's output has the
//! golden columns with matching values, and every transient and AC netlist's
//! output matches ngspice within `tests/acceptance/tolerances.toml`, through
//! the acceptance suite's own comparators.

use spice_acceptance::{
    compare_ac, compare_tran, parse_signal, tolerances, Golden, GoldenKind, Signal,
};
use spice_analysis::{AcSweep, Complex64, Waveform};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;

fn repo(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

fn spice_rs(arg: &str) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_spice-rs"))
        .arg(arg)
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

#[test]
fn dc_netlists_print_the_golden_values() {
    for name in [
        "dc_divider",
        "dc_bridge",
        "dc_ladder",
        "dc_isource",
        "dc_two_sources",
        "dc_suffixes",
        "dc_lc_op",
    ] {
        let out = spice_rs(
            repo(&format!("tests/netlists/{name}.cir"))
                .to_str()
                .unwrap(),
        );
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
    let out = Command::new(env!("CARGO_BIN_EXE_spice-rs"))
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2), "no arguments is a usage error");
}

// ------------------------------------------------- transient and AC output

/// The CLI's CSV for one `.tran` or `.ac` card, read back into the result
/// type the acceptance comparators take. Fails on anything but exactly one
/// well-formed block with the expected scale column.
enum Read {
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
            "expected a time or frequency column, got {:?}",
            g.columns
        )),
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
        (GoldenKind::Tran, Read::Tran(w)) => compare_tran(&w, &golden, &tol.tran),
        (GoldenKind::Ac, Read::Ac(s)) => compare_ac(&s, &golden, &tol.ac),
        (kind, _) => Err(format!("{name}: golden data is {kind:?}, CLI output isn't")),
    }
}

fn check_cli_against_golden(name: &str) {
    let out = spice_rs(
        repo(&format!("tests/netlists/{name}.cir"))
            .to_str()
            .unwrap(),
    );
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
    for name in TRAN_AND_AC {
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

const TRAN_AND_AC: [&str; 11] = [
    "tran_rc_step",
    "tran_rl_step",
    "tran_rlc_under",
    "tran_rlc_over",
    "tran_rc_sine",
    "tran_halfwave",
    "tran_pulse_train",
    "ac_rc_lowpass",
    "ac_rlc_series",
    "ac_rlc_parallel",
    "ac_diode_bias",
];

#[test]
fn every_tran_and_ac_netlist_has_a_cli_test() {
    let mut on_disk: Vec<String> = std::fs::read_dir(repo("tests/netlists"))
        .unwrap()
        .filter_map(|e| {
            let name = e.unwrap().file_name().into_string().unwrap();
            let stem = name.strip_suffix(".cir")?;
            (stem.starts_with("tran_") || stem.starts_with("ac_")).then(|| stem.to_owned())
        })
        .collect();
    on_disk.sort();
    let mut listed: Vec<String> = TRAN_AND_AC.iter().map(|s| s.to_string()).collect();
    listed.sort();
    assert_eq!(
        on_disk, listed,
        "TRAN_AND_AC and the cli_* tests must cover every netlist"
    );
}

macro_rules! cli_golden {
    ($($test:ident => $name:literal $(: $reason:literal)?,)*) => {$(
        #[test]
        $(#[ignore = $reason])?
        fn $test() {
            check_cli_against_golden($name);
        }
    )*};
}

cli_golden! {
    cli_tran_rc_step => "tran_rc_step": "stage 3",
    cli_tran_rl_step => "tran_rl_step": "stage 3",
    cli_tran_rlc_under => "tran_rlc_under": "stage 3",
    cli_tran_rlc_over => "tran_rlc_over": "stage 3",
    cli_tran_rc_sine => "tran_rc_sine": "stage 3",
    cli_tran_halfwave => "tran_halfwave": "stage 3",
    cli_tran_pulse_train => "tran_pulse_train": "stage 3",
    cli_ac_rc_lowpass => "ac_rc_lowpass": "stage 4",
    cli_ac_rlc_series => "ac_rlc_series": "stage 4",
    cli_ac_rlc_parallel => "ac_rlc_parallel": "stage 4",
    cli_ac_diode_bias => "ac_diode_bias": "stage 4",
}
