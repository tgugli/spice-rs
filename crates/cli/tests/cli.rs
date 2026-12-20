//! The binary against the golden data: every DC netlist's output has the
//! golden columns, with matching values.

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

#[test]
fn errors_go_to_stderr_with_nothing_on_stdout() {
    for path in [
        repo("tests/netlists/diode_forward.cir"),
        repo("tests/netlists/tran_rc_step.cir"),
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
