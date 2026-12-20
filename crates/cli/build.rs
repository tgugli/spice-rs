//! Generates the CLI's golden tests from the golden files in `tests/golden/`
//! (owner-only, so they decide which tests exist): one `cli_<name>` test
//! per DC sweep, transient or AC golden, and the lists the other tests walk. A golden
//! whose netlist is missing fails the build. Tests listed in
//! `tests/acceptance/ignored.txt` are generated as ignored and left out of
//! the lists, as in the acceptance suite.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let golden_dir = root.join("tests/golden");
    let netlist_dir = root.join("tests/netlists");
    let ignored_file = root.join("tests/acceptance/ignored.txt");
    for p in [&golden_dir, &netlist_dir, &ignored_file] {
        println!("cargo:rerun-if-changed={}", p.display());
    }

    // (name, kind from the golden's first column, ignore reason)
    let mut goldens: Vec<(String, &str, Option<String>)> = Vec::new();
    let ignored = std::fs::read_to_string(&ignored_file).expect("reading ignored.txt");
    for entry in std::fs::read_dir(&golden_dir).expect("reading tests/golden") {
        let path = entry.expect("reading tests/golden").path();
        let Some(name) = path
            .file_name()
            .and_then(|f| f.to_str())
            .and_then(|f| f.strip_suffix(".csv"))
        else {
            continue;
        };
        assert!(
            netlist_dir.join(format!("{name}.cir")).is_file(),
            "tests/golden/{name}.csv has no tests/netlists/{name}.cir"
        );
        let text = std::fs::read_to_string(&path).expect("reading a golden file");
        let kind = match text.split([',', '\n']).next().map(str::trim) {
            Some("time") => "tran",
            Some("frequency") => "ac",
            Some("v-sweep" | "i-sweep") => "dc",
            _ => "op",
        };
        // ignored.txt is checked in full by the acceptance suite's build.
        let reason = ignored.lines().find_map(|l| {
            let (n, r) = l.trim().split_once(':')?;
            (!l.trim().starts_with('#') && n.trim() == name).then(|| r.trim().to_owned())
        });
        goldens.push((name.to_owned(), kind, reason));
    }
    goldens.sort();

    let list = |want: &[&str]| -> String {
        goldens
            .iter()
            .filter(|(_, k, reason)| want.contains(k) && reason.is_none())
            .map(|(n, ..)| format!("{n:?}, "))
            .collect()
    };
    let mut out = String::new();
    writeln!(
        out,
        "const DC_TRAN_AND_AC: &[&str] = &[{}];",
        list(&["dc", "tran", "ac"])
    )
    .unwrap();
    writeln!(out, "const OP: &[&str] = &[{}];", list(&["op"])).unwrap();
    for (name, kind, reason) in &goldens {
        if *kind == "op" {
            continue;
        }
        out.push_str("#[test]\n");
        if let Some(reason) = reason {
            writeln!(out, "#[ignore = {reason:?}]").unwrap();
        }
        writeln!(
            out,
            "fn cli_{name}() {{\n    check_cli_against_golden({name:?});\n}}\n"
        )
        .unwrap();
    }
    let dest = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("cli_golden_tests.rs");
    std::fs::write(dest, out).expect("writing the generated tests");
}
