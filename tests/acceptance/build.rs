//! Generates one differential test per golden file in `tests/golden/`, so a
//! device's tests are its new netlist and golden files, with no list to
//! edit.
//!
//! The goldens are owner-only, so they decide which tests exist: a golden
//! whose netlist is missing fails the build, and a test goes away only with
//! its golden. Tests to skip are listed in the owner-only `ignored.txt`
//! (`<name>: <reason>` per line) and generated with `#[ignore = reason]`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let golden_dir = root.join("tests/golden");
    let netlist_dir = root.join("tests/netlists");
    let ignored_file = Path::new(env!("CARGO_MANIFEST_DIR")).join("ignored.txt");
    for p in [&golden_dir, &netlist_dir, &ignored_file] {
        println!("cargo:rerun-if-changed={}", p.display());
    }

    let names = golden_names(&golden_dir);
    for name in &names {
        assert!(
            netlist_dir.join(format!("{name}.cir")).is_file(),
            "tests/golden/{name}.csv has no tests/netlists/{name}.cir"
        );
    }
    let ignored = read_ignored(&ignored_file, &names);

    let mut out = String::new();
    for name in &names {
        out.push_str("#[test]\n");
        if let Some(reason) = ignored.get(name) {
            writeln!(out, "#[ignore = {reason:?}]").unwrap();
        }
        writeln!(
            out,
            "fn {name}() {{\n    check_against_golden({name:?});\n}}\n"
        )
        .unwrap();
    }
    let dest = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("golden_tests.rs");
    std::fs::write(dest, out).expect("writing the generated tests");
}

/// The golden files' names, sorted, each a valid test name.
fn golden_names(dir: &Path) -> Vec<String> {
    let mut names = Vec::new();
    for entry in std::fs::read_dir(dir).expect("reading tests/golden") {
        let file = entry.expect("reading tests/golden").file_name();
        let Some(name) = file.to_str().and_then(|f| f.strip_suffix(".csv")) else {
            continue;
        };
        assert!(
            !name.is_empty()
                && name
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
                && !name.starts_with(|c: char| c.is_ascii_digit()),
            "tests/golden/{name}.csv: the name must be a lowercase Rust identifier"
        );
        names.push(name.to_owned());
    }
    names.sort();
    names
}

/// `ignored.txt`: every entry must name a golden and give a reason.
fn read_ignored(path: &Path, names: &[String]) -> BTreeMap<String, String> {
    let text = std::fs::read_to_string(path).expect("reading tests/acceptance/ignored.txt");
    let mut ignored = BTreeMap::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (name, reason) = line
            .split_once(':')
            .map(|(n, r)| (n.trim(), r.trim()))
            .unwrap_or_else(|| panic!("ignored.txt:{}: expected `<name>: <reason>`", i + 1));
        assert!(
            names.iter().any(|n| n == name),
            "ignored.txt:{}: no golden named {name}",
            i + 1
        );
        assert!(
            !reason.is_empty(),
            "ignored.txt:{}: {name} needs a reason",
            i + 1
        );
        assert!(
            ignored.insert(name.to_owned(), reason.to_owned()).is_none(),
            "ignored.txt:{}: {name} listed twice",
            i + 1
        );
    }
    ignored
}
