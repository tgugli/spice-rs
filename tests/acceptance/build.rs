//! Generates one differential test per golden file in `tests/golden/`, so a
//! device's tests are its new netlist and golden files, with no list to
//! edit.
//!
//! The goldens are owner-only, so they decide which tests exist: a golden
//! whose netlist is missing fails the build, and a test goes away only with
//! its golden. Tests to skip are listed in the owner-only `ignored.txt`
//! (`<name>: <reason>` per line) and generated with `#[ignore = reason]`.
//!
//! Also generates one test per corpus netlist in `tests/golden/corpus/p<N>/`
//! (see `src/corpus.rs`), ignored until every feature on its `* features:`
//! line is listed in `tests/corpus/enabled.txt`, with an ignore reason naming
//! its phase and the features still missing.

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

    corpus_tests(&root, &names);
}

/// `corpus_tests.rs`: one test per corpus netlist.
fn corpus_tests(root: &Path, golden_names: &[String]) {
    let corpus = root.join("tests/golden/corpus");
    let enabled_file = root.join("tests/corpus/enabled.txt");
    println!("cargo:rerun-if-changed={}", corpus.display());
    println!("cargo:rerun-if-changed={}", enabled_file.display());

    let features: toml::Table = std::fs::read_to_string(corpus.join("features.toml"))
        .expect("reading tests/golden/corpus/features.toml")
        .parse()
        .expect("parsing tests/golden/corpus/features.toml");
    let phase_of =
        |f: &str| -> Option<i64> { features.get("feature")?.get(f)?.get("phase")?.as_integer() };
    let enabled: Vec<String> = std::fs::read_to_string(&enabled_file)
        .expect("reading tests/corpus/enabled.txt")
        .lines()
        .map(|l| l.split('#').next().unwrap_or("").trim().to_owned())
        .filter(|l| !l.is_empty())
        .collect();
    for f in &enabled {
        assert!(
            phase_of(f).is_some(),
            "tests/corpus/enabled.txt: {f} is not a feature in features.toml"
        );
    }

    let mut tests: BTreeMap<String, String> = BTreeMap::new();
    for dir in std::fs::read_dir(&corpus).expect("reading tests/golden/corpus") {
        let dir = dir.unwrap();
        let dname = dir.file_name().into_string().unwrap();
        let Some(dir_phase) = dname.strip_prefix('p').and_then(|n| n.parse::<i64>().ok()) else {
            continue;
        };
        println!("cargo:rerun-if-changed={}", dir.path().display());
        for f in std::fs::read_dir(dir.path()).unwrap() {
            let path = f.unwrap().path();
            if path.extension().is_none_or(|e| e != "cir") {
                continue;
            }
            let name = path.file_stem().unwrap().to_str().unwrap().to_owned();
            assert!(
                is_test_name(&name) && !golden_names.contains(&name),
                "{}: the name must be a lowercase Rust identifier, unique across \
                 tests/golden and the corpus",
                path.display()
            );
            let text = std::fs::read_to_string(&path).unwrap();
            let used: Vec<&str> = text
                .lines()
                .filter_map(|l| l.strip_prefix("* features:"))
                .flat_map(str::split_whitespace)
                .collect();
            let mut phase = 0;
            for f in &used {
                let p = phase_of(f)
                    .unwrap_or_else(|| panic!("{}: unknown feature {f}", path.display()));
                phase = phase.max(p);
            }
            assert_eq!(
                phase,
                dir_phase,
                "{}: its features' latest phase is {phase}, so it belongs in p{phase}/",
                path.display()
            );
            let missing: Vec<&str> = used
                .iter()
                .copied()
                .filter(|f| !enabled.iter().any(|e| e == f))
                .collect();
            let mut test = String::from("#[test]\n");
            if !missing.is_empty() {
                let reason = format!("phase {phase}: needs {}", missing.join(", "));
                writeln!(test, "#[ignore = {reason:?}]").unwrap();
            }
            writeln!(test, "fn {name}() {{\n    check_corpus({name:?});\n}}\n").unwrap();
            assert!(
                tests.insert(name.clone(), test).is_none(),
                "two corpus netlists are called {name}"
            );
        }
    }
    let dest = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("corpus_tests.rs");
    std::fs::write(dest, tests.into_values().collect::<String>())
        .expect("writing the generated corpus tests");
}

fn is_test_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        && !name.starts_with(|c: char| c.is_ascii_digit())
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
