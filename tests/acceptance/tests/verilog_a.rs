//! What a Verilog-A model does that the simulator can't do as written is an
//! error, never a result without it. The compiler lets most of these through
//! with a warning or none.
//!
//! Each test does nothing until its feature is in `tests/corpus/enabled.txt`.
//! What must work is in the corpus (`tests/golden/corpus/p9/`).

use spice_acceptance::corpus::enabled;
use spice_analysis::AnalysisResult;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

/// Whether the simulator is meant to have `feature` yet.
fn has(feature: &str) -> bool {
    enabled().iter().any(|f| f == feature)
}

/// The start of a module `m(p, n)`.
const HEAD: &str = "`include \"disciplines.vams\"\n\
                    module m(p, n);\ninout p, n;\nelectrical p, n;\n";

/// Run `cards`, a netlist's lines after its title, next to `m.va` with the
/// module `body` after [`HEAD`]. The directory they are in is not in the error, so
/// that nothing in its name can pass for a part of the message.
fn run(body: &str, cards: &str) -> Result<Vec<AnalysisResult>, String> {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let name = format!(
        "{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    );
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("m.va"), format!("{HEAD}{body}\nendmodule\n")).unwrap();
    let path = dir.join("t.cir");
    std::fs::write(&path, format!("t\n{cards}\n.end\n")).unwrap();
    let results = spice_netlist::parse_file(&path)
        .map_err(|e| e.to_string())
        .and_then(|n| spice_analysis::run(&n).map_err(|e| e.to_string()))
        .map_err(|e| e.replace(dir.to_str().unwrap(), ""));
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(!matches!(&results, Ok(r) if r.is_empty()));
    results
}

/// A circuit with one instance of `m` in it, and a transient run.
const CIRCUIT: &str = ".hdl \"m.va\"\nV1 a 0 SIN(0 1 1k)\nR1 a b 1k\nN1 b 0 mm\n\
                       .model mm m\n.tran 10u 1m";

/// Check that the simulator refuses `cards` with an error that has every one of
/// `words`, in any case. `test` says which case it is if it fails.
fn refuses(test: &str, body: &str, cards: &str, words: &[&str]) {
    if !has("va") {
        return;
    }
    match run(body, cards) {
        Ok(_) => panic!("{test}: it gave a result"),
        Err(e) => {
            let e = e.to_lowercase();
            for w in words {
                assert!(e.contains(w), "{test}: no {w:?} in: {e}");
            }
        }
    }
}

const RESISTOR: &str = "parameter real r = 1e3 from (0:inf);\n\
                        (* type = \"instance\" *) parameter real w = 1.0;\n\
                        analog I(p, n) <+ w * V(p, n) / r;";

#[test]
fn the_test_circuit_itself_runs() {
    if has("va") {
        run(RESISTOR, CIRCUIT).unwrap();
        // Both ways to write a model's parameters, and any case.
        let cards = CIRCUIT.replace("mm m\n", "mm M(R=2k)\n");
        run(RESISTOR, &cards).unwrap();
    }
}

/// The compiler only warns that nothing schedules these events, and runs what
/// they guard at every evaluation. So each is refused until it is built.
#[test]
fn analog_events_are_refused_until_built() {
    for (feature, name, event) in [
        ("va_cross", "cross", "cross(V(p, n) - 0.5, 1)"),
        ("va_above", "above", "above(V(p, n) - 0.5)"),
        ("va_timer", "timer", "timer(1u, 1u)"),
        ("", "absdelta", "absdelta(V(p, n), 0.1)"),
    ] {
        if !has(feature) {
            let body = format!(
                "real x;\nanalog begin @({event}) x = V(p, n);\n\
                 I(p, n) <+ 1m * x; end"
            );
            refuses(name, &body, CIRCUIT, &[name]);
        }
    }
}

/// An event has to be watched all the time, so the language doesn't allow one
/// where a condition decides whether it is, or how often.
#[test]
fn events_under_a_condition_are_refused() {
    for (name, event) in [
        ("cross", "cross(V(p, n) - 0.5, 1)"),
        ("above", "above(V(p, n) - 0.5)"),
        ("timer", "timer(1u, 1u)"),
    ] {
        for around in ["if (V(p, n) > 0.1)", "while (x < 1.0)"] {
            let body = format!(
                "real x;\nanalog begin x = 0; {around} @({event}) x = 2;\n\
                 I(p, n) <+ 1m * x; end"
            );
            refuses(&format!("{name}, {around}"), &body, CIRCUIT, &[name]);
        }
    }
}

/// A module that can't be simulated is no reason to refuse another in its file.
#[test]
fn a_file_can_have_modules_that_are_refused() {
    let other = "\nendmodule\nmodule other(p); inout p; electrical p;\n\
                 analog I(p) <+ ac_stim(\"ac\", 1.0);";
    if has("va") {
        run(&format!("{RESISTOR}{other}"), CIRCUIT).unwrap();
    }
}

/// The language checks a parameter's range where it is given, not its default.
#[test]
fn a_default_can_be_out_of_its_range() {
    let body = RESISTOR.replace("r = 1e3", "r = 0");
    let given = CIRCUIT.replace("mm m\n", "mm m r=1k\n");
    if has("va") {
        run(&body, &given).unwrap();
    }
    let given = CIRCUIT.replace("mm m\n", "mm m r=0\n");
    refuses("range", &body, &given, &["parameter r", "range"]);
}

/// An array's elements keep their values from one time point to the next, as
/// other variables do. The compiler makes them 0 without a message.
#[test]
fn a_kept_array_is_kept_or_refused() {
    if !has("va_state") {
        return;
    }
    let body = "real most[0:1];\nanalog begin @(initial_step) most[1] = 0;\n\
                if (V(p, n) > most[1]) most[1] = V(p, n);\n\
                I(p, n) <+ -1m * most[1]; end";
    let cards = "V1 a 0 PWL(0 0 1m 1 2m 0)\nR1 a b 1\nN1 b 0 mm\n.hdl \"m.va\"\n\
                 .model mm m\n.tran 10u 2m";
    match run(body, cards) {
        Err(e) => assert!(e.contains("most") && e.contains("keep"), "{e}"),
        Ok(r) => {
            let [AnalysisResult::Tran(r)] = &r[..] else {
                panic!("not a transient");
            };
            // The most is 1 V but for the current's own drop across R1.
            let last = r.voltages["b"].last().unwrap();
            assert!((last - 1e-3).abs() < 1e-5, "{last}");
        }
    }
}

/// The compiler makes this 0 without a message.
#[test]
fn an_ac_stimulus_is_refused() {
    let body = "analog I(p, n) <+ 1m * V(p, n) + ac_stim(\"ac\", 1.0);";
    refuses("ac_stim", body, CIRCUIT, &["ac_stim"]);
}

/// The compiler makes the current through a port 0 without a message.
#[test]
fn a_port_current_is_refused() {
    let body = "analog begin I(p, n) <+ 1m * V(p, n); I(p, n) <+ I(<p>); end";
    refuses("port", body, CIRCUIT, &["i(<p>)"]);
}

/// Nothing says when the last point is, so what this event sets would never be
/// set (or always, in ngspice).
#[test]
fn a_final_step_that_sets_something_is_refused() {
    let body = "real x;\nanalog begin x = 1; @(final_step) x = 2;\n\
                I(p, n) <+ 1m * x * V(p, n); end";
    refuses("final_step", body, CIRCUIT, &["final_step"]);
}

/// The compiler loses noise that is used in any way but added to one branch, times
/// a constant, and leaves no message. An error is right, and so is the noise.
#[test]
fn noise_is_right_or_refused() {
    if !has("va_noise") {
        return;
    }
    const DENSITY: f64 = 1e-20;
    // The power that comes out for each A^2/Hz at omega = 1000.
    for (contributions, gain) in [
        ("I(p, n) <+ x;", 1.0),
        ("I(p, n) <+ x + x;", 4.0),
        ("I(p, n) <+ V(p, n) * x;", 1.0),
        ("I(p, n) <+ ddt(1m * x);", 1.0),
        ("I(p, n) <+ laplace_nd(x, '{1.0}, '{1.0, 1m});", 0.5),
        ("I(p, n) <+ absdelay(x, 1n);", 1.0),
        // One source in two branches: V(i) is x too.
        ("I(i) <+ V(i) - x; I(p, n) <+ V(i) + x;", 4.0),
        // In the equation of an indirect assignment.
        ("V(i): V(i) == x; I(p, n) <+ V(i);", 1.0),
    ] {
        let body = format!(
            "electrical i;\nreal x;\n\
             analog begin x = white_noise({DENSITY:e}, \"a\");\n{contributions} end"
        );
        let cards = "V1 a 0 DC 1 AC 1\nR1 a b 1k\nN1 b 0 mm\n.hdl \"m.va\"\n.model mm m\n\
                     .noise v(b) V1 lin 1 159.15494309 159.15494309";
        match run(&body, cards) {
            Err(e) => {
                assert_ne!(contributions, "I(p, n) <+ x;", "{e}");
                assert!(e.to_lowercase().contains("noise"), "{contributions}: {e}");
            }
            Ok(r) => {
                let [AnalysisResult::Noise(r)] = &r[..] else {
                    panic!("not a noise spectrum");
                };
                // With R1's own, 4 k T R.
                let own = 4.0 * 1.380649e-23 * 300.15 * 1e3;
                let want = (gain * DENSITY * 1e6 + own).sqrt();
                let got = r.output[0];
                assert!(
                    (got / want - 1.0).abs() < 1e-6,
                    "{contributions}: {got:e} V/sqrt(Hz), not {want:e}"
                );
            }
        }
    }
}

/// Where the compilers are that `scripts/build-openvaf.sh` built.
fn compilers() -> PathBuf {
    let named = std::env::var_os("OPENVAF").map(PathBuf::from);
    let home = std::env::var_os("HOME").map(|h| Path::new(&h).join(".local/openvaf-r/bin"));
    let path = std::env::var_os("PATH").unwrap_or_default();
    let dirs = named.iter().filter_map(|p| Some(p.parent()?.to_owned()));
    dirs.chain(std::env::split_paths(&path))
        .chain(home)
        .find(|dir| dir.join("openvaf-r-without-112").is_file())
        .expect("no openvaf-r-without-112: run scripts/build-openvaf.sh")
}

/// A compiler with a known error that gives no message is refused, whatever it is
/// asked to compile, and whichever of the errors it has. This runs
/// `the_test_circuit_itself_runs` with each compiler.
#[test]
fn compilers_that_make_wrong_models_are_refused() {
    if !has("va") {
        return;
    }
    let dir = compilers();
    for (name, right) in [
        ("openvaf-r", true),
        ("openvaf-r-without-112", false),
        ("openvaf-r-without-113", false),
    ] {
        let out = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "the_test_circuit_itself_runs"])
            .env("OPENVAF", dir.join(name))
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(text.contains("running 1 test"), "{text}");
        assert_eq!(out.status.success(), right, "{name}: {text}");
        assert!(right || text.contains("wrong"), "{name}: {text}");
    }
}

/// What needs a feature that isn't built yet is refused by name.
#[test]
fn operators_with_a_past_are_refused_until_built() {
    for (feature, name, call) in [
        ("va_delay", "absdelay", "absdelay(V(p, n), 1n)"),
        (
            "va_transition",
            "transition",
            "transition(V(p, n) > 0.5 ? 1.0 : 0.0, 0.0, 1n, 1n)",
        ),
        ("va_slew", "slew", "slew(V(p, n), 1e6, -1e6)"),
        ("", "last_crossing", "last_crossing(V(p, n) - 0.5, 1)"),
    ] {
        if !has(feature) {
            let body = format!("analog I(p, n) <+ 1m * {call};");
            refuses(name, &body, CIRCUIT, &[name]);
        }
    }
}

/// A variable that is read before it is set in some evaluation has the value
/// of the last time point, which `va_state` is about. A model that only seems
/// to have one is common, so this isn't refused outright: what must not happen
/// is another answer.
#[test]
fn a_kept_variable_is_kept_or_refused() {
    if !has("va") || has("va_state") {
        return;
    }
    let body = "integer on;\nanalog begin\n\
                if (V(p, n) > 0.5) on = 1; else if (V(p, n) < -0.5) on = 0;\n\
                I(p, n) <+ (on ? 1m : 1u) * V(p, n); end";
    refuses("kept", body, CIRCUIT, &["keep"]);
}

#[test]
fn a_model_that_stops_the_run_is_an_error() {
    for (name, body) in [
        ("fatal", "if (V(p, n) > 0.2) $fatal(0, \"too much\");"),
        ("finish", "if (V(p, n) > 0.2) $finish;"),
        ("stop", "if (V(p, n) > 0.2) $stop;"),
    ] {
        let body = format!("analog begin I(p, n) <+ 1m * V(p, n); {body} end");
        refuses(name, &body, CIRCUIT, &["n1", name]);
    }
}

#[test]
fn what_the_compiler_refuses_is_passed_on() {
    let body = "analog I(p, n) <+ 1m * nothing;";
    refuses("compile", body, CIRCUIT, &["m.va", "nothing"]);
    let body = "analog I(p, n) <+ zi_nd(V(p, n), '{1.0}, '{1.0, 0.5}, 1u);";
    refuses("zi_nd", body, CIRCUIT, &["m.va", "zi_nd"]);
}

#[test]
fn netlist_mistakes_are_refused() {
    let edit = |from: &str, to: &str| {
        assert!(CIRCUIT.contains(from));
        CIRCUIT.replace(from, to)
    };
    for (name, cards, words) in [
        ("no_file", edit("m.va", "none.va"), &["none.va"][..]),
        ("no_module", edit("mm m\n", "mm other\n"), &["other"]),
        (
            "no_parameter",
            edit("mm m\n", "mm m q=1\n"),
            &["parameter q", "mm"],
        ),
        (
            "range",
            edit("mm m\n", "mm m r=-1\n"),
            &["parameter r", "range"],
        ),
        // `r` is the model's alone.
        (
            "instance",
            edit("0 mm\n", "0 mm r=2k\n"),
            &["n1", "parameter r"],
        ),
        ("terminals", edit("b 0 mm\n", "b 0 0 mm\n"), &["n1", "3"]),
        ("no_hdl", edit(".hdl \"m.va\"\n", ""), &[".hdl"]),
    ] {
        refuses(name, RESISTOR, &cards, words);
    }
}
