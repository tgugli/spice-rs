//! What a Verilog-A model does that the simulator can't do as written is an
//! error, never a result without it. The compiler lets most of these through
//! with a warning or none.
//!
//! Each test does nothing until its feature is in `tests/corpus/enabled.txt`.
//! What must work is in the corpus (`tests/golden/corpus/p9/`).

use spice_acceptance::corpus::enabled;
use std::path::PathBuf;

/// Whether the simulator is meant to have `feature` yet.
fn has(feature: &str) -> bool {
    enabled().iter().any(|f| f == feature)
}

/// The start of a module `m(p, n)`.
const HEAD: &str = "`include \"disciplines.vams\"\n\
                    module m(p, n);\ninout p, n;\nelectrical p, n;\n";

/// Run `cards`, a netlist's lines after its title, next to `m.va` with the
/// module `body` after [`HEAD`]. `test` names its directory.
fn run(test: &str, body: &str, cards: &str) -> Result<(), String> {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(test);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("m.va"), format!("{HEAD}{body}\nendmodule\n")).unwrap();
    let path = dir.join("t.cir");
    std::fs::write(&path, format!("t\n{cards}\n.end\n")).unwrap();
    let netlist = spice_netlist::parse_file(&path).map_err(|e| e.to_string())?;
    let results = spice_analysis::run(&netlist).map_err(|e| e.to_string())?;
    assert!(!results.is_empty());
    Ok(())
}

/// A circuit with one instance of `m` in it, and a transient run.
const CIRCUIT: &str = ".hdl \"m.va\"\nV1 a 0 SIN(0 1 1k)\nR1 a b 1k\nN1 b 0 mm\n\
                       .model mm m\n.tran 10u 1m";

/// Check that the simulator refuses `cards` with an error that has every one of
/// `words`, in any case.
fn refuses(test: &str, body: &str, cards: &str, words: &[&str]) {
    if !has("va") {
        return;
    }
    match run(test, body, cards) {
        Ok(()) => panic!("{test}: it gave a result"),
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
        run("runs", RESISTOR, CIRCUIT).unwrap();
        // Both ways to write a model's parameters, and any case.
        let cards = CIRCUIT.replace("mm m\n", "mm M(R=2k)\n");
        run("parentheses", RESISTOR, &cards).unwrap();
    }
}

/// The compiler only warns that nothing schedules these events, and runs what
/// they guard at every evaluation.
#[test]
fn analog_events_are_refused() {
    for (name, event) in [
        ("cross", "cross(V(p, n) - 0.5, 1)"),
        ("above", "above(V(p, n) - 0.5)"),
        ("timer", "timer(1u, 1u)"),
    ] {
        let body = format!(
            "real x;\nanalog begin @({event}) x = V(p, n);\n\
             I(p, n) <+ 1m * x; end"
        );
        refuses(name, &body, CIRCUIT, &[name]);
    }
}

/// The compiler makes this 0 without a message.
#[test]
fn an_ac_stimulus_is_refused() {
    let body = "analog I(p, n) <+ 1m * V(p, n) + ac_stim(\"ac\", 1.0);";
    refuses("ac_stim", body, CIRCUIT, &["ac_stim"]);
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
        ("no_parameter", edit("mm m\n", "mm m q=1\n"), &["q", "mm"]),
        ("range", edit("mm m\n", "mm m r=-1\n"), &["r", "range"]),
        // `r` is the model's alone.
        ("instance", edit("0 mm\n", "0 mm r=2k\n"), &["n1", "r"]),
        ("terminals", edit("b 0 mm\n", "b 0 0 mm\n"), &["n1", "3"]),
        ("no_hdl", edit(".hdl \"m.va\"\n", ""), &["m"]),
    ] {
        refuses(name, RESISTOR, &cards, words);
    }
}
