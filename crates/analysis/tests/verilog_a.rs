//! Verilog-A models where the simulator has something of its own to get right,
//! besides the corpus (`tests/golden/corpus/p9/`), against built-in devices and
//! results that are known.

use spice_analysis::{run_with, AcSweep, AnalysisResult, DcSweep, Engine, Options, Waveform};
use std::path::PathBuf;

/// Run `cards` with the Verilog-A file `source` (after the disciplines) as
/// `m.va`. `test` names the directory they are in.
fn results(
    test: &str,
    source: &str,
    cards: &str,
    engine: Engine,
) -> Result<Vec<AnalysisResult>, String> {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("{test}-{engine:?}"));
    std::fs::create_dir_all(&dir).unwrap();
    let source = format!("`include \"disciplines.vams\"\n{source}\n");
    std::fs::write(dir.join("m.va"), source).unwrap();
    let path = dir.join("t.cir");
    std::fs::write(&path, format!("t\n.hdl \"m.va\"\n{cards}\n.end\n")).unwrap();
    let netlist = spice_netlist::parse_file(&path).map_err(|e| e.to_string())?;
    let mut options = Options::default();
    options.engine = engine;
    run_with(&netlist, &options).map_err(|e| e.to_string())
}

fn only(test: &str, source: &str, cards: &str) -> AnalysisResult {
    let mut all = results(test, source, cards, Engine::Checked).unwrap();
    assert_eq!(all.len(), 1);
    all.remove(0)
}

fn op(test: &str, source: &str, cards: &str, node: &str) -> f64 {
    match only(test, source, cards) {
        AnalysisResult::Op(r) => r.voltages[node],
        _ => panic!("not an operating point"),
    }
}

fn dc(test: &str, source: &str, cards: &str) -> DcSweep {
    match only(test, source, cards) {
        AnalysisResult::Dc(r) => r,
        _ => panic!("not a DC sweep"),
    }
}

fn ac(test: &str, source: &str, cards: &str) -> AcSweep {
    match only(test, source, cards) {
        AnalysisResult::Ac(r) => r,
        _ => panic!("not an AC sweep"),
    }
}

fn tran(test: &str, source: &str, cards: &str, engine: Engine) -> Waveform {
    match results(test, source, cards, engine).unwrap().pop() {
        Some(AnalysisResult::Tran(r)) => r,
        _ => panic!("not a transient result"),
    }
}

/// `node` at time `t`.
fn at(w: &Waveform, node: &str, t: f64) -> f64 {
    let v = &w.voltages[node];
    let k = w.time.partition_point(|&s| s < t).clamp(1, v.len() - 1);
    let f = (t - w.time[k - 1]) / (w.time[k] - w.time[k - 1]);
    v[k - 1] + f * (v[k] - v[k - 1])
}

fn near(got: f64, want: f64, within: f64) {
    assert!((got - want).abs() <= within, "{got} is not {want}");
}

/// What a model works out in its first step only is there in every analysis that
/// follows an operating point, and in the charges that a transient starts from.
#[test]
fn what_the_first_step_sets_stays() {
    let source = "module cap(p, n); inout p, n; electrical p, n; parameter real c = 1n;\n\
                  real inverse;\n\
                  analog begin @(initial_step) inverse = 1 / c;\n\
                  I(p, n) <+ ddt(V(p, n) / inverse); end endmodule";
    let a = ac(
        "first_ac",
        source,
        "V1 a 0 AC 1\nR1 a b 1k\nN1 b 0 cm\n.model cm cap\n.ac lin 1 159154.943 159154.943",
    );
    let b = a.voltages["b"][0];
    near(b.re, 0.5, 1e-6);
    near(b.im, -0.5, 1e-6);
    for engine in [Engine::Checked, Engine::Fast] {
        let cards = "V1 a 0 PWL(0 1 1u 1 1.001u 0)\nR1 a b 1k\nN1 b 0 cm\n.model cm cap\n\
                     .tran 10n 3u";
        let w = tran("first_tran", source, cards, engine);
        near(at(&w, "b", 1e-6), 1.0, 1e-9);
        near(at(&w, "b", 2.0005e-6), (-1.0_f64).exp(), 1e-4);
    }
}

/// Parameters can make two terminals one, or leave nodes of the model's own
/// without any use.
#[test]
fn parameters_can_take_nodes_away() {
    let source = "module res(p, n); inout p, n; electrical p, n, unused, off;\n\
                  parameter real r = 0; parameter integer on = 0;\n\
                  analog begin\n\
                  if (r > 0) I(p, n) <+ V(p, n) / r; else V(p, n) <+ 0;\n\
                  if (on == 1) begin I(p, off) <+ V(p, off) / 1k; I(off) <+ V(off) / 1k; end\n\
                  end endmodule";
    let cards = "V1 a 0 2\nR1 a b 1k\nN1 b c rm\nR2 c 0 1k\n.op";
    let run = |card: &str, node| {
        op(
            "nodes",
            source,
            &format!("{cards}\n.model rm res({card})"),
            node,
        )
    };
    near(run("r=0", "b"), 1.0, 1e-9);
    near(run("r=0", "c"), 1.0, 1e-9);
    near(run("r=2k", "b"), 1.5, 1e-9);
    // 2k to ground at `b`, and `r` a short.
    near(
        run("on=1", "c"),
        2.0 * (2.0 / 3.0) / (1.0 + 2.0 / 3.0),
        1e-9,
    );
    let a = ac(
        "nodes_ac",
        source,
        "V1 a 0 AC 1\nR1 a b 1k\nN1 b 0 rm\n.model rm res(r=1k)\n.ac lin 1 1k 1k",
    );
    near(a.voltages["b"][0].re, 0.5, 1e-9);
}

/// A sweep goes through the states of a model with hysteresis in its order.
#[test]
fn a_sweep_remembers() {
    let source = "module schmitt(i, o); inout i, o; electrical i, o; integer high;\n\
                  analog begin\n\
                  if (V(i) > 0.5) high = 1; else if (V(i) < -0.5) high = 0;\n\
                  V(o) <+ high; end endmodule";
    let cards = "V1 i 0 0\nN1 i o sm\nR1 o 0 1k\n.model sm schmitt\n";
    let up = dc("sweep_up", source, &format!("{cards}.dc V1 -1 1 0.25"));
    let down = dc("sweep_down", source, &format!("{cards}.dc V1 1 -1 -0.25"));
    assert_eq!(
        up.voltages["o"],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
    );
    assert_eq!(
        down.voltages["o"],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    );
}

/// `initial_step` holds at the first point of a sweep only, so a count that it
/// clears goes on from there.
#[test]
fn the_first_step_of_a_sweep_is_its_first_point() {
    let source = "module counter(i, o); inout i, o; electrical i, o; integer n; real last;\n\
                  analog begin @(initial_step) n = 0;\n\
                  if (last < 0.5 && V(i) >= 0.5) n = n + 1;\n\
                  last = V(i); V(o) <+ n; end endmodule";
    let cards = "V1 a 0 0\nB1 i 0 V=abs(v(a))\nN1 i o cm\nR1 o 0 1k\n.model cm counter\n";
    let r = dc(
        "sweep_first",
        source,
        &format!("{cards}.dc V1 -1.5 1.5 0.375"),
    );
    assert_eq!(
        r.voltages["o"],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0]
    );
}

#[test]
fn a_model_can_bound_the_steps() {
    let source = "module res(p, n); inout p, n; electrical p, n;\n\
                  analog begin I(p, n) <+ V(p, n) / 1k; $bound_step(1n); end endmodule";
    let cards = "V1 a 0 1\nN1 a 0 rm\n.model rm res\n.tran 100n 1u";
    let w = tran("bound", source, cards, Engine::Checked);
    let longest = w.time.windows(2).map(|t| t[1] - t[0]).fold(0.0, f64::max);
    assert!(longest <= 1.001e-9, "{longest:e}");
}

/// Without an operating point, the model's own unknowns start where its equations
/// put them.
#[test]
fn a_start_without_an_operating_point() {
    let source = "module int(i, o); inout i, o; electrical i, o, x;\n\
                  analog begin V(x) <+ idt(1M * V(i), 0.25); I(o, x) <+ V(o, x) / 1; end endmodule";
    let cards = "V1 i 0 1\nN1 i o im\nR1 o 0 1meg\n.model im int\n.tran 10n 1u uic";
    let w = tran("uic", source, cards, Engine::Checked);
    near(at(&w, "o", 0.5e-6), 0.75, 1e-5);
    // What the first step sets is there too.
    let source = "module pump(c); inout c; electrical c; integer dir;\n\
                  analog begin @(initial_step) dir = 2; I(c) <+ -1m * dir; end endmodule";
    let cards = "C1 c 0 1n IC=0.5\nN1 c pm\n.model pm pump\n.tran 10n 1u uic";
    let w = tran("uic_first", source, cards, Engine::Checked);
    near(at(&w, "c", 0.5e-6), 1.5, 1e-5);
}

const COMPARATOR: &str = "module cmp(i, o); inout i, o; electrical i, o;\n\
    parameter real td = 0; parameter real tr = 1n; parameter real tf = 1n;\n\
    analog V(o) <+ transition(V(i) > 0.5 ? 1.0 : 0.0, td, tr, tf); endmodule";

/// An input that turns back before the ramp is over: it goes down from where it
/// is, with the slope of a whole ramp.
#[test]
fn a_transition_is_interrupted() {
    let cards = "V1 i 0 PULSE(0 1 10n 2p 2p 50n)\nN1 i o cm\nR1 o 0 1k\n\
                 .model cm cmp(td=5n tr=100n tf=200n)\n.tran 1n 200n";
    for engine in [Engine::Checked, Engine::Fast] {
        let w = tran("interrupted", COMPARATOR, cards, engine);
        // Up from 15.001 ns, down from 65.003 ns.
        near(at(&w, "o", 40.001e-9), 0.25, 1e-5);
        near(at(&w, "o", 65.003e-9), 0.50002, 1e-5);
        near(at(&w, "o", 115.003e-9), 0.25002, 1e-5);
        near(at(&w, "o", 190e-9), 0.0, 1e-9);
    }
}

#[test]
fn a_transition_of_a_moving_input_is_refused() {
    let source = COMPARATOR.replace("V(i) > 0.5 ? 1.0 : 0.0", "V(i)");
    let cards = "V1 i 0 SIN(0 1 1meg)\nN1 i o cm\nR1 o 0 1k\n.model cm cmp\n.tran 10n 1u";
    let e = results("moving", &source, cards, Engine::Checked)
        .err()
        .unwrap();
    assert!(e.contains("n1") && e.contains("transition"), "{e}");
}

/// Two delays in one device, each with corners of its own.
#[test]
fn several_delays() {
    let source = "module twice(i, o); inout i, o; electrical i, o;\n\
                  analog V(o) <+ absdelay(V(i), 3n) + absdelay(V(i), 20n); endmodule";
    let cards =
        "V1 i 0 PULSE(0 1 5n 1n 1n 5n)\nN1 i o dm\nR1 o 0 1k\n.model dm twice\n.tran 1n 50n";
    let w = tran("delays", source, cards, Engine::Checked);
    for (t, v) in [
        (8e-9, 0.0),
        (8.5e-9, 0.5),
        (12e-9, 1.0),
        (14.75e-9, 0.25),
        (25e-9, 0.0),
    ] {
        near(at(&w, "o", t), v, 1e-6);
    }
    for (t, v) in [(25.25e-9, 0.25), (28e-9, 1.0), (31.5e-9, 0.5), (40e-9, 0.0)] {
        near(at(&w, "o", t), v, 1e-6);
    }
}

/// A diode with the built-in limiting and charge, against the built-in diode, and
/// one engine against the other.
#[test]
fn a_diode_is_the_built_in_one() {
    let source = "module dio(a, c); inout a, c; electrical a, c;\n\
        real v; real vt;\n\
        analog begin vt = $vt; v = $limit(V(a, c), \"pnjlim\", vt, 0.7);\n\
        I(a, c) <+ 1e-14 * (limexp(v / vt) - 1) + 1e-12 * V(a, c);\n\
        I(a, c) <+ ddt(1p * v + 1n * 1e-14 * (limexp(v / vt) - 1)); end endmodule";
    let cards = |d: &str| {
        format!("V1 a 0 SIN(0 5 10meg)\nR1 a b 100\n{d}\nR2 o 0 1k\nC2 o 0 20p\n.tran 1n 300n")
    };
    let built_in = cards("D1 b o dm\nC1 b o 1p\n.model dm D(IS=1e-14 TT=1n)");
    let own = cards("N1 b o dm\n.model dm dio");
    let want = tran("diode", source, &built_in, Engine::Checked);
    // (A model that depends on the time has to be evaluated in every step.)
    let timed = source.replace("begin", "begin I(a, c) <+ 1f * sin(1M * $abstime);");
    for (test, source) in [("diode", source), ("timed_diode", &timed)] {
        for engine in [Engine::Checked, Engine::Fast] {
            let got = tran(test, source, &own, engine);
            assert!(
                got.time.len() < 2 * want.time.len(),
                "{} steps",
                got.time.len()
            );
            for k in 0..300 {
                let t = f64::from(k) * 1e-9;
                near(at(&got, "o", t), at(&want, "o", t), 1e-3);
            }
        }
    }
}

/// A resistor's own parameters: an instance's, in any case, and `m` and `temp`.
#[test]
fn parameters_of_an_instance() {
    let source = "module res(p, n); inout p, n; electrical p, n;\n\
        parameter real R = 1k from (0:inf); (* type = \"instance\" *) parameter real w = 1;\n\
        analog I(p, n) <+ w * V(p, n) / R * ($temperature / 300.15); endmodule";
    let run = |card: &str| {
        let cards = format!("V1 a 0 1\nR1 a b 1k\nN1 b 0 rm {card}\n.model rm res(r=2k)\n.op");
        op("instance", source, &cards, "b")
    };
    near(run(""), 2.0 / 3.0, 1e-9);
    near(run("W=2"), 0.5, 1e-9);
    near(run("m=2"), 0.5, 1e-9);
    near(run("w=2 m=2"), 1.0 / 3.0, 1e-9);
    near(run(&format!("temp={}", 2.0 * 300.15 - 273.15)), 0.5, 1e-9);
    near(run("dtemp=300.15"), 0.5, 1e-9);
}

/// The language checks a parameter's range where it is given, not its default.
#[test]
fn a_default_can_be_out_of_range() {
    let source = "module res(p, n); inout p, n; electrical p, n;\n\
        parameter real r = 0 from (0:inf); parameter real g = 0 from (0:inf);\n\
        analog I(p, n) <+ V(p, n) / r + g * V(p, n); endmodule";
    let cards =
        |given: &str| format!("V1 a 0 1\nR1 a b 1k\nN1 b 0 rm\n.model rm res({given})\n.op");
    near(op("range", source, &cards("r=1k"), "b"), 0.5, 1e-9);
    let e = results("range", source, &cards("r=1k g=0"), Engine::Checked).unwrap_err();
    assert!(e.contains("parameter g is out of the range"), "{e}");
}

/// What one module of a file can't do is no reason to refuse another.
#[test]
fn a_file_can_have_modules_that_are_not_supported() {
    let source = "module res(p); inout p; electrical p; analog I(p) <+ V(p) * 1m; endmodule\n\
        module ev(p); inout p; electrical p; real x;\n\
        analog begin @(cross(V(p))) x = 1; I(p) <+ x; end endmodule\n\
        module arr(p); inout p; electrical p; real x[0:1];\n\
        analog begin if (V(p) > 0) x[1] = 1; I(p) <+ x[1]; end endmodule";
    let cards = |kind: &str| format!("V1 a 0 1\nR1 a b 1k\nN1 b m\n.model m {kind}\n.op");
    near(op("modules", source, &cards("res"), "b"), 0.5, 1e-9);
    for (kind, why) in [("ev", "cross"), ("arr", "the array x")] {
        let e = results("modules", source, &cards(kind), Engine::Checked).unwrap_err();
        assert!(e.contains(why), "{e}");
    }
}

/// A transfer function of high order, whose states differ by many powers of ten.
#[test]
fn a_transfer_function_of_order_ten() {
    let factors = |w: f64| {
        (0..10)
            .map(|k| format!("-{w}*pow(10, 0.3*{k}), 0"))
            .collect::<Vec<_>>()
    };
    let source = format!(
        "module hf(p, o); inout p, o; electrical p, o;\n\
         analog V(o) <+ laplace_zp(V(p), '{{{}}}, '{{{}}}); endmodule",
        factors(1e6).join(", "),
        factors(2e6).join(", ")
    );
    let cards = "V1 a 0 PULSE(0 1 1n 1n 1n 1) AC 1\nN1 a o m\n.model m hf";
    let r = ac("order", &source, &format!("{cards}\n.ac dec 1 10 1g"));
    let zeros = |w: f64, f: f64| {
        let of = |k: i32| {
            num_complex::Complex64::new(
                1.0,
                2.0 * std::f64::consts::PI * f / (w * 10f64.powf(0.3 * f64::from(k))),
            )
        };
        (0..10).map(of).product::<num_complex::Complex64>()
    };
    for (f, v) in r.freq.iter().zip(&r.voltages["o"]) {
        let want = zeros(1e6, *f) / zeros(2e6, *f);
        assert!(
            (v - want).norm() < 1e-6 * want.norm(),
            "{f}: {v} not {want}"
        );
    }
    // The response to the edge, by partial fractions.
    let w = tran(
        "order",
        &source,
        &format!("{cards}\n.tran 0.1n 10u"),
        Engine::Checked,
    );
    let root = |w: f64, k: i32| w * 10f64.powf(0.3 * f64::from(k));
    let edge = 1e-9;
    for t in [1e-9, 3e-9, 30e-9, 300e-9, 3e-6] {
        let part = |k: i32| {
            let p = root(2e6, k);
            let zeros: f64 = (0..10).map(|j| 1.0 - p / root(1e6, j)).product();
            let others = (0..10).filter(|j| *j != k);
            let poles: f64 = others.map(|j| 1.0 - p / root(2e6, j)).product();
            let ramp = ((p * edge).exp() - 1.0) / (p * edge);
            zeros / poles * ramp * (-p * t).exp()
        };
        let want = 1.0 - (0..10).map(part).sum::<f64>();
        near(at(&w, "o", 1e-9 + t), want, 1e-3 * 1024.0);
    }
}

/// A current that switches on into a large capacitor without a charge.
#[test]
fn a_large_capacitor_starts_to_charge() {
    let source = "module charger(p, h); inout p, h; electrical p, h;\n\
        analog begin\n\
        I(h) <+ 10u * ddt(V(h));\n\
        if ($abstime > 50u) I(h, p) <+ V(h, p); else I(h) <+ 1p * V(h);\n\
        end endmodule";
    let cards = "V1 a 0 1\nN1 a h m\n.model m charger\n.tran 1u 100u";
    for engine in [Engine::Checked, Engine::Fast] {
        let w = tran("large", source, cards, engine);
        near(at(&w, "h", 49e-6), 0.0, 1e-9);
        near(at(&w, "h", 60e-6), 1.0 - (-1.0_f64).exp(), 1e-3);
    }
}

/// An amplifier that sets its output to whatever makes its input 0.
#[test]
fn an_ideal_amplifier_is_an_indirect_assignment() {
    let source = "module amp(o, p, n); inout o, p, n; electrical o, p, n;\n\
        analog V(o): V(p, n) == 0; endmodule";
    let cards = "V1 a 0 DC 0.5 AC 1\nR1 a m 1k\nR2 m o 4k\nC1 m o 1n\nN1 o 0 m amp1\n\
        .model amp1 amp";
    near(
        op("ideal", source, &format!("{cards}\n.op"), "o"),
        -2.0,
        1e-9,
    );
    let r = ac("ideal", source, &format!("{cards}\n.ac dec 1 1k 1meg"));
    for (f, v) in r.freq.iter().zip(&r.voltages["o"]) {
        let pole = num_complex::Complex64::new(1.0, 2.0 * std::f64::consts::PI * f * 4e-6);
        assert!((v + 4.0 / pole).norm() < 1e-9, "{f}: {v}");
    }
}

/// A mass on a spring, whose position and speed are given by equations. The
/// compiler loses the noise in one, so `.noise` must refuse it.
#[test]
fn a_resonator_is_two_indirect_assignments() {
    let model = |noise: &str| {
        format!(
            "module beam(f, x); inout f, x; electrical f, x; electrical v;\n\
             parameter real w = 1 from (0:inf); parameter real q = 1 from (0:inf);\n\
             analog begin\n\
             V(x): ddt(V(x)) == w * V(v);\n\
             V(v): ddt(V(v)) == w * (V(f) - V(x) - V(v) / q{noise});\n\
             end endmodule"
        )
    };
    let (w, q) = (2.0 * std::f64::consts::PI * 1e6, 100.0);
    let cards =
        format!("V1 f 0 DC 0 AC 1 PULSE(0 1 0 1n 1n 1)\nN1 f x m\n.model m beam(w={w:e} q={q})");
    let r = ac(
        "beam",
        &model(""),
        &format!("{cards}\n.ac lin 201 0.99meg 1.01meg"),
    );
    for (f, v) in r.freq.iter().zip(&r.voltages["x"]) {
        let s = f / 1e6;
        let want = 1.0 / num_complex::Complex64::new(1.0 - s * s, s / q);
        assert!(
            (v - want).norm() < 1e-6 * want.norm(),
            "{f}: {v} not {want}"
        );
    }
    // It rings around 1, and has lost little after five periods.
    let t = tran(
        "beam",
        &model(""),
        &format!("{cards}\n.tran 5n 5u"),
        Engine::Checked,
    );
    let damping = w / (2.0 * q);
    for time in [0.5e-6, 1e-6, 2.5e-6, 4.5e-6] {
        // The middle of the source's edge is at 0.5 ns.
        let since = time - 0.5e-9;
        let rings = w * (1.0 - 0.25 / (q * q)).sqrt() * since;
        let want = 1.0 - (-damping * since).exp() * (rings.cos() + rings.sin() / (2.0 * q));
        near(at(&t, "x", time), want, 0.02);
    }
    let noisy = model(" + white_noise(1)");
    let e = results(
        "beam",
        &noisy,
        &format!("{cards}\n.noise v(x) V1 lin 1 1meg 1meg"),
        Engine::Checked,
    );
    let e = e.unwrap_err();
    assert!(e.contains("the noise of n1 is not supported"), "{e}");
}
