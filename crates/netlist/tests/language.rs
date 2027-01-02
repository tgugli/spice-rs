//! The netlist language: parameters, functions, subcircuits, comments and
//! included files. Where a comment gives ngspice's answer, it was observed
//! by running ngspice-47 on the same cards.

use spice_netlist::expr::Expr;
use spice_netlist::measure::{Level, Measurement, Occurrence};
use spice_netlist::{parse, parse_file, Analysis, Netlist, ParseError, TranFunction};
use std::path::{Path, PathBuf};

fn read(body: &str) -> Result<Netlist, ParseError> {
    parse(&format!("title\n{body}\n.end\n"))
}

/// The value of element `name`: its first value, or its DC value.
fn value(n: &Netlist, name: &str) -> f64 {
    let e = n.element(name);
    let card = &e.unwrap_or_else(|| panic!("no {name} in {n:?}")).card;
    match &card.source {
        Some(s) => s.dc.unwrap(),
        None => card.values[0],
    }
}

/// `body`'s value of `name`.
fn get(body: &str, name: &str) -> f64 {
    value(&read(body).unwrap_or_else(|e| panic!("{body}: {e}")), name)
}

fn expression(e: &str) -> Result<f64, ParseError> {
    read(&format!("R1 a 0 {{{e}}}")).map(|n| value(&n, "r1"))
}

/// `body` is refused on line `line` (the title is line 1) with a message
/// that contains `message`.
fn refused(body: &str, line: usize, message: &str) {
    match read(body) {
        Ok(n) => panic!("accepted:\n{body}\n{n:?}"),
        Err(e) => assert!(
            e.line == line && e.message.contains(message),
            "{body}\ngave: {e}"
        ),
    }
}

// -------------------------------------------------------------- parameters

#[test]
fn expressions_give_ngspices_values() {
    for (e, want) in [
        ("4.7k", 4700.0),
        ("log(100)", 100f64.ln()),
        ("ln(100)", 100f64.ln()),
        ("log10(100)", 2.0),
        ("-2^2", -4.0),
        ("2^3^2", 64.0),
        ("2**-1", 0.5),
        ("(2^-3)^2", 1.0 / 64.0),
        ("2^(-(3^2))", 1.0 / 512.0),
        ("-3^2 + 1", -8.0),
        ("2*(-3^2)", -18.0),
        ("2^-1", 0.5),
        ("3*(-abs(-2))", -6.0),
        ("1 ? -4 : 2", -4.0),
        ("--2", 2.0),
        ("1--2", 3.0),
        ("max(-9, -3^2)", -9.0),
        ("2*-3*2^2", -24.0),
        ("!(1^0)", 0.0),
        ("(-2)^2", 4.0),
        ("pow(-2, 3)", -8.0),
        ("2-3-4", -5.0),
        ("16/4/2", 2.0),
        ("2*-3", -6.0),
        ("int(-2.7)", -2.0),
        ("nint(2.5)", 2.0),
        ("sgn(-3)", -1.0),
        ("3 >= 3 ? 10 : 20", 10.0),
        ("1 && 0", 0.0),
    ] {
        let got = expression(e).unwrap();
        assert!((got - want).abs() <= 1e-15 * want.abs(), "{e}: {got}");
    }
    // All comparisons bind equally, unlike in a behavioral source.
    for (e, want) in [
        ("0.5 != 0 > 5", 0.0),
        ("2 == 1 < 2", 1.0),
        ("3 > 2 == 2 > 1", 0.0),
    ] {
        assert_eq!(expression(e).unwrap(), want, "{e}");
    }
    let c = ".func c(x) {2 == x < 2}\nR1 a 0 {c(1)}";
    assert_eq!(get(c, "r1"), 1.0);
    // Only the chosen side of ?: has to have a value.
    assert_eq!(expression("0 > 1 ? 1/0 : 5").unwrap(), 5.0);
}

#[test]
fn expressions_without_one_clear_value_are_refused() {
    for (e, message) in [
        // ngspice gives 8 and 1.41, dropping the base's sign.
        ("(-2)^3", "ambiguous"),
        ("(-2)**0.5", "ambiguous"),
        ("pwr(-2, 3)", "ambiguous"),
        // 1/64 in ngspice, and 2^-9 in its B sources.
        ("2^-3^2", "ambiguous"),
        ("2^-3^2^1", "ambiguous"),
        // 18, 10, -8, 9, -4, 1 and 9 in ngspice.
        ("2*-3^2", "ambiguous"),
        ("1+-3**2", "ambiguous"),
        ("1--3^2", "ambiguous"),
        ("0 ? 2 : -3^2", "ambiguous"),
        ("--2^2", "ambiguous"),
        ("!1^0", "ambiguous"),
        ("+-3^2", "ambiguous"),
        // -6, 3, 6 and 4 in ngspice, and an error.
        ("3*--2", "minus sign after an operator"),
        ("1---2", "minus sign after an operator"),
        ("3+-abs(-2)-1", "minus sign after an operator"),
        ("1 ? -(4) : 2", "minus sign after an operator"),
        ("2^-abs(1)", "minus sign after an operator"),
        // 1e-3 in ngspice, though a plain `1mil` is 25.4e-6 there too.
        ("1mil", "1mil is ambiguous"),
        ("2*10MIL", "10MIL is ambiguous"),
        ("pow(-2, 0.5)", "NaN"),
        ("1/0", "inf"),
        ("1/(1/0)", "inf"),
        ("sqrt(-4)", "NaN"),
        ("x + 1", "\"x\" is not defined"),
        ("time", "time"),
        ("v(a)", "v()"),
        // A random draw in ngspice.
        ("limit(5, 1)", "not supported"),
        ("agauss(1, 2, 3)", "not supported"),
        ("1 +", "expected a value"),
        ("", "expected a value"),
    ] {
        let got = expression(e).unwrap_err();
        assert!(got.line == 2 && got.message.contains(message), "{e}: {got}");
    }
}

#[test]
fn parameters_can_come_in_any_order_and_form() {
    for (body, want) in [
        ("R1 a 0 {j}\n.param j={k*2}\n.param k=3", 6.0),
        (".param k=2 j={k*3 + 1} m = 4\nR1 a 0 {j}", 7.0),
        (".param k=2 j='k*3 + 1' m = 4\nR1 a 0 {j}", 7.0),
        (".param k=2\n.param j = k*3 + 1\nR1 a 0 {j}", 7.0),
        (".param k=2, j='k*3'\nR1 a 0 'j'", 6.0),
        (".param K=2\n+ J={k == 2 ? 5 : 6}\nR1 a 0 {j}", 5.0),
        // The last value given is the one used everywhere.
        (".param k=2\n.param j={k}\n.param k=3\nR1 a 0 {j}", 3.0),
        // A parameter hides a constant of the same name.
        (".param e=3\nR1 a 0 {e}", 3.0),
    ] {
        assert_eq!(get(body, "r1"), want, "{body}");
    }
}

#[test]
fn values_are_exact() {
    // Substituting a value doesn't round it.
    let n = read(".param a={1/3} b=4.7k\nR1 x 0 {a}\nR2 x 0 {b}").unwrap();
    assert_eq!(value(&n, "r1"), 1.0 / 3.0);
    assert_eq!(value(&n, "r2"), 4700.0);
}

#[test]
fn expressions_work_on_every_kind_of_card() {
    let n = read(
        ".param v=2 t=1m w=5u g=1n\nV1 a 0 DC {v} AC {v/2} PULSE(0 {v} {t})\n\
         M1 a b 0 0 nm W=w L={2*w}\n.model nm NMOS(VTO={v/4} KP=g)\n\
         .tran {t/100} {t}\n.options gmin={g}",
    )
    .unwrap();
    let source = n.element("v1").unwrap().card.source.clone().unwrap();
    assert_eq!(source.ac.unwrap().magnitude, 1.0);
    let params = &n.element("m1").unwrap().card.params;
    assert_eq!(params, &[("w".into(), 5e-6), ("l".into(), 1e-5)]);
    let model = &n.models["nm"].params;
    assert_eq!(model, &[("vto".into(), 0.5), ("kp".into(), 1e-9)]);
    assert_eq!(n.options["gmin"], spice_netlist::OptionValue::Number(1e-9));
}

#[test]
fn parameter_errors() {
    refused(".param a={b} b={a}\nR1 x 0 1", 2, "depends on itself");
    // Even when nothing uses it.
    refused(".param a={nope}\nR1 x 0 1", 2, "\"nope\" is not defined");
    refused(".param a=1 a=2\nR1 x 0 1", 2, "given twice");
    refused(".param a=\nR1 x 0 1", 2, "a: expected a value");
    refused(".param a\nR1 x 0 1", 2, "name=value");
    refused(".param 2a=1\nR1 x 0 1", 2, "not a parameter name");
    refused(".param a=1 b\nR1 x 0 1", 2, "after the expression");
    // ngspice ends each of these values at its first space.
    let spaced = "ends the value at its first space";
    refused(".param k=2 *3 j=4", 2, spaced);
    refused(".param k = 2 > 1 ? 5 : 6 j=3", 2, spaced);
    refused(".param j=1 k=2 + 3", 2, spaced);
    refused(".param j=1\n+ k=2 + 3", 2, spaced);
    refused(".subckt s p b = 3 * 2 a = 2\n.ends", 2, spaced);
    refused(".subckt s p b=1\n.ends\nX1 o s b = 3 * 2", 4, spaced);
    // And these where the braces or quotes close, giving 2, or refuses them.
    for value in ["{2}+3", "'2'+3", "2+{3}", "{2}+{3}", "'2'+'3'"] {
        let closed = "where its braces or quotes close";
        refused(&format!(".param b={value}"), 2, closed);
        refused(
            &format!(".subckt s p b=1\n.ends\nX1 o s b={value}"),
            4,
            closed,
        );
    }
    assert_eq!(get(".param b=(2)+3 c={2*{1}+3}\nR1 a 0 {b+c}", "r1"), 10.0);
    // A bare name is a value only after `name=`. ngspice reads this one as
    // a model name.
    refused(".param k=2\nR1 x 0 k", 3, "invalid number");
    // Not 2k: ngspice refuses it too.
    refused(".param r=2\nR1 x 0 {r}k", 3, "stand on its own");
    refused(".param r=2\nR1 x 0 {r", 3, "missing its partner");
}

// --------------------------------------------------------------- functions

#[test]
fn functions_call_functions() {
    for (body, want) in [
        (".func f(x) {x*2}\nR1 a 0 {f(3)}", 6.0),
        (".func f(x)='x*2'\nR1 a 0 {f(3)}", 6.0),
        (".func f(x) = {x*2}\nR1 a 0 {f(3)}", 6.0),
        (".func f(x) x*2 + 1\nR1 a 0 {f(3)}", 7.0),
        (".func f() {4}\nR1 a 0 {f()}", 4.0),
        (
            ".func f(x, y) {x/y}\n.func g(y) {f(y, 2)}\nR1 a 0 {g(f(8, 1))}",
            4.0,
        ),
        (".param k=5\n.func f(x) {k*x}\nR1 a 0 {f(2)}", 10.0),
        // An argument hides a parameter.
        (".param x=5\n.func f(x) {x}\nR1 a 0 {f(2)}", 2.0),
    ] {
        assert_eq!(get(body, "r1"), want, "{body}");
    }
}

#[test]
fn function_errors() {
    refused(".func f(x) {f(x)}\nR1 a 0 {f(1)}", 3, "calls itself");
    refused(".func f(x) {x}\nR1 a 0 {f(1, 2)}", 3, "takes 1 arguments");
    refused(".func f(x) {y}\nR1 a 0 {f(1)}", 3, "\"y\" is not defined");
    refused(".func f(x) {x}\n.func f(x) {2*x}", 3, "defined twice");
    refused(".func f(x, x) {x}", 2, "given twice");
    refused(".func f {x}", 2, ".func takes");
    refused(".func v(x) {x}", 2, "can't be called v");
    // f's body has a different value in a parameter in ngspice (18, not -18).
    let f = ".func f(x) {2*-x^2}";
    refused(&format!("{f}\nR1 a 0 {{f(3)}}"), 3, "f(): a minus sign");
    // x in f is the parameter where f is defined, and g's argument where g
    // calls it. ngspice expands f there and gives 9, not 21.
    refused(
        ".param x=7\n.func f(y) {x*y}\n.func g(x) {f(x)}\nR1 a 0 {g(3)}",
        5,
        "ambiguous",
    );
}

/// More than the stack could take is an error, not a crash.
#[test]
fn long_chains_are_refused() {
    let chain = |n: usize| {
        let mut deck = String::from(".param p0=1\n");
        for k in 1..=n {
            deck += &format!(".param p{k}={{p{}+1}}\n", k - 1);
        }
        deck + &format!("R1 a 0 {{p{n}}}")
    };
    assert_eq!(get(&chain(400), "r1"), 401.0);
    let e = read(&chain(9999)).unwrap_err();
    assert!(e.message.contains("more than 1000 levels deep"), "{e}");
    assert!(e.message.len() < 200, "{e}");
    // So is nesting inside each value, on either side of an operator.
    let nested = "(1+".repeat(40) + "Q" + &")".repeat(40);
    let long = "Q".to_owned() + &"+1".repeat(500);
    for (value, links) in [(&nested, 300), (&long, 900)] {
        // (They are worked out in alphabetical order, so the deepest first.)
        let mut deck = format!(".param p{links:03}=1\n");
        for k in 0..links {
            let q = format!("p{:03}", k + 1);
            deck += &format!(".param p{k:03}={{{}}}\n", value.replace('Q', &q));
        }
        let e = read(&deck).unwrap_err();
        assert!(e.message.contains("levels deep"), "{e}");
    }
    let sum = "1+".repeat(20000) + "1";
    assert_eq!(get(&format!("R1 a 0 {{{sum}}}"), "r1"), 20001.0);
}

// ------------------------------------------------------------- subcircuits

#[test]
fn subcircuits_are_flattened_with_ngspices_names() {
    let n = read(
        ".global vdd\n.subckt inner p\nR1 p m 1\nV1 m vdd 0\nF1 p 0 V1 2\n\
         D1 m 0 dd\n.model dd D(IS=2n)\n.ends\n\
         .subckt outer a b\nX2 a inner\nR1 a b 3\nD1 b 0 dd\n.ends outer\n\
         .model dd D(IS=1n)\nX1 in gnd outer\nR1 in vdd 1",
    )
    .unwrap();
    let names: Vec<_> = n.elements.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "r.x1.x2.r1",
            "v.x1.x2.v1",
            "f.x1.x2.f1",
            "d.x1.x2.d1",
            "r.x1.r1",
            "d.x1.d1",
            "r1"
        ]
    );
    let nodes = |name: &str| n.element(name).unwrap().card.nodes.join(" ");
    assert_eq!(nodes("r.x1.x2.r1"), "in x1.x2.m");
    assert_eq!(nodes("v.x1.x2.v1"), "x1.x2.m vdd");
    assert_eq!(nodes("r.x1.r1"), "in 0");
    let f = &n.element("f.x1.x2.f1").unwrap().card;
    assert_eq!(f.refs, ["v.x1.x2.v1"]);
    // Each diode has the model visible where it is written.
    let model = |name: &str| n.element(name).unwrap().card.model.clone().unwrap();
    assert_eq!(model("d.x1.x2.d1"), "x1.x2:dd");
    assert_eq!(model("d.x1.d1"), "dd");
    assert_eq!(n.models["x1.x2:dd"].params[0].1, 2e-9);
    assert_eq!(n.elements[0].letter(), 'r');
}

#[test]
fn subcircuit_parameters() {
    let sub = ".subckt s p params: a=1 b={a*2}\nR1 p 0 {b}\n.ends\n";
    for (x, want) in [
        ("X1 q s", 2.0),
        ("X1 q s a=5", 10.0),
        ("X1 q s params: a=5", 10.0),
        ("X1 q s PARAMS: b = 7", 7.0),
        // An override is worked out where the instance is.
        (".param a=3\nX1 q s a={a+1}", 8.0),
        (".param g=3\nX1 q s a=g*2 b=g", 3.0),
    ] {
        assert_eq!(get(&format!("{sub}{x}"), "r.x1.r1"), want, "{x}");
    }
    for (body, want) in [
        // Without `params:`, and a local parameter from it.
        (
            ".subckt s p a=1\n.param k={a*10}\nR1 p 0 {k}\n.ends\nX1 q s a=3",
            30.0,
        ),
        // A local parameter hides the netlist's.
        (
            ".param k=2\n.subckt s p\n.param k=9\nR1 p 0 {k}\n.ends\nX1 q s",
            9.0,
        ),
        // The netlist's parameters and functions are visible inside.
        (
            ".param k=2\n.func f(x) {k*x}\n.subckt s p\nR1 p 0 {f(k)}\n.ends\nX1 q s",
            4.0,
        ),
    ] {
        assert_eq!(get(body, "r.x1.r1"), want, "{body}");
    }
}

#[test]
fn a_local_model_takes_each_instances_parameters() {
    let n = read(".subckt s p i=1n\nD1 p 0 dd\n.model dd D(IS={i})\n.ends\nX1 q s\nX2 q s i=4n")
        .unwrap();
    assert_eq!(n.models["x1:dd"].params[0].1, 1e-9);
    assert_eq!(n.models["x2:dd"].params[0].1, 4e-9);
}

#[test]
fn subcircuits_can_be_defined_inside_subcircuits() {
    let inner = ".subckt z p\nR1 p 0 3\n.ends\n";
    let w = format!(".subckt w o\n{inner}X1 o z\n.ends\n");
    assert_eq!(get(&format!("{w}X1 q w"), "r.x1.x1.r1"), 3.0);
    // The inner definition hides an outer one, and isn't visible outside.
    let outer = ".subckt z p\nR1 p 0 7\n.ends\n";
    let n = read(&format!("{outer}{w}X1 q w\nX2 q z")).unwrap();
    assert_eq!((value(&n, "r.x1.x1.r1"), value(&n, "r.x2.r1")), (3.0, 7.0));
    refused(&format!("{w}X2 q z"), 8, "no subcircuit named z");
}

#[test]
fn a_parameter_that_depends_on_who_asks_is_refused() {
    let s = ".subckt s p\nR1 p 0 {k}\n.ends\n";
    // ngspice gives 5 for both: s sees w's k.
    refused(
        &format!(".param k=2\n{s}.subckt w p k=5\nX1 p s\n.ends\nX1 q w"),
        4,
        "k is ambiguous",
    );
    refused(
        &format!("{s}.subckt w p k=5\nX1 p s\n.ends\nX1 q w"),
        3,
        "\"k\" is not defined here (it is a parameter of x1",
    );
    // The same value either way is no problem.
    let same = format!(".param k=2\n{s}.subckt w p k=2\nX1 p s\n.ends\nX1 q w");
    assert_eq!(get(&same, "r.x1.x1.r1"), 2.0);
    // Nor is a parameter of its own.
    let own = ".param k=2\n.subckt s p k=1\nR1 p 0 {k}\n.ends\n\
               .subckt w p k=5\nX1 p s k={k+1}\n.ends\nX1 q w";
    assert_eq!(get(own, "r.x1.x1.r1"), 6.0);
    // An instance's value that uses another of the subcircuit's names: 1, 10,
    // 2, 8 and 2 in ngspice.
    let s = ".param a=3\n.func f(x) {a*x}\n.subckt s p a=1 b=1\n.param k={2*b}\n\
             R1 p 0 {b}\n.ends\n";
    for x in ["b={a}", "b={a} a=10", "b={2*a}", "b={f(2)}"] {
        refused(&format!("{s}X1 q s {x}"), 8, "b: a is ambiguous");
    }
    refused(&format!(".param k=5\n{s}X1 q s b={{k}}"), 9, "b: k is");
    // Its own name is the caller's, and equal values are no problem.
    assert_eq!(get(&format!("{s}X1 q s b={{a}} a=3"), "r.x1.r1"), 3.0);
    let own = s.replace("a=3", "b=3").replace("{a*x}", "{x}");
    assert_eq!(get(&format!("{own}X1 q s b={{b*2}}"), "r.x1.r1"), 6.0);
    assert_eq!(get(&format!("{own}X1 q s b=b"), "r.x1.r1"), 3.0);
    // Functions are looked up where they are written, in ngspice too.
    let f = ".func f(x) {5*x}\n.subckt s p\nR1 p 0 {f(1)}\n.ends\n\
             .subckt w p\n.func f(x) {7*x}\nX1 p s\n.ends\nX1 q w";
    assert_eq!(get(f, "r.x1.x1.r1"), 5.0);
    // A function the subcircuit calls, likewise (ngspice gives 5).
    refused(
        ".param k=2\n.func f(x) {k*x}\n.subckt w p k=5\nR1 p 0 {f(1)}\n.ends\nX1 q w",
        5,
        "ambiguous in f()",
    );
}

#[test]
fn subcircuit_errors() {
    let s = ".subckt s a b\nR1 a b 1\n.ends\n";
    let with = |rest: &str| format!("{s}{rest}");
    refused(&with("X1 q s"), 5, "has 2 ports, found 1");
    refused(&with("X1 q r t s"), 5, "has 2 ports, found 3");
    // ngspice ignores this one.
    refused(&with("X1 q r s w=2"), 5, "no parameter w");
    refused(&with("X1 q r nope"), 5, "no subcircuit named nope");
    refused(&with("X1 q r s\nX1 q r s"), 3, "r.x1.r1 is defined twice");
    refused(&with(s), 5, "already defined on line 2");
    refused(".subckt s a\nR1 a 0 1", 2, "missing its .ends");
    refused(".subckt s a\nR1 a 0 1\n.ends t", 4, "ends subcircuit s");
    refused("R1 a 0 1\n.ends", 3, ".ends without .subckt");
    refused(".subckt s a 0\n.ends", 2, "ground can't be a port");
    refused(".subckt s a a\n.ends", 2, "port a given twice");
    refused(
        ".subckt s a\n.op\n.ends",
        3,
        "not supported in a subcircuit",
    );
    refused(".global vv\n.subckt s vv\n.ends", 3, "also a .global node");
    refused(".subckt s a p=1\n.param p=2\n.ends", 3, "defined twice");
    refused(".subckt s a\nX1 a s\n.ends\nX1 q s", 3, "contains itself");
    refused(
        ".subckt s a\nX1 a t\n.ends\n.subckt t a\nX1 a s\n.ends\nX1 q s",
        6,
        "contains itself",
    );
    // An error inside names the instance.
    refused(".subckt s a\nR1 a 0 {k}\n.ends\nX7 q s", 3, "(in x7)");
    refused(
        ".subckt s a\nD1 a 0 dd\n.ends\nX7 q s",
        3,
        "no .model named dd",
    );
}

#[test]
fn behavioral_sources_follow_their_own_rules() {
    // ngspice-47 gives these values, and others in parameter expressions.
    for (e, want) in [
        ("2*-3^2", -18.0),
        ("2*{2*-3^2}", -36.0),
        ("(-2)^3", -8.0),
        ("m^3", -8.0),
        ("pwr(-2, 3)", -8.0),
        ("2^-3^2", 1.0 / 512.0),
        ("2^-(3^2)", 1.0 / 512.0),
        ("1mil", 25.4e-6),
        ("e", std::f64::consts::E),
        ("{pi}", std::f64::consts::PI),
        ("f(3)", -18.0),
        ("0.5 != 0 > 5", 1.0),
        ("{2 == 1 < 2}", 0.0),
        ("c(1)", 0.0),
        ("g(1)", std::f64::consts::E),
        // An argument still hides them.
        ("h(7)", 7.0),
    ] {
        let n = read(&format!(
            ".param m=-2 e=5 pi=7\n.func f(x) {{2*-x^2}}\n.func g(x) {{x*e}}\n\
             .func h(e) {{e}}\n.func c(x) {{2 == x < 2}}\nB1 a 0 V = {e}"
        ));
        let n = n.unwrap_or_else(|m| panic!("{e}: {m}"));
        let b = n.element("b1").unwrap().card.behavior.clone().unwrap();
        let Expr::Num(got) = b.expr else {
            panic!("{e}: {b:?}")
        };
        assert!((got - want).abs() <= 1e-15 * want.abs(), "{e}: {got}");
    }
    let n = read(".param time=9\nB1 a 0 V = time").unwrap();
    let b = n.element("b1").unwrap().card.behavior.clone().unwrap();
    assert_eq!(b.expr, Expr::Name("time".into()));
    refused(
        ".param temper=5\nB1 a 0 V = temper",
        3,
        "\"temper\" is not supported",
    );
}

#[test]
fn behavioral_sources_take_parameters_and_are_renamed() {
    let n = read(
        ".param g=3\n.func sq(x) {x*x}\n.global vv\nR0 vv 0 1\n\
         .subckt s a b k=2\nV1 a m 0\nR1 m b 1\n\
         B1 b 0 I = k*g*sq(v(a, m)) + i(V1)*v(vv)*2*{k} + time\n\
         E1 e 0 TABLE {k*v(m)} = ({-k}, 0) ({k}, '2*k')\n\
         G1 e 0 POLY(1) m 0 0 {k}\nF1 e 0 POLY(1) V1 0 {k/4}\nH1 h 0 V1 {k}\n.ends\nX1 in out s k=4",
    )
    .unwrap();
    for (name, want) in [
        (
            "b.x1.b1",
            "4*3*(v(in, x1.m)*v(in, x1.m)) + i(v.x1.v1)*v(vv)*2*4 + time",
        ),
        ("g.x1.g1", "4*v(x1.m, 0)"),
        ("f.x1.f1", "1*i(v.x1.v1)"),
    ] {
        // Constant parts are worked out in both.
        let got = &n
            .element(name)
            .unwrap()
            .card
            .behavior
            .as_ref()
            .unwrap()
            .expr;
        let want = Expr::parse(&want.replace("4*3", "12")).unwrap();
        assert_eq!(*got, want, "{name}");
    }
    match &n
        .element("e.x1.e1")
        .unwrap()
        .card
        .behavior
        .as_ref()
        .unwrap()
        .expr
    {
        Expr::Table(e, points) => {
            assert_eq!(**e, Expr::parse("4*v(x1.m)").unwrap());
            assert_eq!(*points, [(-4.0, 0.0), (4.0, 8.0)]);
        }
        e => panic!("{e:?}"),
    }
    assert_eq!(value(&n, "h.x1.h1"), 4.0);
    refused("R1 a 0 1\nB1 a 0 V = 2*nope", 3, "\"nope\" is not defined");
    refused(
        ".subckt s a\nB1 a 0 V = v(out)\n.ends\nR1 out 0 1\nX1 q s",
        3,
        "no element connects to node x1.out",
    );
}

// ---------------------------------------------------------------- comments

#[test]
fn inline_comments() {
    for tail in ["; c", ";c", " $ c", " $c", " // c", "//c", " $", ",$ c"] {
        let n = read(&format!("R1 a 0 1k{tail}\nR2 a 0 2")).unwrap();
        assert_eq!(n.elements.len(), 2, "{tail:?}");
        assert_eq!(value(&n, "r1"), 1e3, "{tail:?}");
    }
    let n = read("R1 a 0 ; first\n* between\n; and this\n+ 1k $ last\n$ whole line").unwrap();
    assert_eq!(value(&n, "r1"), 1e3);
    // A `$` inside a word is part of it.
    let n = read("R1 n$1 0 1k").unwrap();
    assert_eq!(n.elements[0].card.nodes[0], "n$1");
    // The title is not a card, whatever it holds.
    assert_eq!(parse("a ; b $ c\nR1 a 0 1\n").unwrap().title, "a ; b $ c");
}

// ------------------------------------------------------------------- files

/// A directory of files, removed on drop.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str, files: &[(&str, &str)]) -> Dir {
        let id = std::process::id();
        let dir = Dir(std::env::temp_dir().join(format!("spice-netlist-{id}-{name}")));
        for (file, text) in files {
            let path = dir.0.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        dir
    }

    /// Parse a netlist in this directory with `body`.
    fn read(&self, body: &str) -> Result<Netlist, ParseError> {
        let path = self.0.join("main.cir");
        std::fs::write(&path, format!("title\n{body}\n.end\n")).unwrap();
        parse_file(&path)
    }

    fn refused(&self, body: &str, line: usize, message: &str) {
        let e = self.read(body).expect_err(body);
        assert!(
            e.line == line && e.message.contains(message),
            "{body}\ngave: {e}"
        );
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn includes_are_relative_to_the_file_they_are_in() {
    let d = Dir::new(
        "include",
        &[
            // An included file has no title line.
            ("sub/one.inc", "R1 a 0 1\n.include deep/two.inc\n"),
            ("sub/deep/two.inc", "* c\n\nR2 a 0 2\nR3 a 0 bad\n"),
            ("sub/deep/ok.inc", "R2 a 0 2\r\n"),
            ("Two Words.INC", "R1 a 0 1"),
            ("end.inc", "R1 a 0 1\n.end\n"),
            ("loop.inc", ".include loop.inc\n"),
            ("model.inc", "* models\n.model dd D(IS=-1)\n"),
        ],
    );
    let n = d.read(".include sub/deep/ok.inc ; c\nR1 a 0 1").unwrap();
    assert_eq!((value(&n, "r2"), n.elements.len()), (2.0, 2));
    for card in [".include 'Two Words.INC'", ".INC \"Two Words.INC\""] {
        assert_eq!(value(&d.read(card).unwrap(), "r1"), 1.0, "{card}");
    }
    // An error in an included file names it, on the netlist's own line.
    let two = Path::new("sub").join("deep/two.inc");
    d.refused(
        "\n.include sub/one.inc",
        3,
        &format!("{} line 4: ", two.display()),
    );
    d.refused(".include nope.inc", 2, "nope.inc");
    d.refused(".include end.inc", 2, ".end in an included file");
    d.refused(".include loop.inc", 2, "includes itself");
    d.refused(".include", 2, "one file name, found 0");
    d.refused(".include a b", 2, "one file name, found 2");
    // So does an error found later, by a device.
    let n = d.read("R1 a 0 1\n.include model.inc").unwrap();
    let (line, message) = n.place(n.models["dd"].line, "is must be positive".into());
    assert_eq!(line, 3);
    assert!(message.ends_with("model.inc line 2: is must be positive"));
    assert_eq!(n.place(2, "m".into()), (2, "m".into()));
    // Text has no directory to look in.
    refused(".include x.inc", 2, "can't read files");
}

#[test]
fn a_library_gives_only_the_section_asked_for() {
    let d = Dir::new(
        "lib",
        &[
            (
                "a.lib",
                "R0 a 0 bad\n.LIB TT\nR1 a 0 1\n.ENDL tt\n.lib ff\nR1 a 0 2\n\
                 .lib a.lib common\n.endl ff\n.lib common\nR2 a 0 3\n.endl\n",
            ),
            ("open.lib", ".lib tt\nR1 a 0 1\n"),
            ("name.lib", ".lib tt\n.endl ff\n"),
            ("twice.lib", ".lib tt\n.endl\n.lib tt\n.endl\n"),
            ("nested.lib", ".lib tt\n.lib ff\n.endl\n.endl\n"),
            ("self.lib", ".lib tt\n.lib self.lib tt\n.endl\n"),
        ],
    );
    let n = d.read(".lib a.lib tt").unwrap();
    assert_eq!((value(&n, "r1"), n.elements.len()), (1.0, 1));
    // A section can use another one of the same file.
    let n = d.read(".lib 'a.lib' FF").unwrap();
    assert_eq!((value(&n, "r1"), value(&n, "r2")), (2.0, 3.0));
    d.refused(
        ".lib a.lib ss",
        2,
        "has no section ss (it has: tt, ff, common)",
    );
    d.refused(".lib a.lib", 2, "a file name and a section name");
    d.refused(".lib open.lib tt", 2, "missing its .endl");
    d.refused(".lib name.lib tt", 2, ".endl ff ends section tt");
    d.refused(".lib twice.lib tt", 2, "defined twice");
    d.refused(".lib nested.lib tt", 2, "starts before .endl of tt");
    d.refused(".lib self.lib tt", 2, "includes itself");
    d.refused("R1 a 0 1\n.endl", 3, ".endl without .lib");
}

/// The other cards take expressions, and name what is inside an instance.
#[test]
fn cards_reach_into_instances() {
    let sub = ".param v=2\n.subckt div in out\nR1 in mid 1\nR2 mid out 1\n.ends\n\
               V1 a 0 PWL(0 0 {v*1m} {v})\nX1 a 0 div\n";
    let n = read(&format!(
        "{sub}.ic v(x1.mid)={{v/4}}\n.nodeset v(a)={{v}}\n.dc r.x1.r1 1 {{v}} 1 v1 0 {{v}} 1\n\
         .tran 1u 1m\n.meas tran t WHEN v(x1.mid)={{v/4}} RISE={{v}}\n.four {{v*1k}} v(x1.mid)"
    ))
    .unwrap();
    let ic = &n.initial_voltages[0];
    assert_eq!((ic.node.as_str(), ic.volts), ("x1.mid", 0.5));
    let nodeset = &n.nodesets[0];
    assert_eq!((nodeset.node.as_str(), nodeset.volts), ("a", 2.0));
    let Analysis::Dc(sweep) = &n.analyses[0] else {
        panic!("{:?}", n.analyses)
    };
    assert_eq!((sweep.source.as_str(), sweep.stop), ("r.x1.r1", 2.0));
    assert_eq!(sweep.outer.as_ref().unwrap().stop, 2.0);
    let Measurement::When(when) = &n.measures[0].what else {
        panic!("{:?}", n.measures)
    };
    assert_eq!(when.signal.to_string(), "v(x1.mid)");
    assert_eq!(when.level, Level::Value(0.5));
    assert_eq!(when.occurrence, Occurrence::Nth(2));
    assert_eq!(n.fouriers[0].frequency, 2000.0);
    let source = n.element("v1").unwrap().card.source.as_ref().unwrap();
    let Some(TranFunction::Pwl { points, .. }) = &source.tran else {
        panic!("{source:?}")
    };
    assert_eq!(points[..], [(0.0, 0.0), (2e-3, 2.0)]);

    // The small-signal analyses likewise.
    let sub = sub.replace("R2 mid", "V2 mid 0 1\nR2 mid");
    let n = read(&format!(
        "{sub}.tf v(x1.mid) v.x1.v2\n.sens i(v.x1.v2)\n.noise v(x1.mid) v.x1.v2 dec {{v}} 1 {{v}}"
    ));
    assert_eq!(n.unwrap().analyses.len(), 3);
    refused(&format!("{sub}.tf v(mid) v1"), 10, "no node named mid");
    refused(&format!("{sub}.tf v(a) v2"), 10, "no element named v2");
    let sub = sub.replace("V2 mid 0 1\n", "");
    refused(&format!("{sub}.ic v(mid)=1"), 9, "no node named mid");
    refused(&format!("{sub}.dc r1 1 2 1"), 9, "no element named r1");
}

#[test]
fn verilog_a_files_and_their_instances() {
    let d = Dir::new(
        "hdl",
        &[
            ("lib/a.va", ""),
            ("lib/models.inc", ".hdl a.va\n.model rm MyRes(r=1k)\n"),
            ("b//c.va", ""),
        ],
    );
    // Once each, however often it is named, and relative to the file it is in.
    let n = d
        .read(
            ".include lib/models.inc\n.hdl \"lib/a.va\" ; c\n.HDL b//c.va\nN1 a 0 b rm W=2u m = 2",
        )
        .unwrap();
    let names: Vec<_> = n
        .verilog_a
        .iter()
        .map(|f| f.path.file_name().unwrap())
        .collect();
    assert_eq!(names, ["a.va", "c.va"]);
    assert_eq!(n.models["rm"].kind, "myres");
    let card = &n.elements[0].card;
    assert_eq!(card.nodes, ["a", "0", "b"]);
    assert_eq!(card.model.as_deref(), Some("rm"));
    let params = [("w".to_owned(), 2e-6), ("m".to_owned(), 2.0)];
    assert_eq!(card.params, params);
    // In a subcircuit, its nodes and model are the instance's.
    let n = d
        .read(".hdl lib/a.va\n.subckt s p\nN1 p mid rm\n.model rm myres\n.ends\nX1 a s")
        .unwrap();
    assert_eq!(n.elements[0].name, "n.x1.n1");
    assert_eq!(n.elements[0].card.nodes, ["a", "x1.mid"]);

    d.refused("R1 a 0 1\n.hdl none.va", 3, "none.va");
    d.refused(".hdl", 2, ".hdl");
    d.refused("N1 rm", 2, "model name");
    d.refused("N1 a 0 rm\n.model rm myres", 3, "myres");
}
