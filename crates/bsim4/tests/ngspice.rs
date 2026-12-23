//! BSIM4 against ngspice's own, and its derivatives against its values.

use spice_bsim4::Bsim4Model;
use spice_compact::{Card, Compact, Fingers, Geometry, Polarity};
use spice_netlist::{parse, Model};

/// The reference values, and the cards and instances they are for.
const DATA: &str = include_str!("../testdata/bsim4.txt");

fn model(card: &str) -> Model {
    let deck = format!("t\nr1 a 0 1\n.model m {card}\n.end\n");
    let n = parse(&deck).unwrap();
    n.models.into_iter().next().unwrap().1
}

fn read(card: &str) -> Result<Bsim4Model, String> {
    let polarity = match card.starts_with("nmos") {
        true => Polarity::N,
        false => Polarity::P,
    };
    Bsim4Model::read(&model(card), polarity).map_err(|e| e.to_string())
}

/// The geometry of an element line's parameters.
fn geometry(line: &str) -> Geometry {
    // A model card takes any parameter, so it can read these too.
    let m = model(&format!("nmos {line}"));
    let get = |key: &str| m.params.iter().find(|(k, _)| k == key).map(|(_, v)| *v);
    Geometry {
        l: get("l").unwrap(),
        w: get("w").unwrap(),
        ad: get("ad"),
        as_: get("as"),
        pd: get("pd"),
        ps: get("ps"),
        fingers: Fingers {
            nf: get("nf").unwrap_or(1.0),
            min: get("min") == Some(1.0),
            geomod: get("geomod").map(|g| g as u8),
        },
        delvto: get("delvto").unwrap_or(0.0),
        mulu0: get("mulu0").unwrap_or(1.0),
        m: get("m").unwrap_or(1.0),
    }
}

/// Calls `f` with every card of [`DATA`], its transistor, and the numbers of
/// each of its lines.
fn for_each(mut f: impl FnMut(&str, &dyn Compact, &[f64])) {
    let (mut card, mut t) = ("", None);
    for line in DATA.lines().filter(|l| !l.starts_with('#')) {
        if let Some(rest) = line.strip_prefix("model ") {
            let (celsius, rest) = rest.split_once(' ').unwrap();
            let (c, instance) = rest.split_once(" | ").unwrap();
            let m = read(c).unwrap();
            let tnom = m.tnom().unwrap_or(27.0) + 273.15;
            let celsius: f64 = celsius.parse().unwrap();
            let at = m.at(&geometry(instance), celsius + 273.15, tnom, 1e-20);
            (card, t) = (rest, Some(at.unwrap()));
        } else {
            let row: Vec<f64> = line.split(' ').map(|x| x.parse().unwrap()).collect();
            assert_eq!(row.len(), 24);
            f(card, &**t.as_ref().unwrap(), &row);
        }
    }
}

#[test]
fn currents_and_capacitances_match_ngspice() {
    let mut rows = 0;
    for_each(|card, t, row| {
        rows += 1;
        let v = [row[0], row[1], row[2]];
        let (i, q) = (t.currents(v), t.charges(v));
        let check = |what: &str, got: f64, want: f64, tol: f64| {
            assert!(
                (got - want).abs() <= tol,
                "{what} at {v:?}: {got:e}, not {want:e}, of {card}"
            );
        };
        // ngspice's derivatives of the tunnelling and leakage currents, and
        // with LAMBDA, are off by up to a lot (as
        // `derivatives_are_the_slopes_of_the_values` shows, these aren't).
        let slopes = !card.contains("igcmod") && !card.contains("lambda");
        for k in 0..3 {
            let what = ["the gate's", "the drain's", "the bulk's"][k];
            let want = row[3 + k];
            check(
                &format!("{what} current"),
                i[k].v,
                want,
                1e-8 * want.abs() + 1e-19,
            );
            let caps = &row[9 + 6 * k..][..3];
            let largest = caps.iter().fold(0.0_f64, |a, c| a.max(c.abs()));
            for j in 0..3 {
                let (g, c) = (row[6 + 6 * k + j], caps[j]);
                if slopes {
                    let tol = 2e-8 * g.abs() + 1e-15;
                    check(&format!("{what} conductance"), i[k].d[j], g, tol);
                }
                check(&format!("{what} capacitance"), q[k].d[j], c, 1e-8 * largest);
            }
        }
    });
    assert_eq!(rows, 13 * 14);
}

/// At biases away from `vds` = 0, where the capacitances jump.
#[test]
fn derivatives_are_the_slopes_of_the_values() {
    for_each(|card, t, row| {
        if row[1] == 0.0 {
            return;
        }
        // Off the edges between the junctions' formulas.
        let v = [row[0], row[1], row[2] + 0.013];
        for j in 0..3 {
            let h = 1e-5;
            let at = |h: f64| {
                let mut v = v;
                v[j] += h;
                (t.currents(v), t.charges(v))
            };
            let ((i1, q1), (i0, q0), (i, q)) = (at(h), at(-h), at(0.0));
            for k in 0..3 {
                for (what, y1, y0, y) in [("current", i1, i0, i), ("charge", q1, q0, q)] {
                    let slope = (y1[k].v - y0[k].v) / (2.0 * h);
                    let largest = y[k].d.iter().fold(0.0_f64, |a, d| a.max(d.abs()));
                    let rounding = 1e-15 * y[k].v.abs() / h;
                    let tol = 1e-5 * largest + 10.0 * rounding + 1e-19;
                    assert!(
                        (slope - y[k].d[j]).abs() <= tol,
                        "{what} {k} to {j} at {v:?}: {:e}, not {slope:e}, of {card}",
                        y[k].d[j]
                    );
                }
            }
        }
    });
}

#[test]
fn what_isnt_implemented_is_refused() {
    for (card, message) in [
        ("nmos version=4.7", "version 4.7 is not supported"),
        ("nmos capmod=0", "capmod=0 is not supported"),
        ("nmos mobmod=7", "mobmod=7 is not supported"),
        ("nmos rdsmod=1", "rdsmod=1 is not supported"),
        ("nmos rgatemod=2", "rgatemod=2 is not supported"),
        ("nmos rbodymod=1", "rbodymod=1 is not supported"),
        ("nmos trnqsmod=1", "trnqsmod=1 is not supported"),
        ("nmos mtrlmod=1", "mtrlmod=1 is not supported"),
        ("nmos wpemod=1", "wpemod=1 is not supported"),
        ("nmos tox=2n", "\"tox\" is not supported"),
        ("nmos toxe=0", "toxe must be positive"),
        ("nmos toxe=2n dtox=3n", "dtox leaves an oxide"),
        ("nmos mjs=1", "grading coefficient"),
        ("nmos xpart=-1", "negative xpart"),
    ] {
        let e = read(card).unwrap_err();
        assert!(e.contains(message), "{card}: {e}");
    }
    read("nmos level=54 version=4.8.3").unwrap();
}

#[test]
fn a_card_that_doesnt_fit_the_size_is_refused() {
    let g = geometry("l=0.1u w=1u nf=2");
    for (card, message) in [
        ("nmos lint=0.06u", "effective channel length"),
        ("nmos dwj=0.3u", "effective channel width for the junctions"),
        ("nmos vsat=-1", "vsat isn't positive"),
        ("nmos dvt1=0.5 ldvt1=-1", "dvt1 is negative"),
        ("nmos igcmod=1 nigc=0", "nigc, poxedge or pigcd"),
        ("nmos paramchk=0 rdsw=-10", "RDSW and RDSWMIN come to"),
    ] {
        let e = read(card).unwrap().at(&g, 300.15, 300.15, 0.0);
        let e = e.err().unwrap();
        assert!(e.contains(message), "{card}: {e}");
    }
}

/// The gate's overlap that tunnels, which is `LINT` by default, is never
/// negative: that would turn its current around.
#[test]
fn a_negative_overlap_does_not_tunnel() {
    let g = geometry("l=0.25u w=4u");
    let current = |dlcig: &str| {
        let m = read(&format!("nmos lint=-5n igcmod=1 {dlcig}")).unwrap();
        let t = m.at(&g, 300.15, 300.15, 0.0).unwrap();
        t.currents([-1.0, 0.0, 0.0])[0].v
    };
    let none = current("dlcig=0");
    assert_eq!(current(""), none);
    assert_eq!(current("dlcig=-1n dlcigd=-2n"), none);
    assert!(current("dlcig=5n") < 10.0 * none.min(-1e-30));
}
