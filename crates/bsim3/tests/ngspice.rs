//! BSIM3 against ngspice's own, and its derivatives against its values.

use spice_bsim3::Bsim3Model;
use spice_compact::{Card, Compact, Fingers, Geometry, Polarity};
use spice_netlist::{parse, Model};

/// The reference values, and the cards they are for.
const DATA: &str = include_str!("../testdata/bsim3.txt");

/// The instance of every transistor in [`DATA`].
const GEOMETRY: Geometry = Geometry {
    l: 0.25e-6,
    w: 1.3e-6,
    ad: Some(1e-12),
    as_: Some(0.8e-12),
    pd: Some(4e-6),
    ps: Some(0.7e-6),
    fingers: Fingers {
        nf: 1.0,
        min: false,
        geomod: None,
    },
    delvto: 0.05,
    mulu0: 1.1,
    m: 2.0,
};

fn model(card: &str) -> Model {
    let deck = format!("t\nr1 a 0 1\n.model m {card}\n.end\n");
    let n = parse(&deck).unwrap();
    n.models.into_iter().next().unwrap().1
}

fn read(card: &str) -> Result<Bsim3Model, String> {
    let polarity = match card.starts_with("nmos") {
        true => Polarity::N,
        false => Polarity::P,
    };
    Bsim3Model::read(&model(card), polarity).map_err(|e| e.to_string())
}

fn transistor(card: &str, celsius: f64) -> Box<dyn Compact> {
    let m = read(card).unwrap();
    let tnom = m.tnom().unwrap_or(27.0) + 273.15;
    m.at(&GEOMETRY, celsius + 273.15, tnom, 1e-20).unwrap()
}

/// Calls `f` with every card of [`DATA`], its transistor, and the numbers of
/// each of its lines.
fn for_each(mut f: impl FnMut(&str, &dyn Compact, &[f64])) {
    let (mut card, mut t) = ("", None);
    for line in DATA.lines().filter(|l| !l.starts_with('#')) {
        if let Some(rest) = line.strip_prefix("model ") {
            let (celsius, c) = rest.split_once(' ').unwrap();
            (card, t) = (c, Some(transistor(c, celsius.parse().unwrap())));
        } else {
            let row: Vec<f64> = line.split(' ').map(|x| x.parse().unwrap()).collect();
            assert_eq!(row.len(), 23);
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
        check("id", i[1].v, row[3], 1e-8 * row[3].abs() + 1e-18);
        check("ib", i[2].v, row[4], 1e-8 * row[4].abs() + 1e-18);
        // ngspice's derivatives of CAPMOD 3's charges are a little off (as
        // `derivatives_are_the_slopes_of_the_values` shows, these aren't).
        let tol = if card.contains("capmod=2") {
            1e-8
        } else {
            2e-3
        };
        for k in 0..3 {
            for j in 0..3 {
                let (g, c) = (row[5 + 6 * k + j], row[8 + 6 * k + j]);
                check("a conductance", i[k].d[j], g, 2e-8 * g.abs() + 1e-15);
                let largest = row[8 + 6 * k..][..3]
                    .iter()
                    .fold(0.0_f64, |a, c| a.max(c.abs()));
                check("a capacitance", q[k].d[j], c, tol * largest);
            }
        }
    });
    assert_eq!(rows, 11 * 12);
}

/// At biases away from `vds` = 0, where the capacitances jump.
#[test]
fn derivatives_are_the_slopes_of_the_values() {
    for_each(|card, t, row| {
        if row[1] == 0.0 {
            return;
        }
        // Off zero, where the body effect's formula changes.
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
                    // Where `vbseff` and `vdseff` are held at `vbs` and `vds`,
                    // their derivatives aren't quite 1, as in ngspice.
                    let tol = 3e-4 * largest + 10.0 * rounding + 1e-19;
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

/// `delvto` moves the threshold of either polarity by itself.
#[test]
fn delvto_shifts_the_threshold() {
    let m = read("nmos level=8 tox=4n vth0=0.4").unwrap();
    let von = |delvto| {
        let g = Geometry { delvto, ..GEOMETRY };
        m.at(&g, 300.15, 300.15, 0.0)
            .unwrap()
            .evaluate([0.0; 3], false)
            .von
    };
    assert!((von(0.1) - von(0.0) - 0.1).abs() < 1e-12);
}

#[test]
fn what_isnt_implemented_is_refused() {
    for (card, message) in [
        ("nmos level=8 version=3.2", "version 3.2 is not supported"),
        ("nmos level=8 capmod=0", "capmod=0 is not supported"),
        ("nmos level=8 mobmod=4", "mobmod=4 is not supported"),
        ("nmos level=8 nqsmod=1", "nqsmod=1 is not supported"),
        ("nmos level=8 acm=2", "acm=2 is not supported"),
        ("nmos level=8 hdif=1u", "\"hdif\" is not supported"),
        ("nmos level=8 tox=0", "tox must be positive"),
        ("nmos level=8 xpart=-1", "negative xpart"),
        (
            "nmos level=8 version=3.2.4",
            "version 3.24 is not supported",
        ),
    ] {
        let e = read(card).unwrap_err();
        assert!(e.contains(message), "{card}: {e}");
    }
    read("nmos level=49 version=3.3.0").unwrap();
}

#[test]
fn a_card_that_doesnt_fit_the_size_is_refused() {
    for (card, message) in [
        ("nmos level=8 lint=0.2u", "effective channel length"),
        ("nmos level=8 vsat=-1", "vsat isn't positive"),
        ("nmos level=8 dvt1=0.5 ldvt1=-1", "dvt1 is negative"),
        ("nmos level=8 rdsw=-10", "RDSW comes to"),
    ] {
        let e = read(card).unwrap().at(&GEOMETRY, 300.15, 300.15, 0.0);
        let e = e.err().unwrap();
        assert!(e.contains(message), "{card}: {e}");
    }
}
