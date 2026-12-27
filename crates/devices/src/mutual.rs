//! `Kxxx L1 L2 k`: mutual inductance between two inductors.
//!
//! Supported input: the names of two different inductors and a coupling
//! coefficient `0 < k <= 1`. No parameters or flags. The mutual inductance
//! is `M = k sqrt(L1 L2)`. As in ngspice, each inductor's first node is its
//! dotted end: a current flowing into `L2`'s first node induces a voltage
//! in `L1` that is positive at `L1`'s first node.
//!
//! The coupled pair obeys `v1 = L1 di1/dt + M di2/dt` and
//! `v2 = M di1/dt + L2 di2/dt`. Each inductor already stamps its own term in
//! its branch row (see [`crate::inductor`]); a K element adds the `M` terms
//! to both rows:
//!
//! - DC: nothing (both inductors are shorts).
//! - AC: `-jωM i2` in `L1`'s branch row and `-jωM i1` in `L2`'s.
//! - Transient: the coupled companion terms. Backward Euler:
//!   `-(M / h) i2` on the left of `L1`'s row and `-(M / h) i2_prev` on the
//!   right; trapezoidal doubles both (`2 M / h`), and Gear has its own
//!   weights and one more past current ([`Step::companion`]). The inductor's own
//!   trapezoidal term already carries its previous voltage, which includes
//!   the coupled part, so only currents are needed here. The two inductor
//!   currents are this element's state variables, so they get local
//!   truncation error control as part of the coupling too.
//!
//! An inductor may be coupled to any number of others, one K element per
//! pair: a second K on the same pair is refused. Each system of coupled
//! inductors must also be physically possible as a whole: its inductance
//! matrix must be positive semidefinite (see [`check_system`]), which
//! `0 < k <= 1` on each pair alone doesn't ensure.

use crate::device::reject_extras;
use crate::{
    Ac, Bind, Build, Dc, Device, DeviceError, History, Lin, NoiseSource, Nonlinear, Quantity,
    Reactive, Step, Tran,
};
use spice_mna::System;
use spice_netlist::{Element, Netlist};

pub struct Mutual {
    /// The two inductors' names, for `bind`.
    inductors: [String; 2],
    /// The two inductors' branch current unknowns, set in `bind`.
    k: [usize; 2],
    /// The mutual inductance, henries.
    henries: f64,
}

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    reject_extras(e, 1)?;
    let c = coupling(e, b.netlist)?;
    // The other K elements that pass their own checks, in netlist order.
    let all: Vec<(&Element, Coupling)> = b
        .netlist
        .elements
        .iter()
        .filter(|o| o.letter() == 'k')
        .filter_map(|o| Some((o, coupling(o, b.netlist).ok()?)))
        .collect();
    if let Some((first, _)) = all
        .iter()
        .take_while(|(o, _)| o.name != e.name)
        .find(|(_, o)| o.same_pair(&c))
    {
        return Err(DeviceError::at(
            e.line,
            format!(
                "{}: {} and {} are already coupled by {}",
                e.name, c.inductors[0], c.inductors[1], first.name
            ),
        ));
    }
    // Only the first K of each pair counts: a repeat is refused on its own
    // line.
    let mut unique: Vec<(&Element, Coupling)> = Vec::new();
    for (o, oc) in all {
        if !unique.iter().any(|(_, u)| u.same_pair(&oc)) {
            unique.push((o, oc));
        }
    }
    check_system(e, &c, &unique)?;
    Ok(Box::new(Mutual {
        k: [usize::MAX; 2],
        henries: c.k * (c.henries[0] * c.henries[1]).sqrt(),
        inductors: c.inductors,
    }))
}

/// One K element's coupling, checked on its own.
struct Coupling {
    inductors: [String; 2],
    henries: [f64; 2],
    k: f64,
}

impl Coupling {
    fn same_pair(&self, other: &Coupling) -> bool {
        let [a, b] = &self.inductors;
        let [c, d] = &other.inductors;
        (a == c && b == d) || (a == d && b == c)
    }
}

/// K element `e`'s coupling, or why it is refused on its own: an unknown
/// or non-inductor reference, a self-coupling, `k` outside (0, 1], or an
/// inductance that isn't positive.
fn coupling(e: &Element, netlist: &Netlist) -> Result<Coupling, DeviceError> {
    let mut henries = [0.0; 2];
    for (refname, l) in e.card.refs.iter().zip(&mut henries) {
        let Some(other) = netlist.element(refname) else {
            return Err(DeviceError::at(
                e.line,
                format!("{}: no inductor named {refname}", e.name),
            ));
        };
        if other.letter() != 'l' {
            return Err(DeviceError::at(
                e.line,
                format!("{}: {refname} is not an inductor", e.name),
            ));
        }
        *l = crate::inductor::inductance(other)?;
    }
    let [l1, l2] = &e.card.refs[..] else {
        unreachable!("the layout of K has two references");
    };
    if l1 == l2 {
        return Err(DeviceError::at(
            e.line,
            format!("{}: couples {l1} to itself", e.name),
        ));
    }
    let k = e.card.values[0];
    if !(k > 0.0 && k <= 1.0) {
        return Err(DeviceError::at(
            e.line,
            format!("{}: coupling coefficient {k} is outside (0, 1]", e.name),
        ));
    }
    if !henries.iter().all(|&l| l > 0.0) {
        return Err(DeviceError::at(
            e.line,
            format!(
                "{}: {l1} and {l2} must both have positive inductance to be coupled",
                e.name
            ),
        ));
    }
    Ok(Coupling {
        inductors: [l1.clone(), l2.clone()],
        henries,
        k,
    })
}

/// Refuse `e` if the system of inductors it belongs to (every inductor
/// linked to its own through the K elements of `all`) has couplings no
/// physical set of inductors can have: an inductance matrix that is not
/// positive semidefinite. Its stored energy could then be negative, and
/// the transient grows without bound or the matrix is singular.
///
/// ngspice-42 makes the same check (`muttemp.c`) but only prints a
/// warning and simulates anyway; here it is an error at the line of the
/// system's first K element, which is built first. Unlike ngspice, a
/// semidefinite matrix is accepted (a pair or a complete set of perfect,
/// `k = 1`, couplings), and nothing else is exempt.
fn check_system(
    e: &Element,
    c: &Coupling,
    all: &[(&Element, Coupling)],
) -> Result<(), DeviceError> {
    // Grow the system from e's inductors.
    let mut inductors: Vec<&str> = c.inductors.iter().map(String::as_str).collect();
    let mut members: Vec<usize> = Vec::new();
    loop {
        let before = members.len();
        for (i, (_, o)) in all.iter().enumerate() {
            if !members.contains(&i) && o.inductors.iter().any(|l| inductors.contains(&l.as_str()))
            {
                members.push(i);
                for l in &o.inductors {
                    if !inductors.contains(&l.as_str()) {
                        inductors.push(l);
                    }
                }
            }
        }
        if members.len() == before {
            break;
        }
    }
    members.sort_unstable();
    // The inductance matrix scaled to a unit diagonal: k on each coupled
    // pair, 0 elsewhere.
    let n = inductors.len();
    let index = |l: &str| inductors.iter().position(|&x| x == l).expect("a member");
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        a[i * n + i] = 1.0;
    }
    for &m in &members {
        let o = &all[m].1;
        let (i, j) = (index(&o.inductors[0]), index(&o.inductors[1]));
        a[i * n + j] = o.k;
        a[j * n + i] = o.k;
    }
    if positive_semidefinite(&mut a, n) {
        return Ok(());
    }
    let names = |v: Vec<&str>| v.join(", ");
    Err(DeviceError::at(
        e.line,
        format!(
            "{}: couplings {} of inductors {} are not physically possible: \
             their inductance matrix is not positive semidefinite",
            e.name,
            names(members.iter().map(|&m| all[m].0.name.as_str()).collect()),
            names(inductors.clone()),
        ),
    ))
}

/// Whether the symmetric `n` by `n` matrix `a` (row-major, unit diagonal)
/// is positive semidefinite, by symmetric Gaussian elimination. A pivot
/// within rounding of zero is accepted only if the rest of its column is
/// too (as it must be in a semidefinite matrix). `a` is overwritten.
fn positive_semidefinite(a: &mut [f64], n: usize) -> bool {
    /// Rounding allowance on a pivot, relative to the unit diagonal.
    const PIVOT_TOL: f64 = 1e-12;
    /// Allowance on the rest of a zero pivot's column: in a semidefinite
    /// matrix `a_ij^2 <= a_ii a_jj`, so it is about the square root.
    const COLUMN_TOL: f64 = 1e-6;
    for p in 0..n {
        let pivot = a[p * n + p];
        if pivot < -PIVOT_TOL {
            return false;
        }
        if pivot <= PIVOT_TOL {
            if (p + 1..n).any(|i| a[i * n + p].abs() > COLUMN_TOL) {
                return false;
            }
            continue;
        }
        for i in p + 1..n {
            let f = a[i * n + p] / pivot;
            if f == 0.0 {
                continue;
            }
            for j in p + 1..n {
                a[i * n + j] -= f * a[p * n + j];
            }
        }
    }
    true
}

impl Device for Mutual {
    fn bind(&mut self, b: &Bind) -> Result<(), DeviceError> {
        for (name, k) in self.inductors.iter().zip(&mut self.k) {
            *k = b.branch_of(name).expect("an inductor has a branch current");
        }
        Ok(())
    }

    fn dc_linear(&self, _dc: &Dc, _out: &mut Vec<Lin>) -> Result<(), DeviceError> {
        Ok(())
    }

    fn nonlinear(&self) -> Option<&dyn Nonlinear> {
        None
    }

    fn load_ac(&self, sys: &mut System, ac: &Ac) {
        let n = ac.n;
        let wm = ac.omega * self.henries;
        let [k1, k2] = self.k;
        // In each branch row, -jωM times the other inductor's current:
        // Re: ... + ωM ii(other) = 0;  Im: ... - ωM ir(other) = 0.
        for (row, other) in [(k1, k2), (k2, k1)] {
            sys.add(Some(row), Some(other + n), wm);
            sys.add(Some(row + n), Some(other), -wm);
        }
    }

    fn noise(&self, _: &Ac) -> Option<Vec<NoiseSource>> {
        Some(Vec::new())
    }

    fn breakpoints(&self, _tran: &Tran) -> Result<Vec<f64>, DeviceError> {
        Ok(Vec::new())
    }

    fn tran_linear(
        &self,
        step: &Step,
        hist: &[History],
        out: &mut Vec<Lin>,
    ) -> Result<(), DeviceError> {
        let [k1, k2] = self.k;
        // Row of L1: v1 - ohms1 i1 - r i2 = volts1 + e, where M di2/dt =
        // r i2 + e less the part of the voltage history that the inductor's
        // own companion carries (a state here has dy = 0), and the same for
        // L2 with the roles swapped.
        for (row, other, prev) in [(k1, k2, &hist[1]), (k2, k1, &hist[0])] {
            let (r, e) = step.companion(self.henries, prev);
            out.push(Lin::Terms {
                row: Some(row),
                terms: [(Some(other), -r), (None, 0.0)],
                rhs: e,
            });
        }
        Ok(())
    }

    fn reactive(&self) -> Option<&dyn Reactive> {
        Some(self)
    }
}

impl Reactive for Mutual {
    fn states(&self) -> &'static [Quantity] {
        &[Quantity::Current, Quantity::Current]
    }

    fn state(&self, j: usize, x: &[f64]) -> f64 {
        x[self.k[j]]
    }

    fn tran_accept(&self, x: &[f64], _step: &Step, hist: &mut [History]) {
        for (j, h) in hist.iter_mut().enumerate() {
            *h = History {
                y: self.state(j, x),
                dy: 0.0,
                ..*h
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::bench;
    use crate::{DcMode, Method};
    use spice_mna::solve;

    fn refusal(body: &str) -> String {
        let n = spice_netlist::parse(&format!("t\n{body}\n.end\n")).unwrap();
        let node = |_: &str| Some(0);
        let b = Build::new(&n, &node);
        let e = n.elements.last().unwrap();
        match build(e, &b) {
            Err(DeviceError::Netlist { line, message }) => {
                assert_eq!(line, n.elements.len() + 1, "{body}");
                message
            }
            Err(other) => panic!("{body}: {other}"),
            Ok(_) => panic!("{body}: built"),
        }
    }

    #[test]
    fn bad_couplings_are_refused_with_the_line() {
        let ls = "L1 a 0 1m\nL2 b 0 4m\nR1 a b 1k";
        for (k, want) in [
            ("K1 L1 L3 0.5", "k1: no inductor named l3"),
            ("K1 R1 L2 0.5", "k1: r1 is not an inductor"),
            ("K1 L2 L2 0.5", "k1: couples l2 to itself"),
            ("K1 L1 L2 0", "k1: coupling coefficient 0 is outside (0, 1]"),
            ("K1 L1 L2 -0.5", "outside (0, 1]"),
            ("K1 L1 L2 1.0001", "outside (0, 1]"),
            ("K1 L1 L2 0.5 ic=1", "k1: parameter ic is not supported"),
        ] {
            let msg = refusal(&format!("{ls}\n{k}"));
            assert!(msg.contains(want), "{k}: {msg}");
        }
        let msg = refusal("L1 a 0 0\nL2 b 0 1m\nK1 L1 L2 1");
        assert!(msg.contains("positive inductance"), "{msg}");
        // k = 1 is allowed.
        let b = bench(&format!("{ls}\nK1 L1 L2 1"));
        assert_eq!(b.devices.len(), 4);
    }

    /// The line and message of the refusal of `body`, built in netlist
    /// order as the circuit does.
    fn first_refusal(body: &str) -> Option<(usize, String)> {
        let n = spice_netlist::parse(&format!("t\n{body}\n.end\n")).unwrap();
        let node = |_: &str| Some(0);
        let b = Build::new(&n, &node);
        n.elements
            .iter()
            .find_map(|e| match crate::registry::build(e, &b) {
                Err(DeviceError::Netlist { line, message }) => Some((line, message)),
                Err(other) => panic!("{body}: {other}"),
                Ok(_) => None,
            })
    }

    const THREE: &str = "L1 a 0 1m\nL2 b 0 4m\nL3 c 0 9m\nR1 a b 1k\nR2 b c 1k";

    #[test]
    fn a_pair_coupled_twice_is_refused_at_the_repeat() {
        // Two K elements on one pair would add M twice (k = 1.6 here).
        for (k2, want) in [
            ("K2 L1 L2 0.8", "k2: l1 and l2 are already coupled by k1"),
            ("K2 L2 L1 0.8", "k2: l2 and l1 are already coupled by k1"),
        ] {
            let body = format!("{THREE}\nK1 L1 L2 0.8\n{k2}");
            assert_eq!(first_refusal(&body), Some((8, want.to_owned())));
        }
    }

    #[test]
    fn impossible_systems_are_refused_at_their_first_k() {
        for ks in [
            // ngspice-42 warns "is not positive definite" for this one.
            "K1 L1 L2 0.9\nK2 L2 L3 0.9\nK3 L1 L3 0.1",
            // Perfect couplings in a chain without the closing pair.
            "K1 L1 L2 1\nK2 L2 L3 1",
            // Nearly perfect, with the third pair too weak.
            "K1 L1 L2 0.99999999\nK2 L2 L3 1\nK3 L1 L3 0.99",
        ] {
            let (line, msg) = first_refusal(&format!("{THREE}\n{ks}")).expect(ks);
            assert_eq!(line, 7, "{ks}: {msg}");
            assert!(msg.starts_with("k1: couplings k1, k2"), "{ks}: {msg}");
            assert!(msg.contains("of inductors l1, l2, l3"), "{ks}: {msg}");
            assert!(msg.contains("not positive semidefinite"), "{ks}: {msg}");
        }
        // A system refused because of a K that comes after another system.
        let body = format!(
            "{THREE}\nL4 d 0 1m\nL5 e 0 1m\nK9 L4 L5 0.5\n\
                            K1 L1 L2 1\nK2 L2 L3 1"
        );
        let (line, msg) = first_refusal(&body).expect("refused");
        assert_eq!(line, 10, "{msg}");
        assert!(msg.starts_with("k1: couplings k1, k2 of"), "{msg}");
    }

    #[test]
    fn possible_systems_are_accepted() {
        for ks in [
            // Positive definite, though K1 and K2 alone are not.
            "K1 L1 L2 0.9\nK2 L2 L3 0.9\nK3 L1 L3 0.9",
            // Perfect couplings, complete: semidefinite.
            "K1 L1 L2 1\nK2 L2 L3 1\nK3 L1 L3 1",
            "K1 L1 L2 1",
            // Two separate systems.
            "K1 L1 L2 0.5\nL4 d 0 1m\nK2 L3 L4 1",
        ] {
            assert_eq!(first_refusal(&format!("{THREE}\n{ks}")), None, "{ks}");
        }
    }

    #[test]
    fn a_bad_k_is_refused_on_its_own_line_not_in_another_system() {
        // K2 is invalid by itself; K1's system check leaves it out.
        let (line, msg) =
            first_refusal(&format!("{THREE}\nK1 L1 L2 0.9\nK2 L2 L3 1.5")).expect("refused");
        assert_eq!(line, 8, "{msg}");
        assert!(msg.contains("outside (0, 1]"), "{msg}");
    }

    /// Unknowns: a, b, i(l1), i(l2). M = 0.5 sqrt(1m 4m) = 1 mH.
    const PAIR: &str = "L1 a 0 1m\nL2 b 0 4m\nK1 L1 L2 0.5\nR1 a b 1k";

    #[test]
    fn no_effect_at_dc() {
        let b = bench(PAIR);
        let mut lin = Vec::new();
        b.devices[2]
            .dc_linear(&Dc { mode: DcMode::Op }, &mut lin)
            .unwrap();
        assert!(lin.is_empty());
    }

    #[test]
    fn ac_stamps_jwm_in_both_branch_rows() {
        let b = bench(PAIR);
        let n = b.n;
        let omega = 1e4;
        let x_op = vec![0.0; n];
        let mut sys = System::new(2 * n);
        b.devices[2].load_ac(
            &mut sys,
            &Ac {
                n,
                omega,
                x_op: &x_op,
                eval_op: &[],
            },
        );
        let a = sys.matrix();
        let wm = omega * 1e-3;
        for (r, c, v) in [
            (2, 3 + n, wm),
            (2 + n, 3, -wm),
            (3, 2 + n, wm),
            (3 + n, 2, -wm),
        ] {
            assert_eq!(a.get(r, c), v, "({r}, {c})");
        }
        let nonzero = (0..2 * n)
            .flat_map(|r| (0..2 * n).map(move |c| (r, c)))
            .filter(|&(r, c)| a.get(r, c) != 0.0)
            .count();
        assert_eq!(nonzero, 4);
    }

    #[test]
    fn ac_transformer_matches_the_closed_form() {
        // A source of 1 V into L1 (1 mH), L2 (4 mH) loaded by 1 kΩ, M = 1 mH
        // (k = 0.5). Unknowns: in, s, i(v1), i(l1), i(l2).
        let b = bench("V1 in 0 AC 1\nL1 in 0 1m\nL2 s 0 4m\nK1 L1 L2 0.5\nR1 s 0 1k");
        let n = b.n;
        let omega = 2.0 * std::f64::consts::PI * 50e3;
        let x_op = vec![0.0; n];
        let mut sys = System::new(2 * n);
        for d in &b.devices {
            d.load_ac(
                &mut sys,
                &Ac {
                    n,
                    omega,
                    x_op: &x_op,
                    eval_op: &[],
                },
            );
        }
        let x = solve(&sys).unwrap().x;
        // Secondary loop: jωM i1 + jωL2 i2 + R i2 = 0 (i2 flows into s
        // through L2, so v(s) = -R i2); primary: 1 = jωL1 i1 + jωM i2.
        let (l1, l2, m, r) = (1e-3, 4e-3, 1e-3, 1e3);
        let c = |re: f64, im: f64| (re, im);
        let mul = |a: (f64, f64), b: (f64, f64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
        let div = |a: (f64, f64), b: (f64, f64)| {
            let d = b.0 * b.0 + b.1 * b.1;
            ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
        };
        let jwm = c(0.0, omega * m);
        let z2 = c(r, omega * l2);
        // i2 = -jωM i1 / z2; 1 = i1 (jωL1 - (jωM)^2 / z2).
        let zin = {
            let t = div(mul(jwm, jwm), z2);
            (-t.0, omega * l1 - t.1)
        };
        let i1 = div(c(1.0, 0.0), zin);
        let i2 = div(mul(c(-jwm.0, -jwm.1), i1), z2);
        let vs = (-r * i2.0, -r * i2.1);
        for (k, want) in [(3, i1), (4, i2), (1, vs)] {
            for (got, want) in [(x[k], want.0), (x[k + n], want.1)] {
                assert!(
                    (got - want).abs() <= 1e-12 * want.abs().max(1e-6),
                    "unknown {k}: {got} vs {want}"
                );
            }
        }
    }

    /// A step of the pair driven by current sources into each inductor:
    /// the coupled companion must reproduce the integration formula.
    #[test]
    fn tran_companion_is_exact_for_ramps() {
        // Unknowns: a, b, i(l1), i(l2). Ramps i1 = 2 t, i2 = -3 t give
        // v1 = L1 2 + M (-3) = -1 mV and v2 = M 2 + L2 (-3) = -10 mV.
        let b = bench(PAIR);
        let (h, t0) = (0.25, 1.0);
        let i = |t: f64| [2.0 * t, -3.0 * t];
        let v = [1e-3 * 2.0 - 1e-3 * 3.0, 1e-3 * 2.0 - 4e-3 * 3.0];
        for method in [
            Method::BackwardEuler,
            Method::Trapezoidal,
            Method::Gear2 { ratio: 0.5 },
        ] {
            let step = Step {
                tran: Tran {
                    tstep: h,
                    tstop: 10.0,
                },
                t: t0 + h,
                h,
                method,
            };
            let hl = |j: usize| {
                [History {
                    y: i(t0)[j],
                    dy: v[j],
                    y_prev: i(t0 - 2.0 * h)[j],
                    ..History::default()
                }]
            };
            let hk = [0, 1].map(|j| History {
                y: i(t0)[j],
                dy: 0.0,
                y_prev: i(t0 - 2.0 * h)[j],
                ..History::default()
            });
            let mut lin = Vec::new();
            b.devices[0].tran_linear(&step, &hl(0), &mut lin).unwrap();
            b.devices[1].tran_linear(&step, &hl(1), &mut lin).unwrap();
            b.devices[2].tran_linear(&step, &hk, &mut lin).unwrap();
            let mut sys = System::new(b.n);
            for l in &lin {
                l.stamp(&mut sys);
            }
            // At the new point the exact solution satisfies both branch rows.
            let x = [v[0], v[1], i(t0 + h)[0], i(t0 + h)[1]];
            let ax = sys.matrix().mul(&x);
            for row in [2, 3] {
                let res = ax[row] - sys.rhs()[row];
                assert!(res.abs() < 1e-15, "{method:?} row {row}: {res}");
            }
        }
    }

    #[test]
    fn states_are_both_inductor_currents() {
        let b = bench(PAIR);
        let r = b.devices[2].reactive().unwrap();
        assert_eq!(r.states(), &[Quantity::Current, Quantity::Current]);
        let x = [0.0, 0.0, 1.5, -2.5];
        let mut hist = [History::default(); 2];
        r.tran_init(&x, &mut hist);
        assert_eq!(hist.map(|h| h.y), [1.5, -2.5]);
    }
}
