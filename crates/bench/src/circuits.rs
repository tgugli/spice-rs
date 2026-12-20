//! The benchmark circuits: generated decks that scale from tens to
//! thousands of nodes.
//!
//! Decks use only what the spice-rs parser supports and carry no
//! `.options` card, so both simulators read the same text.

/// One benchmark circuit.
#[derive(Debug, Clone, PartialEq)]
pub struct Case {
    pub name: String,
    /// Node count (excluding ground), where it is known.
    pub nodes: Option<usize>,
    pub deck: Vec<String>,
}

/// Which sizes to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sizes {
    Quick,
    Default,
    Large,
}

const DIODE_MODEL: &str = ".model dmod D(IS=1e-14 N=1.05 RS=0.5)";

/// A circuit family: a generator and its sizes.
pub struct Family {
    pub name: &'static str,
    pub description: &'static str,
    generate: fn(usize) -> (Vec<String>, usize),
    quick: &'static [usize],
    default: &'static [usize],
    large: &'static [usize],
}

impl Family {
    pub fn case(&self, n: usize) -> Case {
        let (deck, nodes) = (self.generate)(n);
        Case {
            name: format!("{}_{n}", self.name),
            nodes: Some(nodes),
            deck,
        }
    }

    pub fn sizes(&self, sizes: Sizes) -> &'static [usize] {
        match sizes {
            Sizes::Quick => self.quick,
            Sizes::Default => self.default,
            Sizes::Large => self.large,
        }
    }
}

pub const FAMILIES: &[Family] = &[
    Family {
        name: "op_resistor_grid",
        description: "N×N mesh of 1k resistors: one large sparse linear solve",
        generate: op_resistor_grid,
        quick: &[10, 30],
        default: &[10, 30, 100],
        large: &[10, 30, 100, 200],
    },
    Family {
        name: "op_diode_chain",
        description: "resistor chain with a diode clamp at every node: Newton-Raphson on N coupled nonlinear devices",
        generate: op_diode_chain,
        quick: &[10, 100],
        default: &[10, 100, 1000],
        large: &[10, 100, 1000, 5000],
    },
    Family {
        name: "tran_rc_ladder",
        description: "N-section RC ladder driven by a pulse train: linear transient",
        generate: tran_rc_ladder,
        quick: &[10, 100],
        default: &[10, 100, 1000],
        large: &[10, 100, 1000, 3000],
    },
    Family {
        name: "tran_rectifiers",
        description: "N half-wave rectifiers with RC loads on one sine: nonlinear transient with sharp turn-on edges",
        generate: tran_rectifiers,
        quick: &[1, 10],
        default: &[1, 10, 100],
        large: &[1, 10, 100, 300],
    },
    Family {
        name: "ac_lc_ladder",
        description: "N-section lossy LC ladder, 1 kHz to 1 GHz at 20 points per decade: complex solves",
        generate: ac_lc_ladder,
        quick: &[10, 100],
        default: &[10, 100, 1000],
        large: &[10, 100, 1000, 5000],
    },
];

fn op_resistor_grid(n: usize) -> (Vec<String>, usize) {
    let mut d = vec![
        format!("{n}x{n} resistor mesh"),
        "V1 in 0 DC 1".into(),
        "Rin in g0_0 100".into(),
    ];
    for i in 0..n {
        for j in 0..n {
            if j + 1 < n {
                d.push(format!("Rh{i}_{j} g{i}_{j} g{i}_{} 1k", j + 1));
            }
            if i + 1 < n {
                d.push(format!("Rv{i}_{j} g{i}_{j} g{}_{j} 1k", i + 1));
            }
        }
    }
    d.push(format!("Rload g{0}_{0} 0 1k", n - 1));
    d.extend([".op".into(), ".end".into()]);
    (d, n * n + 1)
}

fn op_diode_chain(n: usize) -> (Vec<String>, usize) {
    let mut d = vec![
        format!("{n}-stage diode clamp chain"),
        "V1 n0 0 DC 5".into(),
        DIODE_MODEL.into(),
    ];
    for k in 1..=n {
        d.push(format!("R{k} n{} n{k} {}", k - 1, 100 + k % 7 * 50));
        d.push(format!("D{k} n{k} 0 dmod"));
    }
    d.extend([".op".into(), ".end".into()]);
    // Each diode's series resistance adds an internal node.
    (d, 2 * n + 1)
}

fn tran_rc_ladder(n: usize) -> (Vec<String>, usize) {
    let mut d = vec![
        format!("{n}-section RC ladder"),
        "V1 n0 0 PULSE(0 1 0 1u 1u 0.2m 0.5m)".into(),
    ];
    for k in 1..=n {
        d.push(format!("R{k} n{} n{k} 10", k - 1));
        d.push(format!("C{k} n{k} 0 1n"));
    }
    d.extend([".tran 1u 1m".into(), ".end".into()]);
    (d, n + 1)
}

fn tran_rectifiers(n: usize) -> (Vec<String>, usize) {
    let mut d = vec![
        format!("{n} half-wave rectifiers"),
        "V1 in 0 SIN(0 5 1k)".into(),
        DIODE_MODEL.into(),
    ];
    for k in 1..=n {
        d.push(format!("Rs{k} in a{k} {}", 10 + k % 5));
        d.push(format!("D{k} a{k} o{k} dmod"));
        d.push(format!("C{k} o{k} 0 {}u", 1 + k % 3));
        d.push(format!("RL{k} o{k} 0 {}", 1000 + 100 * (k % 11)));
    }
    d.extend([".tran 10u 5m".into(), ".end".into()]);
    (d, 3 * n + 1)
}

fn ac_lc_ladder(n: usize) -> (Vec<String>, usize) {
    let mut d = vec![
        format!("{n}-section LC ladder"),
        "V1 in 0 AC 1".into(),
        "Rs in n0 50".into(),
    ];
    for k in 1..=n {
        d.push(format!("L{k} n{} n{k} 1u", k - 1));
        d.push(format!("C{k} n{k} 0 400p"));
        d.push(format!("Rp{k} n{k} 0 100k"));
    }
    d.push(format!("RL n{n} 0 50"));
    d.extend([".ac dec 20 1k 1g".into(), ".end".into()]);
    (d, n + 2)
}

/// The deck with an `.options` card added before `.end`.
pub fn with_options(deck: &[String], options: &str) -> Vec<String> {
    if options.is_empty() {
        return deck.to_vec();
    }
    let mut out: Vec<String> = deck
        .iter()
        .filter(|l| !l.trim().eq_ignore_ascii_case(".end"))
        .cloned()
        .collect();
    out.push(format!(".options {options}"));
    out.push(".end".into());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn every_case_parses_with_the_spice_rs_parser() {
        for f in FAMILIES {
            for &n in f.sizes(Sizes::Quick) {
                let c = f.case(n);
                let src = c.deck.join("\n") + "\n";
                if let Err(e) = spice_netlist::parse(&src) {
                    panic!("{}: {e}", c.name);
                }
            }
        }
    }

    /// The node count each generator reports is the number of distinct
    /// non-ground nodes in its deck, plus one internal node per diode.
    #[test]
    fn node_counts_are_right() {
        for f in FAMILIES {
            for n in [1, 3, 7] {
                let c = f.case(n);
                let mut nodes = BTreeSet::new();
                let mut diodes = 0;
                for line in &c.deck[1..] {
                    let t: Vec<&str> = line.split_whitespace().collect();
                    if line.starts_with('.') {
                        continue;
                    }
                    if t[0].starts_with('D') {
                        diodes += 1;
                    }
                    for node in &t[1..3] {
                        if *node != "0" {
                            nodes.insert(node.to_string());
                        }
                    }
                }
                assert_eq!(c.nodes, Some(nodes.len() + diodes), "{}", c.name);
            }
        }
    }

    #[test]
    fn sizes_grow() {
        for f in FAMILIES {
            for s in [Sizes::Quick, Sizes::Default, Sizes::Large] {
                assert!(f.sizes(s).windows(2).all(|w| w[0] < w[1]), "{}", f.name);
            }
            assert!(f.sizes(Sizes::Default).starts_with(f.sizes(Sizes::Quick)));
            assert!(f.sizes(Sizes::Large).starts_with(f.sizes(Sizes::Default)));
        }
    }

    #[test]
    fn options_go_before_end() {
        let deck: Vec<String> = ["t", "R1 a 0 1", ".op", ".END"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(with_options(&deck, ""), deck);
        assert_eq!(
            with_options(&deck, "klu"),
            ["t", "R1 a 0 1", ".op", ".options klu", ".end"]
        );
    }
}
