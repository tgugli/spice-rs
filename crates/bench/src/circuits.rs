//! The benchmark circuits: generated decks that scale from tens to
//! thousands of nodes.
//!
//! Decks use only what the spice-rs parser supports and carry no
//! `.options` card, so both simulators read the same text. A transient
//! must end with current still flowing from every source that drives a
//! load: the sanity check compares the last point, and once a circuit has
//! gone idle its source currents are only rounding noise.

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
const NMOS_MODEL: &str = ".model nm NMOS(VTO=0.45 KP=300u GAMMA=0.4 PHI=0.8 LAMBDA=0.1)";
const PMOS_MODEL: &str = ".model pm PMOS(VTO=-0.45 KP=100u GAMMA=0.4 PHI=0.8 LAMBDA=0.1)";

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
        name: "op_resistor_cube",
        description: "N×N×N mesh of 1k resistors: a linear solve whose factors fill in far more than a flat mesh's",
        generate: op_resistor_cube,
        quick: &[4, 7],
        default: &[4, 7, 10],
        large: &[4, 7, 10, 15],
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
        name: "tran_supply_grid",
        description: "N×N on-chip supply mesh with decoupling capacitors and pulsed current loads: linear transient on a grid",
        generate: tran_supply_grid,
        quick: &[8, 16],
        default: &[8, 16, 24],
        large: &[8, 16, 24, 48],
    },
    Family {
        name: "tran_coupled_bus",
        description: "32 parallel RC wires of N sections with coupling capacitors between neighbours, every other wire switching: linear transient on an extracted-style layout",
        generate: tran_coupled_bus,
        quick: &[4, 8],
        default: &[4, 8, 16],
        large: &[4, 8, 16, 32],
    },
    Family {
        name: "tran_inverters",
        description: "N chains of 10 CMOS inverters, each stage driving an RC wire, on an ideal supply: MOSFET transient",
        generate: tran_inverters,
        quick: &[1, 2],
        default: &[1, 2, 3],
        large: &[1, 2, 3, 10],
    },
    Family {
        name: "tran_logic_on_grid",
        description: "the inverter chains powered from a resistive supply mesh instead: MOSFETs and a grid in one matrix",
        generate: tran_logic_on_grid,
        quick: &[1, 2],
        default: &[1, 2],
        large: &[1, 2, 10],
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

fn op_resistor_cube(n: usize) -> (Vec<String>, usize) {
    let mut d = vec![
        format!("{n}x{n}x{n} resistor mesh"),
        "V1 in 0 DC 1".into(),
        "Rin in g0_0_0 100".into(),
    ];
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let here = format!("{i}_{j}_{k}");
                if k + 1 < n {
                    d.push(format!("Rx{here} g{here} g{i}_{j}_{} 1k", k + 1));
                }
                if j + 1 < n {
                    d.push(format!("Ry{here} g{here} g{i}_{}_{k} 1k", j + 1));
                }
                if i + 1 < n {
                    d.push(format!("Rz{here} g{here} g{}_{j}_{k} 1k", i + 1));
                }
            }
        }
    }
    d.push(format!("Rload g{0}_{0}_{0} 0 1k", n - 1));
    d.extend([".op".into(), ".end".into()]);
    (d, n * n * n + 1)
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

/// An n×n supply mesh `g{i}_{j}` of 0.5 Ω segments with `decap` at every
/// node, fed from `source` through 0.1 Ω pads every `pitch` nodes.
fn supply_mesh(d: &mut Vec<String>, n: usize, source: &str, decap: &str, pitch: usize) {
    // Centred when the mesh is smaller than one pitch, so there is always
    // at least one pad.
    let pad = (pitch / 2).min(n / 2);
    for i in 0..n {
        for j in 0..n {
            if j + 1 < n {
                d.push(format!("Rh{i}_{j} g{i}_{j} g{i}_{} 0.5", j + 1));
            }
            if i + 1 < n {
                d.push(format!("Rv{i}_{j} g{i}_{j} g{}_{j} 0.5", i + 1));
            }
            d.push(format!("Cg{i}_{j} g{i}_{j} 0 {decap}"));
            if i % pitch == pad && j % pitch == pad {
                d.push(format!("Rb{i}_{j} {source} g{i}_{j} 0.1"));
            }
        }
    }
}

fn tran_supply_grid(n: usize) -> (Vec<String>, usize) {
    let mut d = vec![format!("{n}x{n} supply grid"), "V1 in 0 DC 1.8".into()];
    supply_mesh(&mut d, n, "in", "1p", 16);
    for i in (1..n).step_by(2) {
        for j in (1..n).step_by(2) {
            let peak = format!("{}m", 1.0 + ((i * 7 + j) % 13) as f64 / 10.0);
            d.push(format!(
                "I{i}_{j} g{i}_{j} 0 PULSE(0 {peak} 0.2n 0.1n 0.1n 0.5n 2n)"
            ));
        }
    }
    // Ends with the loads on.
    d.extend([".tran 20p 0.6n".into(), ".end".into()]);
    (d, n * n + 1)
}

fn tran_coupled_bus(n: usize) -> (Vec<String>, usize) {
    const WIRES: usize = 32;
    let mut d = vec![
        format!("{WIRES}-wire coupled bus, {n} sections"),
        "V1 in 0 PULSE(0 1 2p 50p 50p 2n 5n)".into(),
    ];
    for w in 0..WIRES {
        // The quiet wires' drivers hold them at ground.
        let mut from = if w % 2 == 1 { "in" } else { "0" }.to_string();
        for k in 0..n {
            let to = format!("n{w}_{k}");
            // The first section includes the wire's 200 Ω driver.
            let r = if k == 0 { 200 } else { 2 };
            d.push(format!("R{w}_{k} {from} {to} {r}"));
            d.push(format!("C{w}_{k} {to} 0 1f"));
            if w > 0 {
                d.push(format!("CC{w}_{k} {to} n{}_{k} 1.5f", w - 1));
            }
            from = to;
        }
        d.push(format!("RL{w} {from} 0 10k"));
    }
    // Long enough for the coupling to settle, leaving the load currents.
    d.extend([".tran 5p 0.6n".into(), ".end".into()]);
    (d, WIRES * n + 1)
}

/// Long enough for the input edge to reach the end of every chain.
const LOGIC_TRAN: &str = ".tran 5p 0.25n";

/// Inverters per chain in [`inverter_chain`].
const STAGES: usize = 10;

/// Chain `b`: [`STAGES`] CMOS inverters from node `in`, each driving a
/// 4-segment RC wire (50 nodes). The last wire ends in 10 kΩ to ground, so
/// the settled chain still draws supply current. `supply(s)` is the node powering stage `s`.
fn inverter_chain(d: &mut Vec<String>, b: usize, supply: impl Fn(usize) -> String) {
    let mut input = "in".to_string();
    for s in 0..STAGES {
        let (q, vdd) = (format!("b{b}s{s}"), supply(s));
        d.push(format!(
            "MP{q} {q}w0 {input} {vdd} {vdd} pm L=0.18u W={}u",
            2 + b % 3
        ));
        d.push(format!("MN{q} {q}w0 {input} 0 0 nm L=0.18u W=1.{}u", b % 5));
        for w in 0..4 {
            d.push(format!("R{q}w{w} {q}w{w} {q}w{} {}", w + 1, 20 + s));
            d.push(format!("C{q}w{w} {q}w{} 0 1f", w + 1));
        }
        d.push(format!("CG{q} {q}w4 0 5f"));
        input = format!("{q}w4");
    }
    d.push(format!("RL{b} {input} 0 10k"));
}

fn tran_inverters(n: usize) -> (Vec<String>, usize) {
    let mut d = vec![
        format!("{n} chains of {STAGES} inverters"),
        "VDD vdd 0 DC 1.8".into(),
        "VIN in 0 PULSE(0 1.8 2p 50p 50p 2n 5n)".into(),
        NMOS_MODEL.into(),
        PMOS_MODEL.into(),
    ];
    for b in 0..n {
        inverter_chain(&mut d, b, |_| "vdd".into());
    }
    d.extend([LOGIC_TRAN.into(), ".end".into()]);
    (d, 50 * n + 2)
}

fn tran_logic_on_grid(n: usize) -> (Vec<String>, usize) {
    // About two mesh nodes per inverter; the inverters tap every other one.
    let m = ((2 * STAGES * n) as f64).sqrt().round() as usize;
    let mut d = vec![
        format!("{n} chains of {STAGES} inverters on a {m}x{m} supply grid"),
        "VDD vdd 0 DC 1.8".into(),
        "VIN in 0 PULSE(0 1.8 2p 50p 50p 2n 5n)".into(),
        NMOS_MODEL.into(),
        PMOS_MODEL.into(),
    ];
    supply_mesh(&mut d, m, "vdd", "10f", 8);
    for b in 0..n {
        inverter_chain(&mut d, b, |s| {
            let tap = 2 * (b * STAGES + s);
            format!("g{}_{}", tap / m % m, tap % m)
        });
    }
    d.extend([LOGIC_TRAN.into(), ".end".into()]);
    (d, 50 * n + m * m + 2)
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
                    // A MOSFET has four terminals, everything else here two.
                    let terminals = if t[0].starts_with('M') { 4 } else { 2 };
                    for node in &t[1..=terminals] {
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
