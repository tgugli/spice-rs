//! Property tests on random linear resistor networks: Kirchhoff's laws,
//! superposition and Tellegen's theorem must hold for every circuit.
//!
//! Each case is generated from a seed. On failure, proptest reports the seed
//! and the panic message includes the full netlist, so a failing case can be
//! pasted into a `.cir` file and reproduced.

use proptest::prelude::*;
use spice_acceptance::{only_op, simulate, tolerances};
use spice_analysis::OpPoint;

/// Deterministic generator (SplitMix64), so a seed always builds the same
/// circuit.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Log-uniform in [lo, hi].
    fn log_uniform(&mut self, lo: f64, hi: f64) -> f64 {
        (lo.ln() + self.unit() * (hi.ln() - lo.ln())).exp()
    }
    fn signed(&mut self, lo: f64, hi: f64) -> f64 {
        let v = self.log_uniform(lo, hi);
        if self.next() & 1 == 0 {
            v
        } else {
            -v
        }
    }
}

/// Node 0 is ground; nodes 1..=n are named n1..nn.
fn node(i: usize) -> String {
    if i == 0 {
        "0".into()
    } else {
        format!("n{i}")
    }
}

#[derive(Debug, Clone)]
struct Network {
    nodes: usize,
    resistors: Vec<(usize, usize, f64)>,
    /// Current sources (from, to, amps): current flows from `from` through
    /// the source to `to`, as in SPICE.
    isources: Vec<(usize, usize, f64)>,
    /// Voltage sources (+ node, - node, volts). At most one, to ground, so
    /// there is never a loop of voltage sources.
    vsources: Vec<(usize, usize, f64)>,
}

impl Network {
    fn random(seed: u64) -> Network {
        let mut rng = Rng(seed);
        let nodes = 1 + rng.below(6);
        let mut resistors = Vec::new();
        // A spanning tree to ground keeps every node's DC path to ground.
        for i in 1..=nodes {
            resistors.push((i, rng.below(i), rng.log_uniform(10.0, 1e5)));
        }
        for _ in 0..rng.below(nodes + 1) {
            let a = rng.below(nodes + 1);
            let b = (a + 1 + rng.below(nodes)) % (nodes + 1);
            resistors.push((a, b, rng.log_uniform(10.0, 1e5)));
        }
        let mut isources = Vec::new();
        for _ in 0..1 + rng.below(2) {
            let a = rng.below(nodes + 1);
            let b = (a + 1 + rng.below(nodes)) % (nodes + 1);
            isources.push((a, b, rng.signed(1e-6, 1e-2)));
        }
        let mut vsources = Vec::new();
        if rng.below(2) == 1 {
            vsources.push((1 + rng.below(nodes), 0, rng.signed(0.1, 10.0)));
        }
        Network {
            nodes,
            resistors,
            isources,
            vsources,
        }
    }

    fn source_count(&self) -> usize {
        self.isources.len() + self.vsources.len()
    }

    /// The netlist, with source k scaled by `scale[k]` (current sources
    /// first, then voltage sources).
    fn netlist(&self, scale: &[f64]) -> String {
        let mut s = String::from("random resistor network\n");
        for (k, (a, b, r)) in self.resistors.iter().enumerate() {
            s += &format!("R{k} {} {} {r:e}\n", node(*a), node(*b));
        }
        for (k, (a, b, v)) in self.isources.iter().enumerate() {
            s += &format!("I{k} {} {} DC {:e}\n", node(*a), node(*b), v * scale[k]);
        }
        let off = self.isources.len();
        for (k, (a, b, v)) in self.vsources.iter().enumerate() {
            s += &format!(
                "V{k} {} {} DC {:e}\n",
                node(*a),
                node(*b),
                v * scale[off + k]
            );
        }
        s + ".op\n.end\n"
    }

    fn solve(&self, scale: &[f64]) -> (String, OpPoint) {
        let src = self.netlist(scale);
        let op = only_op(&simulate(&src)).clone();
        (src, op)
    }
}

fn volt(op: &OpPoint, i: usize) -> f64 {
    if i == 0 {
        0.0
    } else {
        *op.voltages
            .get(&node(i))
            .unwrap_or_else(|| panic!("no voltage reported for {}", node(i)))
    }
}

fn vsource_current(op: &OpPoint, k: usize) -> f64 {
    *op.currents
        .get(&format!("v{k}"))
        .unwrap_or_else(|| panic!("no current reported for v{k}"))
}

/// Every branch as (+ node, - node, current from + to - through it).
fn branches(net: &Network, op: &OpPoint) -> Vec<(usize, usize, f64)> {
    let mut out = Vec::new();
    for &(a, b, r) in &net.resistors {
        out.push((a, b, (volt(op, a) - volt(op, b)) / r));
    }
    for &(a, b, i) in &net.isources {
        out.push((a, b, i));
    }
    for (k, &(a, b, _)) in net.vsources.iter().enumerate() {
        out.push((a, b, vsource_current(op, k)));
    }
    out
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// KCL at every node, and each voltage source holds its value (KVL).
    #[test]
    #[ignore = "stage 1: parser and linear DC not implemented yet"]
    fn kirchhoff_laws_hold(seed in any::<u64>()) {
        let tol = tolerances().properties;
        let net = Network::random(seed);
        let (src, op) = net.solve(&vec![1.0; net.source_count()]);
        let b = branches(&net, &op);
        for n in 1..=net.nodes {
            let (mut sum, mut mag) = (0.0, 0.0);
            for &(p, m, i) in &b {
                // Current leaving node n.
                let leaving = if p == n { i } else if m == n { -i } else { continue };
                sum += leaving;
                mag += leaving.abs();
            }
            // Resistor currents here are (v(a) - v(b)) / r from f64 node
            // voltages, so even exact voltages, rounded once, can leave an
            // error of an ulp of each end over r. A node carrying nanoamps
            // at tens of volts has no more resolution than that, so allow
            // a few ulps per resistor on top of the relative tolerance.
            let representable: f64 = net
                .resistors
                .iter()
                .filter(|&&(a, c, _)| a == n || c == n)
                .map(|&(a, c, r)| {
                    4.0 * f64::EPSILON * (volt(&op, a).abs() + volt(&op, c).abs()) / r
                })
                .sum();
            prop_assert!(sum.abs() <= tol.kcl_rel * mag + representable + 1e-18,
                "KCL at {}: net current {sum:e} of {mag:e} (resolution {representable:e})\n{src}",
                node(n));
        }
        for (k, &(p, m, v)) in net.vsources.iter().enumerate() {
            let across = volt(&op, p) - volt(&op, m);
            prop_assert!((across - v).abs() <= tol.kvl_rel * v.abs(),
                "V{k} holds {across:e}, expected {v:e}\n{src}");
        }
    }

    /// The response to all sources is the sum of the responses to each
    /// source alone, and doubling every source doubles every voltage.
    #[test]
    #[ignore = "stage 1: parser and linear DC not implemented yet"]
    fn superposition_holds(seed in any::<u64>()) {
        let tol = tolerances().properties;
        let net = Network::random(seed);
        let n = net.source_count();
        let (src, all) = net.solve(&vec![1.0; n]);
        let (_, doubled) = net.solve(&vec![2.0; n]);
        let mut sum = vec![0.0; net.nodes + 1];
        for k in 0..n {
            let mut scale = vec![0.0; n];
            scale[k] = 1.0;
            let (_, one) = net.solve(&scale);
            for (i, s) in sum.iter_mut().enumerate() {
                *s += volt(&one, i);
            }
        }
        let largest = (1..=net.nodes).map(|i| volt(&all, i).abs()).fold(0.0, f64::max);
        let limit = tol.superposition_rel * largest + 1e-15;
        for (i, &summed) in sum.iter().enumerate().skip(1) {
            let v = volt(&all, i);
            prop_assert!((summed - v).abs() <= limit,
                "{}: sum of single-source responses {summed:e}, all sources {v:e}\n{src}", node(i));
            prop_assert!((volt(&doubled, i) - 2.0 * v).abs() <= 2.0 * limit,
                "{}: doubled sources give {:e}, expected {:e}\n{src}", node(i), volt(&doubled, i), 2.0 * v);
        }
    }

    /// Tellegen's theorem: power absorbed summed over all branches is zero.
    #[test]
    #[ignore = "stage 1: parser and linear DC not implemented yet"]
    fn tellegen_power_balance(seed in any::<u64>()) {
        let tol = tolerances().properties;
        let net = Network::random(seed);
        let (src, op) = net.solve(&vec![1.0; net.source_count()]);
        let (mut total, mut mag) = (0.0, 0.0);
        for (p, m, i) in branches(&net, &op) {
            let power = (volt(&op, p) - volt(&op, m)) * i;
            total += power;
            mag += power.abs();
        }
        prop_assert!(total.abs() <= tol.tellegen_rel * mag + 1e-21,
            "branch powers sum to {total:e} of {mag:e}\n{src}");
    }
}

/// The generator itself: circuits are connected, sources are valid, and
/// the netlist text is well-formed. This runs now, before the simulator
/// exists, so the property tests are known to exercise real circuits.
#[test]
fn generator_builds_valid_networks() {
    for seed in 0..500 {
        let net = Network::random(seed);
        assert!(net.nodes >= 1);
        assert!(!net.isources.is_empty());
        assert!(net.vsources.len() <= 1);
        // Every node reaches ground through resistors.
        let mut reached = vec![false; net.nodes + 1];
        reached[0] = true;
        loop {
            let mut changed = false;
            for &(a, b, _) in &net.resistors {
                if reached[a] != reached[b] {
                    reached[a] = true;
                    reached[b] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        assert!(reached.iter().all(|&r| r), "seed {seed}: floating node");
        for &(a, b, _) in net.resistors.iter().chain(&net.isources) {
            assert_ne!(a, b, "seed {seed}: element shorted to itself");
        }
        let text = net.netlist(&vec![1.0; net.source_count()]);
        assert!(text.ends_with(".op\n.end\n"));
        assert_eq!(
            text.lines().count(),
            1 + net.resistors.len() + net.source_count() + 2
        );
    }
}
