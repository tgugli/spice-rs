//! Circuits that the solver must not take more work for than they need,
//! counted in orderings and factor entries, which don't depend on the machine.

use spice_analysis::{run, AnalysisResult};
use spice_mna::take_work;

/// Chains of ten CMOS inverters, each driving a wire of four segments and
/// taking its supply from a point of a square resistor grid.
fn logic_on_a_supply_grid(chains: usize) -> String {
    let side = (20.0 * chains as f64).sqrt().round() as usize;
    let mut src = String::from(
        "logic on a supply grid\nVDD vs 0 1.8\nVIN in 0 0\n\
         .model nm NMOS(VTO=0.45 KP=300u GAMMA=0.4 PHI=0.8 LAMBDA=0.1)\n\
         .model pm PMOS(VTO=-0.45 KP=100u GAMMA=0.4 PHI=0.8 LAMBDA=0.1)\n",
    );
    for i in 0..side {
        for j in 0..side {
            if j + 1 < side {
                src += &format!("Rh{i}_{j} g{i}_{j} g{i}_{} 0.5\n", j + 1);
            }
            if i + 1 < side {
                src += &format!("Rv{i}_{j} g{i}_{j} g{}_{j} 0.5\n", i + 1);
            }
            if i % 8 == 4 && j % 8 == 4 {
                src += &format!("Rb{i}_{j} vs g{i}_{j} 0.1\n");
            }
        }
    }
    for c in 0..chains {
        for s in 0..10 {
            let gate = match s {
                0 => "in".to_owned(),
                _ => format!("c{c}s{}w4", s - 1),
            };
            let tap = 2 * (10 * c + s);
            let supply = format!("g{}_{}", tap / side % side, tap % side);
            let (q, wp) = (format!("c{c}s{s}"), 2 + c % 3);
            src += &format!(
                "MP{q} {q}w0 {gate} {supply} {supply} pm L=0.18u W={wp}u\n\
                 MN{q} {q}w0 {gate} 0 0 nm L=0.18u W=1u\n"
            );
            for w in 0..4 {
                src += &format!("R{q}{w} {q}w{w} {q}w{} {}\n", w + 1, 20 + s);
            }
        }
    }
    src + ".op\n.end\n"
}

/// On the way to the operating point, Newton iterates turn drivers off and
/// swap the drains and sources of others. The first used to fill the matrix
/// in (at 100,000 nodes, one factorization took 97 s in place of 2 s), and
/// the second to order and factor it afresh every time.
#[test]
fn logic_on_a_supply_grid_does_not_fill_in() {
    let chains = 160;
    let n = spice_netlist::parse(&logic_on_a_supply_grid(chains)).unwrap();
    take_work();
    let results = run(&n).unwrap();
    let work = take_work();
    let AnalysisResult::Op(op) = &results[0] else {
        panic!("not an operating point");
    };
    // The input is low, so every other stage is high.
    for c in 0..chains {
        for s in 0..10 {
            let v = op.voltages[&format!("c{c}s{s}w4")];
            let want = if s % 2 == 0 { 1.8 } else { 0.0 };
            assert!((v - want).abs() < 1e-3, "chain {c}, stage {s}: {v}");
        }
    }
    let nodes = op.voltages.len();
    assert!(nodes > 11_000, "{nodes} nodes");
    // About 19 entries per node with every pivot on the diagonal; it was 44
    // when the matrix filled in.
    assert!(work.most_entries < 25 * nodes, "{nodes} nodes: {work:?}");
    // The structure never changes; it was ordered 22 times or more.
    assert_eq!(work.orderings, 1, "{nodes} nodes: {work:?}");
}
