//! Temperature behaviour that needs a whole circuit to show.

use spice_analysis::{run, AnalysisResult};

/// `RBM` is `RB` at `TNOM` by default and doesn't follow `TRB1`, so away
/// from `TNOM` the base resistance depends on the bias. The value is
/// ngspice-47's.
#[test]
fn a_base_resistance_with_trb_depends_on_the_bias_when_hot() {
    let netlist = spice_netlist::parse(
        "t\nV1 s 0 10\nRb s b 2k\nQ1 s b 0 qn\nRl s 0 1k\n\
         .model qn NPN(IS=1e-15 BF=100 IKF=20m RB=200 TRB1=5m)\n.temp 127\n.op\n.end\n",
    )
    .unwrap();
    let result = run(&netlist).unwrap();
    let [AnalysisResult::Op(op)] = &result[..] else {
        panic!("not an operating point")
    };
    let v = op.voltages["b"];
    assert!((v - 1.675431).abs() < 1e-6, "{v}");
}
