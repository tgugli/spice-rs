//! Differential tests: each netlist in `tests/netlists/` against ngspice's
//! output in `tests/golden/`, within `tolerances.toml`.
//!
//! One test per netlist, so a failure names the circuit and each stage can
//! un-ignore exactly the tests it should now pass.

use spice_acceptance::check_against_golden;

macro_rules! golden {
    ($($name:ident: $reason:literal,)*) => {$(
        #[test]
        #[ignore = $reason]
        fn $name() {
            check_against_golden(stringify!($name));
        }
    )*};
}

golden! {
    dc_divider: "stage 1: parser and linear DC not implemented yet",
    dc_bridge: "stage 1: parser and linear DC not implemented yet",
    dc_ladder: "stage 1: parser and linear DC not implemented yet",
    dc_isource: "stage 1: parser and linear DC not implemented yet",
    dc_two_sources: "stage 1: parser and linear DC not implemented yet",
    dc_suffixes: "stage 1: parser and linear DC not implemented yet",
    dc_lc_op: "stage 1: parser and linear DC not implemented yet",
    diode_forward: "stage 2: Newton-Raphson and diode not implemented yet",
    diode_reverse: "stage 2: Newton-Raphson and diode not implemented yet",
    diode_params: "stage 2: Newton-Raphson and diode not implemented yet",
    diode_bridge_dc: "stage 2: Newton-Raphson and diode not implemented yet",
    diode_clamp: "stage 2: Newton-Raphson and diode not implemented yet",
    tran_rc_step: "stage 3: transient not implemented yet",
    tran_rl_step: "stage 3: transient not implemented yet",
    tran_rlc_under: "stage 3: transient not implemented yet",
    tran_rlc_over: "stage 3: transient not implemented yet",
    tran_rc_sine: "stage 3: transient not implemented yet",
    tran_halfwave: "stage 3: transient not implemented yet",
    tran_pulse_train: "stage 3: transient not implemented yet",
    ac_rc_lowpass: "stage 4: AC not implemented yet",
    ac_rlc_series: "stage 4: AC not implemented yet",
    ac_rlc_parallel: "stage 4: AC not implemented yet",
    ac_diode_bias: "stage 4: AC not implemented yet",
}

/// Every netlist has a test above, so a new netlist can't be added without
/// one.
#[test]
fn every_netlist_has_a_differential_test() {
    let source = include_str!("differential.rs");
    let dir = spice_acceptance::repo_path("tests/netlists");
    for entry in std::fs::read_dir(dir).unwrap() {
        let file = entry.unwrap().file_name().into_string().unwrap();
        if let Some(name) = file.strip_suffix(".cir") {
            assert!(
                source.contains(&format!("    {name}: \"")),
                "{name}.cir has no test in differential.rs"
            );
        }
    }
}
