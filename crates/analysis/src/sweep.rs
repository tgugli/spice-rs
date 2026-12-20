//! The DC sweep (`.dc srcname start stop incr`): a DC operating point at
//! each value of one independent voltage or current source, as ngspice's
//! `dctrcurv.c` computes it.
//!
//! - The sweep values are [`spice_netlist::DcSweep::points`]: exactly
//!   ngspice's, accumulated one `incr` at a time.
//! - At each value the swept source's DC value is replaced by the sweep
//!   value (also when the source has no DC value of its own, only a
//!   transient function), and every other source takes its `.op` value.
//! - The first point is solved from scratch, as `.op` is. Each later point
//!   starts its Newton iteration from the previous point's solution and
//!   evaluation points (ngspice's continuation). If that fails, the point
//!   is solved again from scratch, as ngspice falls back to a
//!   full operating point; if that fails too, the sweep fails with an error
//!   that names the sweep value. Each point must pass the same convergence
//!   test as `.op`, so where it starts from changes only how many
//!   iterations it takes, not the answer.

use crate::circuit::Circuit;
use crate::{dc_newton, dc_start, op_point, DcSweep, Options, SimError};
use spice_devices::DcMode;
use spice_netlist::Netlist;

pub(crate) fn run(
    netlist: &Netlist,
    sweep: &spice_netlist::DcSweep,
    options: &Options,
) -> Result<DcSweep, SimError> {
    let netlist_error = |message: String| SimError::Netlist {
        line: sweep.line,
        message,
    };
    let values = sweep.points().map_err(netlist_error)?;
    let name = &sweep.source;
    let index = netlist
        .elements
        .iter()
        .position(|e| &e.name == name)
        .ok_or_else(|| netlist_error(format!(".dc: no element named {name}")))?;
    if !matches!(netlist.elements[index].letter(), 'v' | 'i') {
        return Err(netlist_error(format!(
            ".dc: {name} is not an independent voltage or current source"
        )));
    }

    // The netlist with the swept source at each value in turn. Compiling it
    // afresh at each point keeps the devices' own reading of their source
    // specification the only place a source value is decided; the unknowns
    // are laid out the same way every time, so the previous point's
    // solution is a valid starting guess.
    let mut at_value = netlist.clone();
    let mut result = DcSweep {
        source: name.clone(),
        values: Vec::with_capacity(values.len()),
        ..DcSweep::default()
    };
    let mut x: Vec<f64> = Vec::new();
    let mut eval: Vec<f64> = Vec::new();
    for (k, &value) in values.iter().enumerate() {
        at_value.elements[index]
            .card
            .source
            .get_or_insert_with(Default::default)
            .dc = Some(value);
        let c = Circuit::compile(&at_value)?;
        let n = c.u.len();
        if n > 0 {
            let lin = c.dc_stamps(DcMode::Op)?;
            let context = format!("in the DC sweep at {name} = {value:e}");
            let analysis = format!("dc sweep at {name} = {value:e}");
            let solve = |x: &mut Vec<f64>, eval: &mut Vec<f64>| {
                dc_newton(&c, &lin, x, eval, options, &context, &analysis)
            };
            // A failed continuation, of any kind, is retried from scratch,
            // whose own failure is the one reported.
            let continued = k > 0 && x.len() == n && eval.len() == c.eval_len;
            if !(continued && solve(&mut x, &mut eval).is_ok()) {
                x = vec![0.0; n];
                eval = dc_start(&c);
                solve(&mut x, &mut eval)?;
            }
        }
        let op = op_point(&c, &x);
        for (signals, point) in [
            (&mut result.voltages, op.voltages),
            (&mut result.currents, op.currents),
        ] {
            for (signal, v) in point {
                signals
                    .entry(signal)
                    .or_insert_with(|| Vec::with_capacity(values.len()))
                    .push(v);
            }
        }
        result.values.push(value);
    }
    Ok(result)
}
