//! The DC sweep (`.dc name start stop incr [name2 start2 stop2 incr2]`): a
//! DC operating point at each value of one independent source or resistor,
//! or of the circuit's temperature (`.dc temp`, °C), for each value of an
//! optional second one, as ngspice's `dctrcurv.c` computes it.
//!
//! - The sweep values are [`spice_netlist::DcSweep::points`]: exactly
//!   ngspice's, accumulated one `incr` at a time.
//! - At each value the swept source's DC value is replaced by the sweep
//!   value (also when the source has no DC value of its own, only a
//!   transient function), and every other source takes its `.op` value. A
//!   swept resistor's resistance is replaced; a sweep that takes it to
//!   exactly zero is refused, as a zero resistance is anywhere. A swept
//!   temperature replaces `.options temp`, so a device with its own `temp=`
//!   keeps that.
//! - The first point is solved from scratch, as `.op` is. Each later point
//!   starts its Newton iteration from the previous point's solution and
//!   evaluation points (ngspice's continuation). If that fails, the point
//!   is solved again from scratch, as ngspice falls back to a full
//!   operating point (gmin and source stepping included); if that fails too,
//!   the sweep fails with an error that names the sweep value. Each point
//!   must pass the same convergence test as `.op`, so where it starts from
//!   changes only how many iterations it takes, not the answer (unless the
//!   circuit has several).
//! - A nested sweep runs the first (inner) one in full at each value of the
//!   second, starting from scratch each time, as ngspice does.

use crate::circuit::Circuit;
use crate::{dc_newton, initial, op_point, DcSweep, Options, SimError};
use spice_devices::{verilog_a::Modules, DcMode, ZERO_CELSIUS};
use spice_netlist::{Netlist, OptionValue, SWEEP_TEMPERATURE};
use spice_timing::{self as timing, Counter};

/// What a sweep changes: an element, by its index in the netlist, or the
/// temperature.
#[derive(Debug, Clone, Copy)]
enum Target {
    /// The DC value of an independent source.
    Source(usize),
    /// The resistance of a resistor.
    Resistor(usize),
    /// The circuit's temperature, °C.
    Temperature,
}

impl Target {
    fn find(netlist: &Netlist, sweep: &spice_netlist::DcSweep) -> Result<Target, SimError> {
        let error = |message: String| {
            Err(SimError::Netlist {
                line: sweep.line,
                message,
            })
        };
        let name = &sweep.source;
        if name == SWEEP_TEMPERATURE {
            let values = points(sweep)?;
            return match values.iter().find(|t| **t <= -ZERO_CELSIUS) {
                Some(t) => error(format!(".dc temp: {t} C is not above absolute zero")),
                None => Ok(Target::Temperature),
            };
        }
        let Some(index) = netlist.elements.iter().position(|e| &e.name == name) else {
            return error(format!(".dc: no element named {name}"));
        };
        match netlist.elements[index].letter() {
            'v' | 'i' => Ok(Target::Source(index)),
            'r' => Ok(Target::Resistor(index)),
            _ => error(format!(
                ".dc: {name} is not an independent source or a resistor"
            )),
        }
    }

    fn set(self, netlist: &mut Netlist, value: f64) {
        match self {
            Target::Source(i) => {
                netlist.elements[i]
                    .card
                    .source
                    .get_or_insert_with(Default::default)
                    .dc = Some(value)
            }
            Target::Resistor(i) => {
                // A resistor sized by its model has no value of its own, but
                // takes one in place of its size.
                let values = &mut netlist.elements[i].card.values;
                values.clear();
                values.push(value);
            }
            Target::Temperature => {
                netlist
                    .options
                    .insert(SWEEP_TEMPERATURE.into(), OptionValue::Number(value));
            }
        }
    }
}

fn points(sweep: &spice_netlist::DcSweep) -> Result<Vec<f64>, SimError> {
    sweep.points().map_err(|message| SimError::Netlist {
        line: sweep.line,
        message,
    })
}

pub(crate) fn run(
    netlist: &Netlist,
    sweep: &spice_netlist::DcSweep,
    options: &Options,
    modules: &Modules,
) -> Result<DcSweep, SimError> {
    let values = points(sweep)?;
    let target = Target::find(netlist, sweep)?;
    // The outer sweep's points, or one pass without one.
    let passes: Vec<Option<(Target, &str, f64)>> = match sweep.outer.as_deref() {
        None => vec![None],
        Some(outer) => {
            let target = Target::find(netlist, outer)?;
            points(outer)?
                .into_iter()
                .map(|v| Some((target, outer.source.as_str(), v)))
                .collect()
        }
    };

    // The netlist with the swept elements at each value in turn. Compiling
    // it afresh at each point keeps the devices' own reading of their
    // values the only place they are decided; the unknowns
    // are laid out the same way every time, so the previous point's
    // solution is a valid starting guess.
    let mut at_value = netlist.clone();
    let name = &sweep.source;
    let total = values.len() * passes.len();
    let mut result = DcSweep {
        source: name.clone(),
        values: Vec::with_capacity(total),
        ..DcSweep::default()
    };
    for pass in passes {
        let mut outer_at = String::new();
        if let Some((target, name, value)) = pass {
            target.set(&mut at_value, value);
            outer_at = format!(", {name} = {value:e}");
        }
        // The previous point's solution and evaluation points, and whether it was
        // the first.
        let mut previous: Option<(Vec<f64>, Vec<f64>, bool)> = None;
        for &value in &values {
            timing::count(Counter::SweepPoints, 1);
            target.set(&mut at_value, value);
            let c = Circuit::compile(&at_value, modules)?;
            let mut x = Vec::new();
            if c.u.len() > 0 {
                let lin = c.dc_stamps(DcMode::Op)?;
                let context = format!("in the DC sweep at {name} = {value:e}{outer_at}");
                let analysis = format!("dc sweep at {name} = {value:e}{outer_at}");
                // A failed continuation, of any kind, is retried from
                // scratch, whose own failure is the one reported.
                let is_first = previous.is_none();
                let continued = previous
                    .filter(|(x, eval, _)| x.len() == c.u.len() && eval.len() == c.eval_len)
                    .and_then(|(mut x, mut eval, first)| {
                        for (d, slot, _) in c.nonlinear() {
                            d.resume(&mut eval[slot], first);
                        }
                        dc_newton(&c, &lin, &mut x, &mut eval, options, &context, &analysis)
                            .ok()
                            .map(|_| (x, eval))
                    });
                let solution = match continued {
                    Some(s) => s,
                    None => initial::dc_from_scratch(&c, &lin, options, &context, &analysis)?,
                };
                c.approve(&solution.1)?;
                x.clone_from(&solution.0);
                previous = Some((solution.0, solution.1, is_first));
            } else {
                previous = None;
            }
            let op = op_point(&c, &x);
            for (signals, point) in [
                (&mut result.voltages, op.voltages),
                (&mut result.currents, op.currents),
            ] {
                for (signal, v) in point {
                    signals
                        .entry(signal)
                        .or_insert_with(|| Vec::with_capacity(total))
                        .push(v);
                }
            }
            result.values.push(value);
        }
    }
    Ok(result)
}
