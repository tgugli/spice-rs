//! Command-line entry point: run a netlist and write CSV.
//!
//! `spice-rs <file.cir>` runs every analysis card and writes each `.op`
//! result to stdout as CSV in the `tests/golden` format: a header row of
//! signal names, then one row of values. Node voltages `v(node)` come
//! first, then branch currents `i(element)`, each sorted by name. Several
//! `.op` cards give several CSV blocks, separated by a blank line.
//!
//! Any parse or simulation error goes to stderr with a non-zero exit status
//! and nothing on stdout, so a failed run can't be mistaken for a result.

use spice_analysis::{AnalysisResult, OpPoint};
use std::fmt::Write as _;
use std::process::ExitCode;

/// `x` as ngspice's `wrdata` writes it with 15 digits: `1.000000000000000e+01`.
fn format_value(x: f64) -> String {
    let s = format!("{x:.15e}");
    let (mantissa, exp) = s.split_once('e').expect("{:e} always has an exponent");
    let exp: i32 = exp.parse().expect("{:e} exponent is an integer");
    let sign = if exp < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}", exp.abs())
}

fn op_csv(op: &OpPoint) -> String {
    let columns: Vec<(String, f64)> = op
        .voltages
        .iter()
        .map(|(n, v)| (format!("v({n})"), *v))
        .chain(op.currents.iter().map(|(n, i)| (format!("i({n})"), *i)))
        .collect();
    let mut out = String::new();
    let header: Vec<&str> = columns.iter().map(|(n, _)| n.as_str()).collect();
    let values: Vec<String> = columns.iter().map(|(_, v)| format_value(*v)).collect();
    let _ = writeln!(out, "{}", header.join(","));
    let _ = writeln!(out, "{}", values.join(","));
    out
}

fn run(path: &str) -> Result<String, String> {
    let src = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let netlist = spice_netlist::parse(&src).map_err(|e| format!("{path}:{e}"))?;
    if netlist.analyses.is_empty() {
        eprintln!("spice-rs: {path}: no analysis cards (.op, .tran, .ac); nothing to do");
    }
    let results = spice_analysis::run(&netlist).map_err(|e| format!("{path}: {e}"))?;
    let mut blocks = Vec::new();
    for r in &results {
        match r {
            AnalysisResult::Op(op) => blocks.push(op_csv(op)),
            AnalysisResult::Tran(_) => {
                return Err(format!(
                    "{path}: CSV output for .tran is not implemented yet"
                ))
            }
            AnalysisResult::Ac(_) => {
                return Err(format!("{path}: CSV output for .ac is not implemented yet"))
            }
        }
    }
    Ok(blocks.join("\n"))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [path] = args.as_slice() else {
        eprintln!("usage: spice-rs <file.cir>");
        return ExitCode::from(2);
    };
    match run(path) {
        Ok(csv) => {
            print!("{csv}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("spice-rs: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn values_match_the_golden_format() {
        assert_eq!(format_value(10.0), "1.000000000000000e+01");
        assert_eq!(format_value(-2.5e-3), "-2.500000000000000e-03");
        assert_eq!(format_value(0.0), "0.000000000000000e+00");
        assert_eq!(format_value(1.5e-123), "1.500000000000000e-123");
        let x = 9.144521504017234;
        assert_eq!(format_value(x).parse::<f64>().unwrap(), x, "round trip");
    }

    #[test]
    fn voltages_then_currents() {
        let op = OpPoint {
            voltages: BTreeMap::from([("mid".into(), 7.5), ("in".into(), 10.0)]),
            currents: BTreeMap::from([("v1".into(), -2.5e-3)]),
        };
        assert_eq!(
            op_csv(&op),
            "v(in),v(mid),i(v1)\n1.000000000000000e+01,7.500000000000000e+00,-2.500000000000000e-03\n"
        );
    }
}
