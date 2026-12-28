//! `.options`: what each entry of [`spice_netlist::Netlist::options`] does.
//!
//! Every option is in one of three groups, and nothing is dropped silently:
//! - **Honored**: `gmin` (the conductance across every junction, through
//!   [`spice_devices::Build::gmin`]), `reltol`, `vntol` and `abstol`
//!   (tolerances), `itl1` and `itl4` (iteration caps), `temp` and `tnom`
//!   (the circuit's and the model parameters' temperatures, °C, through
//!   [`spice_devices::Build`]), `method` and `maxord` (the transient's
//!   integration), and `gminsteps` and `srcsteps`: 0 turns gmin or source
//!   stepping off, and any other number leaves it on, with this
//!   simulator's own adaptive steps. The tolerances and
//!   caps only ever ask for more than the built-in values, which are
//!   already tighter and larger than ngspice's defaults in most cases: a
//!   netlist's `reltol=1e-3` doesn't make an answer worse. `vrefmin`, the
//!   top of the lowest voltage bin in transient step control (this simulator's
//!   own option, see the `tran` module), is taken as given: lower is more
//!   accurate for small signals, higher is faster.
//! - **Harmless** ([`HARMLESS`]): options that control ngspice's own solver,
//!   error estimates or printing. They can't change a correct answer, so
//!   they are accepted and do nothing.
//! - **Refused**: everything else, by name. An option that changes the
//!   circuit or its models and isn't supported must not be ignored.

use crate::{Integration, Options, SimError};
use spice_devices::ZERO_CELSIUS;
use spice_netlist::OptionValue;
use std::collections::BTreeMap;

/// Options accepted without effect: error estimates and iteration limits
/// this simulator controls itself, the linear solver's pivoting, and what
/// is printed or saved.
const HARMLESS: &[&str] = &[
    "chgtol",
    "trtol",
    "itl2",
    "itl3",
    "itl5",
    "itl6",
    "minbreak",
    "bypass",
    "noopiter",
    "pivrel",
    "pivtol",
    "klu",
    "sparse",
    // (The command line reads these two, for what it says about the run.)
    "acct",
    "noacct",
    "list",
    "nolist",
    "mod",
    "nomod",
    "node",
    "page",
    "nopage",
    "opts",
    "noinit",
    "numdgt",
    "limpts",
    "limtim",
    "cptime",
    "ingold",
    "post",
    "probe",
    "brief",
    "width",
    "warn",
    "savecurrents",
    "keepopinfo",
];

/// `base` with the netlist's options applied, or the first one (by name)
/// that isn't supported or has an invalid value.
pub(crate) fn apply(
    options: &BTreeMap<String, OptionValue>,
    base: &Options,
) -> Result<Options, SimError> {
    let mut out = base.clone();
    for (name, value) in options {
        let positive = || match value {
            OptionValue::Number(v) if *v > 0.0 && v.is_finite() => Ok(*v),
            _ => Err(SimError::Unsupported(format!(
                ".options {name} must be a positive number"
            ))),
        };
        let whole = |least: f64, most: f64| match value {
            OptionValue::Number(v) if v.fract() == 0.0 && (least..=most).contains(v) => Ok(*v),
            _ => Err(SimError::Unsupported(format!(
                ".options {name} must be a whole number from {least} to {most}"
            ))),
        };
        match name.as_str() {
            // Read by the devices; only checked here.
            "gmin" => {
                positive()?;
            }
            "temp" | "tnom" => match value {
                OptionValue::Number(c) if *c > -ZERO_CELSIUS && c.is_finite() => {}
                _ => {
                    return Err(SimError::Unsupported(format!(
                        ".options {name} must be a temperature above {} C",
                        -ZERO_CELSIUS
                    )))
                }
            },
            "method" => {
                out.method = match value {
                    OptionValue::Word(w) if w == "gear" => Integration::Gear,
                    OptionValue::Word(w) if w == "trap" || w == "trapezoidal" => {
                        Integration::Trapezoidal
                    }
                    _ => {
                        return Err(SimError::Unsupported(
                            ".options method must be trap or gear".into(),
                        ))
                    }
                }
            }
            "maxord" => out.max_order = whole(1.0, 6.0)? as usize,
            "gminsteps" => out.gmin_stepping = whole(0.0, 1e6)? != 0.0,
            "srcsteps" => out.source_stepping = whole(0.0, 1e6)? != 0.0,
            "reltol" => out.reltol = out.reltol.min(positive()?),
            "vntol" => out.vntol = out.vntol.min(positive()?),
            "abstol" => out.abstol = out.abstol.min(positive()?),
            "vrefmin" => match value {
                OptionValue::Number(v) if *v >= 0.0 && v.is_finite() => out.vrefmin = *v,
                _ => {
                    return Err(SimError::Unsupported(
                        ".options vrefmin must be a number of volts, 0 or more".into(),
                    ))
                }
            },
            // (A float to integer cast saturates.)
            "itl1" => out.dc_max_iterations = out.dc_max_iterations.max(positive()? as usize),
            "itl4" => out.tran_max_iterations = out.tran_max_iterations.max(positive()? as usize),
            h if HARMLESS.contains(&h) => {}
            _ => {
                return Err(SimError::Unsupported(format!(
                    ".options {name} is not supported, and ignoring it could change the answer"
                )))
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{run, AnalysisResult};

    fn applied(card: &str) -> Result<Options, SimError> {
        let n = spice_netlist::parse(&format!("t\n.options {card}\n.end\n")).unwrap();
        apply(&n.options, &Options::default())
    }

    #[test]
    fn tolerances_only_tighten_and_caps_only_grow() {
        let builtin = Options::default();
        let loose = applied("reltol=1e-3 abstol=1n vntol=1m itl1=10 itl4=5").unwrap();
        assert_eq!(loose.newton_tolerances(), builtin.newton_tolerances());
        assert_eq!(loose.dc_max_iterations, builtin.dc_max_iterations);
        assert_eq!(loose.tran_max_iterations, builtin.tran_max_iterations);
        let tight = applied("reltol=1e-11 abstol=1e-18 vntol=1e-14 itl1=500 itl4=60").unwrap();
        let t = tight.newton_tolerances();
        assert_eq!((t.reltol, t.vntol, t.abstol), (1e-11, 1e-14, 1e-18));
        assert_eq!(
            (tight.dc_max_iterations, tight.tran_max_iterations),
            (500, 60)
        );
    }

    #[test]
    fn vrefmin_is_taken_as_given() {
        assert_eq!(applied("noacct").unwrap().vrefmin, 0.5);
        for (card, want) in [
            ("vrefmin=10m", 0.01),
            ("VREFMIN=5", 5.0),
            ("vrefmin=0", 0.0),
        ] {
            assert_eq!(applied(card).unwrap().vrefmin, want, "{card}");
        }
        for card in ["vrefmin=-1", "vrefmin", "vrefmin=low"] {
            assert!(applied(card).is_err(), "{card}");
        }
    }

    #[test]
    fn unsupported_options_are_refused_by_name() {
        for card in ["scale=1u", "rshunt=1e12", "xyzzy"] {
            let name = card.split('=').next().unwrap();
            let e = applied(card).unwrap_err().to_string();
            assert!(e.contains(&format!(".options {name} ")), "{card}: {e}");
        }
        for card in [
            "gmin=0",
            "gmin=-1n",
            "gmin",
            "gmin=big",
            "reltol=0",
            "temp=-274",
            "temp",
            "tnom=hot",
            "method=euler",
            "method=2",
            "maxord=0",
            "maxord=2.5",
            "maxord=7",
            "gminsteps=-1",
            "srcsteps",
        ] {
            assert!(applied(card).is_err(), "{card}");
        }
        assert!(applied("noacct trtol=7 pivtol=1e-13").is_ok());
    }

    #[test]
    fn integration_and_stepping_options_are_honored() {
        let d = Options::default();
        assert_eq!((d.method, d.max_order), (Integration::Trapezoidal, 2));
        assert!(d.gmin_stepping && d.source_stepping);
        let o = applied("method=GEAR maxord=3 gminsteps=0 srcsteps=0").unwrap();
        assert_eq!((o.method, o.max_order), (Integration::Gear, 3));
        assert!(!o.gmin_stepping && !o.source_stepping);
        let o = applied("method=trap gminsteps=10 srcsteps=1 temp=-40 tnom=25").unwrap();
        assert_eq!(o, d);
    }

    #[test]
    fn a_tighter_reltol_makes_a_transient_more_accurate() {
        // An RC charging from 0 to 1 V; the exact answer is 1 - exp(-t / RC).
        let error = |card: &str| {
            let n = spice_netlist::parse(&format!(
                "t\n{card}\nV1 in 0 PULSE(0 1 0 1n 1n 1 2)\nR1 in out 1k\nC1 out 0 1u\n\
                 .tran 100u 5m\n.end\n"
            ))
            .unwrap();
            match &run(&n).unwrap()[..] {
                [AnalysisResult::Tran(w)] => {
                    let exact = |t: f64| 1.0 - (-(t - 0.5e-9) / 1e-3).exp();
                    let e = w
                        .time
                        .iter()
                        .zip(&w.voltages["out"])
                        .skip_while(|(t, _)| **t < 1e-6);
                    e.map(|(t, v)| (v - exact(*t)).abs()).fold(0.0, f64::max)
                }
                other => panic!("{other:?}"),
            }
        };
        let (default, loose, tight) = (
            error(""),
            error(".options reltol=0.01"),
            error(".options reltol=1e-7"),
        );
        assert_eq!(default, loose);
        assert!(tight < default / 4.0, "{tight:e} vs {default:e}");
    }

    #[test]
    fn gmin_reaches_every_junction_and_the_switches_default_roff() {
        // 1 V in reverse across a junction whose own current is negligible:
        // the current is gmin, times the junctions in parallel.
        for (body, junctions) in [
            ("D1 0 a dm\n.model dm D(IS=1e-30)", 1.0),
            // The base-collector junction; the substrate one sees 1 V too.
            ("Q1 a 0 0 qm\n.model qm NPN(IS=1e-30)", 2.0),
            ("J1 a 0 a jm\n.model jm NJF(IS=1e-30 VTO=-0.1)", 2.0),
            ("M1 a 0 0 0 mm\n.model mm NMOS(IS=1e-30 VTO=1)", 1.0),
            ("S1 a 0 0 0 sm\n.model sm SW(VT=1)", 1.0),
        ] {
            for (card, gmin) in [("", 1e-12), (".options gmin=1n", 1e-9)] {
                let src = format!("t\n{card}\nV1 a 0 1\n{body}\n.op\n.end\n");
                match &run(&spice_netlist::parse(&src).unwrap()).unwrap()[..] {
                    [AnalysisResult::Op(op)] => {
                        let (i, want) = (-op.currents["v1"], junctions * gmin);
                        assert!((i - want).abs() <= 1e-6 * want, "{body} {card}: {i:e}");
                    }
                    other => panic!("{other:?}"),
                }
            }
        }
    }
}
