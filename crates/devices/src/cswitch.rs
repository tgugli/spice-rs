//! `Wxxx n+ n- vname model [on|off]` with `.model name CSW(IT= IH= RON=
//! ROFF=)`: a current-controlled switch, as ngspice-42's `csw` device.
//!
//! Supported input: two nodes, the controlling element, a model name and the
//! flags `on` and `off` (the last one given wins; `off` is the default). No
//! values or parameters. The control is the controlling element's branch
//! current (positive into its + node, as `i(vname)` is reported), so it must
//! be an element with one, such as a voltage source; an unknown name or one
//! without a branch current is a line-numbered error. The model takes `IT`
//! (threshold, A, default 0), `IH` (hysteresis, A, default 0, may be
//! negative), `RON` (default 1 ohm) and `ROFF` (default `1 / GMIN`, 1e12
//! ohms), both positive; any other model parameter is refused.
//!
//! It behaves as the voltage-controlled switch ([`crate::vswitch`]) does in
//! every analysis, with the control current in place of the control
//! voltage, except where ngspice's `CSWload` differs from `SWload`: with a
//! positive `IH`, a control inside the band keeps the last accepted state
//! rather than the iteration's, so at an operating point (where the last
//! accepted state is off) a switch in its band is off even with `on`.

use crate::vswitch::{build_switch, Control, Flavor, SwitchModel};
use crate::{Build, Device, DeviceError};
use spice_netlist::{Element, Model};

/// Check a `.model ... CSW(...)` card.
pub fn check_model(_name: &str, m: &Model) -> Result<(), DeviceError> {
    SwitchModel::from_model(m, Flavor::Current).map(|_| ())
}

pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    let control = Control::Current {
        source: e.card.refs[0].clone(),
        k: usize::MAX,
    };
    build_switch(e, b, Flavor::Current, control)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::bench;
    use crate::{registry, Bind, History};
    use spice_netlist::parse;

    #[test]
    fn the_control_is_the_named_branch_current() {
        // Nodes a (0), b (1); V1's branch is unknown 2.
        let b = bench(
            "V1 b 0 1\nW1 a 0 V1 wm\nR1 a 0 1k\n.model wm CSW(IT=1m IH=0.5m RON=10 ROFF=1meg)",
        );
        let w = &b.devices[1];
        let nl = w.nonlinear().unwrap();
        let mut eval = [0.0; 2];
        nl.dc_start(&mut eval);
        // 2 mA through V1 turns it on; -2 mA leaves it off.
        assert!(nl.limit(&[0.0, 1.0, 2e-3], &mut eval));
        assert_eq!(eval[0], 1.0);
        assert!(nl.limit(&[0.0, 1.0, -2e-3], &mut eval));
        assert_eq!(eval[0], 0.0);
        // In the band W keeps the last accepted state (eval[1]).
        eval = [1.0, 0.0];
        assert!(nl.limit(&[0.0, 1.0, 1e-3], &mut eval));
        assert_eq!(eval[0], 0.0);
        // Transient: held per accepted point.
        let r = w.reactive().unwrap();
        let mut hist = [History::default()];
        r.tran_init(&[0.0, 1.0, 2e-3], &mut hist);
        nl.accept(&[1.0, 0.0], &mut hist);
        assert_eq!(hist[0].dy, 1.0);
        nl.eval_from(&[0.0, 1.0, 1e-3], &hist, &mut eval);
        assert_eq!(eval, [1.0, 1.0]);
        assert!(!nl.limit(&[0.0, 1.0, 1e-3], &mut eval));
    }

    #[test]
    fn a_bad_controlling_source_is_a_line_numbered_error() {
        for (body, want) in [
            ("W1 a 0 Vx wm\nR1 a 0 1k", "unknown controlling source vx"),
            ("W1 a 0 R1 wm\nR1 a 0 1k", "r1 has no branch current"),
        ] {
            let n = parse(&format!("t\n{body}\n.model wm CSW\n.end\n")).unwrap();
            let node = |_: &str| Some(0);
            let b = Build::new(&n, &node);
            let mut d = registry::build(&n.elements[0], &b).unwrap();
            let none = |_: &str| None;
            let e = d.bind(&Bind::new(&[], &[], &n, &none)).err().unwrap();
            assert!(
                matches!(&e, DeviceError::Netlist { line: 2, message } if message.contains(want)),
                "{body}: {e}"
            );
        }
    }

    #[test]
    fn model_type_and_parameters_are_checked() {
        for body in [
            "W1 a 0 V1 sm\nV1 b 0 1\n.model sm SW",
            "W1 a 0 V1 wm closed\nV1 b 0 1\n.model wm CSW",
        ] {
            let n = parse(&format!("t\n{body}\n.end\n")).unwrap();
            let node = |_: &str| Some(0);
            let b = Build::new(&n, &node);
            assert!(build(&n.elements[0], &b).is_err(), "{body}");
        }
        let n = parse("t\n.model wm CSW(VT=1)\n.end\n").unwrap();
        let e = check_model("wm", &n.models["wm"]).unwrap_err();
        assert!(e.to_string().starts_with("line 2: "), "{e}");
    }
}
