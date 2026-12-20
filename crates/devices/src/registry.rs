//! Which module builds each element letter and checks each `.model` type.
//!
//! Every letter and model type the parser accepts is listed here already,
//! most of them pointing at stub modules that refuse the netlist, so
//! implementing a device means editing only its own module.

use crate::{
    bjt, capacitor, cccs, ccvs, cswitch, diode, inductor, isource, jfet, mosfet, mutual, resistor,
    vccs, vcvs, vsource, vswitch, Build, Device, DeviceError,
};
use spice_netlist::{Element, Model};

/// A device module's constructor.
pub type Builder = fn(&Element, &Build) -> Result<Box<dyn Device>, DeviceError>;

/// A device module's `.model` check: every parameter supported and valid.
pub type ModelCheck = fn(&str, &Model) -> Result<(), DeviceError>;

/// The constructor for element letter `letter` (lowercase).
pub fn builder(letter: char) -> Option<Builder> {
    Some(match letter {
        'r' => resistor::build,
        'c' => capacitor::build,
        'l' => inductor::build,
        'v' => vsource::build,
        'i' => isource::build,
        'd' => diode::build,
        'e' => vcvs::build,
        'g' => vccs::build,
        'f' => cccs::build,
        'h' => ccvs::build,
        'k' => mutual::build,
        's' => vswitch::build,
        'w' => cswitch::build,
        'j' => jfet::build,
        'm' => mosfet::build,
        'q' => bjt::build,
        _ => return None,
    })
}

/// The check for `.model` type `kind` (lowercase).
pub fn model_check(kind: &str) -> Option<ModelCheck> {
    Some(match kind {
        "d" => diode::check_model,
        "npn" | "pnp" => bjt::check_model,
        "njf" | "pjf" => jfet::check_model,
        "nmos" | "pmos" => mosfet::check_model,
        "sw" => vswitch::check_model,
        "csw" => cswitch::check_model,
        _ => return None,
    })
}

/// Build the device for element `e`.
pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    match builder(e.letter()) {
        Some(build) => build(e, b),
        None => Err(DeviceError::at(
            e.line,
            format!("{}: unsupported element type", e.name),
        )),
    }
}

/// Check `.model` `name`.
pub fn check_model(name: &str, m: &Model) -> Result<(), DeviceError> {
    match model_check(&m.kind) {
        Some(check) => check(name, m),
        None => Err(DeviceError::at(
            m.line,
            format!("model {name}: type {:?} is not supported", m.kind),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spice_netlist::{layout::layout, MODEL_TYPES};

    #[test]
    fn every_letter_and_model_type_the_parser_accepts_is_registered() {
        for letter in 'a'..='z' {
            assert_eq!(
                layout(letter).is_some(),
                builder(letter).is_some(),
                "{letter}"
            );
        }
        for kind in MODEL_TYPES {
            assert!(model_check(kind).is_some(), "{kind}");
        }
    }

    #[test]
    fn stubs_refuse_with_the_line() {
        let n =
            spice_netlist::parse("t\nR1 a 0 1k\nE1 a 0 b 0 2\nQ1 c b 0 qm\n.model qm NPN\n.end\n")
                .unwrap();
        let node = |_: &str| None;
        let b = Build::new(&n, &node);
        for (e, line) in n.elements[1..].iter().zip([3, 4]) {
            match build(e, &b) {
                Err(DeviceError::Netlist { line: l, message }) => {
                    assert_eq!(l, line);
                    assert!(message.contains("not supported yet"), "{message}");
                }
                Err(other) => panic!("{other}"),
                Ok(_) => panic!("{} was built", e.name),
            }
        }
        let e = check_model("qm", &n.models["qm"]).unwrap_err();
        assert_eq!(
            e.to_string(),
            "line 5: model qm: type NPN is not supported yet"
        );
    }
}
