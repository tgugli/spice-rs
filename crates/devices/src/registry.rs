//! Which module builds each element letter and checks each `.model` type.
//!
//! Every letter and model type the parser accepts is listed here already,
//! each pointing at its own module (a new device starts as a stub there that
//! refuses the netlist), so implementing a device means editing only its own
//! module.

use crate::{
    behavioral, bjt, capacitor, cccs, ccvs, cswitch, diode, inductor, isource, jfet, ltra, mosfet,
    mutual, resistor, tline, urc, vccs, vcvs, verilog_a, vsource, vswitch, Build, Device,
    DeviceError,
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
        'b' => behavioral::build,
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
        't' => tline::build,
        'o' => ltra::build,
        'u' => urc::build,
        'n' => verilog_a::build,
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
        "r" => resistor::check_model,
        "c" => capacitor::check_model,
        "ltra" => ltra::check_model,
        "urc" => urc::check_model,
        _ => return None,
    })
}

/// Build the device for element `e`.
pub fn build(e: &Element, b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    if e.card.behavior.is_some() {
        // B, or a controlled source with an expression.
        return behavioral::build(e, b);
    }
    match builder(e.letter()) {
        Some(build) => build(e, b),
        None => Err(DeviceError::at(
            e.line,
            format!("{}: unsupported element type", e.name),
        )),
    }
}

/// Check `.model` `name` of the netlist that `b` is for.
pub fn check(name: &str, m: &Model, b: &Build) -> Result<(), DeviceError> {
    if !b.netlist.verilog_a.is_empty() && b.modules()?.is_module(&m.kind) {
        return verilog_a::model(name, m, b).map(|_| ());
    }
    check_model(name, m)
}

/// Check `.model` `name`, of a built-in type.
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
    fn refusals_keep_their_line() {
        let n =
            spice_netlist::parse("t\nR1 a 0 1k\nS1 a 0 c 0 sm closed\n.model sm SW(VON=1)\n.end\n")
                .unwrap();
        let node = |_: &str| None;
        let b = Build::new(&n, &node);
        match build(&n.elements[1], &b) {
            Err(DeviceError::Netlist { line, message }) => {
                assert_eq!(line, 3);
                assert!(message.contains("closed"), "{message}");
            }
            Err(other) => panic!("{other}"),
            Ok(_) => panic!("s1 was built"),
        }
        let e = check_model("sm", &n.models["sm"]).unwrap_err();
        assert!(e.to_string().starts_with("line 4: "), "{e}");
    }
}
