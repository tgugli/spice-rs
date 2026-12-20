//! `Gxxx n+ n- nc+ nc- gm`, a voltage-controlled current source: not
//! implemented yet.
//!
//! The parser already splits the line (see `spice_netlist::layout`). Building
//! one refuses the netlist with a line-numbered error. To implement the
//! device, replace [`build`] with the real thing in this file only; the
//! registry already points here.

use crate::device::not_supported_yet;
use crate::{Build, Device, DeviceError};
use spice_netlist::Element;

/// Refuses: voltage-controlled current sources are not supported yet.
pub fn build(e: &Element, _b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    Err(not_supported_yet(e, "voltage-controlled current sources"))
}
