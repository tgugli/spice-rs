//! `Wxxx n+ n- vname model [on|off]` with `.model name CSW(...)`, a current-
//! controlled switch: not implemented yet.
//!
//! The parser already splits the line (see `spice_netlist::layout`), and the
//! parser accepts `.model ... CSW`. Building one refuses the netlist with a
//! line-numbered error. To implement the device, replace [`build`] and
//! [`check_model`] with the real thing in this file only; the registry
//! already points here.

use crate::device::{model_not_supported_yet, not_supported_yet};
use crate::{Build, Device, DeviceError};
use spice_netlist::{Element, Model};

/// Refuses: the model type is not supported yet.
pub fn check_model(name: &str, m: &Model) -> Result<(), DeviceError> {
    Err(model_not_supported_yet(name, m))
}

/// Refuses: current-controlled switches are not supported yet.
pub fn build(e: &Element, _b: &Build) -> Result<Box<dyn Device>, DeviceError> {
    Err(not_supported_yet(e, "current-controlled switches"))
}
