//! Reading a `.model` card's parameters one at a time.

use crate::DeviceError;
use spice_netlist::Model;

/// The parameters of a `.model` card. Every one a model reads becomes a
/// supported one; [`Params::finish`] refuses a card with any other.
pub struct Params<'a> {
    model: &'a Model,
    /// What the model is, for messages: `MOSFET level 2`.
    what: &'static str,
    supported: Vec<&'static str>,
}

impl<'a> Params<'a> {
    pub fn new(model: &'a Model, what: &'static str) -> Params<'a> {
        Params {
            model,
            what,
            supported: Vec::new(),
        }
    }

    /// An error about this card.
    pub fn error(&self, why: String) -> DeviceError {
        DeviceError::at(self.model.line, format!("{} model: {why}", self.what))
    }

    /// Parameter `key`, if the card has it.
    pub fn given(&mut self, key: &'static str) -> Result<Option<f64>, DeviceError> {
        self.supported.push(key);
        let found = self.model.params.iter().find(|(k, _)| k == key);
        match found {
            Some((_, v)) if !v.is_finite() => Err(self.error(format!("{key} must be finite"))),
            other => Ok(other.map(|(_, v)| *v)),
        }
    }

    /// Parameter `key`, which must meet `ok`, described by `must`.
    fn checked(
        &mut self,
        key: &'static str,
        must: &str,
        ok: impl Fn(f64) -> bool,
    ) -> Result<Option<f64>, DeviceError> {
        match self.given(key)? {
            Some(v) if !ok(v) => Err(self.error(format!("{key} must {must}, not {v}"))),
            v => Ok(v),
        }
    }

    /// Whether the card has parameter `key`.
    pub fn has(&self, key: &str) -> bool {
        self.model.params.iter().any(|(k, _)| k == key)
    }

    /// A parameter that chooses between the values in `allowed`.
    pub fn choice(
        &mut self,
        key: &'static str,
        default: u8,
        allowed: &[u8],
    ) -> Result<u8, DeviceError> {
        let Some(v) = self.given(key)? else {
            return Ok(default);
        };
        match allowed.iter().find(|&&a| f64::from(a) == v) {
            Some(&a) => Ok(a),
            None => {
                let list: Vec<_> = allowed.iter().map(u8::to_string).collect();
                Err(self.error(format!(
                    "{key}={v} is not supported (only {})",
                    list.join(", ")
                )))
            }
        }
    }

    pub fn positive(&mut self, key: &'static str) -> Result<Option<f64>, DeviceError> {
        self.checked(key, "be positive", |v| v > 0.0)
    }

    pub fn non_negative(&mut self, key: &'static str) -> Result<Option<f64>, DeviceError> {
        self.checked(key, "not be negative", |v| v >= 0.0)
    }

    /// A parameter at least 0 and below 1.
    pub fn fraction(&mut self, key: &'static str) -> Result<Option<f64>, DeviceError> {
        let ok = |v| (0.0..1.0).contains(&v);
        self.checked(key, "be at least 0 and below 1", ok)
    }

    /// Refuse the card if it has a parameter that nothing asked for.
    pub fn finish(self) -> Result<(), DeviceError> {
        let unknown = |(k, _): &&(String, f64)| !self.supported.contains(&k.as_str());
        match self.model.params.iter().find(unknown) {
            None => Ok(()),
            Some((k, _)) => {
                let mut why = format!("parameter {k:?} is not supported");
                // The BSIM models have hundreds; a list of those helps nobody.
                if self.supported.len() < 100 {
                    let list: Vec<_> = self.supported.iter().map(|k| k.to_uppercase()).collect();
                    why += &format!(" ({})", list.join(", "));
                }
                Err(self.error(why))
            }
        }
    }
}
