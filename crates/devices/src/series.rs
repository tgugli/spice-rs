//! Series resistances between a device's terminals and the nodes inside it.

use crate::noise::{self, NoiseSource};
use crate::{ac, Ac, Lin, Node, Unknowns};
use spice_mna::System;

/// A device's terminal and the node inside the device behind it, which
/// differ if there is a resistance between them.
pub(crate) struct Lead {
    terminal: Node,
    /// `terminal` itself without resistance; otherwise the internal node,
    /// set in [`bind`].
    inner: Node,
    /// The name of the internal node, for error messages, if there is one.
    internal: Option<String>,
    /// The resistance as a conductance, S; `None` if there is none, or if it
    /// depends on the bias and is the device's to stamp.
    siemens: Option<f64>,
}

impl Lead {
    /// A lead with a constant conductance `siemens`, or no resistance if
    /// that is 0. `internal` names its internal node.
    pub fn new(terminal: Node, siemens: f64, internal: String) -> Lead {
        let resists = siemens > 0.0;
        Lead {
            terminal,
            inner: terminal,
            internal: resists.then_some(internal),
            siemens: resists.then_some(siemens),
        }
    }

    /// A lead whose resistance the device itself stamps.
    pub fn varying(terminal: Node, internal: String) -> Lead {
        Lead {
            terminal,
            inner: terminal,
            internal: Some(internal),
            siemens: None,
        }
    }

    pub fn terminal(&self) -> Node {
        self.terminal
    }

    pub fn inner(&self) -> Node {
        self.inner
    }
}

/// The conductance of a resistance of `ohms`, 0 for none.
pub(crate) fn siemens(ohms: f64) -> f64 {
    if ohms > 0.0 {
        1.0 / ohms
    } else {
        0.0
    }
}

/// The leads of a field-effect transistor `name` at its drain and source,
/// whose series resistances `RD` and `RS` have conductances `siemens`.
pub(crate) fn channel_leads(name: &str, terminals: [Node; 2], siemens: [f64; 2]) -> [Lead; 2] {
    let [d, s] = terminals;
    let lead = |terminal, siemens, end, r| {
        let node = format!("the internal {end} node of {name} (between {r} and the channel)");
        Lead::new(terminal, siemens, node)
    };
    [
        lead(d, siemens[0], "drain", "RD"),
        lead(s, siemens[1], "source", "RS"),
    ]
}

/// The internal nodes, for [`Device::unknowns`](crate::Device::unknowns).
pub(crate) fn unknowns(leads: &[Lead]) -> Unknowns {
    Unknowns {
        internal: leads.iter().filter_map(|l| l.internal.clone()).collect(),
        ..Unknowns::default()
    }
}

/// Take the internal nodes' places, for [`Device::bind`](crate::Device::bind).
pub(crate) fn bind(leads: &mut [Lead], nodes: &[usize]) {
    let internal = leads.iter_mut().filter(|l| l.internal.is_some());
    for (lead, &node) in internal.zip(nodes) {
        lead.inner = Some(node);
    }
}

/// The constant resistances: their ends and conductances.
fn constant(leads: &[Lead]) -> impl Iterator<Item = (Node, Node, f64)> + '_ {
    leads
        .iter()
        .filter_map(|l| Some((l.terminal, l.inner, l.siemens?)))
}

/// The constant resistances' stamps, at DC and in a transient.
pub(crate) fn linear(leads: &[Lead], out: &mut Vec<Lin>) {
    out.extend(constant(leads).map(|(a, b, g)| Lin::G { a, b, g }));
}

/// The constant resistances' stamps in an AC system.
pub(crate) fn load_ac(leads: &[Lead], sys: &mut System, a: &Ac) {
    for (p, q, g) in constant(leads) {
        ac::conductance(sys, a.n, p, q, g);
    }
}

/// The constant resistances' thermal noise, at thermal voltage `vt`.
pub(crate) fn noise(leads: &[Lead], vt: f64) -> impl Iterator<Item = NoiseSource> + '_ {
    constant(leads).map(move |(a, b, g)| noise::thermal(a, b, g, vt))
}

/// Give each internal node the voltage of its terminal, for
/// [`Device::uic_unknowns`](crate::Device::uic_unknowns).
pub(crate) fn at_terminals(leads: &[Lead], x: &mut [f64]) {
    for l in leads {
        if let Some(i) = l.inner {
            x[i] = l.terminal.map_or(0.0, |t| x[t]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_node_for_each_lead_that_has_a_resistance() {
        let name = |s: &str| s.to_string();
        let mut leads = [
            Lead::new(Some(0), siemens(50.0), name("a")),
            Lead::new(Some(1), siemens(0.0), name("b")),
            Lead::varying(None, name("c")),
        ];
        assert_eq!(unknowns(&leads).internal, ["a", "c"]);
        bind(&mut leads, &[7, 8]);
        assert_eq!(
            leads.each_ref().map(Lead::inner),
            [Some(7), Some(1), Some(8)]
        );
        // The one that varies is not stamped here.
        let mut out = Vec::new();
        linear(&leads, &mut out);
        let g = 1.0 / 50.0;
        assert_eq!(
            out,
            [Lin::G {
                a: Some(0),
                b: Some(7),
                g
            }]
        );
        let mut x = vec![3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
        at_terminals(&leads, &mut x);
        assert_eq!(x[7..], [3.0, 0.0]);
    }
}
