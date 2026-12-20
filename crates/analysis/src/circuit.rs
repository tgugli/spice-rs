//! A netlist compiled to unknown indices, and the stamps every analysis
//! shares.

use crate::SimError;
use spice_devices as dev;
use spice_mna::{SolveError, System};
use spice_netlist::{ElementKind, Netlist, SourceSpec, GROUND};
use std::collections::HashMap;

/// Unknown indices: reported node voltages first, in order of first
/// appearance, then internal (unreported) nodes, then one branch current per
/// voltage source and inductor, in netlist order. A circuit without diode
/// series resistances has no internal nodes, so its layout is the one the
/// linear-only simulator used.
pub(crate) struct Unknowns {
    pub nodes: Vec<String>,
    node_index: HashMap<String, usize>,
    /// The diode each internal node belongs to, in order.
    pub internal: Vec<String>,
    /// (element name, unknown index)
    pub branches: Vec<(String, usize)>,
}

impl Unknowns {
    pub fn node(&self, name: &str) -> Option<usize> {
        if name == GROUND {
            None
        } else {
            Some(self.node_index[name])
        }
    }

    fn add_node(&mut self, name: &str) {
        if name != GROUND && !self.node_index.contains_key(name) {
            self.node_index.insert(name.to_owned(), self.nodes.len());
            self.nodes.push(name.to_owned());
        }
    }

    /// Node unknowns, reported and internal.
    pub fn node_count(&self) -> usize {
        self.nodes.len() + self.internal.len()
    }

    pub fn len(&self) -> usize {
        self.node_count() + self.branches.len()
    }

    /// The signal an unknown stands for, as ngspice names it.
    pub fn describe(&self, index: usize) -> String {
        if index < self.nodes.len() {
            format!("v({})", self.nodes[index])
        } else if index < self.node_count() {
            format!(
                "the internal node of {} (between its series resistance and junction)",
                self.internal[index - self.nodes.len()]
            )
        } else {
            let (name, _) = &self.branches[index - self.node_count()];
            format!("i({name})")
        }
    }
}

/// One element, with node and branch indices resolved.
pub(crate) enum Elem<'n> {
    R {
        a: Option<usize>,
        b: Option<usize>,
        ohms: f64,
    },
    C {
        a: Option<usize>,
        b: Option<usize>,
        farads: f64,
    },
    L {
        a: Option<usize>,
        b: Option<usize>,
        k: usize,
        henries: f64,
    },
    V {
        name: &'n str,
        pos: Option<usize>,
        neg: Option<usize>,
        k: usize,
        spec: &'n SourceSpec,
    },
    I {
        name: &'n str,
        pos: Option<usize>,
        neg: Option<usize>,
        spec: &'n SourceSpec,
    },
    /// Index into [`Circuit::diodes`].
    D(usize),
}

/// A diode: an optional series resistance from `anode` to `junction`, then
/// the junction from `junction` to `cathode`.
pub(crate) struct DiodeInst {
    pub anode: Option<usize>,
    /// `anode` itself when there is no series resistance.
    pub junction: Option<usize>,
    pub cathode: Option<usize>,
    pub model: dev::Diode,
    /// Series resistance, ohms; 0 for none.
    pub rs: f64,
}

impl DiodeInst {
    /// The junction voltage in solution `x`.
    pub fn vj(&self, x: &[f64]) -> f64 {
        let v = |n: Option<usize>| n.map_or(0.0, |i| x[i]);
        v(self.junction) - v(self.cathode)
    }
}

pub(crate) struct Circuit<'n> {
    pub u: Unknowns,
    pub elems: Vec<Elem<'n>>,
    pub diodes: Vec<DiodeInst>,
}

impl<'n> Circuit<'n> {
    pub fn compile(netlist: &'n Netlist) -> Result<Circuit<'n>, SimError> {
        let mut u = Unknowns {
            nodes: Vec::new(),
            node_index: HashMap::new(),
            internal: Vec::new(),
            branches: Vec::new(),
        };
        for e in &netlist.elements {
            let (a, b) = match &e.kind {
                ElementKind::Resistor { a, b, .. }
                | ElementKind::Capacitor { a, b, .. }
                | ElementKind::Inductor { a, b, .. } => (a, b),
                ElementKind::VoltageSource { pos, neg, .. }
                | ElementKind::CurrentSource { pos, neg, .. } => (pos, neg),
                ElementKind::Diode { anode, cathode, .. } => (anode, cathode),
            };
            u.add_node(a);
            u.add_node(b);
        }
        for e in &netlist.elements {
            if let ElementKind::Diode { model, .. } = &e.kind {
                if netlist.models[model].rs > 0.0 {
                    u.internal.push(e.name.clone());
                }
            }
        }
        let first_branch = u.node_count();
        for e in &netlist.elements {
            if matches!(
                e.kind,
                ElementKind::VoltageSource { .. } | ElementKind::Inductor { .. }
            ) {
                let k = first_branch + u.branches.len();
                u.branches.push((e.name.clone(), k));
            }
        }
        let branch_of: HashMap<&str, usize> =
            u.branches.iter().map(|(n, k)| (n.as_str(), *k)).collect();

        let mut elems = Vec::with_capacity(netlist.elements.len());
        let mut diodes = Vec::new();
        let mut next_internal = u.nodes.len();
        for e in &netlist.elements {
            elems.push(match &e.kind {
                ElementKind::Resistor { a, b, ohms } => Elem::R {
                    a: u.node(a),
                    b: u.node(b),
                    ohms: *ohms,
                },
                ElementKind::Capacitor { a, b, farads } => Elem::C {
                    a: u.node(a),
                    b: u.node(b),
                    farads: *farads,
                },
                ElementKind::Inductor { a, b, henries } => Elem::L {
                    a: u.node(a),
                    b: u.node(b),
                    k: branch_of[e.name.as_str()],
                    henries: *henries,
                },
                ElementKind::VoltageSource { pos, neg, spec } => Elem::V {
                    name: &e.name,
                    pos: u.node(pos),
                    neg: u.node(neg),
                    k: branch_of[e.name.as_str()],
                    spec,
                },
                ElementKind::CurrentSource { pos, neg, spec } => Elem::I {
                    name: &e.name,
                    pos: u.node(pos),
                    neg: u.node(neg),
                    spec,
                },
                ElementKind::Diode {
                    anode,
                    cathode,
                    model,
                } => {
                    let m = &netlist.models[model];
                    let anode = u.node(anode);
                    let junction = if m.rs > 0.0 {
                        next_internal += 1;
                        Some(next_internal - 1)
                    } else {
                        anode
                    };
                    diodes.push(DiodeInst {
                        anode,
                        junction,
                        cathode: u.node(cathode),
                        model: dev::Diode { is: m.is, n: m.n },
                        rs: m.rs,
                    });
                    Elem::D(diodes.len() - 1)
                }
            });
        }
        Ok(Circuit { u, elems, diodes })
    }

    /// The linear part of the circuit at DC, with source values from
    /// `value`: capacitors open, inductors shorted, diode series resistances
    /// as resistors. Diode junctions are not included.
    pub fn dc_stamps(
        &self,
        value: impl Fn(&str, &SourceSpec) -> Result<f64, SimError>,
    ) -> Result<Vec<Lin>, SimError> {
        let mut lin = Vec::with_capacity(self.elems.len());
        for e in &self.elems {
            match *e {
                Elem::R { a, b, ohms } => lin.push(Lin::G {
                    a,
                    b,
                    g: 1.0 / ohms,
                }),
                Elem::C { .. } => {}
                Elem::L { a, b, k, .. } => lin.push(Lin::Branch {
                    pos: a,
                    neg: b,
                    k,
                    ohms: 0.0,
                    volts: 0.0,
                }),
                Elem::V {
                    name,
                    pos,
                    neg,
                    k,
                    spec,
                } => lin.push(Lin::Branch {
                    pos,
                    neg,
                    k,
                    ohms: 0.0,
                    volts: value(name, spec)?,
                }),
                Elem::I {
                    name,
                    pos,
                    neg,
                    spec,
                } => lin.push(Lin::I {
                    from: pos,
                    to: neg,
                    amps: value(name, spec)?,
                }),
                Elem::D(i) => {
                    let d = &self.diodes[i];
                    if d.rs > 0.0 {
                        lin.push(Lin::G {
                            a: d.anode,
                            b: d.junction,
                            g: 1.0 / d.rs,
                        });
                    }
                }
            }
        }
        Ok(lin)
    }
}

/// A linear stamp, as the DC and transient analyses see each element (a
/// capacitor in a transient step is a conductance and a current source).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Lin {
    /// A conductance between `a` and `b`.
    G {
        a: Option<usize>,
        b: Option<usize>,
        g: f64,
    },
    /// A fixed current from `from`, through the element, to `to`.
    I {
        from: Option<usize>,
        to: Option<usize>,
        amps: f64,
    },
    /// Branch current `k` from `pos` to `neg`, with
    /// `v(pos) - v(neg) - ohms * i = volts`.
    Branch {
        pos: Option<usize>,
        neg: Option<usize>,
        k: usize,
        ohms: f64,
        volts: f64,
    },
}

impl Lin {
    pub fn stamp(&self, sys: &mut System) {
        match *self {
            Lin::G { a, b, g } => dev::conductance(sys, a, b, g),
            Lin::I { from, to, amps } => dev::current_source(sys, from, to, amps),
            Lin::Branch {
                pos,
                neg,
                k,
                ohms,
                volts,
            } => dev::thevenin_branch(sys, pos, neg, k, ohms, volts),
        }
    }
}

/// A solver refusal as a [`SimError`]. `context` says where, such as "in
/// the DC operating point"; `dc_hint` adds the DC causes of a singular
/// matrix (a node with no DC path to ground, a loop of voltage sources).
pub(crate) fn solve_error(err: SolveError, u: &Unknowns, context: &str, dc_hint: bool) -> SimError {
    match err {
        SolveError::Singular { index } => SimError::SingularMatrix {
            detail: if dc_hint {
                format!(
                    "{context}, at {}. Check for a node with no DC path to ground \
                     (connected only through capacitors or current sources), a loop of \
                     voltage sources and inductors, or a circuit with no ground node",
                    u.describe(index)
                )
            } else {
                format!(
                    "{context}, at {}. Check for a floating node or a loop of voltage \
                     sources",
                    u.describe(index)
                )
            },
        },
        SolveError::IllConditioned { .. } => SimError::IllConditioned {
            detail: format!(
                "{context}: {err}, so the solver can't correct its own rounding error \
                 and no answer is given. Check for extreme component values or a nearly \
                 floating node"
            ),
        },
        SolveError::Inaccurate { .. } => SimError::IllConditioned {
            detail: format!(
                "{context}: {err}. The answer is too sensitive to rounding in the \
                 component values to be trusted, so none is given. Check for components \
                 whose effects nearly cancel"
            ),
        },
        SolveError::NonFinite { row } => SimError::Unsupported(format!(
            "a component value is too extreme to represent (in the equation for {}, {context})",
            u.describe(row)
        )),
        SolveError::Empty => {
            SimError::Unsupported(format!("{context}: the circuit has no unknowns"))
        }
    }
}
