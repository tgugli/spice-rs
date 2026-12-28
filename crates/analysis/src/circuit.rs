//! A netlist compiled to unknown indices and devices.

use crate::initial::Hold;
use crate::newton::FastState;
use crate::SimError;
use spice_devices::{
    registry, verilog_a::Modules, Approval, Bind, Build, Dc, DcMode, Device, Lin, Nonlinear,
    Quantity, Reactive, SETTLED,
};
use spice_mna::{SolveError, System};
use spice_netlist::{Netlist, NodeVoltage, GROUND};
use spice_timing::{self as timing, Phase};
use std::cell::{Cell, OnceCell};
use std::collections::HashMap;
use std::ops::Range;

/// Unknown indices: reported node voltages first, in order of first
/// appearance, then internal (unreported) nodes, then branch currents, each
/// in netlist order. A circuit whose devices ask for no internal nodes has
/// the layout the linear-only simulator used.
pub(crate) struct Unknowns {
    pub nodes: Vec<String>,
    node_index: HashMap<String, usize>,
    /// What each internal node is, in order, as its device describes it.
    pub internal: Vec<String>,
    /// (reported name, unknown index)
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
            self.internal[index - self.nodes.len()].clone()
        } else {
            let (name, _) = &self.branches[index - self.node_count()];
            format!("i({name})")
        }
    }
}

/// Where a device's slice of each per-device vector is.
pub(crate) struct Slots {
    /// Its evaluation points, in the Newton iteration's vector of them.
    pub eval: Range<usize>,
    /// Its transient state variables, in the vector of all of them.
    pub states: Range<usize>,
}

pub(crate) struct Circuit {
    pub u: Unknowns,
    /// One per element, in netlist order.
    pub devices: Vec<Box<dyn Device>>,
    /// One per device.
    pub slots: Vec<Slots>,
    /// The devices with a nonlinear part, in order.
    pub nonlinear: Vec<usize>,
    /// The devices with transient state, in order.
    pub reactive: Vec<usize>,
    /// The length of the vector of evaluation points.
    pub eval_len: usize,
    /// Every state variable's quantity, in order.
    pub states: Vec<Quantity>,
    /// Whether it might ring. Resistors, capacitors, diodes and sources
    /// alone can't: that takes an inductor or something that amplifies.
    pub may_ring: bool,
    /// The netlist's `.ic` and `.nodeset` voltages (see [`crate::initial`]).
    pub ics: Vec<Hold>,
    pub nodesets: Vec<Hold>,
    /// The memory of the last Newton iteration's system, for the next one.
    pub scratch: Cell<Option<System>>,
    /// The same for the fast engine's (see [`crate::Engine::Fast`]).
    pub quick: Cell<Option<Box<FastState>>>,
    /// The linear stamps of every device whose stamps are the same at each
    /// transient step ([`Device::steady`]), once they are needed.
    pub steady: OnceCell<Vec<Lin>>,
    /// See [`Circuit::allow_tangents`].
    pub tangents: Cell<bool>,
}

impl Circuit {
    /// The circuit of `netlist`, whose Verilog-A modules are `modules`.
    pub fn compile(netlist: &Netlist, modules: &Modules) -> Result<Circuit, SimError> {
        let _t = timing::enter(Phase::Build);
        let mut u = Unknowns {
            nodes: Vec::new(),
            node_index: HashMap::new(),
            internal: Vec::new(),
            branches: Vec::new(),
        };
        for e in &netlist.elements {
            for n in &e.card.nodes {
                u.add_node(n);
            }
        }
        let mut devices = {
            let node = |name: &str| u.node(name);
            let b = Build::new(netlist, &node).with_modules(modules);
            for (name, m) in &netlist.models {
                registry::check(name, m, &b)?;
            }
            netlist
                .elements
                .iter()
                .map(|e| registry::build(e, &b))
                .collect::<Result<Vec<_>, _>>()?
        };

        let asks: Vec<_> = devices.iter().map(|d| d.unknowns()).collect();
        let mut internal = Vec::with_capacity(devices.len());
        for ask in &asks {
            let first = u.node_count();
            u.internal.extend(ask.internal.iter().cloned());
            internal.push((first..u.node_count()).collect::<Vec<_>>());
        }
        let first_branch = u.node_count();
        let mut branches = Vec::with_capacity(devices.len());
        for ask in &asks {
            let mut ks = Vec::with_capacity(ask.branches.len());
            for name in &ask.branches {
                let k = first_branch + u.branches.len();
                u.branches.push((name.clone(), k));
                ks.push(k);
            }
            branches.push(ks);
        }
        let branch_of: HashMap<&str, usize> = netlist
            .elements
            .iter()
            .zip(&branches)
            // (A module can have several, none of them the element's own.)
            .filter(|(e, _)| e.letter() != 'n')
            .filter_map(|(e, ks)| Some((e.name.as_str(), *ks.first()?)))
            .collect();
        let lookup = |name: &str| branch_of.get(name).copied();
        for (i, d) in devices.iter_mut().enumerate() {
            d.bind(&Bind::new(&internal[i], &branches[i], netlist, &lookup))?;
        }

        let mut slots = Vec::with_capacity(devices.len());
        let mut nonlinear = Vec::new();
        let mut reactive = Vec::new();
        let mut states = Vec::new();
        let mut eval_len = 0;
        for (i, d) in devices.iter().enumerate() {
            let points = d.nonlinear().map_or(0, |nl| nl.eval_points());
            if d.nonlinear().is_some() {
                nonlinear.push(i);
            }
            if d.reactive().is_some() {
                reactive.push(i);
            }
            let first_state = states.len();
            let quantities = d.reactive().map_or(&[][..], |r| r.states());
            states.extend_from_slice(quantities);
            slots.push(Slots {
                eval: eval_len..eval_len + points,
                states: first_state..states.len(),
            });
            eval_len += points;
        }
        let holds = |voltages: &[NodeVoltage]| {
            voltages
                .iter()
                .filter_map(|v| {
                    Some(Hold {
                        node: u.node(&v.node)?,
                        volts: v.volts,
                        line: v.line,
                    })
                })
                .collect()
        };
        let (ics, nodesets) = (holds(&netlist.initial_voltages), holds(&netlist.nodesets));
        Ok(Circuit {
            u,
            devices,
            slots,
            nonlinear,
            reactive,
            eval_len,
            states,
            may_ring: netlist
                .elements
                .iter()
                .any(|e| !matches!(e.letter(), 'r' | 'c' | 'd' | 'v' | 'i')),
            ics,
            nodesets,
            scratch: Cell::new(None),
            quick: Cell::new(None),
            steady: OnceCell::new(),
            tangents: Cell::new(false),
        })
    }

    /// Every device's linear stamps at DC, in a DC solution of `mode`.
    pub fn dc_stamps(&self, mode: DcMode) -> Result<Vec<Lin>, SimError> {
        let _t = timing::enter(Phase::LinearParts);
        let mut lin = Vec::with_capacity(self.devices.len());
        for d in &self.devices {
            d.dc_linear(&Dc { mode }, &mut lin)?;
        }
        Ok(lin)
    }

    /// Have every device approve of the solution with evaluation points `eval`
    /// (see [`Nonlinear::approve`]). Returns what they ask for together.
    pub fn approve(&self, eval: &[f64]) -> Result<Approval, SimError> {
        let mut all = Approval::default();
        for (d, slot, _) in self.nonlinear() {
            let one = d.approve(&eval[slot])?;
            all.longest_step = all.longest_step.min(one.longest_step);
            all.breakpoints.extend(one.breakpoints);
        }
        Ok(all)
    }

    /// The transient state of the devices that have any, each with its slice of
    /// the state variables.
    pub fn reactive(&self) -> impl Iterator<Item = (&dyn Reactive, Range<usize>)> + '_ {
        self.reactive.iter().map(|&i| {
            let r = self.devices[i]
                .reactive()
                .expect("listed devices are reactive");
            (r, self.slots[i].states.clone())
        })
    }

    /// Whether the devices may answer for a bias near one where they were
    /// evaluated with the tangent there, which only the fast engine allows for.
    pub fn allow_tangents(&self, allow: bool) {
        if self.tangents.replace(allow) != allow {
            for (d, _, _) in self.nonlinear() {
                d.allow_tangents(if allow { SETTLED } else { 0.0 });
            }
        }
    }

    /// Whether, where [`Circuit::allow_tangents`] does, the devices may also
    /// answer from evaluations of others that are the same. Starts afresh.
    pub fn share_evaluations(&self, share: bool) {
        for (d, _, _) in self.nonlinear() {
            d.share_evaluations(share);
        }
    }

    /// The nonlinear devices' nonlinear parts, each with its slice of the
    /// evaluation points and of the state variables.
    pub fn nonlinear(
        &self,
    ) -> impl Iterator<Item = (&dyn Nonlinear, Range<usize>, Range<usize>)> + '_ {
        self.nonlinear.iter().map(|&i| {
            let nl = self.devices[i]
                .nonlinear()
                .expect("listed devices are nonlinear");
            (nl, self.slots[i].eval.clone(), self.slots[i].states.clone())
        })
    }
}

/// A solver refusal as a [`SimError`]. `context` says where, such as "in
/// the DC operating point"; `dc_hint` adds the DC causes of a singular
/// matrix ([`spice_devices::SINGULAR_DC_HINT`]).
pub(crate) fn solve_error(err: SolveError, u: &Unknowns, context: &str, dc_hint: bool) -> SimError {
    match err {
        SolveError::Singular { index } => SimError::SingularMatrix {
            detail: if dc_hint {
                format!(
                    "{context}, at {}. {}",
                    u.describe(index),
                    spice_devices::SINGULAR_DC_HINT
                )
            } else {
                format!(
                    "{context}, at {}. {}",
                    u.describe(index),
                    spice_devices::SINGULAR_HINT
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
