//! How each element letter's line is split into a [`Card`](crate::Card).
//!
//! This is syntax only: which words are nodes, which name other elements or
//! a model, and which are numbers. What the values and parameters mean, and
//! which of them a device supports, is up to the device's module in
//! `spice-devices`, which rejects the rest with a line-numbered error.
//!
//! Every letter the simulator plans to support is listed here already, laid
//! out as ngspice writes it, so adding a device doesn't touch this table.

/// The layout of one element letter's line:
///
/// `name nodes... refs... [model] values... [optional values...] [key=value | ic=list | flag]...`
///
/// or, for an independent source, `name nodes... <source specification>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    /// What the netlist calls each node, in order (for error messages).
    pub nodes: &'static [&'static str],
    /// An optional extra node after `nodes`, present when the word after
    /// `nodes` isn't a model name but the word after it is (a BJT's
    /// substrate node, as ngspice decides it).
    pub optional_node: Option<&'static str>,
    /// Whether there may be any number of nodes after `nodes`: every word up to
    /// the model name, which is the last one before the parameters.
    pub open_nodes: bool,
    /// What the netlist calls each referenced element name, in order.
    pub refs: &'static [&'static str],
    /// Whether a model name follows the nodes and references.
    pub model: bool,
    /// Whether a model name may follow the required values, and make them
    /// optional: `R1 a b 1k`, `R1 a b rmod L=20u` or `R1 a b 1k rmod`. The
    /// word is a model name when a `.model` has it.
    pub value_or_model: bool,
    /// What the netlist calls each required value, in order.
    pub values: &'static [&'static str],
    /// What the netlist calls each optional value, in order; each may be
    /// given only if the ones before it are.
    pub optional_values: &'static [&'static str],
    /// Whether the rest of the line is a source specification (`DC`, `AC`,
    /// `PULSE(...)` and so on) instead of values, parameters and flags.
    pub source: bool,
    /// The most values an `ic=` (initial condition) list may have; 0 where
    /// it means nothing.
    pub initial: usize,
}

const fn simple(nodes: &'static [&'static str], value: &'static [&'static str]) -> Layout {
    Layout {
        nodes,
        optional_node: None,
        open_nodes: false,
        refs: &[],
        model: false,
        value_or_model: false,
        values: value,
        optional_values: &[],
        source: false,
        initial: 0,
    }
}

const fn with_model(
    nodes: &'static [&'static str],
    refs: &'static [&'static str],
    optional_values: &'static [&'static str],
) -> Layout {
    Layout {
        nodes,
        optional_node: None,
        open_nodes: false,
        refs,
        model: true,
        value_or_model: false,
        values: &[],
        optional_values,
        source: false,
        initial: 0,
    }
}

const TWO: &[&str] = &["node", "node"];
const FOUR: &[&str] = &["node", "node", "controlling node", "controlling node"];

const PORTS: &[&str] = &[
    "port 1 node",
    "port 1 return node",
    "port 2 node",
    "port 2 return node",
];

/// The layout of element letter `letter` (lowercase), or `None` for a letter
/// the parser doesn't know.
pub fn layout(letter: char) -> Option<Layout> {
    Some(match letter {
        'r' => Layout {
            value_or_model: true,
            ..simple(TWO, &["resistance"])
        },
        // ... [ic=volts]; [ic=amps].
        'c' => Layout {
            initial: 1,
            value_or_model: true,
            ..simple(TWO, &["capacitance"])
        },
        'l' => Layout {
            initial: 1,
            ..simple(TWO, &["inductance"])
        },
        'v' | 'i' => Layout {
            source: true,
            ..simple(TWO, &[])
        },
        // Dxxx a c model [area] [ic=vd].
        'd' => Layout {
            initial: 1,
            ..with_model(&["anode", "cathode"], &[], &["area"])
        },
        // Exxx n+ n- nc+ nc- gain; Gxxx n+ n- nc+ nc- gm.
        'e' => simple(FOUR, &["gain"]),
        'g' => simple(FOUR, &["transconductance"]),
        // Fxxx n+ n- vname gain; Hxxx n+ n- vname r.
        'f' => Layout {
            refs: &["controlling source"],
            ..simple(TWO, &["gain"])
        },
        'h' => Layout {
            refs: &["controlling source"],
            ..simple(TWO, &["transresistance"])
        },
        // Bxxx n+ n- V = expression | I = expression (see `behavioral`).
        'b' => simple(TWO, &[]),
        // Kxxx L1 L2 k.
        'k' => Layout {
            refs: &["inductor", "inductor"],
            ..simple(&[], &["coupling coefficient"])
        },
        // Sxxx n+ n- nc+ nc- model [on|off]; Wxxx n+ n- vname model [on|off].
        's' => with_model(FOUR, &[], &[]),
        'w' => with_model(TWO, &["controlling source"], &[]),
        // Jxxx d g s model [area] [ic=vds,vgs];
        // Mxxx d g s b model [L= W= ...] [ic=vds,vgs,vbs];
        // Qxxx c b e [s] model [area] [ic=vbe,vce].
        'j' => Layout {
            initial: 2,
            ..with_model(&["drain", "gate", "source"], &[], &["area"])
        },
        'm' => Layout {
            initial: 3,
            ..with_model(&["drain", "gate", "source", "bulk"], &[], &[])
        },
        'q' => Layout {
            initial: 2,
            optional_node: Some("substrate"),
            ..with_model(&["collector", "base", "emitter"], &[], &["area"])
        },
        // Txxx a+ a- b+ b- Z0= TD= (or F= NL=); Oxxx a+ a- b+ b- model;
        // Uxxx n1 n2 nref model L= [N=].
        't' => simple(PORTS, &[]),
        'o' => with_model(PORTS, &[], &[]),
        'u' => with_model(&["node", "node", "reference node"], &[], &[]),
        // Nxxx nodes... model [parameter=value ...]: a Verilog-A module.
        'n' => Layout {
            open_nodes: true,
            ..with_model(&["node"], &[], &[])
        },
        _ => return None,
    })
}
