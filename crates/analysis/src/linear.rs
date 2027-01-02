//! The circuit linearized at a DC operating point: what every small-signal
//! analysis (`.ac`, `.tf`, `.sens`, `.noise`, `.pz`) is built from.

use crate::circuit::{solve_error, Circuit};
use crate::{dc_solution, Options, SimError};
use num_complex::Complex64;
use spice_devices::{Ac, DcMode, Node};
use spice_mna::{LinearSolver, SolveError, System};
use spice_netlist::{Netlist, Output};
use spice_timing::{self as timing, Phase};

/// A circuit and its operating point.
pub(crate) struct Linearized<'a> {
    pub c: &'a Circuit,
    /// Every unknown at the operating point.
    pub x_op: &'a [f64],
    /// The nonlinear devices' evaluation points there.
    pub eval_op: &'a [f64],
    /// The linear solver.
    pub solver: LinearSolver,
}

impl Linearized<'_> {
    /// Run `analysis` on the circuit linearized at its `.op` solution.
    pub fn at_op<T>(
        c: &Circuit,
        options: &Options,
        analysis: impl FnOnce(&Linearized) -> Result<T, SimError>,
    ) -> Result<T, SimError> {
        let (x, eval) = dc_solution(c, options, DcMode::Op)?;
        c.approve(&eval)?;
        analysis(&Linearized {
            c,
            x_op: &x,
            eval_op: &eval,
            solver: options.solver,
        })
    }

    /// What device `i` gets at angular frequency `omega`.
    pub fn ac(&self, i: usize, omega: f64) -> Ac<'_> {
        Ac {
            n: self.c.u.len(),
            omega,
            x_op: self.x_op,
            eval_op: &self.eval_op[self.c.slots[i].eval.clone()],
        }
    }

    /// The small-signal system at angular frequency `omega`, driven by the
    /// sources' `AC` values: a real system of twice the size, as
    /// [`spice_devices::ac`] lays it out.
    pub fn system(&self, omega: f64) -> System {
        let _t = timing::enter(Phase::Linearize);
        let mut sys = System::new(2 * self.c.u.len());
        for (i, d) in self.c.devices.iter().enumerate() {
            d.load_ac(&mut sys, &self.ac(i, omega));
        }
        sys
    }

    /// The transpose of [`Linearized::system`], undriven. With an output's
    /// weights ([`Linearized::drive_output`]) on its right-hand side, its
    /// solution is how much the output moves per unit added to each
    /// equation's right-hand side (complex conjugated), so one solve gives
    /// the effect of any number of sources.
    pub fn adjoint_system(&self, omega: f64) -> System {
        let _t = timing::enter(Phase::Linearize);
        let mut sys = System::new(2 * self.c.u.len());
        let mut ends = Vec::with_capacity(self.c.devices.len());
        for (i, d) in self.c.devices.iter().enumerate() {
            d.load_ac(&mut sys, &self.ac(i, omega));
            ends.push(sys.term_count());
        }
        sys.transposed(&ends)
    }

    /// Solve `sys`; `context` says where, as "in the AC analysis at 1e3 Hz".
    pub fn solve(&self, sys: &System, context: &str) -> Result<Vec<f64>, SimError> {
        let n = self.c.u.len();
        let x = spice_mna::solve_with_solver(sys, self.solver).map(|s| s.x);
        x.map_err(|e| {
            // Unknown k + n is the imaginary part of unknown k.
            let e = match e {
                SolveError::Singular { index } => SolveError::Singular { index: index % n },
                SolveError::NonFinite { row } => SolveError::NonFinite { row: row % n },
                other => other,
            };
            solve_error(e, &self.c.u, context, false)
        })
    }

    /// The complex value of unknown `k` in solution `x`.
    pub fn value(&self, x: &[f64], k: Node) -> Complex64 {
        k.map_or(Complex64::new(0.0, 0.0), |k| {
            Complex64::new(x[k], x[k + self.c.u.len()])
        })
    }

    /// The branch current of the source named `name`.
    pub fn branch(&self, name: &str) -> usize {
        let (_, k) = self
            .c
            .u
            .branches
            .iter()
            .find(|(n, _)| n == name)
            .expect("the parser checked that it is a voltage source");
        *k
    }

    /// The unknowns `output` is the difference of.
    pub fn output(&self, output: &Output) -> (Node, Node) {
        match output {
            Output::Voltage { pos, neg } => (self.c.u.node(pos), self.c.u.node(neg)),
            Output::Current(source) => (Some(self.branch(source)), None),
        }
    }

    /// Add 1 to the right-hand side at `output`'s first unknown and -1 at
    /// its second: a unit current into the output nodes, or a unit voltage
    /// in series with the output's source.
    pub fn drive_output(&self, sys: &mut System, output: &Output) {
        let (pos, neg) = self.output(output);
        sys.add_rhs(pos, 1.0);
        sys.add_rhs(neg, -1.0);
    }

    /// The equations a unit of independent source `name` drives, as
    /// (equation, value added to its right-hand side).
    pub fn source_drive(&self, netlist: &Netlist, name: &str) -> [(Node, f64); 2] {
        let e = netlist
            .element(name)
            .expect("the parser checked that the source exists");
        if e.letter() == 'v' {
            [(Some(self.branch(name)), 1.0), (None, 0.0)]
        } else {
            let node = |k: usize| self.c.u.node(&e.card.nodes[k]);
            [(node(0), -1.0), (node(1), 1.0)]
        }
    }
}
