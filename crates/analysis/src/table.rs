//! Every analysis result as one named table: the form the test corpus
//! (`tests/golden/corpus/`) compares against its references.
//!
//! The corpus is written ahead of the analyses it tests, so its comparator
//! can't name result types that don't exist yet. Instead each result turns
//! itself into a [`Table`], and a new analysis is checked against the corpus
//! by adding its variant to [`AnalysisResult::table`]: no test code changes.
//!
//! Naming follows ngspice's vectors, as the corpus goldens record them (see
//! `tests/golden/corpus/README.md` for every analysis kind):
//! - signals are `v(node)` then `i(element)`, each sorted by name;
//! - a swept analysis puts its scale first: `v-sweep`/`i-sweep` (`.dc`),
//!   `time` (`.tran`), `frequency` (`.ac`, `.noise`);
//! - a complex signal is two columns, `<name>.re` and `<name>.im`;
//! - `.meas` has a column per measurement, by name, and `.four` two per
//!   harmonic k of each signal, `<name>.h<k>.re` and `.im`.

use crate::{
    AcSweep, AnalysisResult, DcSweep, FourierSeries, Measurements, NoiseSpectrum, OpPoint,
    PolesZeros, Sensitivities, TransferFunction, Waveform,
};
use std::collections::BTreeMap;

/// One analysis result as columns of numbers.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Table {
    /// The analysis kind, as the corpus goldens name it: `op`, `dc`, `tran`,
    /// `ac`, and so on.
    pub analysis: String,
    /// Column names; for a swept analysis the first is the scale.
    pub columns: Vec<String>,
    /// One vector per column, all the same length (one row for `op`).
    pub data: Vec<Vec<f64>>,
}

impl Table {
    /// The column called `name`, if there is one.
    pub fn column(&self, name: &str) -> Option<&[f64]> {
        let i = self.columns.iter().position(|c| c == name)?;
        Some(&self.data[i])
    }

    fn push(&mut self, name: String, values: Vec<f64>) {
        self.columns.push(name);
        self.data.push(values);
    }
}

fn signals<'a, T>(
    voltages: &'a BTreeMap<String, T>,
    currents: &'a BTreeMap<String, T>,
) -> impl Iterator<Item = (String, &'a T)> {
    voltages
        .iter()
        .map(|(n, v)| (format!("v({n})"), v))
        .chain(currents.iter().map(|(n, i)| (format!("i({n})"), i)))
}

fn op_table(op: &OpPoint) -> Table {
    let mut t = Table {
        analysis: "op".into(),
        ..Table::default()
    };
    for (name, &v) in signals(&op.voltages, &op.currents) {
        t.push(name, vec![v]);
    }
    t
}

fn dc_table(s: &DcSweep) -> Table {
    let mut t = Table {
        analysis: "dc".into(),
        ..Table::default()
    };
    t.push(s.scale_name(), s.values.clone());
    for (name, ys) in signals(&s.voltages, &s.currents) {
        t.push(name, ys.clone());
    }
    t
}

fn tran_table(w: &Waveform) -> Table {
    let mut t = Table {
        analysis: "tran".into(),
        ..Table::default()
    };
    t.push("time".into(), w.time.clone());
    for (name, ys) in signals(&w.voltages, &w.currents) {
        t.push(name, ys.clone());
    }
    t
}

fn ac_table(s: &AcSweep) -> Table {
    let mut t = Table {
        analysis: "ac".into(),
        ..Table::default()
    };
    t.push("frequency".into(), s.freq.clone());
    for (name, zs) in signals(&s.voltages, &s.currents) {
        t.push(format!("{name}.re"), zs.iter().map(|z| z.re).collect());
        t.push(format!("{name}.im"), zs.iter().map(|z| z.im).collect());
    }
    t
}

fn meas_table(m: &Measurements) -> Table {
    let mut t = Table {
        analysis: "meas".into(),
        ..Table::default()
    };
    for (name, value) in &m.values {
        t.push(name.clone(), vec![*value]);
    }
    t
}

fn tf_table(r: &TransferFunction) -> Table {
    let mut t = Table {
        analysis: "tf".into(),
        ..Table::default()
    };
    t.push("transfer_function".into(), vec![r.gain]);
    t.push("output_impedance".into(), vec![r.output_resistance]);
    t.push("input_impedance".into(), vec![r.input_resistance]);
    t
}

fn sens_table(s: &Sensitivities) -> Table {
    let mut t = Table {
        analysis: "sens".into(),
        ..Table::default()
    };
    for (name, v) in &s.values {
        t.push(name.clone(), vec![*v]);
    }
    t
}

fn four_table(f: &FourierSeries) -> Table {
    let mut t = Table {
        analysis: "four".into(),
        ..Table::default()
    };
    for (name, harmonics) in &f.harmonics {
        for (k, z) in harmonics.iter().enumerate() {
            t.push(format!("{name}.h{k}.re"), vec![z.re]);
            t.push(format!("{name}.h{k}.im"), vec![z.im]);
        }
    }
    t
}

fn noise_table(n: &NoiseSpectrum) -> Table {
    let mut t = Table {
        analysis: "noise".into(),
        ..Table::default()
    };
    t.push("frequency".into(), n.freq.clone());
    t.push("onoise_spectrum".into(), n.output.clone());
    t.push("inoise_spectrum".into(), n.input.clone());
    t
}

fn pz_table(r: &PolesZeros) -> Table {
    let mut t = Table {
        analysis: "pz".into(),
        ..Table::default()
    };
    for (what, roots) in [("pole", &r.poles), ("zero", &r.zeros)] {
        for (k, z) in roots.iter().flatten().enumerate() {
            t.push(format!("{what}({}).re", k + 1), vec![z.re]);
            t.push(format!("{what}({}).im", k + 1), vec![z.im]);
        }
    }
    t
}

impl AnalysisResult {
    /// This result as a [`Table`].
    pub fn table(&self) -> Table {
        match self {
            AnalysisResult::Op(op) => op_table(op),
            AnalysisResult::Dc(s) => dc_table(s),
            AnalysisResult::Tran(w) => tran_table(w),
            AnalysisResult::Ac(s) => ac_table(s),
            AnalysisResult::Meas(m) => meas_table(m),
            AnalysisResult::Four(f) => four_table(f),
            AnalysisResult::Tf(t) => tf_table(t),
            AnalysisResult::Sens(s) => sens_table(s),
            AnalysisResult::Noise(n) => noise_table(n),
            AnalysisResult::Pz(p) => pz_table(p),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Complex64;

    #[test]
    fn op_is_one_row_voltages_then_currents() {
        let op = OpPoint {
            voltages: BTreeMap::from([("b".into(), 2.0), ("a".into(), 1.0)]),
            currents: BTreeMap::from([("v1".into(), -1e-3)]),
        };
        let t = AnalysisResult::Op(op).table();
        assert_eq!(t.analysis, "op");
        assert_eq!(t.columns, ["v(a)", "v(b)", "i(v1)"]);
        assert_eq!(t.data, [vec![1.0], vec![2.0], vec![-1e-3]]);
    }

    #[test]
    fn swept_results_put_the_scale_first() {
        let s = DcSweep {
            source: "i1".into(),
            values: vec![0.0, 1.0],
            voltages: BTreeMap::from([("a".into(), vec![0.0, 5.0])]),
            currents: BTreeMap::new(),
        };
        let t = AnalysisResult::Dc(s).table();
        assert_eq!(
            (t.analysis.as_str(), t.columns[0].as_str()),
            ("dc", "i-sweep")
        );
        assert_eq!(t.column("v(a)"), Some(&[0.0, 5.0][..]));

        let w = Waveform {
            time: vec![0.0, 1.0],
            voltages: BTreeMap::from([("out".into(), vec![0.0, 0.5])]),
            currents: BTreeMap::new(),
        };
        let t = AnalysisResult::Tran(w).table();
        assert_eq!(t.columns, ["time", "v(out)"]);

        let a = AcSweep {
            freq: vec![10.0],
            voltages: BTreeMap::from([("out".into(), vec![Complex64::new(0.5, -0.5)])]),
            currents: BTreeMap::new(),
        };
        let t = AnalysisResult::Ac(a).table();
        assert_eq!(t.columns, ["frequency", "v(out).re", "v(out).im"]);
        assert_eq!(t.column("v(out).im"), Some(&[-0.5][..]));
        assert_eq!(t.column("v(x).re"), None);
    }
}
