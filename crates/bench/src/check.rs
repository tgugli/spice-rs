//! Reading both simulators' results, and the sanity check that compares
//! them.
//!
//! A benchmark time for a wrong answer is worse than no time, so before a
//! case is timed, the last point of every signal spice-rs prints is
//! compared with ngspice run at the `tests/golden` tolerances. The check is
//! loose on purpose (see [`ALLOWED_REL`], [`ALLOWED_FULL_SCALE`],
//! [`ALLOWED_ABS`]): it
//! catches an unsolved or wrong circuit, not small accuracy differences,
//! which are the acceptance suite's job.

use std::collections::BTreeMap;

/// A signal value at one point: real for `.op` and `.tran`, complex
/// `(re, im)` for `.ac`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Value {
    Real(f64),
    Complex(f64, f64),
}

impl Value {
    fn abs(self) -> f64 {
        match self {
            Value::Real(x) => x.abs(),
            Value::Complex(re, im) => re.hypot(im),
        }
    }

    fn dist(self, other: Value) -> f64 {
        let (a, b) = (self.parts(), other.parts());
        (a.0 - b.0).hypot(a.1 - b.1)
    }

    fn parts(self) -> (f64, f64) {
        match self {
            Value::Real(x) => (x, 0.0),
            Value::Complex(re, im) => (re, im),
        }
    }
}

impl std::fmt::Display for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Value::Real(x) => write!(f, "{x:e}"),
            Value::Complex(re, im) => write!(f, "{re:e}{im:+e}j"),
        }
    }
}

/// The signals at one point, by name (`v(node)`, `i(element)`), and how
/// many points the result had.
#[derive(Debug, Clone, PartialEq)]
pub struct LastPoint {
    pub values: BTreeMap<String, Value>,
    pub points: usize,
}

fn num(s: &str) -> Result<f64, String> {
    s.trim().parse().map_err(|_| format!("not a number: {s:?}"))
}

/// The last row of spice-rs CSV output (one analysis block). `x.re` and
/// `x.im` columns become one complex `x`; the axis column is dropped.
pub fn spice_rs_last_point(csv: &str) -> Result<LastPoint, String> {
    let mut lines = csv.lines().filter(|l| !l.trim().is_empty());
    let header: Vec<&str> = lines.next().ok_or("empty output")?.split(',').collect();
    let mut points = 0;
    let mut last = None;
    for l in lines {
        points += 1;
        last = Some(l);
    }
    let row: Vec<f64> = last
        .ok_or("no data rows")?
        .split(',')
        .map(num)
        .collect::<Result<_, _>>()?;
    if row.len() != header.len() {
        return Err(format!("{} values for {} columns", row.len(), header.len()));
    }
    let col: BTreeMap<&str, f64> = header.iter().copied().zip(row).collect();
    let mut values = BTreeMap::new();
    for (&name, &x) in &col {
        if name == "time" || name == "frequency" || name.ends_with(".im") {
            continue;
        }
        if let Some(base) = name.strip_suffix(".re") {
            let im = col
                .get(format!("{base}.im").as_str())
                .ok_or(format!("{name} without {base}.im"))?;
            values.insert(base.to_string(), Value::Complex(x, *im));
        } else {
            values.insert(name.to_string(), Value::Real(x));
        }
    }
    Ok(LastPoint { values, points })
}

/// The last point of an ngspice ASCII raw file.
pub fn raw_last_point(raw: &str) -> Result<LastPoint, String> {
    let mut lines = raw.lines();
    lines
        .by_ref()
        .find(|l| l.starts_with("Variables:"))
        .ok_or("no Variables: section")?;
    let mut names = Vec::new();
    for l in lines.by_ref() {
        if l.starts_with("Values:") {
            break;
        }
        let name = l
            .split_whitespace()
            .nth(1)
            .ok_or(format!("bad variable line {l:?}"))?;
        names.push(name.to_ascii_lowercase());
    }
    if names.is_empty() {
        return Err("no variables".into());
    }
    // Each point is "index<TAB>value" then one "<TAB>value" line per
    // further variable; the value is the last field either way.
    let values: Vec<&str> = lines
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split_whitespace().last().unwrap_or(""))
        .collect();
    if values.is_empty() || !values.len().is_multiple_of(names.len()) {
        return Err(format!(
            "{} values for {} variables",
            values.len(),
            names.len()
        ));
    }
    let points = values.len() / names.len();
    let mut out = BTreeMap::new();
    for (name, v) in names.iter().zip(&values[values.len() - names.len()..]) {
        let v = match v.split_once(',') {
            Some((re, im)) => Value::Complex(num(re)?, num(im)?),
            None => Value::Real(num(v)?),
        };
        if name != "time" && name != "frequency" {
            out.insert(name.clone(), v);
        }
    }
    Ok(LastPoint {
        values: out,
        points,
    })
}

/// Allowed disagreement relative to the reference value.
pub const ALLOWED_REL: f64 = 1e-3;
/// Allowed disagreement relative to the largest reference value of the
/// same kind (all voltages, or all currents) at that point.
pub const ALLOWED_FULL_SCALE: f64 = 1e-6;
/// Allowed absolute disagreement (volts or amperes), the golden data's
/// `abstol`: when every signal has decayed to almost nothing, the full-scale
/// term vanishes too, and 1e-21 V against -4e-27 V is agreement.
pub const ALLOWED_ABS: f64 = 1e-15;

/// The worst disagreement, as a multiple of what is allowed (so `<= 1`
/// passes), and the signal where it occurs.
#[derive(Debug, Clone, PartialEq)]
pub struct Agreement {
    pub worst: f64,
    pub signal: String,
    pub ours: Value,
    pub reference: Value,
}

/// Compares every signal both results report. Errors if they share none, or
/// if spice-rs leaves out a signal ngspice reports (other than the internal
/// nodes and branches ngspice adds, which spice-rs doesn't print).
pub fn compare(ours: &LastPoint, reference: &LastPoint) -> Result<Agreement, String> {
    let common: Vec<&String> = ours
        .values
        .keys()
        .filter(|k| reference.values.contains_key(*k))
        .collect();
    if common.is_empty() {
        return Err("no signals in common".into());
    }
    if let Some(missing) = ours
        .values
        .keys()
        .find(|k| !reference.values.contains_key(*k))
    {
        return Err(format!("ngspice doesn't report {missing}"));
    }
    let kind = |k: &str| k.chars().next().unwrap_or(' ');
    let mut scale: BTreeMap<char, f64> = BTreeMap::new();
    for k in &common {
        let s = scale.entry(kind(k)).or_insert(0.0);
        *s = s.max(reference.values[*k].abs());
    }
    let mut worst: Option<Agreement> = None;
    for k in common {
        let (a, b) = (ours.values[k], reference.values[k]);
        let allowed = ALLOWED_REL * b.abs() + ALLOWED_FULL_SCALE * scale[&kind(k)] + ALLOWED_ABS;
        let err = a.dist(b) / allowed;
        if !err.is_finite() {
            return Err(format!("{k}: {a} vs {b}"));
        }
        if worst.as_ref().is_none_or(|w| err > w.worst) {
            worst = Some(Agreement {
                worst: err,
                signal: k.clone(),
                ours: a,
                reference: b,
            });
        }
    }
    Ok(worst.expect("common is not empty"))
}

/// ngspice can exit 0 after an aborted analysis, so its output is read
/// too: the first line that reports a failure.
pub fn ngspice_failure(output: &str) -> Option<String> {
    const MARKS: [&str; 5] = [
        "simulation(s) aborted",
        "singular matrix",
        "timestep too small",
        "no convergence",
        "error",
    ];
    output
        .lines()
        .find(|l| {
            let l = l.to_ascii_lowercase();
            !l.contains("warning") && MARKS.iter().any(|m| l.contains(m))
        })
        .map(|l| l.trim().to_string())
}

/// "No. of Data Rows : N" from ngspice's batch output.
pub fn ngspice_rows(output: &str) -> Option<usize> {
    output.lines().find_map(|l| {
        let rest = l.trim().strip_prefix("No. of Data Rows")?;
        rest.trim_start().strip_prefix(':')?.trim().parse().ok()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const RAW_AC: &str = "Title: t\nPlotname: AC Analysis\nFlags: complex\nNo. Variables: 3\n\
No. Points: 2\nVariables:\n\t0\tfrequency\tfrequency grid=3\n\t1\tv(out)\tvoltage\n\
\t2\ti(v1)\tcurrent\nValues:\n 0\t1.0e+00,0.0e+00\n\t9.0e-01,-1.0e-01\n\t-1.0e-06,-2.0e-06\n\n\
 1\t1.0e+01,0.0e+00\n\t5.0e-01,-5.0e-01\n\t-3.0e-06,-4.0e-06\n";

    fn point(v: &[(&str, Value)]) -> LastPoint {
        LastPoint {
            values: v.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
            points: 1,
        }
    }

    #[test]
    fn reads_spice_rs_csv() {
        let p = spice_rs_last_point("time,v(a),i(v1)\n0,1,2\n1e-3,3,4\n").unwrap();
        assert_eq!(p.points, 2);
        assert_eq!(
            p,
            LastPoint {
                points: 2,
                ..point(&[("v(a)", Value::Real(3.0)), ("i(v1)", Value::Real(4.0))])
            }
        );
        let ac = spice_rs_last_point("frequency,v(a).re,v(a).im\n10,0.5,-0.25\n").unwrap();
        assert_eq!(ac.values["v(a)"], Value::Complex(0.5, -0.25));
        assert!(spice_rs_last_point("").is_err());
        assert!(spice_rs_last_point("v(a)\n").is_err());
        assert!(spice_rs_last_point("v(a),v(b)\n1\n").is_err());
        assert!(spice_rs_last_point("v(a).re\n1\n").is_err());
    }

    #[test]
    fn reads_ngspice_ascii_raw() {
        let p = raw_last_point(RAW_AC).unwrap();
        assert_eq!(p.points, 2);
        assert_eq!(p.values["v(out)"], Value::Complex(0.5, -0.5));
        assert_eq!(p.values["i(v1)"], Value::Complex(-3e-6, -4e-6));
        assert!(!p.values.contains_key("frequency"));
        let op = "Variables:\n\t0\tv(a)\tvoltage\nValues:\n 0\t2.5e+00\n";
        assert_eq!(raw_last_point(op).unwrap().values["v(a)"], Value::Real(2.5));
        assert!(raw_last_point("Variables:\n\t0\tv(a)\tvoltage\nValues:\n").is_err());
        assert!(raw_last_point(&RAW_AC[..RAW_AC.len() - 20]).is_err());
    }

    #[test]
    fn comparison_tolerance() {
        let reference = point(&[("v(a)", Value::Real(1.0)), ("v(b)", Value::Real(1e-9))]);
        // 1e-3 relative passes; double that fails.
        let ok = point(&[("v(a)", Value::Real(1.0009)), ("v(b)", Value::Real(1e-9))]);
        assert!(compare(&ok, &reference).unwrap().worst <= 1.0);
        let bad = point(&[("v(a)", Value::Real(1.002)), ("v(b)", Value::Real(1e-9))]);
        let a = compare(&bad, &reference).unwrap();
        assert!(a.worst > 1.0 && a.signal == "v(a)");
        // A tiny signal is held to the full-scale floor (1e-6 of 1 V), not to
        // its own size.
        let small = point(&[("v(a)", Value::Real(1.0)), ("v(b)", Value::Real(5e-7))]);
        assert!(compare(&small, &reference).unwrap().worst <= 1.0);
        let off = point(&[("v(a)", Value::Real(1.0)), ("v(b)", Value::Real(5e-6))]);
        assert_eq!(compare(&off, &reference).unwrap().signal, "v(b)");
        // Currents have their own full scale.
        let r = point(&[("v(a)", Value::Real(1.0)), ("i(v1)", Value::Real(1e-6))]);
        let o = point(&[("v(a)", Value::Real(1.0)), ("i(v1)", Value::Real(1.1e-6))]);
        assert!(compare(&o, &r).unwrap().worst > 1.0);
        // Everything decayed to nothing: the absolute floor applies.
        let r = point(&[("v(a)", Value::Real(-4e-27))]);
        let o = point(&[("v(a)", Value::Real(1.6e-21))]);
        assert!(compare(&o, &r).unwrap().worst <= 1.0);
        let o = point(&[("v(a)", Value::Real(2e-15))]);
        assert!(compare(&o, &r).unwrap().worst > 1.0);
    }

    #[test]
    fn missing_or_broken_values_are_errors() {
        let reference = point(&[("v(a)", Value::Real(1.0))]);
        assert!(compare(&point(&[("v(x)", Value::Real(1.0))]), &reference).is_err());
        let extra = point(&[("v(a)", Value::Real(1.0)), ("v(x)", Value::Real(1.0))]);
        assert!(compare(&extra, &reference).is_err());
        assert!(compare(&point(&[("v(a)", Value::Real(f64::NAN))]), &reference).is_err());
        // ngspice's extra internal signals are fine.
        let more = point(&[("v(a)", Value::Real(1.0)), ("v(d1#int)", Value::Real(0.0))]);
        assert!(compare(&reference, &more).is_ok());
    }

    #[test]
    fn complex_comparison() {
        let r = point(&[("v(a)", Value::Complex(0.0, 1.0))]);
        let o = point(&[("v(a)", Value::Complex(5e-4, 1.0))]);
        assert!(compare(&o, &r).unwrap().worst <= 1.0);
        let o = point(&[("v(a)", Value::Complex(0.0, -1.0))]);
        assert!(compare(&o, &r).unwrap().worst > 1.0);
    }

    #[test]
    fn ngspice_output() {
        let ok = "Circuit: x\nNo. of Data Rows : 1078\nTotal analysis time (seconds) = 0.1\n";
        assert_eq!(ngspice_failure(ok), None);
        assert_eq!(ngspice_rows(ok), Some(1078));
        let bad = "Warning: singular matrix is fine here\ndoAnalyses: TRAN:  Timestep too small\n";
        assert_eq!(
            ngspice_failure(bad).as_deref(),
            Some("doAnalyses: TRAN:  Timestep too small")
        );
        assert_eq!(ngspice_rows("nothing"), None);
    }
}
