//! The Markdown report and the JSON record of every measurement.

use crate::{CaseResult, Cell, Config, Environment, Settings, CONFIGS, TIGHT};
use std::fmt::Write as _;

pub fn fmt_time(s: f64) -> String {
    if s >= 1.0 {
        format!("{s:.2} s")
    } else if s >= 0.01 {
        format!("{:.0} ms", s * 1e3)
    } else {
        format!("{:.1} ms", s * 1e3)
    }
}

pub fn fmt_mib(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / f64::from(1 << 20))
}

fn cell(c: &Cell, f: impl Fn(&crate::Timing) -> String) -> String {
    match c {
        Cell::Ok(t) => f(t),
        Cell::Failed(_) => "FAILED".into(),
    }
}

fn ratio(a: &Cell, b: &Cell) -> String {
    match (a, b) {
        (Cell::Ok(a), Cell::Ok(b)) => format!("{:.2}×", a.wall_median / b.wall_median),
        _ => "—".into(),
    }
}

fn label(id: &str) -> &'static str {
    CONFIGS
        .iter()
        .find(|c| c.id == id)
        .map_or("?", |c: &Config| c.label)
}

pub fn markdown(env: &Environment, settings: &Settings, results: &[CaseResult]) -> String {
    let mut o = String::new();
    let w = &mut o;
    let _ = writeln!(w, "# spice-rs vs ngspice: runtime and memory\n");
    let _ = writeln!(
        w,
        "- Date: {}; spice-rs commit `{}`{}",
        env.date,
        env.commit,
        if env.dirty {
            " (uncommitted changes)"
        } else {
            ""
        }
    );
    let _ = writeln!(w, "- {}; {}", env.ngspice, env.rustc);
    let _ = writeln!(w, "- {}, {} cores; {}", env.cpu, env.cores, env.os);
    let _ = writeln!(
        w,
        "- Median of up to {} runs after one warm-up run, aiming at {} s per cell; a run longer \
         than that is timed once, without a warm-up. Every run is a fresh process.",
        settings.repeat, settings.budget
    );
    let _ = writeln!(
        w,
        "- Time is wall clock, spawn to exit. Memory is peak resident set size (MiB) from \
         wait4(2); a do-nothing process (`true`) measures {} MiB this way, so that is the floor.",
        fmt_mib(env.floor_rss)
    );
    let _ = writeln!(
        w,
        "- ngspice (default) uses its default solver (Sparse 1.3) and tolerances \
         (reltol=1e-3). \"golden tolerances\" are the ones tests/golden was generated with: \
         `{TIGHT}`."
    );

    let _ = writeln!(w, "\n## Circuits\n");
    let _ = writeln!(
        w,
        "- `startup`: tests/netlists/dc_divider.cir, the fixed cost of a run"
    );
    for f in crate::circuits::FAMILIES {
        let _ = writeln!(w, "- `{}_N`: {}", f.name, f.description);
    }

    let _ = writeln!(w, "\n## Runtime\n");
    let _ = write!(w, "| case | nodes |");
    for c in CONFIGS {
        let _ = write!(w, " {} |", c.label);
    }
    let _ = writeln!(w, " spice-rs ÷ ngspice KLU | spice-rs ÷ KLU golden tol. |");
    let _ = writeln!(w, "|---|---:|{}---:|---:|", "---:|".repeat(CONFIGS.len()));
    for r in results {
        let nodes = r.nodes.map_or("—".into(), |n| n.to_string());
        let _ = write!(w, "| {} | {nodes} |", r.name);
        for c in &r.cells {
            let _ = write!(w, " {} |", cell(c, |t| fmt_time(t.wall_median)));
        }
        let _ = writeln!(
            w,
            " {} | {} |",
            ratio(&r.cells[0], &r.cells[2]),
            ratio(&r.cells[0], &r.cells[3])
        );
    }

    let _ = writeln!(w, "\n## Peak memory (MiB)\n");
    let _ = write!(w, "| case |");
    for c in CONFIGS {
        let _ = write!(w, " {} |", c.label);
    }
    let _ = writeln!(w, "\n|---|{}", "---:|".repeat(CONFIGS.len()));
    for r in results {
        let _ = write!(w, "| {} |", r.name);
        for c in &r.cells {
            let _ = write!(w, " {} |", cell(c, |t| fmt_mib(t.rss_max)));
        }
        let _ = writeln!(w);
    }

    let tran: Vec<&CaseResult> = results
        .iter()
        .filter(|r| r.name.starts_with("tran"))
        .collect();
    if !tran.is_empty() {
        let _ = writeln!(w, "\n## Transient time points\n");
        let _ = writeln!(
            w,
            "Accepted time points written by each simulator (spice-rs CSV rows; ngspice \
             raw-file rows).\n"
        );
        let _ = writeln!(
            w,
            "| case | spice-rs | ngspice (default) | ngspice KLU, golden tolerances |"
        );
        let _ = writeln!(w, "|---|---:|---:|---:|");
        let rows = |c: &Cell| match c {
            Cell::Ok(t) => t.ngspice_rows.map_or("—".into(), |n| n.to_string()),
            Cell::Failed(_) => "—".into(),
        };
        for r in tran {
            let ours = r
                .check
                .as_ref()
                .map_or("—".into(), |c| c.spice_rs_points.to_string());
            let _ = writeln!(
                w,
                "| {} | {ours} | {} | {} |",
                r.name,
                rows(&r.cells[1]),
                rows(&r.cells[3])
            );
        }
    }

    let _ = writeln!(w, "\n## Sanity check against ngspice\n");
    let bad: Vec<&CaseResult> = results
        .iter()
        .filter(|r| !r.check.as_ref().is_ok_and(|c| c.agreement.worst <= 1.0))
        .collect();
    if bad.is_empty() {
        let _ = writeln!(
            w,
            "Every case's last point agrees with ngspice (golden tolerances) within {:e} \
             relative plus {:e} of full scale plus {:e} absolute.",
            crate::check::ALLOWED_REL,
            crate::check::ALLOWED_FULL_SCALE,
            crate::check::ALLOWED_ABS
        );
    }
    for r in bad {
        let _ = match &r.check {
            Err(e) => writeln!(w, "- **{}: not checked** — {e}", r.name),
            Ok(c) => writeln!(
                w,
                "- **{}: MISMATCH** — {}: spice-rs {} vs ngspice {}",
                r.name, c.agreement.signal, c.agreement.ours, c.agreement.reference
            ),
        };
    }

    let failed: Vec<String> = results
        .iter()
        .flat_map(|r| {
            r.cells
                .iter()
                .zip(CONFIGS)
                .filter_map(move |(c, cfg)| match c {
                    Cell::Failed(e) => Some(format!("- {}, {}: {e}", r.name, label(cfg.id))),
                    Cell::Ok(_) => None,
                })
        })
        .collect();
    if !failed.is_empty() {
        let _ = writeln!(w, "\n## Failed runs\n\n{}", failed.join("\n"));
    }
    o
}

/// A JSON string literal.
fn js(s: &str) -> String {
    let mut o = String::from("\"");
    for ch in s.chars() {
        match ch {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c if (c as u32) < 0x20 => {
                let _ = write!(o, "\\u{:04x}", c as u32);
            }
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// A JSON number; JSON has no NaN or infinity.
fn jn(x: f64) -> String {
    if x.is_finite() {
        format!("{x}")
    } else {
        "null".into()
    }
}

fn jopt<T: ToString>(v: Option<T>) -> String {
    v.map_or("null".into(), |v| v.to_string())
}

pub fn json(env: &Environment, results: &[CaseResult]) -> String {
    let mut o = String::from("{\n \"env\": {");
    let fields = [
        ("date", js(&env.date)),
        ("commit", js(&env.commit)),
        ("dirty", env.dirty.to_string()),
        ("spice_rs", js(&env.spice_rs)),
        ("rustc", js(&env.rustc)),
        ("ngspice", js(&env.ngspice)),
        ("cpu", js(&env.cpu)),
        ("cores", env.cores.to_string()),
        ("os", js(&env.os)),
        ("floor_rss", env.floor_rss.to_string()),
    ];
    let f: Vec<String> = fields
        .iter()
        .map(|(k, v)| format!("{}: {v}", js(k)))
        .collect();
    o.push_str(&f.join(", "));
    o.push_str("},\n \"results\": [\n");
    let rows: Vec<String> = results
        .iter()
        .map(|r| {
            let check = match &r.check {
                Ok(c) => format!(
                    "{{\"ok\": {}, \"worst\": {}, \"worst_signal\": {}, \"spice_rs_points\": {}, \"reference_points\": {}}}",
                    c.agreement.worst <= 1.0,
                    jn(c.agreement.worst),
                    js(&c.agreement.signal),
                    c.spice_rs_points,
                    c.reference_points
                ),
                Err(e) => format!("{{\"ok\": false, \"error\": {}}}", js(e)),
            };
            let cells: Vec<String> = r
                .cells
                .iter()
                .zip(CONFIGS)
                .map(|(c, cfg)| {
                    let body = match c {
                        Cell::Ok(t) => format!(
                            "{{\"runs\": {}, \"wall_median\": {}, \"wall_min\": {}, \"wall_max\": {}, \"cpu_median\": {}, \"rss_max\": {}, \"ngspice_rows\": {}}}",
                            t.runs,
                            jn(t.wall_median),
                            jn(t.wall_min),
                            jn(t.wall_max),
                            jn(t.cpu_median),
                            t.rss_max,
                            jopt(t.ngspice_rows)
                        ),
                        Cell::Failed(e) => format!("{{\"error\": {}}}", js(e)),
                    };
                    format!("{}: {body}", js(cfg.id))
                })
                .collect();
            format!(
                "  {{\"name\": {}, \"nodes\": {}, \"check\": {check}, \"configs\": {{{}}}}}",
                js(&r.name),
                jopt(r.nodes),
                cells.join(", ")
            )
        })
        .collect();
    o.push_str(&rows.join(",\n"));
    o.push_str("\n ]\n}\n");
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats() {
        assert_eq!(fmt_time(0.0013), "1.3 ms");
        assert_eq!(fmt_time(0.137), "137 ms");
        assert_eq!(fmt_time(6.849), "6.85 s");
        assert_eq!(fmt_mib(3 << 20), "3.0");
        assert_eq!(js("a\"b\\c\nd\u{1}"), "\"a\\\"b\\\\c\\nd\\u0001\"");
        assert_eq!(jn(f64::NAN), "null");
        assert_eq!(jopt(None::<usize>), "null");
    }
}
