//! `spice-bench`: runtime and peak-memory comparison of spice-rs against
//! ngspice.
//!
//! Generates scaled benchmark circuits ([`circuits`]), runs each one through
//! spice-rs and through ngspice in several configurations ([`CONFIGS`]),
//! and writes `bench/results/<date>.md` and `<date>.json`. See
//! `bench/README.md`.
//!
//! ```text
//! cargo run --release -p spice-bench -- [--quick | --large] [--repeat N]
//!     [--budget SECS] [--timeout SECS] [--filter SUBSTR]
//!     [--spice-rs PATH] [--ngspice PATH] [--out DIR]
//! ```
//!
//! Every run is a fresh process, timed from spawn to exit and measured with
//! `wait4(2)` ([`measure`]), so both simulators pay their own start-up,
//! parsing and output costs, as a user running them would. A failed run is
//! reported as a failure, never as a time, and each case is first checked
//! against ngspice ([`check`]).

mod check;
mod circuits;
#[cfg(unix)]
mod measure;
mod report;

use circuits::{Case, Sizes, FAMILIES};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Duration;

/// The tolerances `tests/golden/generate.sh` gives ngspice.
pub const TIGHT: &str = "reltol=1e-6 vntol=1e-9 abstol=1e-15 trtol=1";

/// One simulator configuration: a column of the report.
pub struct Config {
    pub id: &'static str,
    pub label: &'static str,
    /// `None` for spice-rs; for ngspice, the `.options` added to the deck.
    pub ngspice_options: Option<&'static str>,
}

/// The configurations, in report column order. The report's ratio columns
/// assume this order.
pub const CONFIGS: &[Config] = &[
    Config {
        id: "spice-rs",
        label: "spice-rs",
        ngspice_options: None,
    },
    Config {
        id: "ng-sparse",
        label: "ngspice (default)",
        ngspice_options: Some(""),
    },
    Config {
        id: "ng-klu",
        label: "ngspice KLU",
        ngspice_options: Some("klu"),
    },
    Config {
        id: "ng-klu-tight",
        label: "ngspice KLU, golden tolerances",
        ngspice_options: Some(concat!(
            "klu ",
            "reltol=1e-6 vntol=1e-9 abstol=1e-15 trtol=1"
        )),
    },
];

pub struct Settings {
    pub sizes: Sizes,
    pub repeat: usize,
    pub budget: f64,
    pub timeout: f64,
    pub filter: String,
    pub spice_rs: Option<PathBuf>,
    pub ngspice: String,
    pub out: PathBuf,
}

pub struct Environment {
    pub date: String,
    pub commit: String,
    pub dirty: bool,
    pub spice_rs: String,
    pub rustc: String,
    pub ngspice: String,
    pub cpu: String,
    pub cores: usize,
    pub os: String,
    pub floor_rss: u64,
}

/// The timed runs of one case in one configuration.
pub struct Timing {
    pub runs: usize,
    pub wall_median: f64,
    pub wall_min: f64,
    pub wall_max: f64,
    pub cpu_median: f64,
    pub rss_max: u64,
    /// The accepted points ngspice reports, for ngspice configurations.
    pub ngspice_rows: Option<usize>,
}

pub enum Cell {
    Ok(Timing),
    Failed(String),
}

pub struct CheckResult {
    pub agreement: check::Agreement,
    pub spice_rs_points: usize,
    pub reference_points: usize,
}

pub struct CaseResult {
    pub name: String,
    pub nodes: Option<usize>,
    pub check: Result<CheckResult, String>,
    pub cells: Vec<Cell>,
}

const USAGE: &str = "usage: spice-bench [--quick | --large] [--repeat N] [--budget SECS] \
[--timeout SECS] [--filter SUBSTR] [--spice-rs PATH] [--ngspice PATH] [--out DIR]";

fn workspace_root() -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    root.canonicalize().unwrap_or(root)
}

fn parse_args(args: &[String]) -> Result<Settings, String> {
    let mut s = Settings {
        sizes: Sizes::Default,
        repeat: 5,
        budget: 1.0,
        timeout: 600.0,
        filter: String::new(),
        spice_rs: None,
        ngspice: "ngspice".into(),
        out: workspace_root().join("bench/results"),
    };
    let mut it = args.iter();
    let positive = |name: &str, v: Option<&String>| -> Result<f64, String> {
        v.and_then(|v| v.parse::<f64>().ok())
            .filter(|x| x.is_finite() && *x > 0.0)
            .ok_or(format!("{name} needs a positive number"))
    };
    while let Some(a) = it.next() {
        match a.as_str() {
            "--quick" | "--large" if s.sizes != Sizes::Default => {
                return Err("--quick and --large are exclusive".into())
            }
            "--quick" => s.sizes = Sizes::Quick,
            "--large" => s.sizes = Sizes::Large,
            "--repeat" => {
                let n = positive(a, it.next())?;
                if n.fract() != 0.0 {
                    return Err("--repeat needs a whole number".into());
                }
                s.repeat = n as usize;
            }
            "--budget" => s.budget = positive(a, it.next())?,
            "--timeout" => s.timeout = positive(a, it.next())?,
            "--filter" => s.filter = it.next().ok_or("--filter needs a value")?.clone(),
            "--spice-rs" => s.spice_rs = Some(it.next().ok_or("--spice-rs needs a path")?.into()),
            "--ngspice" => s.ngspice = it.next().ok_or("--ngspice needs a path")?.clone(),
            "--out" => s.out = it.next().ok_or("--out needs a directory")?.into(),
            "-h" | "--help" => return Err(USAGE.into()),
            other => return Err(format!("unknown argument {other:?}\n{USAGE}")),
        }
    }
    Ok(s)
}

fn cases(settings: &Settings) -> Result<Vec<Case>, String> {
    let startup = workspace_root().join("tests/netlists/dc_divider.cir");
    let text =
        std::fs::read_to_string(&startup).map_err(|e| format!("{}: {e}", startup.display()))?;
    let mut out = vec![Case {
        name: "startup".into(),
        nodes: None,
        deck: text.lines().map(String::from).collect(),
    }];
    for f in FAMILIES {
        out.extend(f.sizes(settings.sizes).iter().map(|&n| f.case(n)));
    }
    out.retain(|c| c.name.contains(&settings.filter));
    Ok(out)
}

/// The UTC date and time, as `YYYY-MM-DD` and `YYYY-MM-DD HH:MM UTC`.
fn utc_now() -> (String, String) {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs()) as i64;
    let (y, m, d) = civil_from_days(secs.div_euclid(86_400));
    let t = secs.rem_euclid(86_400);
    let date = format!("{y:04}-{m:02}-{d:02}");
    let stamp = format!("{date} {:02}:{:02} UTC", t / 3600, t % 3600 / 60);
    (date, stamp)
}

/// Days since 1970-01-01 to a proleptic Gregorian date (Howard Hinnant's
/// algorithm).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d)
}

fn command_output(program: &str, args: &[&str]) -> String {
    Command::new(program)
        .args(args)
        .current_dir(workspace_root())
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|_| "?".into())
}

fn write_deck(path: &Path, deck: &[String]) -> Result<(), String> {
    std::fs::write(path, deck.join("\n") + "\n").map_err(|e| format!("{}: {e}", path.display()))
}

fn read_lossy(path: &Path) -> String {
    std::fs::read(path)
        .map(|b| String::from_utf8_lossy(&b).into_owned())
        .unwrap_or_default()
}

#[cfg(unix)]
mod driver {
    use super::*;
    use crate::measure::{err_path, measure_via_self, Measurement};

    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(f64::total_cmp);
        let n = v.len();
        if n % 2 == 1 {
            v[n / 2]
        } else {
            (v[n / 2 - 1] + v[n / 2]) / 2.0
        }
    }

    /// The failure a run ended in, if any.
    fn failure(m: &Measurement, stdout: &Path, ngspice: bool, timeout: f64) -> Option<String> {
        let err = read_lossy(&err_path(stdout));
        if m.timed_out {
            return Some(format!("timed out after {timeout:.0} s"));
        }
        if m.exit != Some(0) {
            let how = m
                .exit
                .map_or(format!("signal {}", m.signal.unwrap_or(0)), |e| {
                    format!("exit {e}")
                });
            return Some(format!(
                "{how}: {}",
                err.lines().last().unwrap_or("").trim()
            ));
        }
        if ngspice {
            return check::ngspice_failure(&(read_lossy(stdout) + &err));
        }
        None
    }

    /// Where [`run_config`] leaves the program's stdout.
    fn stdout_path(cfg: &Config, case: &Case, work: &Path) -> PathBuf {
        work.join(format!("{}.{}.out", case.name, cfg.id))
    }

    /// One warm-up run, then up to `repeat` timed runs (fewer when a run is
    /// long, aiming at `budget` seconds). A run that takes the whole budget
    /// is timed as it is: process start-up and cold caches are lost in it.
    pub fn run_config(
        cfg: &Config,
        case: &Case,
        work: &Path,
        spice_rs: &Path,
        s: &Settings,
    ) -> Result<Cell, String> {
        let base = work.join(format!("{}.{}", case.name, cfg.id));
        let deck = base.with_extension(format!("{}.cir", cfg.id));
        let stdout = stdout_path(cfg, case, work);
        let argv: Vec<String> = match cfg.ngspice_options {
            None => {
                write_deck(&deck, &case.deck)?;
                vec![spice_rs.display().to_string(), deck.display().to_string()]
            }
            Some(opts) => {
                write_deck(&deck, &circuits::with_options(&case.deck, opts))?;
                let raw = base.with_extension(format!("{}.raw", cfg.id));
                vec![
                    s.ngspice.clone(),
                    "-b".into(),
                    "-r".into(),
                    raw.display().to_string(),
                    deck.display().to_string(),
                ]
            }
        };
        let ngspice = cfg.ngspice_options.is_some();
        let timeout = Duration::from_secs_f64(s.timeout);
        let first = measure_via_self(&argv, &stdout, timeout)?;
        if let Some(why) = failure(&first, &stdout, ngspice, s.timeout) {
            return Ok(Cell::Failed(why));
        }
        let rows = if ngspice {
            check::ngspice_rows(&read_lossy(&stdout))
        } else {
            None
        };
        let repeat = ((s.budget / first.wall.max(1e-3)).ceil() as usize).clamp(1, s.repeat);
        let mut runs = Vec::with_capacity(repeat);
        if first.wall >= s.budget {
            runs.push(first);
        }
        while runs.len() < repeat {
            let m = measure_via_self(&argv, &stdout, timeout)?;
            if let Some(why) = failure(&m, &stdout, ngspice, s.timeout) {
                return Ok(Cell::Failed(why));
            }
            runs.push(m);
        }
        let walls: Vec<f64> = runs.iter().map(|r| r.wall).collect();
        Ok(Cell::Ok(Timing {
            runs: runs.len(),
            wall_median: median(walls.clone()),
            wall_min: walls.iter().copied().fold(f64::INFINITY, f64::min),
            wall_max: walls.iter().copied().fold(0.0, f64::max),
            cpu_median: median(runs.iter().map(Measurement::cpu).collect()),
            rss_max: runs.iter().map(|r| r.maxrss_bytes).max().unwrap_or(0),
            ngspice_rows: rows,
        }))
    }

    /// Compares the last point of the timed spice-rs runs with an untimed
    /// ngspice run at golden tolerances.
    pub fn sanity_check(
        case: &Case,
        work: &Path,
        spice_rs: &Cell,
        s: &Settings,
    ) -> Result<CheckResult, String> {
        if let Cell::Failed(why) = spice_rs {
            return Err(format!("spice-rs failed: {why}"));
        }
        let out = stdout_path(&CONFIGS[0], case, work);
        let ours = check::spice_rs_last_point(&read_lossy(&out))
            .map_err(|e| format!("reading spice-rs output: {e}"))?;

        let raw = work.join(format!("{}.check.raw", case.name));
        let mut ng: Vec<String> = case
            .deck
            .iter()
            .filter(|l| !l.trim().eq_ignore_ascii_case(".end"))
            .cloned()
            .collect();
        ng.extend([
            format!(".options klu {TIGHT}"),
            ".control".into(),
            "set filetype=ascii".into(),
            "run".into(),
            format!("write {}", raw.display()),
            ".endc".into(),
            ".end".into(),
        ]);
        let ngdeck = work.join(format!("{}.check-ng.cir", case.name));
        write_deck(&ngdeck, &ng)?;
        let ng_out = Command::new(&s.ngspice)
            .arg("-b")
            .arg(&ngdeck)
            .output()
            .map_err(|e| format!("running ngspice: {e}"))?;
        let ng_text = String::from_utf8_lossy(&ng_out.stdout).into_owned()
            + &String::from_utf8_lossy(&ng_out.stderr);
        if let Some(why) = check::ngspice_failure(&ng_text) {
            return Err(format!("ngspice failed: {why}"));
        }
        let reference = check::raw_last_point(&read_lossy(&raw))
            .map_err(|e| format!("reading the ngspice result: {e}"))?;
        let agreement = check::compare(&ours, &reference)?;
        Ok(CheckResult {
            agreement,
            spice_rs_points: ours.points,
            reference_points: reference.points,
        })
    }

    fn environment(s: &Settings, spice_rs: &Path, floor_rss: u64) -> Environment {
        let cpu = std::fs::read_to_string("/proc/cpuinfo")
            .ok()
            .and_then(|t| {
                t.lines()
                    .find(|l| l.starts_with("model name"))
                    .and_then(|l| l.split_once(':'))
                    .map(|(_, v)| v.trim().to_string())
            })
            .unwrap_or_else(|| command_output("sysctl", &["-n", "machdep.cpu.brand_string"]));
        let ng = command_output(&s.ngspice, &["--version"]);
        let ng = ng
            .lines()
            .find(|l| l.contains("ngspice-"))
            .map_or(ng.clone(), |l| {
                l.trim_matches(|c| c == '*' || c == ' ').to_string()
            });
        Environment {
            date: utc_now().1,
            commit: command_output("git", &["rev-parse", "--short", "HEAD"]),
            dirty: !command_output("git", &["status", "--porcelain", "--untracked-files=no"])
                .is_empty(),
            spice_rs: spice_rs.display().to_string(),
            rustc: command_output("rustc", &["--version"]),
            ngspice: ng,
            cpu,
            cores: std::thread::available_parallelism().map_or(0, |n| n.get()),
            os: format!(
                "{} {}",
                command_output("uname", &["-s"]),
                command_output("uname", &["-r"])
            ),
            floor_rss,
        }
    }

    /// A fresh scratch directory, removed on drop.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> Result<Scratch, String> {
            let p = std::env::temp_dir().join(format!("spice-bench-{}", std::process::id()));
            std::fs::create_dir_all(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            Ok(Scratch(p))
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    pub fn run(s: &Settings) -> Result<(), String> {
        if Command::new(&s.ngspice).arg("--version").output().is_err() {
            return Err(format!(
                "{} not found (Ubuntu: apt install ngspice; or pass --ngspice)",
                s.ngspice
            ));
        }
        let spice_rs = match &s.spice_rs {
            Some(p) => p.clone(),
            None => {
                let ok = Command::new(env!("CARGO"))
                    .args(["build", "--release", "--locked", "-p", "spice-cli"])
                    .current_dir(workspace_root())
                    .status()
                    .map_err(|e| format!("cargo: {e}"))?
                    .success();
                if !ok {
                    return Err("building spice-rs failed".into());
                }
                workspace_root().join("target/release/spice-rs")
            }
        };
        let cases = cases(s)?;
        if cases.is_empty() {
            return Err(format!("no case matches --filter {:?}", s.filter));
        }
        let scratch = Scratch::new()?;
        let work = &scratch.0;

        let mut floor = 0;
        for _ in 0..5 {
            let m = measure_via_self(
                &["true".into()],
                &work.join("true"),
                Duration::from_secs(10),
            )?;
            floor = floor.max(m.maxrss_bytes);
        }
        let env = environment(s, &spice_rs, floor);

        let started = std::time::Instant::now();
        let mut results = Vec::new();
        for case in &cases {
            println!("== {}", case.name);
            let mut cells = Vec::new();
            for cfg in CONFIGS {
                let cell = run_config(cfg, case, work, &spice_rs, s)?;
                let shown = match &cell {
                    Cell::Ok(t) => format!(
                        "{}, {} MiB",
                        report::fmt_time(t.wall_median),
                        report::fmt_mib(t.rss_max)
                    ),
                    Cell::Failed(e) => format!("FAILED: {e}"),
                };
                println!("   {:32} {shown}", cfg.label);
                cells.push(cell);
            }
            let check = sanity_check(case, work, &cells[0], s);
            match &check {
                Err(e) => println!("   sanity check: {e}"),
                Ok(c) if c.agreement.worst > 1.0 => println!(
                    "   sanity check: MISMATCH at {}: {} vs {}",
                    c.agreement.signal, c.agreement.ours, c.agreement.reference
                ),
                Ok(_) => {}
            }
            results.push(CaseResult {
                name: case.name.clone(),
                nodes: case.nodes,
                check,
                cells,
            });
        }

        std::fs::create_dir_all(&s.out).map_err(|e| format!("{}: {e}", s.out.display()))?;
        let day = utc_now().0;
        let md = s.out.join(format!("{day}.md"));
        let js = s.out.join(format!("{day}.json"));
        std::fs::write(&md, report::markdown(&env, s, &results))
            .map_err(|e| format!("{}: {e}", md.display()))?;
        std::fs::write(&js, report::json(&env, &results))
            .map_err(|e| format!("{}: {e}", js.display()))?;
        println!(
            "\nwrote {} ({} cases in {:.0} s)",
            md.display(),
            results.len(),
            started.elapsed().as_secs_f64()
        );
        Ok(())
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    #[cfg(unix)]
    let result = if args.first().map(String::as_str) == Some("measure") {
        measure::measure_main(&args[1..])
    } else {
        parse_args(&args).and_then(|s| driver::run(&s))
    };
    #[cfg(not(unix))]
    let result: Result<(), String> = parse_args(&args)
        .and_then(|_| Err("spice-bench needs wait4(2), which this platform lacks".into()));
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("spice-bench: {e}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn tight_options_match_the_tight_config() {
        assert_eq!(CONFIGS[3].ngspice_options, Some(&*format!("klu {TIGHT}")));
        assert_eq!(CONFIGS[0].ngspice_options, None);
        assert_eq!(CONFIGS[2].id, "ng-klu");
    }

    #[test]
    fn args() {
        let d = parse_args(&[]).unwrap();
        assert_eq!(
            (d.sizes, d.repeat, d.filter.as_str()),
            (Sizes::Default, 5, "")
        );
        let a = parse_args(&s(&["--quick", "--repeat", "3", "--filter", "tran"])).unwrap();
        assert_eq!(
            (a.sizes, a.repeat, a.filter.as_str()),
            (Sizes::Quick, 3, "tran")
        );
        assert!(parse_args(&s(&["--quick", "--large"])).is_err());
        assert!(parse_args(&s(&["--repeat", "0"])).is_err());
        assert!(parse_args(&s(&["--repeat", "2.5"])).is_err());
        assert!(parse_args(&s(&["--budget"])).is_err());
        assert!(parse_args(&s(&["--bogus"])).is_err());
    }

    #[test]
    fn cases_include_startup_and_filter() {
        let mut st = parse_args(&s(&["--quick"])).unwrap();
        let all = cases(&st).unwrap();
        assert_eq!(all[0].name, "startup");
        assert_eq!(all.len(), 1 + 2 * FAMILIES.len());
        st.filter = "tran_rc".into();
        let names: Vec<String> = cases(&st).unwrap().into_iter().map(|c| c.name).collect();
        assert_eq!(names, ["tran_rc_ladder_10", "tran_rc_ladder_100"]);
    }

    #[test]
    fn dates() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(11_016), (2000, 2, 29));
        assert_eq!(civil_from_days(20_807), (2026, 12, 20));
        assert_eq!(civil_from_days(-1), (1969, 12, 31));
    }
}
