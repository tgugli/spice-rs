//! Running one process and measuring it: wall time, CPU time and peak
//! resident set size, from `wait4(2)`.
//!
//! Linux carries a process's memory high-water mark across `exec`, so a
//! child reports at least the size of the process it was spawned from. The
//! benchmark driver holds whole simulation results in memory, so it never
//! spawns a measured program itself: it re-executes its own small binary in
//! `measure` mode ([`measure_main`]), which spawns the program and writes
//! the [`Measurement`] to a file. The floor this leaves is reported (by
//! measuring `true`).

use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// What one run cost, and how it ended.
#[derive(Debug, Clone, PartialEq)]
pub struct Measurement {
    pub wall: f64,
    pub user: f64,
    pub sys: f64,
    pub maxrss_bytes: u64,
    pub exit: Option<i32>,
    pub signal: Option<i32>,
    pub timed_out: bool,
}

impl Measurement {
    /// One line: `wall user sys maxrss exit signal timed_out`, with `-` for
    /// a missing exit status or signal.
    pub fn encode(&self) -> String {
        let opt = |v: Option<i32>| v.map_or("-".to_string(), |v| v.to_string());
        format!(
            "{} {} {} {} {} {} {}\n",
            self.wall,
            self.user,
            self.sys,
            self.maxrss_bytes,
            opt(self.exit),
            opt(self.signal),
            self.timed_out
        )
    }

    pub fn decode(s: &str) -> Result<Measurement, String> {
        let f: Vec<&str> = s.split_whitespace().collect();
        let bad = || format!("malformed measurement {s:?}");
        if f.len() != 7 {
            return Err(bad());
        }
        let opt = |v: &str| -> Result<Option<i32>, String> {
            if v == "-" {
                Ok(None)
            } else {
                v.parse().map(Some).map_err(|_| bad())
            }
        };
        Ok(Measurement {
            wall: f[0].parse().map_err(|_| bad())?,
            user: f[1].parse().map_err(|_| bad())?,
            sys: f[2].parse().map_err(|_| bad())?,
            maxrss_bytes: f[3].parse().map_err(|_| bad())?,
            exit: opt(f[4])?,
            signal: opt(f[5])?,
            timed_out: f[6].parse().map_err(|_| bad())?,
        })
    }

    pub fn cpu(&self) -> f64 {
        self.user + self.sys
    }
}

fn seconds(t: libc::timeval) -> f64 {
    t.tv_sec as f64 + t.tv_usec as f64 * 1e-6
}

/// Runs `argv` to completion with stdin from `/dev/null` and stdout and
/// stderr inherited, killing it after `timeout`.
pub fn measure(argv: &[String], timeout: Duration) -> std::io::Result<Measurement> {
    let start = Instant::now();
    let child = Command::new(&argv[0])
        .args(&argv[1..])
        .stdin(Stdio::null())
        .spawn()?;
    let pid = child.id() as libc::pid_t;
    let timed_out = Arc::new(AtomicBool::new(false));
    let done = Arc::new(AtomicBool::new(false));
    {
        let (timed_out, done) = (timed_out.clone(), done.clone());
        std::thread::spawn(move || {
            let deadline = Instant::now() + timeout;
            while Instant::now() < deadline {
                if done.load(Ordering::SeqCst) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            if !done.load(Ordering::SeqCst) {
                timed_out.store(true, Ordering::SeqCst);
                // The child isn't reaped until wait4 below returns, so the
                // pid can't have been reused yet.
                unsafe { libc::kill(pid, libc::SIGKILL) };
            }
        });
    }
    let mut status: libc::c_int = 0;
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    let r = loop {
        let r = unsafe { libc::wait4(pid, &mut status, 0, &mut ru) };
        if r == -1 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
            continue;
        }
        break r;
    };
    let wall = start.elapsed().as_secs_f64();
    done.store(true, Ordering::SeqCst);
    // wait4 reaped `child`; dropping a std Child never waits.
    drop(child);
    if r == -1 {
        return Err(std::io::Error::last_os_error());
    }
    // ru_maxrss is KiB on Linux and the BSDs, bytes on macOS.
    let unit = if cfg!(target_os = "macos") { 1 } else { 1024 };
    Ok(Measurement {
        wall,
        user: seconds(ru.ru_utime),
        sys: seconds(ru.ru_stime),
        maxrss_bytes: ru.ru_maxrss.max(0) as u64 * unit,
        exit: libc::WIFEXITED(status).then(|| libc::WEXITSTATUS(status)),
        signal: libc::WIFSIGNALED(status).then(|| libc::WTERMSIG(status)),
        timed_out: timed_out.load(Ordering::SeqCst),
    })
}

/// `spice-bench measure <timeout-secs> <report-file> <program> [args...]`:
/// the re-executed measuring process.
pub fn measure_main(args: &[String]) -> Result<(), String> {
    let [timeout, report, argv @ ..] = args else {
        return Err("usage: spice-bench measure <timeout> <report> <program> [args...]".into());
    };
    if argv.is_empty() {
        return Err("measure: no program".into());
    }
    let secs: f64 = timeout
        .parse()
        .ok()
        .filter(|s: &f64| s.is_finite() && *s > 0.0)
        .ok_or("measure: timeout must be a positive number of seconds")?;
    let m = measure(argv, Duration::from_secs_f64(secs))
        .map_err(|e| format!("measure: {}: {e}", argv[0]))?;
    std::fs::write(report, m.encode()).map_err(|e| format!("measure: {report}: {e}"))
}

/// Measures `argv` through a fresh `measure` process of this binary, with
/// the program's stdout and stderr going to `stdout` and `stdout.err`.
pub fn measure_via_self(
    argv: &[String],
    stdout: &Path,
    timeout: Duration,
) -> Result<Measurement, String> {
    let me = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let report = stdout.with_extension("measure");
    let out = std::fs::File::create(stdout).map_err(|e| e.to_string())?;
    let err = std::fs::File::create(err_path(stdout)).map_err(|e| e.to_string())?;
    let status = Command::new(me)
        .arg("measure")
        .arg(timeout.as_secs_f64().to_string())
        .arg(&report)
        .args(argv)
        .stdin(Stdio::null())
        .stdout(out)
        .stderr(err)
        .status()
        .map_err(|e| format!("spawning the measure process: {e}"))?;
    if !status.success() {
        let msg = std::fs::read_to_string(err_path(stdout)).unwrap_or_default();
        return Err(format!("measuring {} failed: {}", argv[0], msg.trim()));
    }
    Measurement::decode(&std::fs::read_to_string(&report).map_err(|e| e.to_string())?)
}

/// Where [`measure_via_self`] puts the program's stderr.
pub fn err_path(stdout: &Path) -> std::path::PathBuf {
    let mut p = stdout.as_os_str().to_owned();
    p.push(".err");
    p.into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn exit_status_and_memory() {
        let m = measure(&s(&["sh", "-c", "exit 3"]), Duration::from_secs(10)).unwrap();
        assert_eq!((m.exit, m.signal, m.timed_out), (Some(3), None, false));
        assert!(m.maxrss_bytes > 0 && m.wall > 0.0);
    }

    #[test]
    fn timeout_kills() {
        let m = measure(&s(&["sleep", "5"]), Duration::from_millis(100)).unwrap();
        assert!(m.timed_out);
        assert_eq!(m.signal, Some(libc::SIGKILL));
        assert!(m.wall < 4.0, "{}", m.wall);
    }

    #[test]
    fn missing_program_is_an_error() {
        assert!(measure(&s(&["/nonexistent/program"]), Duration::from_secs(1)).is_err());
    }

    #[test]
    fn encode_decode_round_trip() {
        for m in [
            Measurement {
                wall: 0.5,
                user: 0.25,
                sys: 1e-6,
                maxrss_bytes: 1024,
                exit: Some(0),
                signal: None,
                timed_out: false,
            },
            Measurement {
                wall: 3.0,
                user: 0.0,
                sys: 0.0,
                maxrss_bytes: 0,
                exit: None,
                signal: Some(9),
                timed_out: true,
            },
        ] {
            assert_eq!(Measurement::decode(&m.encode()).unwrap(), m);
        }
        assert!(Measurement::decode("1 2 3").is_err());
        assert!(Measurement::decode("x 0 0 0 0 - false").is_err());
    }
}
