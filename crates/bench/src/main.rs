//! `spice-measure [--timeout SECS] [--report FILE] [--] <program> [args...]`:
//! run one program and record how long it took and its peak memory, for
//! `bench/bench.py`.
//!
//! The program's stdin is `/dev/null`; its stdout and stderr are inherited.
//! On exit, one JSON line goes to `FILE` (so the measured program's own
//! output is untouched), or to stderr without `--report`:
//!
//! `{"wall":0.0123,"user":0.01,"sys":0.002,"maxrss_bytes":3145728,"exit":0,"signal":null,"timed_out":false}`
//!
//! Peak memory is `ru_maxrss` from `wait4(2)`. Linux carries a process's
//! high-water mark across `exec`, so a child spawned straight from a large
//! process (such as a Python interpreter holding a big result) reports at
//! least that process's size. This launcher is small, so the floor it adds
//! is small too; `bench.py` measures it (by running `true`) and reports it.
//! The exit status of `spice-measure` is 0 whenever the measurement worked,
//! whatever the program's own status; it is 2 for a usage or spawn error.

#[cfg(unix)]
fn main() -> std::process::ExitCode {
    unix::main()
}

#[cfg(not(unix))]
fn main() -> std::process::ExitCode {
    eprintln!("spice-measure: needs wait4(2), which this platform lacks");
    std::process::ExitCode::from(2)
}

#[cfg(unix)]
mod unix {
    use std::path::PathBuf;
    use std::process::{Command, ExitCode, Stdio};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    /// What one run cost.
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
        pub fn to_json(&self) -> String {
            let opt = |v: Option<i32>| v.map_or("null".to_string(), |v| v.to_string());
            format!(
                "{{\"wall\":{},\"user\":{},\"sys\":{},\"maxrss_bytes\":{},\"exit\":{},\"signal\":{},\"timed_out\":{}}}",
                self.wall,
                self.user,
                self.sys,
                self.maxrss_bytes,
                opt(self.exit),
                opt(self.signal),
                self.timed_out
            )
        }
    }

    fn seconds(t: libc::timeval) -> f64 {
        t.tv_sec as f64 + t.tv_usec as f64 * 1e-6
    }

    /// Runs `argv` to completion, killing it after `timeout` if given.
    pub fn measure(argv: &[String], timeout: Option<Duration>) -> std::io::Result<Measurement> {
        let start = Instant::now();
        let child = Command::new(&argv[0])
            .args(&argv[1..])
            .stdin(Stdio::null())
            .spawn()?;
        let pid = child.id() as libc::pid_t;
        let timed_out = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        if let Some(limit) = timeout {
            let (timed_out, done) = (timed_out.clone(), done.clone());
            std::thread::spawn(move || {
                let step = Duration::from_millis(10);
                let deadline = Instant::now() + limit;
                while Instant::now() < deadline {
                    if done.load(Ordering::SeqCst) {
                        return;
                    }
                    std::thread::sleep(step);
                }
                if !done.load(Ordering::SeqCst) {
                    timed_out.store(true, Ordering::SeqCst);
                    // The child is not reaped until wait4 below, so the
                    // pid can't have been reused.
                    unsafe { libc::kill(pid, libc::SIGKILL) };
                }
            });
        }
        let mut status: libc::c_int = 0;
        let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
        let r = loop {
            let r = unsafe { libc::wait4(pid, &mut status, 0, &mut ru) };
            if r == -1 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted
            {
                continue;
            }
            break r;
        };
        let wall = start.elapsed().as_secs_f64();
        done.store(true, Ordering::SeqCst);
        // `child` was reaped by wait4; dropping a std Child never waits.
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

    /// The parsed command line.
    #[derive(Debug, PartialEq)]
    pub struct Args {
        pub timeout: Option<Duration>,
        pub report: Option<PathBuf>,
        pub argv: Vec<String>,
    }

    const USAGE: &str =
        "usage: spice-measure [--timeout SECS] [--report FILE] [--] <program> [args...]";

    pub fn parse_args(args: &[String]) -> Result<Args, String> {
        let mut timeout = None;
        let mut report = None;
        let mut rest = args;
        loop {
            match rest.first().map(String::as_str) {
                Some("--timeout") => {
                    let secs: f64 = rest
                        .get(1)
                        .and_then(|s| s.parse().ok())
                        .filter(|s: &f64| s.is_finite() && *s > 0.0)
                        .ok_or("--timeout needs a positive number of seconds")?;
                    timeout = Some(Duration::from_secs_f64(secs));
                    rest = &rest[2..];
                }
                Some("--report") => {
                    report = Some(PathBuf::from(rest.get(1).ok_or("--report needs a file")?));
                    rest = &rest[2..];
                }
                Some("--") => {
                    rest = &rest[1..];
                    break;
                }
                _ => break,
            }
        }
        if rest.is_empty() {
            return Err(USAGE.into());
        }
        Ok(Args {
            timeout,
            report,
            argv: rest.to_vec(),
        })
    }

    pub fn main() -> ExitCode {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let args = match parse_args(&args) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("spice-measure: {e}");
                return ExitCode::from(2);
            }
        };
        let m = match measure(&args.argv, args.timeout) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("spice-measure: {}: {e}", args.argv[0]);
                return ExitCode::from(2);
            }
        };
        let line = m.to_json() + "\n";
        match &args.report {
            Some(path) => {
                if let Err(e) = std::fs::write(path, line) {
                    eprintln!("spice-measure: {}: {e}", path.display());
                    return ExitCode::from(2);
                }
            }
            None => eprint!("{line}"),
        }
        ExitCode::SUCCESS
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn s(v: &[&str]) -> Vec<String> {
            v.iter().map(|s| s.to_string()).collect()
        }

        #[test]
        fn args() {
            let plain = parse_args(&s(&["true"])).unwrap();
            assert_eq!(
                (plain.timeout, plain.report, plain.argv),
                (None, None, s(&["true"]))
            );
            let a = parse_args(&s(&[
                "--timeout",
                "1.5",
                "--report",
                "r.json",
                "--",
                "a",
                "-b",
            ]));
            let a = a.unwrap();
            assert_eq!(a.timeout, Some(Duration::from_millis(1500)));
            assert_eq!(a.report, Some(PathBuf::from("r.json")));
            assert_eq!(a.argv, s(&["a", "-b"]));
            assert!(parse_args(&s(&["--report"])).is_err());
            assert!(parse_args(&s(&[])).is_err());
            assert!(parse_args(&s(&["--timeout", "-1", "x"])).is_err());
            assert!(parse_args(&s(&["--timeout", "nan", "x"])).is_err());
        }

        #[test]
        fn exit_status_and_memory() {
            let m = measure(&s(&["sh", "-c", "exit 3"]), None).unwrap();
            assert_eq!((m.exit, m.signal, m.timed_out), (Some(3), None, false));
            assert!(m.maxrss_bytes > 0 && m.wall > 0.0);
        }

        #[test]
        fn timeout_kills() {
            let m = measure(&s(&["sleep", "5"]), Some(Duration::from_millis(100))).unwrap();
            assert!(m.timed_out);
            assert_eq!(m.signal, Some(libc::SIGKILL));
            assert!(m.wall < 4.0, "{}", m.wall);
        }

        #[test]
        fn json_is_one_line() {
            let m = Measurement {
                wall: 0.5,
                user: 0.25,
                sys: 0.0,
                maxrss_bytes: 1024,
                exit: Some(0),
                signal: None,
                timed_out: false,
            };
            assert_eq!(
                m.to_json(),
                "{\"wall\":0.5,\"user\":0.25,\"sys\":0,\"maxrss_bytes\":1024,\"exit\":0,\"signal\":null,\"timed_out\":false}"
            );
        }
    }
}
