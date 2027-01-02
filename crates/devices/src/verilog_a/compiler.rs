//! Running the compiler: finding it, warning of errors that it is known to make,
//! and keeping what it compiled.
//!
//! OpenVAF-Reloaded is a separate program that the user installs. It is the one
//! that the environment variable `OPENVAF` names, or else `openvaf-r` in
//! `PATH`.
//!
//! What it compiled is kept in `$XDG_CACHE_HOME/spice-rs/verilog-a` (or
//! `~/.cache/...`) and used again for the same preprocessed source, compiler and
//! processor.

use super::library::Library;
use std::collections::hash_map::DefaultHasher;
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU32, Ordering};
use std::{env, fs, process};

/// Every model is compiled for its variables to keep their values from one time
/// point to the next, as the language says. Without this the compiler lets them
/// go without a message.
///
/// (An event that nothing schedules isn't made an error here, as that would refuse
/// the file's other modules too: `source` finds the modules with one.)
const FLAGS: &[&str] = &[
    "--hidden-state",
    "--deny",
    "hidden_state_operator",
    "--allow",
    "unscheduled_event",
];

/// A model that shows the errors known of released compilers, none of which is
/// reported when a model is compiled, or can be told from what it compiled:
/// - a sum times one constant and then another can be another value, in every
///   release before OpenVAF-Reloaded's pull request 112. (It depends on the form:
///   `(V + V) * g` is right in all of them.);
/// - a `ddt()` value that is used more than once loses charge, before 113.
///
/// At 1 V it has to draw 2 A and hold 3 nC.
const CHECK: &str = "\
`include \"disciplines.vams\"
module spice_rs_check(p, n);
inout p, n;
electrical p, n;
parameter real g = 1.0;
real i;
analog begin
  i = ddt(1e-9 * V(p, n));
  I(p, n) <+ g * ((2.0 + 2.0 * V(p, n)) * 0.5);
  I(p, n) <+ i + i + i;
end
endmodule
";

/// A compiler that was checked: see [`CHECK`].
pub struct Compiler {
    program: PathBuf,
    /// What tells it from any other: where it is, when it was made, and the
    /// processor it compiles for.
    identity: String,
    /// Where what it compiled is kept.
    cache: PathBuf,
}

impl Compiler {
    pub fn find() -> Result<Compiler, String> {
        let program = program()?;
        let about = fs::metadata(&program)
            .map_err(|e| format!("the Verilog-A compiler {}: {e}", program.display()))?;
        let identity = format!(
            "{} {} {:?} {} {}",
            program.display(),
            about.len(),
            about.modified().ok(),
            FLAGS.join(" "),
            processor()
        );
        let compiler = Compiler {
            program,
            identity,
            cache: cache()?,
        };
        if let Some(wrong) = compiler.check()? {
            eprintln!("warning: {wrong}");
        }
        Ok(compiler)
    }

    /// Compile the file at `path`.
    pub fn compile(&self, path: &Path) -> Result<Compiled, String> {
        let out = self.run(path, &[OsStr::new("--print-expansion"), path.as_os_str()])?;
        let source = String::from_utf8_lossy(&out.stdout).into_owned();
        let library = self.library(path, &source)?;
        Ok(Compiled { library, source })
    }

    /// The compiled form of the file at `path`, whose preprocessed text is
    /// `source`.
    fn library(&self, path: &Path, source: &str) -> Result<PathBuf, String> {
        let cannot = |e: std::io::Error| format!("writing to {}: {e}", self.cache.display());
        let text = format!("// {}\n{source}", self.identity);
        let mut hash = DefaultHasher::new();
        text.hash(&mut hash);
        let name = format!("{:016x}", hash.finish());
        let library = self.cache.join(format!("{name}.osdi"));
        // Kept next to it, so that no other source can be taken for this one.
        let record = self.cache.join(format!("{name}.va"));
        if library.is_file() && fs::read(&record).is_ok_and(|t| t == text.as_bytes()) {
            return Ok(library);
        }
        fs::create_dir_all(&self.cache).map_err(cannot)?;
        // Another process may be doing the same, so each file appears whole.
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let unique = format!(
            "{name}-{}-{}",
            process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let new = self.cache.join(format!("{unique}.osdi"));
        let mut args: Vec<&OsStr> = FLAGS.iter().map(OsStr::new).collect();
        args.extend([OsStr::new("--output"), new.as_os_str(), path.as_os_str()]);
        self.run(path, &args)?;
        fs::rename(&new, &library).map_err(cannot)?;
        let new = self.cache.join(format!("{unique}.va"));
        fs::write(&new, text).map_err(cannot)?;
        fs::rename(&new, &record).map_err(cannot)?;
        Ok(library)
    }

    fn run(&self, path: &Path, args: &[&OsStr]) -> Result<Output, String> {
        let out = Command::new(&self.program)
            .args(args)
            .output()
            .map_err(|e| format!("running {}: {e}", self.program.display()))?;
        if out.status.success() {
            return Ok(out);
        }
        let mut messages = plain(&String::from_utf8_lossy(&out.stderr));
        messages.push_str(&plain(&String::from_utf8_lossy(&out.stdout)));
        Err(format!(
            "compiling {} failed ({}):\n{}",
            path.display(),
            out.status,
            messages.trim()
        ))
    }

    /// What is wrong with what the compiler makes of [`CHECK`], if anything. The
    /// answer is kept in the cache.
    fn check(&self) -> Result<Option<String>, String> {
        let mut hash = DefaultHasher::new();
        (CHECK, &self.identity).hash(&mut hash);
        let record = self.cache.join(format!("{:016x}.checked", hash.finish()));
        let about = format!("{}\n{CHECK}\n", self.identity);
        let (amps, coulombs) = match self.recorded(&record, &about) {
            Some(known) => known,
            None => {
                let found = self.try_check()?;
                let cannot =
                    |e: std::io::Error| format!("writing to {}: {e}", self.cache.display());
                // Another process may be doing the same, so it appears whole.
                let new = record.with_extension(format!("{}.new", process::id()));
                fs::write(&new, format!("{about}{:e} {:e}", found.0, found.1)).map_err(cannot)?;
                fs::rename(&new, &record).map_err(cannot)?;
                found
            }
        };
        let off = |got: f64, want: f64| {
            let error = (got / want - 1.0).abs();
            error.is_nan() || error > 1e-9
        };
        let mut wrong = String::new();
        if off(amps, 2.0) {
            let _ = write!(
                wrong,
                "\n- some sums times a factor: g * ((2 + 2 V) * 0.5) with V = g = 1 is {amps} \
                 instead of 2"
            );
        }
        if off(coulombs, 3e-9) {
            let _ = write!(
                wrong,
                "\n- a ddt() value that a contribution uses more than once: t + t + t, with \
                 t = ddt(1n * V) and V = 1, holds {coulombs:e} C instead of 3e-9"
            );
        }
        Ok((!wrong.is_empty()).then(|| {
            format!(
                "the Verilog-A compiler {} gets these wrong without a message:{wrong}\n\
                 Results of a model that has one can be wrong. A later release may be right.",
                self.program.display()
            )
        }))
    }

    /// What `record` says that [`Compiler::try_check`] found, if it is about the
    /// same compiler.
    fn recorded(&self, record: &Path, about: &str) -> Option<(f64, f64)> {
        let text = fs::read_to_string(record).ok()?;
        let (amps, coulombs) = text.strip_prefix(about)?.split_once(' ')?;
        Some((amps.parse().ok()?, coulombs.parse().ok()?))
    }

    /// The current (A) and the charge (C) of [`CHECK`] at 1 V.
    fn try_check(&self) -> Result<(f64, f64), String> {
        let cannot = |e: std::io::Error| format!("writing to {}: {e}", self.cache.display());
        fs::create_dir_all(&self.cache).map_err(cannot)?;
        let source = self.cache.join(format!("check-{}.va", process::id()));
        fs::write(&source, CHECK).map_err(cannot)?;
        let compiled = self.library(&source, CHECK);
        // (Failing to remove it does no harm.)
        let _ = fs::remove_file(&source);
        Library::open(&compiled?)?.check_model()
    }
}

/// What the compiler made of a file.
pub struct Compiled {
    pub library: PathBuf,
    /// The source with its macros expanded and its includes read.
    pub source: String,
}

const NAME: &str = "openvaf-r";

fn program() -> Result<PathBuf, String> {
    if let Some(named) = env::var_os("OPENVAF").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(named));
    }
    let on_path = env::var_os("PATH").unwrap_or_default();
    env::split_paths(&on_path)
        .map(|dir| dir.join(NAME))
        .find(|p| p.is_file())
        .ok_or_else(|| {
            format!(
                "Verilog-A models need the compiler OpenVAF-Reloaded, and there is no {NAME} \
                 in PATH. Download a release from \
                 https://github.com/OpenVAF/OpenVAF-Reloaded/releases, or set OPENVAF to \
                 where it is"
            )
        })
}

fn cache() -> Result<PathBuf, String> {
    let base = env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| Some(Path::new(&env::var_os("HOME")?).join(".cache")))
        .ok_or("no place to keep compiled Verilog-A models: set HOME or XDG_CACHE_HOME")?;
    Ok(base.join("spice-rs").join("verilog-a"))
}

/// The processor that a model is compiled for, which is this one, as far as it
/// matters: a home directory can be shared with another.
fn processor() -> String {
    let about = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let features = about
        .lines()
        .find(|l| l.starts_with("flags") || l.starts_with("Features"))
        .unwrap_or_default();
    format!("{} {features}", env::consts::ARCH)
}

/// `text` without the escape sequences that color it.
fn plain(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            // ESC [ parameters letter
            for c in chars.by_ref() {
                if c.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colors_are_taken_out() {
        assert_eq!(
            plain("\u{1b}[0m\u{1b}[1m\u{1b}[31merror\u{1b}[0m: a"),
            "error: a"
        );
    }
}
