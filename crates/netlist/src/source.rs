//! From files to statements: comments, continuation lines, `.include` and
//! `.lib`.
//!
//! A line whose first character is `*` is a comment. So is the rest of any
//! line from `;`, `//`, or a `$` that starts the line or follows white space
//! or a comma, none of them inside quotes. A line starting with `+`
//! continues the previous one, comments and blank lines between them aside.
//!
//! `.include file` (or `.inc`, `.incl`) is replaced by the file's statements,
//! and `.lib file section` by those between `.lib section` and `.endl` in
//! the file. A relative path starts from the directory of the file the card
//! is in. Only the netlist itself has a title line, and only it can have
//! `.end`.
//!
//! `.hdl file` names a Verilog-A file, found the same way, which is not read
//! here.
//!
//! Every statement keeps its line. The netlist's own lines are numbered from
//! 1 and an included file's lines continue after everything read before it,
//! so one number says which file and line a statement is from (see
//! [`Included`]).

use crate::{err, ParseError, VerilogA};
use std::fs;
use std::path::{Path, PathBuf};

/// A file read by `.include` or `.lib`, and which lines are its.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Included {
    pub path: PathBuf,
    /// The line of the card that reads it (itself in this numbering).
    pub from: usize,
    /// The number of the file's first line.
    pub first: usize,
    /// How many lines the file has.
    pub lines: usize,
}

/// Where `line` is: the line of the netlist itself, and, for a line of an
/// included file, that file and its own line number, as text.
fn locate(files: &[Included], line: usize) -> (usize, Option<String>) {
    let find = |line| {
        files
            .iter()
            .find(|f| (f.first..f.first + f.lines).contains(&line))
    };
    let Some(file) = find(line) else {
        return (line, None);
    };
    let place = format!("{} line {}", file.path.display(), line - file.first + 1);
    let mut from = file.from;
    while let Some(outer) = find(from) {
        from = outer.from;
    }
    (from, Some(place))
}

/// [`crate::Netlist::place`].
pub(crate) fn place(files: &[Included], line: usize, message: String) -> (usize, String) {
    match locate(files, line) {
        (line, None) => (line, message),
        (line, Some(place)) => (line, format!("{place}: {message}")),
    }
}

/// A logical line: its first physical line's number and its text, with
/// comments dropped and continuation lines joined.
#[derive(Debug, Clone)]
pub(crate) struct Statement {
    pub line: usize,
    pub text: String,
}

impl Statement {
    /// The first word, lowercase.
    fn keyword(&self) -> String {
        let word = self.text.split_whitespace().next().unwrap_or_default();
        word.to_ascii_lowercase()
    }
}

/// `line` up to its inline comment, if it has one.
fn without_comment(line: &str) -> &str {
    let first = line.split_whitespace().next().unwrap_or_default();
    // A path can hold `//`.
    let first = first.to_ascii_lowercase();
    let slashes = !is_include(&first) && !matches!(first.as_str(), ".lib" | ".hdl");
    let mut quote = None;
    let mut before = ' ';
    for (i, c) in line.char_indices() {
        match quote {
            Some(q) => {
                if c == q {
                    quote = None;
                }
            }
            None => match c {
                '\'' | '"' => quote = Some(c),
                ';' => return &line[..i],
                '$' if before.is_whitespace() || before == ',' => return &line[..i],
                '/' if slashes && line[i..].starts_with("//") => return &line[..i],
                _ => {}
            },
        }
        before = c;
    }
    line
}

fn is_include(keyword: &str) -> bool {
    matches!(keyword, ".include" | ".inc" | ".incl")
}

/// The logical lines of `lines` (each with its number).
fn join<'a>(lines: impl Iterator<Item = (usize, &'a str)>) -> Result<Vec<Statement>, ParseError> {
    let mut out: Vec<Statement> = Vec::new();
    for (line, raw) in lines {
        let raw = raw.trim();
        if raw.starts_with('*') {
            continue;
        }
        let text = without_comment(raw).trim();
        if text.is_empty() {
            continue;
        }
        if let Some(rest) = text.strip_prefix('+') {
            match out.last_mut() {
                Some(prev) => {
                    prev.text.push(' ');
                    prev.text.push_str(rest);
                }
                None => return err(line, "continuation line with nothing to continue"),
            }
            continue;
        }
        out.push(Statement {
            line,
            text: text.to_owned(),
        });
    }
    Ok(out)
}

/// Lines end at `\r\n`, `\n` or a lone `\r` (classic Mac), so no line ending
/// can hide the circuit inside the title.
fn normalize(src: &str) -> String {
    src.replace("\r\n", "\n").replace('\r', "\n")
}

/// The words of an `.include` or `.lib` card after its keyword, a quoted one
/// keeping its spaces.
fn arguments(st: &Statement) -> Result<Vec<String>, ParseError> {
    let mut rest = st.text[st.keyword().len()..].trim_start();
    let mut out = Vec::new();
    while let Some(c) = rest.chars().next() {
        let (word, after) = if c == '"' || c == '\'' {
            match rest[1..].split_once(c) {
                Some(split) => split,
                None => return err(st.line, format!("{c} is missing its partner")),
            }
        } else {
            let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
            rest.split_at(end)
        };
        out.push(word.to_owned());
        rest = after.trim_start();
    }
    Ok(out)
}

/// Reads a netlist and every file it pulls in.
pub(crate) struct Loader {
    pub files: Vec<Included>,
    /// The Verilog-A files, each once.
    pub verilog_a: Vec<VerilogA>,
    /// The number the next file's first line gets.
    next_line: usize,
    /// The files being read, each with the section taken from it.
    open: Vec<(PathBuf, Option<String>)>,
}

impl Loader {
    pub fn new() -> Loader {
        Loader {
            files: Vec::new(),
            verilog_a: Vec::new(),
            next_line: 1,
            open: Vec::new(),
        }
    }

    /// The title and statements of netlist text `src`, up to its `.end`.
    /// `path` is the file it is from; text on its own can't include files.
    pub fn netlist(
        &mut self,
        src: &str,
        path: Option<&Path>,
    ) -> Result<(String, Vec<Statement>), ParseError> {
        let src = normalize(src);
        let mut lines = src.lines().enumerate().map(|(i, l)| (i + 1, l));
        let title = match lines.next() {
            Some((_, t)) => t.trim().to_owned(),
            None => return err(0, "empty netlist"),
        };
        let mut statements = join(lines)?;
        if let Some(end) = statements.iter().position(|s| s.keyword() == ".end") {
            statements.truncate(end + 1);
        }
        self.next_line = src.lines().count() + 1;
        if let Some(path) = path {
            self.open.push((canonical(path), None));
        }
        let dir = path.map(|p| p.parent().unwrap_or(Path::new("")));
        let mut out = Vec::with_capacity(statements.len());
        self.expand(statements, dir, &mut out)?;
        Ok((title, out))
    }

    /// Append `statements` to `out`, replacing each `.include` and `.lib`, and
    /// taking each `.hdl`.
    fn expand(
        &mut self,
        statements: Vec<Statement>,
        dir: Option<&Path>,
        out: &mut Vec<Statement>,
    ) -> Result<(), ParseError> {
        for st in statements {
            if !st.text.starts_with('.') {
                out.push(st);
                continue;
            }
            let keyword = st.keyword();
            let section = match keyword.as_str() {
                k if is_include(k) || k == ".hdl" => match &arguments(&st)?[..] {
                    [_] => None,
                    other => {
                        let n = other.len();
                        return err(st.line, format!("{k} takes one file name, found {n}"));
                    }
                },
                ".lib" => match &arguments(&st)?[..] {
                    [_, section] => Some(section.to_ascii_lowercase()),
                    _ => {
                        return err(
                            st.line,
                            ".lib takes a file name and a section name here (a section is \
                             defined only in a file that .lib reads)",
                        )
                    }
                },
                ".endl" => return err(st.line, ".endl without .lib"),
                _ => {
                    out.push(st);
                    continue;
                }
            };
            let file = arguments(&st)?.swap_remove(0);
            let Some(dir) = dir else {
                return err(
                    st.line,
                    format!("{keyword}: a netlist given as text can't read files"),
                );
            };
            let path = dir.join(file);
            if keyword != ".hdl" {
                self.file(&path, section, st.line, out)?;
            } else if !path.is_file() {
                return err(st.line, format!(".hdl: no file {}", path.display()));
            } else {
                let same = |v: &VerilogA| canonical(&v.path) == canonical(&path);
                if !self.verilog_a.iter().any(same) {
                    let line = st.line;
                    self.verilog_a.push(VerilogA { path, line });
                }
            }
        }
        Ok(())
    }

    /// Append the statements of the file at `path`, or of one section of it,
    /// for the card on line `from`.
    fn file(
        &mut self,
        path: &Path,
        section: Option<String>,
        from: usize,
        out: &mut Vec<Statement>,
    ) -> Result<(), ParseError> {
        let src = fs::read_to_string(path).map_err(|e| ParseError {
            line: from,
            message: format!("reading {}: {e}", path.display()),
        })?;
        let src = normalize(&src);
        let first = self.next_line;
        let lines = src.lines().count();
        self.next_line += lines;
        self.files.push(Included {
            path: path.to_owned(),
            from,
            first,
            lines,
        });
        let entry = (canonical(path), section);
        if self.open.contains(&entry) {
            return err(from, format!("{} includes itself", path.display()));
        }
        let mut statements = join(src.lines().enumerate().map(|(i, l)| (first + i, l)))?;
        if let Some(section) = &entry.1 {
            statements = take_section(statements, section, path, from)?;
        }
        if let Some(end) = statements.iter().find(|s| s.keyword() == ".end") {
            return err(end.line, ".end in an included file");
        }
        self.open.push(entry);
        let dir = path.parent().unwrap_or(Path::new(""));
        self.expand(statements, Some(dir), out)?;
        self.open.pop();
        Ok(())
    }
}

/// `path` in a form that is the same however it is written.
fn canonical(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_owned())
}

/// The statements between `.lib section` and its `.endl`.
fn take_section(
    statements: Vec<Statement>,
    section: &str,
    path: &Path,
    from: usize,
) -> Result<Vec<Statement>, ParseError> {
    let mut names: Vec<String> = Vec::new();
    // The open section's name and line.
    let mut open: Option<(String, usize)> = None;
    let mut out = Vec::new();
    for st in statements {
        let args = match st.keyword().as_str() {
            ".lib" | ".endl" => arguments(&st)?,
            _ => Vec::new(),
        };
        match (st.keyword().as_str(), &args[..]) {
            (".lib", [name]) => {
                let name = name.to_ascii_lowercase();
                if let Some((outer, _)) = open {
                    return err(
                        st.line,
                        format!("section {name} starts before .endl of {outer}"),
                    );
                }
                if names.contains(&name) {
                    return err(st.line, format!("section {name} is defined twice"));
                }
                names.push(name.clone());
                open = Some((name, st.line));
            }
            (".endl", ends) => {
                let Some((name, _)) = open.take() else {
                    return err(st.line, ".endl without .lib");
                };
                if ends.len() > 1 || ends.iter().any(|e| !e.eq_ignore_ascii_case(&name)) {
                    return err(
                        st.line,
                        format!(".endl {} ends section {name}", ends.join(" ")),
                    );
                }
            }
            _ => {
                if open.as_ref().is_some_and(|(name, _)| name == section) {
                    out.push(st);
                }
            }
        }
    }
    if let Some((name, line)) = open {
        return err(line, format!("section {name} is missing its .endl"));
    }
    if !names.iter().any(|n| n == section) {
        return err(
            from,
            format!(
                "{} has no section {section} (it has: {})",
                path.display(),
                names.join(", ")
            ),
        );
    }
    Ok(out)
}
