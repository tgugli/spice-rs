//! Parameters, functions, models and subcircuits, and where each is visible.
//!
//! [`collect`] sorts a netlist's statements into a tree of [`Body`]s: the
//! netlist itself, and one per `.subckt`. A [`Scope`] is a body being used:
//! the netlist's, or a subcircuit's for one `X` instance, with that
//! instance's parameter values. The flattening in `lib.rs` walks the scopes.
//!
//! **Names are lexical.** A subcircuit sees its own parameters, functions,
//! models and subcircuits, then those of the body it is defined in, and so
//! on out to the netlist. Within one body the order of the cards doesn't
//! matter. ngspice looks models and subcircuits up this way too, but it
//! looks parameters up in the *instantiating* circuit first, and expands
//! `.func` bodies where they are called. So a name for which the two rules
//! give different values is an error rather than a choice made silently.
//! For the same reason an instance's value can't use a name the subcircuit
//! gives another value: ngspice would take the subcircuit's.
//!
//! Parameter values are worked out when first needed ([`Scope::value`]), so
//! parameters can refer to later ones, and a cycle is an error.

use crate::expr::{BinOp, Expr, CONSTANTS};
use crate::source::Statement;
use crate::{behavioral, cursor, err, is_number, tokenize, ParseError, Tok, GROUND};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;

/// How deeply expressions may nest through the parameters and `.func`s they
/// use, before they are refused (rather than exhausting the stack). A
/// parameter `{p+1}` of another counts as two.
const MAX_DEPTH: usize = 1000;

/// An expression and the line it is on.
#[derive(Debug)]
pub(crate) struct Param {
    expr: Expr,
    line: usize,
}

/// A `.func`.
#[derive(Debug)]
struct Function {
    args: Vec<String>,
    /// The body as a behavioral source reads it.
    body: Expr,
    /// The body as a parameter expression reads it, or why it can't be used
    /// in one: see [`Expr::parse_parameter`].
    parameter_body: Result<Expr, String>,
}

/// A tokenized statement.
#[derive(Debug)]
pub(crate) struct Line {
    pub line: usize,
    pub toks: Vec<Tok>,
    /// The statement as written, if the `behavioral` module reads it.
    pub text: Option<String>,
}

/// Names and the expressions given to them, in order.
type Assignments = Vec<(String, Expr)>;

/// `Xname nodes... subcircuit [params:] [name=value ...]`.
#[derive(Debug)]
pub(crate) struct Instance {
    pub line: usize,
    pub name: String,
    pub nodes: Vec<String>,
    pub subckt: String,
    pub params: Assignments,
}

/// An element, instance or other card, in netlist order.
#[derive(Debug)]
pub(crate) enum Item {
    Line(Line),
    Instance(Instance),
}

/// `.subckt name ports... [params:] [name=default ...]` to `.ends`.
#[derive(Debug)]
pub(crate) struct Subckt {
    line: usize,
    pub ports: Vec<String>,
    /// The parameters an instance may set. Their defaults are in the body's
    /// `params`.
    formals: Vec<String>,
    pub body: Body,
}

/// The cards of a netlist or subcircuit, those of the subcircuits it
/// defines apart.
#[derive(Debug, Default)]
pub(crate) struct Body {
    params: BTreeMap<String, Param>,
    functions: HashMap<String, Function>,
    /// `.model` cards, by name.
    pub models: BTreeMap<String, Line>,
    subckts: BTreeMap<String, Subckt>,
    pub items: Vec<Item>,
}

// ------------------------------------------------------------- collecting

/// Sort the statements of a netlist into its body, and add every `.global`
/// node to `globals`.
pub(crate) fn collect(
    statements: &[Statement],
    globals: &mut HashSet<String>,
) -> Result<Body, ParseError> {
    let mut body = Body::default();
    let mut rest = statements.iter();
    collect_into(&mut body, &mut rest, None, globals)?;
    check_ports(&body, globals)?;
    Ok(body)
}

/// Collect up to the end or, in subcircuit `inside` (its name and line), up
/// to its `.ends`.
fn collect_into(
    body: &mut Body,
    rest: &mut std::slice::Iter<Statement>,
    inside: Option<(&str, usize)>,
    globals: &mut HashSet<String>,
) -> Result<(), ParseError> {
    while let Some(st) = rest.next() {
        let line = st.line;
        let at = |message: String| ParseError { line, message };
        let (keyword, text) = match st.text.split_once(char::is_whitespace) {
            Some((k, t)) => (k.to_ascii_lowercase(), t),
            None => (st.text.to_ascii_lowercase(), ""),
        };
        match keyword.as_str() {
            ".param" => {
                let (head, params) = assignments(text, true).map_err(at)?;
                if !head.is_empty() || params.is_empty() {
                    return err(line, ".param takes name=value pairs");
                }
                for (name, expr) in params {
                    let new = Param { expr, line };
                    // As in ngspice, a parameter can be given again, and
                    // the last value is the one used everywhere.
                    let old = body.params.insert(name.clone(), new);
                    if let (Some(_), Some((subckt, start))) = (&old, inside) {
                        return err(
                            line,
                            format!(
                                "parameter {name} is defined twice in subcircuit {subckt} \
                                 (line {start})"
                            ),
                        );
                    }
                }
            }
            ".func" => {
                let (name, f) = function(text).map_err(at)?;
                if body.functions.insert(name.clone(), f).is_some() {
                    return err(line, format!("function {name} is defined twice"));
                }
            }
            ".model" => {
                let toks = tokenize(&st.text, line)?;
                let mut c = cursor(&toks, line);
                c.pos = 1;
                let name = c.word("model name")?.to_owned();
                let model = Line {
                    line,
                    toks,
                    text: None,
                };
                if body.models.insert(name.clone(), model).is_some() {
                    return err(line, format!("model {name} is defined twice"));
                }
            }
            ".global" => {
                let toks = tokenize(text, line)?;
                let mut c = cursor(&toks, line);
                while !c.at_end() {
                    globals.insert(c.node("node name")?);
                }
            }
            ".subckt" => {
                let (name, mut subckt) = subckt(text, line).map_err(at)?;
                collect_into(&mut subckt.body, rest, Some((&name, line)), globals)?;
                if let Some(first) = body.subckts.get(&name) {
                    return err(
                        line,
                        format!(
                            "subcircuit {name} is already defined on line {}",
                            first.line
                        ),
                    );
                }
                body.subckts.insert(name, subckt);
            }
            ".ends" => {
                let Some((name, _)) = inside else {
                    return err(line, ".ends without .subckt");
                };
                let ends = text.trim();
                if !ends.is_empty() && !ends.eq_ignore_ascii_case(name) {
                    return err(line, format!(".ends {ends} ends subcircuit {name}"));
                }
                return Ok(());
            }
            ".end" => break,
            k if k.starts_with('.') && inside.is_some() => {
                return err(line, format!("card {k} is not supported in a subcircuit"));
            }
            k if k.starts_with('x') => {
                let instance = instance(k, text, line).map_err(at)?;
                body.items.push(Item::Instance(instance));
            }
            _ => {
                let letter = keyword.chars().next().unwrap_or_default();
                let (tokenized, text) = match behavioral::tokenized_part(letter, &st.text) {
                    Some(part) => (part, Some(st.text.clone())),
                    None => (st.text.as_str(), None),
                };
                let toks = tokenize(tokenized, line)?;
                body.items.push(Item::Line(Line { line, toks, text }));
            }
        }
    }
    match inside {
        Some((name, line)) => err(line, format!("subcircuit {name} is missing its .ends")),
        None => Ok(()),
    }
}

/// A port can't be a node that already means the same thing everywhere.
fn check_ports(body: &Body, globals: &HashSet<String>) -> Result<(), ParseError> {
    for (name, s) in &body.subckts {
        if let Some(p) = s.ports.iter().find(|p| globals.contains(*p)) {
            return err(
                s.line,
                format!("subcircuit {name}: port {p} is also a .global node"),
            );
        }
        check_ports(&s.body, globals)?;
    }
    Ok(())
}

fn is_name(s: &str) -> bool {
    s.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Split `head name=value name=value ...`: the text before the first
/// `name=`, and each name (lowercase) with its expression, which runs up to
/// the next `name=`. `PARAMS:` before the first name is dropped.
///
/// ngspice ends a value that isn't in braces or quotes at its first space,
/// unless it is the only one of a `.param` (`spaced`), and one that is where
/// they close. So anything after that is an error.
fn assignments(text: &str, spaced: bool) -> Result<(&str, Assignments), String> {
    // Where each assignment's name starts, and where its `=` is.
    let mut found: Vec<(usize, usize)> = Vec::new();
    let mut depth = 0usize;
    let mut quoted = false;
    let bytes = text.as_bytes();
    for (i, c) in text.char_indices() {
        match c {
            '\'' => quoted = !quoted,
            _ if quoted => {}
            '(' | '{' => depth += 1,
            ')' | '}' => depth = depth.saturating_sub(1),
            '=' if depth == 0 => {
                let comparison = bytes.get(i + 1) == Some(&b'=')
                    || i > 0 && matches!(bytes[i - 1], b'=' | b'<' | b'>' | b'!');
                if !comparison {
                    let before = text[..i].trim_end();
                    let start = before
                        .rfind(|c: char| c.is_whitespace() || c == ',')
                        .map_or(0, |k| k + 1);
                    found.push((start, i));
                }
            }
            _ => {}
        }
    }
    let head = &text[..found.first().map_or(text.len(), |f| f.0)];
    let mut out = Assignments::new();
    for (k, &(start, eq)) in found.iter().enumerate() {
        let mut name = text[start..eq].trim().to_ascii_lowercase();
        if k == 0 {
            if let Some(rest) = name.strip_prefix("params:") {
                name = rest.to_owned();
            }
        }
        if !is_name(&name) {
            return Err(format!("{name:?} is not a parameter name"));
        }
        let end = found.get(k + 1).map_or(text.len(), |f| f.0);
        let value = text
            .get(eq + 1..end)
            .unwrap_or_default()
            .trim_matches(|c: char| c.is_whitespace() || c == ',');
        let expr = Expr::parse_parameter(value).map_err(|m| format!("{name}: {m}"))?;
        let grouped = value.contains(['{', '\'']);
        let spaced = spaced && found.len() == 1;
        if grouped && !is_one_group(value) {
            return Err(format!(
                "{name}: ngspice ends the value where its braces or quotes close. Put all of \
                 {value:?} in one pair of braces"
            ));
        }
        if !grouped && !spaced && value.contains(char::is_whitespace) {
            return Err(format!(
                "{name}: ngspice ends the value at its first space. Put {value:?} in braces"
            ));
        }
        if out.iter().any(|(n, _)| *n == name) {
            return Err(format!("parameter {name} given twice"));
        }
        out.push((name, expr));
    }
    let head = head.trim_end();
    let cut = head.len().saturating_sub("params:".len());
    let head = match head.get(cut..) {
        Some(tail) if tail.eq_ignore_ascii_case("params:") => &head[..cut],
        _ => head,
    };
    Ok((head.trim(), out))
}

/// Whether `s` is all inside one pair of braces or quotes.
fn is_one_group(s: &str) -> bool {
    if let Some(rest) = s.strip_prefix('\'') {
        return rest.find('\'') == Some(rest.len().wrapping_sub(1));
    }
    let mut depth = 0usize;
    let close = s.char_indices().find(|(_, c)| {
        match c {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            _ => {}
        }
        depth == 0
    });
    s.starts_with('{') && close.is_some_and(|(i, _)| i + 1 == s.len())
}

/// `name(arg, ...) {body}`, with an optional `=` before the body.
fn function(text: &str) -> Result<(String, Function), String> {
    let usage = || ".func takes name(argument, ...) {expression}".to_owned();
    let (name, rest) = text.split_once('(').ok_or_else(usage)?;
    let (args, body) = rest.split_once(')').ok_or_else(usage)?;
    let name = name.trim().to_ascii_lowercase();
    if !is_name(&name) {
        return Err(usage());
    }
    if name == "v" || name == "i" {
        return Err(format!("a function can't be called {name}"));
    }
    let args: Vec<String> = if args.trim().is_empty() {
        Vec::new()
    } else {
        args.split(',')
            .map(|a| a.trim().to_ascii_lowercase())
            .collect()
    };
    for (k, a) in args.iter().enumerate() {
        if !is_name(a) {
            return Err(format!("{name}: {a:?} is not an argument name"));
        }
        if args[..k].contains(a) {
            return Err(format!("{name}: argument {a} given twice"));
        }
    }
    let body = body.trim();
    let body = body.strip_prefix('=').unwrap_or(body);
    let f = Function {
        args,
        body: Expr::parse(body).map_err(|m| format!("{name}: {m}"))?,
        parameter_body: Expr::parse_parameter(body),
    };
    Ok((name, f))
}

/// The plain words of `text`, lowercase.
fn words(text: &str, line: usize) -> Result<Vec<String>, String> {
    let toks = tokenize(text, line).map_err(|e| e.message)?;
    let mut c = cursor(&toks, line);
    let mut out = Vec::new();
    while !c.at_end() {
        out.push(c.word("a name").map_err(|e| e.message)?.to_owned());
    }
    Ok(out)
}

fn subckt(text: &str, line: usize) -> Result<(String, Subckt), String> {
    let (head, defaults) = assignments(text, false)?;
    let mut ports = words(head, line)?.into_iter();
    let name = ports.next().ok_or(".subckt needs a name")?;
    let ports: Vec<String> = ports.collect();
    for (k, p) in ports.iter().enumerate() {
        if p == GROUND || p == "gnd" {
            return Err(format!("subcircuit {name}: ground can't be a port"));
        }
        if ports[..k].contains(p) {
            return Err(format!("subcircuit {name}: port {p} given twice"));
        }
    }
    let formals = defaults.iter().map(|(n, _)| n.clone()).collect();
    let params = defaults
        .into_iter()
        .map(|(n, expr)| (n, Param { expr, line }))
        .collect();
    Ok((
        name,
        Subckt {
            line,
            ports,
            formals,
            body: Body {
                params,
                ..Body::default()
            },
        },
    ))
}

fn instance(name: &str, text: &str, line: usize) -> Result<Instance, String> {
    let (head, params) = assignments(text, false)?;
    let mut nodes = words(head, line)?;
    let subckt = nodes
        .pop()
        .ok_or_else(|| format!("{name} needs nodes and a subcircuit name"))?;
    for n in &mut nodes {
        if n == "gnd" {
            *n = GROUND.into();
        }
    }
    Ok(Instance {
        line,
        name: name.to_owned(),
        nodes,
        subckt,
        params,
    })
}

// ----------------------------------------------------------------- scopes

/// A body in use. See the module documentation for what is visible.
pub(crate) struct Scope<'a> {
    pub body: &'a Body,
    /// The scope the body is defined in; `None` for the netlist.
    parent: Option<&'a Scope<'a>>,
    /// The scope of the instance; `None` for the netlist.
    caller: Option<&'a Scope<'a>>,
    /// The instance names down to here, joined with dots; empty for the
    /// netlist.
    pub path: String,
    /// What each port is connected to.
    ports: HashMap<&'a str, String>,
    /// The parameters worked out so far; `None` for one being worked out.
    values: RefCell<HashMap<String, Option<f64>>>,
    /// How many expressions are being worked out, each part of the one
    /// before or of what it uses, in every scope.
    depth: Rc<Cell<usize>>,
}

impl<'a> Scope<'a> {
    pub fn netlist(body: &'a Body) -> Scope<'a> {
        Scope {
            body,
            parent: None,
            caller: None,
            path: String::new(),
            ports: HashMap::new(),
            values: RefCell::default(),
            depth: Rc::default(),
        }
    }

    /// The scope of instance `x` in `caller`, whose nodes are connected to
    /// `nodes`.
    pub fn instance(
        caller: &'a Scope<'a>,
        x: &Instance,
        nodes: Vec<String>,
    ) -> Result<Scope<'a>, String> {
        let name = &x.subckt;
        let (subckt, parent) = caller
            .lexical()
            .find_map(|s| Some((s.body.subckts.get(name)?, s)))
            .ok_or_else(|| format!("{}: no subcircuit named {name}", x.name))?;
        if caller.callers().any(|s| std::ptr::eq(s.body, &subckt.body)) {
            return Err(format!("{}: subcircuit {name} contains itself", x.name));
        }
        if nodes.len() != subckt.ports.len() {
            return Err(format!(
                "{}: subcircuit {name} has {} ports, found {} nodes",
                x.name,
                subckt.ports.len(),
                nodes.len()
            ));
        }
        let mut values = HashMap::new();
        let mut named = Vec::new();
        for (p, expr) in &x.params {
            if !subckt.formals.contains(p) {
                return Err(format!(
                    "{}: subcircuit {name} has no parameter {p}",
                    x.name
                ));
            }
            let used = RefCell::default();
            let v = reduce(expr, &View::Scope(caller), &Kind::Parameter(Some(&used)))
                .and_then(|e| e.eval(&|_| None))
                .map_err(|m| format!("{p}: {m}"))?;
            values.insert(p.clone(), Some(v));
            let hidden = |n: &String| n != p && subckt.body.params.contains_key(n);
            named.extend(used.into_inner().into_iter().filter(hidden).map(|n| (p, n)));
        }
        let path = if caller.path.is_empty() {
            x.name.clone()
        } else {
            format!("{}.{}", caller.path, x.name)
        };
        let scope = Scope {
            body: &subckt.body,
            parent: Some(parent),
            caller: Some(caller),
            path,
            ports: subckt.ports.iter().map(String::as_str).zip(nodes).collect(),
            values: RefCell::new(values),
            depth: caller.depth.clone(),
        };
        for (p, n) in named {
            if Some(scope.own_value(&n)?) != caller.value(&n)? {
                return Err(format!(
                    "{p}: {n} is ambiguous: ngspice takes the subcircuit's own {n}, which is \
                     different. Rename one"
                ));
            }
        }
        Ok(scope)
    }

    /// This scope and those it is defined in, innermost first.
    fn lexical(&self) -> impl Iterator<Item = &Scope<'a>> {
        std::iter::successors(Some(self), |s| s.parent)
    }

    /// This scope and those it is instantiated from, innermost first.
    fn callers(&self) -> impl Iterator<Item = &Scope<'a>> {
        std::iter::successors(Some(self), |s| s.caller)
    }

    // ------------------------------------------------------------- names

    /// The netlist-wide name of node `n` of this body.
    pub fn node(&self, n: &str, globals: &HashSet<String>) -> String {
        if self.path.is_empty() || n == GROUND || globals.contains(n) {
            n.to_owned()
        } else if let Some(outer) = self.ports.get(n) {
            outer.clone()
        } else {
            format!("{}.{n}", self.path)
        }
    }

    /// The netlist-wide name of element `n` of this body, as ngspice names
    /// it: `r1` in `x1` is `r.x1.r1`.
    pub fn element(&self, n: &str) -> String {
        match n.chars().next() {
            Some(letter) if !self.path.is_empty() => format!("{letter}.{}.{n}", self.path),
            _ => n.to_owned(),
        }
    }

    /// The netlist-wide name of this body's own model `n`.
    pub fn own_model(&self, n: &str) -> String {
        if self.path.is_empty() {
            n.to_owned()
        } else {
            format!("{}:{n}", self.path)
        }
    }

    /// The netlist-wide name of the model called `n` here, if there is one.
    pub fn model(&self, n: &str) -> Option<String> {
        self.lexical()
            .find(|s| s.body.models.contains_key(n))
            .map(|s| s.own_model(n))
    }

    // ------------------------------------------------------------ values

    /// Work out every parameter of this body, so that a bad one is an error
    /// even if nothing uses it.
    pub fn check_params(&self) -> Result<(), ParseError> {
        for (name, p) in &self.body.params {
            self.own_value(name).map_err(|message| ParseError {
                line: p.line,
                message,
            })?;
        }
        Ok(())
    }

    /// Run `f`, one level deeper than now.
    fn deeper<T>(&self, f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
        let depth = self.depth.get();
        if depth == MAX_DEPTH {
            return Err(format!(
                "parameters and functions use each other more than {MAX_DEPTH} levels deep, \
                 or a function calls itself"
            ));
        }
        self.depth.set(depth + 1);
        let r = f();
        self.depth.set(depth);
        r
    }

    /// The value of this body's own parameter `name`.
    fn own_value(&self, name: &str) -> Result<f64, String> {
        match self.values.borrow().get(name) {
            Some(Some(v)) => return Ok(*v),
            Some(None) => return Err(format!("parameter {name} depends on itself")),
            None => {}
        }
        self.values.borrow_mut().insert(name.to_owned(), None);
        let v = self.eval(&self.body.params[name].expr).map_err(|m| {
            match m.starts_with("parameter ") {
                true => m, // It says which one of those this depends on.
                false => format!("parameter {name}: {m}"),
            }
        })?;
        self.values.borrow_mut().insert(name.to_owned(), Some(v));
        Ok(v)
    }

    /// The value of the parameter called `name` here, if there is one.
    pub fn value(&self, name: &str) -> Result<Option<f64>, String> {
        let owns = |s: &&Scope<'a>| s.body.params.contains_key(name);
        let seen = self.lexical().find(owns);
        // What ngspice would find.
        let called = self.callers().find(owns);
        match (seen, called) {
            (None, None) => Ok(None),
            (None, Some(c)) => Err(format!(
                "{name:?} is not defined here (it is a parameter of {}, which has to pass it)",
                c.describe()
            )),
            (Some(s), called) => {
                let v = s.own_value(name)?;
                if let Some(c) = called.filter(|c| !std::ptr::eq(*c, s)) {
                    if c.own_value(name)? != v {
                        return Err(format!(
                            "{name} is ambiguous: it is {v:e} in {} and different in {}, \
                             which instantiates this. Pass it as a parameter, or rename one",
                            s.describe(),
                            c.describe()
                        ));
                    }
                }
                Ok(Some(v))
            }
        }
    }

    fn describe(&self) -> String {
        if self.path.is_empty() {
            "the netlist".into()
        } else {
            self.path.clone()
        }
    }

    /// The function called `name` here and the scope it is defined in.
    /// (ngspice looks functions up this way too.)
    fn function(&self, name: &str) -> Option<(&'a Function, &Scope<'a>)> {
        self.lexical()
            .find_map(|s| Some((s.body.functions.get(name)?, s)))
    }

    /// `e` with every parameter and `.func` call replaced and every constant
    /// part worked out. What is left is a number, or an expression of `v()`,
    /// `i()` and `time`. For behavioral sources: see [`Kind`].
    pub fn reduce(&self, e: &Expr) -> Result<Expr, String> {
        reduce(e, &View::Scope(self), &Kind::Source)
    }

    /// The value of parameter expression `e` here.
    pub fn eval(&self, e: &Expr) -> Result<f64, String> {
        // (If it isn't a number, this is the error that says why.)
        reduce(e, &View::Scope(self), &Kind::Parameter(None))?.eval(&|_| None)
    }

    /// `toks` with every braced or quoted expression replaced by its value
    /// and, if `named`, so is a parameter's bare name after `=` (`W=wn`, as
    /// ngspice allows on elements and models).
    pub fn resolve(&self, toks: &[Tok], named: bool, line: usize) -> Result<Vec<Tok>, ParseError> {
        let at = |message| ParseError { line, message };
        let mut out: Vec<Tok> = Vec::with_capacity(toks.len());
        for t in toks {
            let value = match t {
                Tok::Expr(text) => {
                    let e = Expr::parse_parameter(text).and_then(|e| self.eval(&e));
                    Some(e.map_err(|m| at(format!("{{{text}}}: {m}")))?)
                }
                Tok::Word(w) if named && out.last() == Some(&Tok::Eq) && !is_number(w) => {
                    self.value(w).map_err(at)?
                }
                _ => None,
            };
            out.push(match value {
                Some(v) => Tok::Word(format!("{v:e}")),
                None => t.clone(),
            });
        }
        Ok(out)
    }
}

/// What the names in an expression mean: those of a scope or, in a `.func`
/// body, its arguments and then the scope that defines it.
enum View<'v> {
    Scope(&'v Scope<'v>),
    Call {
        function: &'v str,
        args: Vec<(&'v str, Expr)>,
        scope: &'v Scope<'v>,
        /// The view of the expression that calls it.
        site: &'v View<'v>,
    },
}

impl View<'_> {
    /// Where the expression is written.
    fn scope(&self) -> &Scope<'_> {
        match self {
            View::Scope(s) | View::Call { scope: s, .. } => s,
        }
    }

    /// What the argument called `n` is.
    fn argument(&self, n: &str) -> Option<&Expr> {
        match self {
            View::Scope(_) => None,
            View::Call { args, .. } => args.iter().find(|(a, _)| *a == n).map(|(_, e)| e),
        }
    }

    fn name(&self, n: &str, kind: &Kind) -> Result<Option<Expr>, String> {
        match self {
            View::Scope(s) => {
                if let Kind::Parameter(Some(used)) = kind {
                    used.borrow_mut().insert(n.to_owned());
                }
                Ok(s.value(n)?.map(Expr::Num))
            }
            View::Call {
                function,
                scope,
                site,
                ..
            } => {
                if let Some(e) = self.argument(n) {
                    return Ok(Some(e.clone()));
                }
                let here = scope.value(n)?.map(Expr::Num);
                if site.name(n, kind)? != here {
                    return Err(format!(
                        "{n} is ambiguous in {function}(): it is different where the \
                         function is defined and where it is called. Make it an argument"
                    ));
                }
                Ok(here)
            }
        }
    }

    fn function(&self, name: &str) -> Option<(&Function, &Scope<'_>)> {
        self.scope().function(name)
    }
}

/// Which of ngspice's two sets of rules an expression follows. They differ in
/// what a few forms mean and in which names come first.
enum Kind<'k> {
    /// A behavioral source's.
    Source,
    /// A parameter's, or `{}` on any other element. The parameters it uses
    /// are added to the set, if there is one.
    Parameter(Option<&'k RefCell<BTreeSet<String>>>),
}

/// See [`Scope::reduce`].
fn reduce(e: &Expr, view: &View, kind: &Kind) -> Result<Expr, String> {
    view.scope().deeper(|| reduce_parts(e, view, kind))
}

/// `a op b`, worked out if it is constant.
fn operation(op: BinOp, a: Expr, b: Expr, kind: &Kind) -> Result<Expr, String> {
    let known = matches!((&a, &b), (Expr::Num(_), Expr::Num(_)));
    if let (Kind::Parameter(_), BinOp::Pow, Expr::Num(x), Expr::Num(y)) = (kind, op, &a, &b) {
        // ngspice's `^` takes the base's magnitude in parameter
        // expressions: (-2)^3 is 8 there.
        if *x < 0.0 && x.powf(*y) != x.abs().powf(*y) {
            return Err(format!(
                "({x})^{y} is ambiguous: ngspice drops the base's sign. Use pow() or abs()"
            ));
        }
    }
    let e = Expr::Binary(op, Box::new(a), Box::new(b));
    if known {
        e.eval(&|_| None).map(Expr::Num)
    } else {
        Ok(e)
    }
}

fn reduce_parts(e: &Expr, view: &View, kind: &Kind) -> Result<Expr, String> {
    let sub = |e: &Expr| reduce(e, view, kind).map(Box::new);
    let constant = |e: &Expr| matches!(e, Expr::Num(_));
    let (e, known) = match e {
        Expr::Num(_) | Expr::Voltage(..) | Expr::Current(_) => return Ok(e.clone()),
        Expr::Name(n) => {
            // In a source, these come before any parameter of the same name.
            let own = matches!(kind, Kind::Source)
                && (n == "time" || n == "temper" || CONSTANTS.iter().any(|(c, _)| c == n));
            let found = match view.argument(n) {
                None if !own => view.name(n, kind)?,
                argument => argument.cloned(),
            };
            if let Some(e) = found {
                return Ok(e);
            }
            return match CONSTANTS.iter().find(|(c, _)| c == n) {
                Some(&(_, v)) => Ok(Expr::Num(v)),
                None if n == "time" => Ok(e.clone()),
                None if n == "temper" => Err("\"temper\" is not supported".into()),
                None => Err(format!("{n:?} is not defined")),
            };
        }
        Expr::Neg(a) => {
            let a = sub(a)?;
            let known = constant(&a);
            (Expr::Neg(a), known)
        }
        Expr::Not(a) => {
            let a = sub(a)?;
            let known = constant(&a);
            (Expr::Not(a), known)
        }
        Expr::Binary(..) => {
            // A long sum nests on the left, one level for each term, so go
            // down that side without recursion.
            let mut rest = Vec::new();
            let mut first = e;
            while let Expr::Binary(op, a, b) = first {
                rest.push((*op, b));
                first = a;
            }
            let mut a = reduce(first, view, kind)?;
            for (op, b) in rest.into_iter().rev() {
                a = operation(op, a, reduce(b, view, kind)?, kind)?;
            }
            return Ok(a);
        }
        Expr::Cond(c, a, b) => {
            let c = sub(c)?;
            if let Expr::Num(v) = *c {
                return reduce(if v != 0.0 { a } else { b }, view, kind);
            }
            (Expr::Cond(c, sub(a)?, sub(b)?), false)
        }
        Expr::Table(a, points) => {
            let a = sub(a)?;
            let known = constant(&a);
            (Expr::Table(a, points.clone()), known)
        }
        Expr::Call(name, args) => {
            let args = args
                .iter()
                .map(|a| reduce(a, view, kind))
                .collect::<Result<Vec<_>, _>>()?;
            if let Some((f, scope)) = view.function(name) {
                if args.len() != f.args.len() {
                    return Err(format!(
                        "{name}() takes {} arguments, found {}",
                        f.args.len(),
                        args.len()
                    ));
                }
                let body = match (kind, &f.parameter_body) {
                    (Kind::Source, _) => &f.body,
                    (Kind::Parameter(_), Ok(body)) => body,
                    (Kind::Parameter(_), Err(m)) => return Err(format!("{name}(): {m}")),
                };
                let call = View::Call {
                    function: name,
                    args: f.args.iter().map(String::as_str).zip(args).collect(),
                    scope,
                    site: view,
                };
                return reduce(body, &call, kind);
            }
            let known = args.iter().all(constant);
            if let (Kind::Parameter(_), "pwr", [Expr::Num(x), _]) = (kind, name.as_str(), &args[..])
            {
                if *x < 0.0 {
                    return Err(format!(
                        "pwr({x}, ...) is ambiguous: ngspice drops the sign in parameter \
                         expressions only. Use pow() or abs()"
                    ));
                }
            }
            (Expr::Call(name.clone(), args), known)
        }
    };
    if known {
        e.eval(&|_| None).map(Expr::Num)
    } else {
        Ok(e)
    }
}
