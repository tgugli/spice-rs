//! What the compiler lets through without a message although it doesn't do what
//! the source says. It is found in the source, after its macros are expanded:
//! the compiled model doesn't show it.
//!
//! - `ac_stim`, whose value is always 0;
//! - events other than `initial_step` and `final_step`, such as `cross` and
//!   `timer`: what they guard would run at every evaluation, with only a warning;
//! - `last_crossing`, which needs an event located more closely than the time
//!   steps do;
//! - arrays whose elements keep their values from the last time point: the
//!   compiler keeps those of other variables only, and these are 0;
//! - the current through a port, `I(<p>)`, which is always 0. Many published
//!   models compute one only to show it, which does no harm, so this is about
//!   those that reach a contribution;
//! - what `@(final_step)` guards, other than messages: it would never run;
//! - `$fatal` where it depends on the solution: it isn't called. (Where it
//!   depends on the parameters alone, as a check of those, it is.)
//!
//! Noise inside an operator such as `ddt`, or in the equation of an indirect
//! assignment, is lost too, which only matters to `.noise`.
//!
//! Also whether the model limits its voltages with functions of its own, which
//! can't be told to give the same value again (see `limits`).

use std::collections::{BTreeMap, HashSet};

/// The words, numbers, strings (with their first quote) and signs of `source`.
fn tokens(source: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = source;
    while let Some(c) = rest.chars().next() {
        let is_word = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '$' | '.');
        let len = if rest.starts_with("//") {
            rest = rest.split_once('\n').map_or("", |r| r.1);
            continue;
        } else if rest.starts_with("/*") {
            rest = rest[2..].split_once("*/").map_or("", |r| r.1);
            continue;
        } else if c.is_whitespace() {
            rest = &rest[c.len_utf8()..];
            continue;
        } else if c == '"' {
            let mut escaped = false;
            let end = rest[1..].find(|c: char| {
                let ends = c == '"' && !escaped;
                escaped = c == '\\' && !escaped;
                ends
            });
            end.map_or(rest.len(), |k| k + 2)
        } else if is_word(c) {
            rest.find(|c| !is_word(c)).unwrap_or(rest.len())
        } else if ["<+", "==", "<=", ">=", "!="]
            .iter()
            .any(|s| rest.starts_with(s))
        {
            2
        } else {
            c.len_utf8()
        };
        let (token, after) = rest.split_at(len);
        out.push(token);
        rest = after;
    }
    out
}

/// What the source says about a module.
#[derive(Default, Clone)]
pub struct Findings {
    /// Why it can't be simulated, if it can't.
    pub refusal: Option<String>,
    /// Whether it has limiting functions of its own.
    pub limits_itself: bool,
    /// Whether noise goes into an operator that loses it.
    pub loses_noise: bool,
}

/// What `source` says about each of its modules, by name.
pub fn examine(source: &str) -> BTreeMap<String, Findings> {
    let tokens = tokens(source);
    let mut modules: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    // What is outside the modules, such as natures, is every module's.
    let mut outside: Vec<&str> = Vec::new();
    for text in tokens.split(|t| *t == "endmodule") {
        let start = text
            .iter()
            .position(|t| ["module", "macromodule"].contains(t));
        let (before, inside) = text.split_at(start.unwrap_or(text.len()));
        outside.extend_from_slice(before);
        if let [_, name, inside @ ..] = inside {
            modules.insert(name, inside.to_vec());
        }
    }
    for text in modules.values_mut() {
        text.extend(&outside);
    }
    let own: BTreeMap<&str, Findings> = modules
        .iter()
        .map(|(name, t)| (*name, examine_module(t)))
        .collect();
    let with_parts = |name: &str| {
        // A module is made of those that it instantiates too, and they of others.
        let mut parts = vec![name];
        let mut k = 0;
        while k < parts.len() {
            for t in &modules[parts[k]] {
                if modules.contains_key(t) && !parts.contains(t) {
                    parts.push(t);
                }
            }
            k += 1;
        }
        let mut all = Findings::default();
        for part in parts {
            all.refusal = all.refusal.or_else(|| own[part].refusal.clone());
            all.limits_itself |= own[part].limits_itself;
            all.loses_noise |= own[part].loses_noise;
        }
        all
    };
    modules
        .keys()
        .map(|name| (name.to_string(), with_parts(name)))
        .collect()
}

fn examine_module(tokens: &[&str]) -> Findings {
    let called = |name: &str| tokens.windows(2).any(|w| w == [name, "("]);
    let refusal = if called("ac_stim") {
        Some("ac_stim is not supported (the compiler makes it 0)".into())
    } else if let Some(event) = unknown_event(tokens) {
        Some(format!("the event {event} is not supported"))
    } else if called("last_crossing") {
        Some("last_crossing is not supported".into())
    } else if let Some(array) = kept_array(tokens) {
        Some(format!(
            "the array {array} has to keep values from one time point to the next, which is \
             not supported (the compiler makes them 0). Use separate variables, or assign \
             its elements at every evaluation"
        ))
    } else if final_step_acts(tokens) {
        Some("final_step is not supported for anything but messages".into())
    } else if fatal_depends_on_solution(tokens) {
        Some(
            "$fatal is not supported where it depends on the solution (the compiler drops it). \
             Use $finish, with a $strobe for the message"
                .into(),
        )
    } else {
        port_current_used(tokens).map(|port| {
            format!(
                "the current through a port, I(<{port}>), is not supported (the compiler \
                 makes it 0), and the model's equations use it"
            )
        })
    };
    Findings {
        refusal,
        limits_itself: limits_itself(tokens),
        loses_noise: noise_in_operator(tokens),
    }
}

/// An event that the compiler doesn't know when to run.
fn unknown_event<'a>(tokens: &[&'a str]) -> Option<&'a str> {
    let known = ["initial_step", "final_step", "or", ",", "(", ")"];
    let starts = (0..tokens.len()).filter(|&k| tokens[k] == "@");
    starts.into_iter().find_map(|start| {
        let mut depth = 0usize;
        for t in &tokens[start + 1..] {
            match *t {
                "(" => depth += 1,
                ")" => depth = depth.saturating_sub(1),
                t if !known.contains(&t) && !t.starts_with('"') => return Some(t),
                _ => {}
            }
            if depth == 0 {
                break;
            }
        }
        None
    })
}

/// An array that is read where it might not have been assigned to in the same
/// evaluation, so that it would have to keep its value.
fn kept_array<'a>(tokens: &[&'a str]) -> Option<&'a str> {
    let mut arrays: BTreeMap<&str, HashSet<&str>> = BTreeMap::new();
    let mut in_function = false;
    let mut k = 0;
    while k < tokens.len() {
        match tokens[k] {
            "function" => in_function = true,
            "endfunction" => in_function = false,
            "real" | "integer" if !in_function && k > 0 && tokens[k - 1] != "parameter" => {
                let end = tokens[k..]
                    .iter()
                    .position(|t| *t == ";")
                    .map_or(0, |n| k + n);
                let mut depth = 0;
                for at in k + 1..end {
                    match tokens[at] {
                        "[" if depth == 0 && !["real", "integer"].contains(&tokens[at - 1]) => {
                            arrays.insert(tokens[at - 1], HashSet::new());
                            depth = 1;
                        }
                        "[" | "{" | "(" => depth += 1,
                        "]" | "}" | ")" => depth -= 1,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        k += 1;
    }
    if arrays.is_empty() {
        return None;
    }
    // Every index that each is assigned at. A loop's is taken to cover the array.
    for s in body(tokens).statements.iter().filter(|s| !s.in_function) {
        if let Some((name, index)) = s.target().and_then(|k| element(s.tokens, k)) {
            arrays.entry(name).and_modify(|a| _ = a.insert(index));
        }
    }
    walk(tokens, arrays).unassigned
}

/// What is at `k` of an array: its name, and its index if it is a number, or `*`.
fn element<'a>(tokens: &[&'a str], k: usize) -> Option<(&'a str, &'a str)> {
    let index = match tokens.get(k + 1..)? {
        ["[", index, "]", ..] if index.starts_with(|c: char| c.is_ascii_digit()) => index,
        _ => "*",
    };
    Some((tokens[k], index))
}

/// Whether a `$limit` names a function that isn't a string, the simulator's own.
fn limits_itself(tokens: &[&str]) -> bool {
    let starts = (0..tokens.len()).filter(|&k| tokens[k] == "$limit");
    starts.into_iter().any(|start| {
        let mut depth = 0;
        for (k, t) in tokens.iter().enumerate().skip(start + 1) {
            match *t {
                "(" => depth += 1,
                ")" if depth == 1 => return false,
                ")" => depth -= 1,
                "," if depth == 1 => {
                    return tokens.get(k + 1).is_some_and(|t| !t.starts_with('"'));
                }
                _ => {}
            }
        }
        false
    })
}

/// An assignment, contribution or call.
struct Statement<'t, 'a> {
    tokens: &'t [&'a str],
    /// The innermost condition that decides whether it runs.
    condition: Option<usize>,
    in_function: bool,
}

/// What a statement is under, and the condition around that, which comes before it.
struct Condition<'t, 'a> {
    tokens: &'t [&'a str],
    outer: Option<usize>,
}

/// The modules' `analog` blocks and functions.
#[derive(Default)]
struct Body<'t, 'a> {
    statements: Vec<Statement<'t, 'a>>,
    conditions: Vec<Condition<'t, 'a>>,
}

fn body<'t, 'a>(tokens: &'t [&'a str]) -> Body<'t, 'a> {
    walk(tokens, BTreeMap::new()).out
}

/// Pass all the statements of `tokens`, where `arrays` has the indexes that each
/// array is assigned at.
fn walk<'t, 'a>(
    tokens: &'t [&'a str],
    arrays: BTreeMap<&'a str, HashSet<&'a str>>,
) -> Walk<'t, 'a> {
    let mut walk = Walk {
        tokens,
        at: 0,
        condition: None,
        in_function: false,
        out: Body::default(),
        arrays,
        assigned: HashSet::new(),
        unassigned: None,
    };
    while walk.at < tokens.len() {
        let is_analog = walk.next() == Some("analog");
        walk.at += 1;
        if !is_analog {
            continue;
        }
        if walk.next() == Some("initial") {
            walk.at += 1;
        }
        walk.in_function = walk.next() == Some("function");
        if walk.in_function {
            while walk.at < tokens.len() && walk.next() != Some("endfunction") {
                walk.statement();
            }
        } else {
            walk.statement();
        }
    }
    walk
}

struct Walk<'t, 'a> {
    tokens: &'t [&'a str],
    at: usize,
    condition: Option<usize>,
    in_function: bool,
    out: Body<'t, 'a>,
    arrays: BTreeMap<&'a str, HashSet<&'a str>>,
    /// The elements that were assigned to by here, however the conditions went.
    assigned: HashSet<(&'a str, &'a str)>,
    /// The first array that was read before that.
    unassigned: Option<&'a str>,
}

impl<'a> Walk<'_, 'a> {
    fn next(&self) -> Option<&'a str> {
        self.tokens.get(self.at).copied()
    }

    /// Pass what is in parentheses next, and make it a condition.
    fn condition(&mut self) {
        let start = self.at;
        let mut depth = 0usize;
        while let Some(t) = self.next() {
            self.at += 1;
            match t {
                "(" => depth += 1,
                ")" => depth = depth.saturating_sub(1),
                _ => {}
            }
            if depth == 0 {
                break;
            }
        }
        self.read(start, self.at, None);
        self.out.conditions.push(Condition {
            tokens: &self.tokens[start..self.at],
            outer: self.condition,
        });
        self.condition = Some(self.out.conditions.len() - 1);
    }

    /// Note the arrays that are read from `start` to `end`, where one at `target`
    /// is assigned to.
    fn read(&mut self, start: usize, end: usize, target: Option<usize>) {
        if self.in_function || self.arrays.is_empty() {
            return;
        }
        for k in (start..end).filter(|k| Some(*k) != target) {
            let Some((name, index)) = element(self.tokens, k) else {
                continue;
            };
            let Some(all) = self.arrays.get(name) else {
                continue;
            };
            let is_assigned = |i: &str| self.assigned.contains(&(name, i));
            let known = all.is_empty()
                || is_assigned("*")
                || is_assigned(index)
                || (index == "*" || !all.contains(index) && !all.contains("*"))
                    && all.iter().all(|i| is_assigned(i));
            if !known && self.unassigned.is_none() {
                self.unassigned = Some(name);
            }
        }
        if let Some((name, index)) = target.and_then(|k| element(self.tokens, k)) {
            self.assigned.insert((name, index));
        }
    }

    /// Pass everything up to `last`, or the end.
    fn skip_past(&mut self, last: &str) {
        while self.next().is_some_and(|t| t != last) {
            self.at += 1;
        }
        self.at += 1;
    }

    fn statement(&mut self) {
        while self.tokens[self.at.min(self.tokens.len())..].starts_with(&["(", "*"]) {
            // An attribute.
            while self.at < self.tokens.len() && !self.tokens[self.at..].starts_with(&["*", ")"]) {
                self.at += 1;
            }
            self.at += 2;
        }
        let outer = self.condition;
        match self.next() {
            Some("begin") => {
                self.at += 1;
                if self.next() == Some(":") {
                    self.at += 2;
                }
                while self.next().is_some_and(|t| t != "end") {
                    self.statement();
                }
                self.at += 1;
            }
            Some("if") => {
                self.at += 1;
                self.condition();
                let before = self.assigned.clone();
                self.statement();
                let after = std::mem::replace(&mut self.assigned, before);
                if self.next() == Some("else") {
                    self.at += 1;
                    self.statement();
                }
                self.assigned.retain(|a| after.contains(a));
            }
            Some("while" | "repeat" | "for") => {
                self.at += 1;
                self.condition();
                self.statement();
            }
            Some("@") => {
                self.at += 1;
                self.condition();
                let before = self.assigned.clone();
                self.statement();
                self.assigned = before;
            }
            Some("case" | "casex" | "casez") => {
                self.at += 1;
                self.condition();
                let before = self.assigned.clone();
                let mut after: Option<HashSet<_>> = None;
                let mut has_default = false;
                while self.next().is_some_and(|t| t != "endcase") {
                    has_default |= self.next() == Some("default");
                    if self.next() == Some("default") && self.tokens.get(self.at + 1) != Some(&":")
                    {
                        self.at += 1;
                    } else {
                        self.skip_past(":");
                    }
                    self.statement();
                    let branch = std::mem::replace(&mut self.assigned, before.clone());
                    after = Some(match after {
                        Some(a) => &a & &branch,
                        None => branch,
                    });
                }
                if let (Some(after), true) = (after, has_default) {
                    self.assigned = after;
                }
                self.at += 1;
            }
            _ => {
                let start = self.at;
                self.skip_past(";");
                let end = self.at.min(self.tokens.len());
                let statement = Statement {
                    tokens: &self.tokens[start..end],
                    condition: self.condition,
                    in_function: self.in_function,
                };
                if !["real", "integer", "input", "output", "inout"].contains(&self.tokens[start]) {
                    self.read(start, end, statement.target().map(|k| start + k));
                }
                self.out.statements.push(statement);
            }
        }
        self.condition = outer;
    }
}

impl<'a> Statement<'_, 'a> {
    /// The variable that it assigns to, by its place.
    fn target(&self) -> Option<usize> {
        let k = self.tokens.iter().position(|t| *t == "=")?;
        // (Or an element of an array: `x[k] =`.)
        let left = &self.tokens[..k];
        let bracket = left.iter().rposition(|t| *t == "[");
        let end = bracket.filter(|_| left.last() == Some(&"]")).unwrap_or(k);
        end.checked_sub(1)
    }
}

/// Which statements of `body` depend on what `source` finds in a list of tokens,
/// by themselves or through variables: in their own text, and in the conditions
/// they are under.
fn dependents(body: &Body, source: impl Fn(&[&str]) -> bool) -> (Vec<bool>, Vec<bool>) {
    let mut from: HashSet<&str> = HashSet::new();
    let of = |s: &Statement| source(s.tokens);
    let mut own: Vec<bool> = body.statements.iter().map(of).collect();
    let of = |c: &Condition| source(c.tokens);
    let mut conditions: Vec<bool> = body.conditions.iter().map(of).collect();
    loop {
        for (k, c) in body.conditions.iter().enumerate() {
            conditions[k] = conditions[k]
                || c.outer.is_some_and(|k| conditions[k])
                || c.tokens.iter().any(|t| from.contains(t));
        }
        let known = from.len();
        for (own, s) in own.iter_mut().zip(&body.statements) {
            let target = s.target();
            let mut words = s.tokens.iter().enumerate();
            *own = *own || words.any(|(k, t)| Some(k) != target && from.contains(t));
            if let (Some(k), true) = (target, *own || s.condition.is_some_and(|k| conditions[k])) {
                from.insert(s.tokens[k]);
            }
        }
        if from.len() == known {
            let under = |s: &Statement| s.condition.is_some_and(|k| conditions[k]);
            return (own, body.statements.iter().map(under).collect());
        }
    }
}

/// Whether anything that `@(final_step)` guards could change a result.
fn final_step_acts(tokens: &[&str]) -> bool {
    if !tokens.contains(&"final_step") {
        return false;
    }
    let body = body(tokens);
    let is_final = |mut k: Option<usize>| {
        while let Some(c) = k.map(|k| &body.conditions[k]) {
            if c.tokens.contains(&"final_step") {
                return true;
            }
            k = c.outer;
        }
        false
    };
    let messages = [
        "$strobe", "$display", "$write", "$monitor", "$debug", "$info", "$warning", ";",
    ];
    let acts = |s: &Statement| !s.tokens.first().is_none_or(|t| messages.contains(t));
    body.statements
        .iter()
        .any(|s| is_final(s.condition) && acts(s))
}

/// Whether noise, by itself or through variables, is an argument of an operator
/// with an equation of its own, or in the equation of an indirect assignment
/// (`V(x): ddt(V(x)) == ...`): those equations have no noise.
fn noise_in_operator(tokens: &[&str]) -> bool {
    const NOISE: [&str; 4] = [
        "white_noise",
        "flicker_noise",
        "noise_table",
        "noise_table_log",
    ];
    let is_noise = |s: &[&str]| s.iter().any(|t| NOISE.contains(t));
    let is_operator =
        |t: &str| ["ddt", "idt", "idtmod", "absdelay"].contains(&t) || t.starts_with("laplace_");
    if !is_noise(tokens) {
        return false;
    }
    let body = body(tokens);
    let (own, _) = dependents(&body, is_noise);
    let noisy = body.statements.iter().zip(own).filter(|(_, own)| *own);
    let variables: HashSet<&str> = noisy
        .filter_map(|(s, _)| Some(s.tokens[s.target()?]))
        .collect();
    let noisy = |t: &&str| NOISE.contains(t) || variables.contains(*t);
    // Only an indirect assignment has `==` outside of parentheses, and no `=`.
    let is_indirect = |s: &[&str]| {
        let mut depth = 0i32;
        let mut outside = s.iter().filter(|t| {
            depth += i32::from(**t == "(") - i32::from(**t == ")");
            depth == 0
        });
        outside.find(|t| ["=", "<+", "=="].contains(*t)) == Some(&"==")
    };
    let mut statements = tokens.split(|t| *t == ";");
    if statements.any(|s| is_indirect(s) && s.iter().any(noisy)) {
        return true;
    }
    (0..tokens.len())
        .filter(|&k| is_operator(tokens[k]))
        .any(|k| {
            let mut depth = 0usize;
            let arguments = tokens[k + 1..].iter().take_while(|t| {
                match **t {
                    "(" => depth += 1,
                    ")" => depth = depth.saturating_sub(1),
                    _ => {}
                }
                depth > 0
            });
            arguments.into_iter().any(noisy)
        })
}

/// A port whose current the equations depend on.
fn port_current_used<'a>(tokens: &[&'a str]) -> Option<&'a str> {
    let port = |s: &[&'a str]| {
        s.windows(5).find_map(|w| match *w {
            ["(", "<", port, ">", ")"] => Some(port),
            _ => None,
        })
    };
    let first = port(tokens)?;
    let body = body(tokens);
    let finds = |s: &[&str]| s.windows(5).any(|w| matches!(*w, ["(", "<", _, ">", ")"]));
    let (own, conditional) = dependents(&body, finds);
    let statements = &body.statements;
    let used = |k: usize| (own[k] || conditional[k]) && statements[k].tokens.contains(&"<+");
    (0..statements.len()).any(used).then_some(first)
}

/// Whether a `$fatal` depends on the solution, or may.
fn fatal_depends_on_solution(tokens: &[&str]) -> bool {
    if !tokens.contains(&"$fatal") {
        return false;
    }
    let mut probes = HashSet::from(["V", "I", "potential", "flow", "analysis"]);
    // (The natures' own names for them: `access = Temp;`.)
    probes.extend(
        tokens
            .windows(3)
            .filter(|w| w[..2] == ["access", "="])
            .map(|w| w[2]),
    );
    let finds = |s: &[&str]| {
        s.contains(&"$abstime") || s.windows(2).any(|w| w[1] == "(" && probes.contains(w[0]))
    };
    let body = body(tokens);
    let (_, conditional) = dependents(&body, finds);
    let fatal = |(s, conditional): (&Statement, &bool)| {
        s.tokens.contains(&"$fatal") && (*conditional || s.in_function)
    };
    body.statements.iter().zip(&conditional).any(fatal)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What is found in the one module of `source`, or in it as the text of one.
    fn only(source: &str) -> Findings {
        let bare = format!("module m(p); {source} endmodule");
        let source = if source.contains("endmodule") {
            source
        } else {
            &bare
        };
        let found = examine(source);
        assert_eq!(found.len(), 1);
        found.into_values().next().unwrap()
    }

    fn refused(source: &str) -> bool {
        only(source).refusal.is_some()
    }

    #[test]
    fn a_module_is_refused_for_its_own_text_and_its_parts() {
        let found = examine(
            "module good(p); analog I(p) <+ V(p); endmodule
             module bad(p); analog @(initial_step or cross(V(p))) x = 1; endmodule
             module outer(p); middle m1(p); endmodule
             module middle(p); bad b1(p); endmodule",
        );
        let refused = |name: &str| found[name].refusal.is_some();
        assert!(!refused("good"));
        assert!(refused("bad") && refused("middle") && refused("outer"));
    }

    #[test]
    fn events_that_nothing_schedules_are_found() {
        assert!(!refused(
            "analog begin @(initial_step(\"ac\", \"dc\")) x = 1; end"
        ));
        assert!(!refused(
            "analog @(initial_step or final_step) $strobe(\"cross(1)\");"
        ));
        assert!(refused("analog @(timer(0, 1)) x = 1;"));
        assert!(refused("analog @(above(V(p) - 1));"));
        assert!(refused("analog @tick x = 1;"));
    }

    #[test]
    fn what_the_compiler_drops_is_found_outside_comments_and_strings() {
        assert!(refused("I(p) <+ ac_stim (\"ac\", 1);"));
        assert!(!refused(
            "// ac_stim(1)\n/* ac_stim(1) */ I(p) <+ f(\"ac_stim(1)\");"
        ));
        assert!(!refused("real my_ac_stim; x = my_ac_stim(1);"));
        assert!(refused("t = last_crossing(V(p));"));
    }

    fn module(body: &str) -> String {
        format!("module m(p); real x; analog begin {body} end endmodule")
    }

    #[test]
    fn a_port_current_matters_only_in_the_equations() {
        for (body, wrong) in [
            ("ic = I(<c>); beta = ic / ib; I(c) <+ x;", false),
            ("if (x > 0) ic = I(<c>); else ic = 0; I(c) <+ x;", false),
            (
                "ic = I(<c>); if (ic > 1) begin : a gm = 1; end I(c) <+ x;",
                false,
            ),
            ("I(o) <+ 2 * I(<c>);", true),
            ("ic = I(<c>); beta = ic / ib; I(o) <+ beta;", true),
            ("I(o) <+ y; y = x[1]; x[k] = I(<c>);", true),
            (
                "ic = I(<c>); if (ic > 1) begin on = 1; end I(o) <+ on;",
                true,
            ),
            ("ic = I(<c>); if (ic > 1) on = 1; I(o) <+ on;", true),
            ("ic = I(<c>); if (ic > 1) a = 0; else I(o) <+ 1;", true),
            (
                "case (I(<c>)) 0, 1: x = 1; default: x = 2; endcase I(o) <+ x;",
                true,
            ),
            (
                "case (y) 0: ic = I(<c>); default x = 2; endcase I(o) <+ x;",
                false,
            ),
        ] {
            assert_eq!(refused(&module(body)), wrong, "{body}");
        }
    }

    #[test]
    fn noise_in_an_operator_is_found() {
        for (body, lost) in [
            ("I(p) <+ white_noise(1, \"a\") + ddt(x);", false),
            ("I(p) <+ ddt(x * white_noise(1, \"a\"));", true),
            (
                "x = flicker_noise(1, 1); y = 2 * x; I(p) <+ laplace_nd(y, a, b);",
                true,
            ),
            ("if (V(p) > white_noise(1)) x = 1; I(p) <+ ddt(x);", false),
            ("I(i) <+ V(i) + white_noise(1); I(p) <+ idt(V(i));", false),
            ("V(i): V(i) == -V(p) * white_noise(1);", true),
            (
                "x = white_noise(1); if (V(p) == 0) V(i): ddt(V(i)) == x;",
                true,
            ),
            (
                "if (V(p) == 0) I(p) <+ white_noise(1); V(i): V(p) == 0;",
                false,
            ),
        ] {
            assert_eq!(only(&module(body)).loses_noise, lost, "{body}");
        }
    }

    #[test]
    fn arrays_that_need_their_last_values_are_found() {
        for (body, kept) in [
            ("a[0] = 1; a[1] = 2; I(p) <+ a[0] + a[k];", false),
            ("I(p) <+ a[0]; a[0] = 1;", true),
            ("if (V(p) > 0) a[0] = 1; I(p) <+ a[0];", true),
            (
                "if (V(p) > 0) a[0] = 1; else a[0] = 2; I(p) <+ a[0];",
                false,
            ),
            ("a[0] = 1; if (V(p) > 0) a[1] = 2; I(p) <+ a[1];", true),
            ("a[0] = 1; if (V(p) > 0) a[1] = 2; I(p) <+ a[0];", false),
            ("if (V(p) > 0) begin a[0] = 1; I(p) <+ a[0]; end", false),
            (
                "@(initial_step) for (k = 0; k < 2; k = k + 1) a[k] = k; I(p) <+ a[0];",
                true,
            ),
            (
                "for (k = 0; k < 2; k = k + 1) a[k] = k; I(p) <+ laplace_nd(V(p), a, b);",
                false,
            ),
            (
                "case (k) 0: a[0] = 1; default: a[0] = 2; endcase I(p) <+ a[0];",
                false,
            ),
            (
                "case (k) 0: a[0] = 1; 1: a[0] = 2; endcase I(p) <+ a[0];",
                true,
            ),
            ("I(p) <+ b[1];", false),
            ("if (V(p) > 0) x = 1; I(p) <+ x;", false),
        ] {
            let source =
                format!("real a[0:1], x; real b[0:1] = '{{1.0, 2.0}}; analog begin {body} end");
            assert_eq!(refused(&source), kept, "{body}");
        }
    }

    #[test]
    fn a_final_step_can_only_write_messages() {
        for (body, wrong) in [
            ("@(final_step) $strobe(\"%g\", x);", false),
            (
                "@(final_step) begin $display(x); if (x > 1) $write(x); end",
                false,
            ),
            ("@(final_step) x = 1;", true),
            (
                "@(final_step) begin $strobe(x); if (r > 1) x = 1; end",
                true,
            ),
            ("@(initial_step or final_step(\"tran\")) x = 1;", true),
            ("@(initial_step) x = 1;", false),
        ] {
            assert_eq!(refused(&module(body)), wrong, "{body}");
        }
    }

    #[test]
    fn a_fatal_error_that_depends_on_the_solution_is_found() {
        for (body, wrong) in [
            ("if (r < 0) $fatal(0, \"r\"); I(p) <+ V(p) / r;", false),
            ("if (V(p) > 1) $fatal(0, \"v\");", true),
            ("x = V(p); if (r > 0) begin if (x > 1) $fatal; end", true),
            ("if ($abstime > 1) $fatal;", true),
            ("if (Temp(t) > 1) $fatal;", true),
            ("if (V(p) > 1) $finish;", false),
        ] {
            let source = format!("nature T; access = Temp; endnature {}", module(body));
            assert_eq!(refused(&source), wrong, "{body}");
        }
        let f = "analog function real f; input x; if (x > 1) $fatal; endfunction";
        assert!(refused(f));
    }

    #[test]
    fn limiting_functions_of_the_model_are_found() {
        let own = |s: &str| only(s).limits_itself;
        assert!(!own("v = $limit(V(a, f(c)), \"pnjlim\", vt, vcrit);"));
        assert!(!own("v = $limit(V(a));"));
        assert!(own("v = $limit(V(a), mylim, vt);"));
    }
}
