//! The small-signal analysis cards besides `.ac`: `.tf`, `.sens`, `.noise`
//! and `.pz`.
//!
//! ```text
//! .tf    v(n1[,n2])|i(vsrc) source
//! .sens  v(n1[,n2])|i(vsrc)
//! .noise v(n1[,n2]) source dec|oct|lin points fstart fstop
//! .pz    in+ in- out+ out- vol|cur pol|zer|pz
//! ```
//!
//! A card that names a node or element the circuit doesn't have is refused
//! ([`check`]), and so are the forms not supported: `.sens ... ac` and
//! `.noise`'s last argument (the points per summary, which asks for each
//! device's own contribution).

use crate::{
    describe, err, parse_freq_sweep, Analysis, Cursor, Element, FreqSweep, ParseError, Tok, GROUND,
};

/// The output of a small-signal analysis.
#[derive(Debug, Clone, PartialEq)]
pub enum Output {
    /// `v(pos)` or `v(pos,neg)`; `neg` is ground when omitted.
    Voltage { pos: String, neg: String },
    /// `i(source)`: the current through a voltage source (lowercase name).
    Current(String),
}

/// `.tf output source`: DC small-signal gain and resistances.
#[derive(Debug, Clone, PartialEq)]
pub struct TransferFunction {
    pub output: Output,
    /// Lowercase name of the input, a `V` or `I` element.
    pub source: String,
    /// The 1-based line of the card.
    pub line: usize,
}

/// `.sens output`: DC sensitivities of an output to element values.
#[derive(Debug, Clone, PartialEq)]
pub struct Sensitivity {
    pub output: Output,
    /// The 1-based line of the card.
    pub line: usize,
}

/// `.noise v(pos[,neg]) source dec|oct|lin points fstart fstop`.
#[derive(Debug, Clone, PartialEq)]
pub struct Noise {
    /// Always an [`Output::Voltage`].
    pub output: Output,
    /// Lowercase name of the source the noise is referred to, a `V` or `I`
    /// element.
    pub source: String,
    pub sweep: FreqSweep,
    /// The 1-based line of the card.
    pub line: usize,
}

/// `.pz in+ in- out+ out- vol|cur pol|zer|pz`: poles and zeros of a
/// transfer function.
#[derive(Debug, Clone, PartialEq)]
pub struct PoleZero {
    /// The input port's nodes, + then -.
    pub input: [String; 2],
    /// The output port's nodes, + then -.
    pub output: [String; 2],
    /// `cur`: the function is `v(out) / i(in)`. Otherwise (`vol`) it is
    /// `v(out) / v(in)`.
    pub current_input: bool,
    /// Whether the poles are asked for (`pol`, `pz`).
    pub poles: bool,
    /// Whether the zeros are asked for (`zer`, `pz`).
    pub zeros: bool,
    /// The 1-based line of the card.
    pub line: usize,
}

/// `v(n1[,n2])` or `i(vsrc)`.
fn output(card: &str, c: &mut Cursor) -> Result<Output, ParseError> {
    let kind = c.word("an output, v(node), v(node,node) or i(source)")?;
    if !matches!(kind, "v" | "i") {
        return err(
            c.line,
            format!(".{card} output must be v(node), v(node,node) or i(source), found {kind:?}"),
        );
    }
    c.expect(Tok::Open)?;
    let out = if kind == "i" {
        Output::Current(c.word("voltage source name")?.to_owned())
    } else {
        let pos = c.node("node")?;
        let neg = if c.peek() == Some(&Tok::Close) {
            GROUND.to_owned()
        } else {
            c.node("node")?
        };
        if pos == neg {
            return err(
                c.line,
                format!(".{card} output is between {pos} and itself"),
            );
        }
        Output::Voltage { pos, neg }
    };
    c.expect(Tok::Close)?;
    Ok(out)
}

/// Parse the card `.card` after its name, if it is one of this module's.
pub(crate) fn parse_card(card: &str, c: &mut Cursor) -> Result<Option<Analysis>, ParseError> {
    let line = c.line;
    Ok(Some(match card {
        "tf" => {
            let output = output(card, c)?;
            let source = c.word("input source name")?.to_owned();
            c.finish(".tf")?;
            Analysis::Tf(TransferFunction {
                output,
                source,
                line,
            })
        }
        "sens" => {
            let output = output(card, c)?;
            if !c.at_end() {
                return err(
                    line,
                    format!(
                        "unexpected {} after .sens output: only DC sensitivity is supported",
                        describe(c.peek())
                    ),
                );
            }
            Analysis::Sens(Sensitivity { output, line })
        }
        "noise" => {
            let output = output(card, c)?;
            if let Output::Current(source) = &output {
                return err(
                    line,
                    format!(".noise output must be a voltage, found i({source})"),
                );
            }
            let source = c.word("input source name")?.to_owned();
            let sweep = parse_freq_sweep(card, c)?;
            if !c.at_end() {
                return err(
                    line,
                    format!(
                        "unexpected {} after .noise fstop: each device's own noise \
                         (points per summary) is not supported",
                        describe(c.peek())
                    ),
                );
            }
            Analysis::Noise(Noise {
                output,
                source,
                sweep,
                line,
            })
        }
        "pz" => {
            let mut port = |name: &str| -> Result<[String; 2], ParseError> {
                let nodes = [
                    c.node(&format!("{name} + node"))?,
                    c.node(&format!("{name} - node"))?,
                ];
                if nodes[0] == nodes[1] {
                    return err(
                        line,
                        format!(".pz {name} is shorted: both nodes are {}", nodes[0]),
                    );
                }
                Ok(nodes)
            };
            let input = port("input")?;
            let output = port("output")?;
            let current_input = match c.word("vol or cur")? {
                "vol" => false,
                "cur" => true,
                w => {
                    return err(
                        line,
                        format!(".pz transfer type must be vol or cur, found {w:?}"),
                    )
                }
            };
            let (poles, zeros) = match c.word("pol, zer or pz")? {
                "pol" => (true, false),
                "zer" => (false, true),
                "pz" => (true, true),
                w => {
                    return err(
                        line,
                        format!(".pz must ask for pol, zer or pz, found {w:?}"),
                    )
                }
            };
            c.finish(".pz")?;
            Analysis::Pz(PoleZero {
                input,
                output,
                current_input,
                poles,
                zeros,
                line,
            })
        }
        _ => return Ok(None),
    }))
}

/// Every node and element that this module's cards name must be in the
/// circuit, and be of the right kind.
pub(crate) fn check(analyses: &[Analysis], elements: &[Element]) -> Result<(), ParseError> {
    let node = |card: &str, line: usize, name: &str| {
        let known = name == GROUND
            || elements
                .iter()
                .any(|e| e.card.nodes.iter().any(|n| n == name));
        if known {
            Ok(())
        } else {
            err(line, format!(".{card}: no node named {name}"))
        }
    };
    let element = |card: &str, line: usize, name: &str, letters: &[char], what: &str| match elements
        .iter()
        .find(|e| e.name == name)
    {
        None => err(line, format!(".{card}: no element named {name}")),
        Some(e) if !letters.contains(&e.letter()) => {
            err(line, format!(".{card}: {name} is not {what}"))
        }
        Some(_) => Ok(()),
    };
    let output = |card: &str, line: usize, o: &Output| match o {
        Output::Voltage { pos, neg } => node(card, line, pos).and_then(|()| node(card, line, neg)),
        Output::Current(name) => element(card, line, name, &['v'], "a voltage source"),
    };
    let source = |card: &str, line: usize, name: &str| {
        let what = "an independent voltage or current source";
        element(card, line, name, &['v', 'i'], what)
    };
    for a in analyses {
        match a {
            Analysis::Tf(t) => {
                output("tf", t.line, &t.output)?;
                source("tf", t.line, &t.source)?;
            }
            Analysis::Sens(s) => output("sens", s.line, &s.output)?,
            Analysis::Noise(n) => {
                output("noise", n.line, &n.output)?;
                source("noise", n.line, &n.source)?;
            }
            Analysis::Pz(p) => {
                for name in p.input.iter().chain(&p.output) {
                    node("pz", p.line, name)?;
                }
            }
            Analysis::Op | Analysis::Dc(_) | Analysis::Tran { .. } | Analysis::Ac(_) => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{parse, Spacing};

    fn card(card: &str) -> Result<Analysis, ParseError> {
        let src = format!("t\nV1 in 0 1\nR1 in out 1k\nR2 out 0 1k\n{card}\n.end\n");
        parse(&src).map(|n| n.analyses[0].clone())
    }

    #[test]
    fn cards_parse() {
        let v = |pos: &str, neg: &str| Output::Voltage {
            pos: pos.into(),
            neg: neg.into(),
        };
        assert_eq!(
            card(".TF V(out, in) V1").unwrap(),
            Analysis::Tf(TransferFunction {
                output: v("out", "in"),
                source: "v1".into(),
                line: 5
            })
        );
        assert_eq!(
            card(".sens i(V1)").unwrap(),
            Analysis::Sens(Sensitivity {
                output: Output::Current("v1".into()),
                line: 5
            })
        );
        assert_eq!(
            card(".noise v(out) v1 oct 3 1 1k").unwrap(),
            Analysis::Noise(Noise {
                output: v("out", "0"),
                source: "v1".into(),
                sweep: FreqSweep {
                    spacing: Spacing::Octave,
                    points: 3,
                    fstart: 1.0,
                    fstop: 1e3
                },
                line: 5
            })
        );
        assert_eq!(
            card(".pz in gnd out 0 cur zer").unwrap(),
            Analysis::Pz(PoleZero {
                input: ["in".into(), "0".into()],
                output: ["out".into(), "0".into()],
                current_input: true,
                poles: false,
                zeros: true,
                line: 5
            })
        );
    }

    #[test]
    fn bad_cards_are_refused_with_their_line() {
        for (text, says) in [
            (".tf v(out)", "input source"),
            (".tf v(out) r1", "not an independent"),
            (".tf v(out) v9", "no element named v9"),
            (".tf v(x) v1", "no node named x"),
            (".tf i(r1) v1", "not a voltage source"),
            (".tf p(out) v1", "output must be"),
            (".tf v(out,out) v1", "itself"),
            (".tf v(out) v1 v1", "unexpected"),
            (".sens v(out) ac dec 1 1 10", "only DC"),
            (".noise i(v1) v1 dec 1 1 10", "must be a voltage"),
            (".noise v(out) v1 dec 1 1 10 1", "points per summary"),
            (".noise v(out) v1 dec 0 1 10", "positive integer"),
            (".pz in 0 out 0 vol", "pol, zer or pz"),
            (".pz in 0 out 0 volts pz", "vol or cur"),
            (".pz in in out 0 vol pz", "shorted"),
            (".pz in 0 out nope vol pz", "no node named nope"),
        ] {
            let e = card(text).unwrap_err();
            assert_eq!(e.line, 5, "{text}: {e}");
            assert!(e.message.contains(says), "{text}: {e}");
        }
    }
}
