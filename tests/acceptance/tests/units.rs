//! SI suffix parsing. A wrong suffix gives a plausible-looking circuit with
//! values off by orders of magnitude, so every suffix is pinned here.

use spice_acceptance::tolerances;
use spice_netlist::parse_value;

#[test]
#[ignore = "stage 1: parser and linear DC not implemented yet"]
fn suffixes_convert_to_si() {
    let rel = tolerances().parser.value_rel;
    let cases = [
        ("1", 1.0),
        ("1.5", 1.5),
        ("-2", -2.0),
        (".5", 0.5),
        ("1e3", 1e3),
        ("2.5E-3", 2.5e-3),
        ("1t", 1e12),
        ("1g", 1e9),
        ("1meg", 1e6),
        ("1MEG", 1e6),
        ("2.2Meg", 2.2e6),
        ("1k", 1e3),
        ("1K", 1e3),
        ("4.7k", 4.7e3),
        ("1m", 1e-3),
        ("1M", 1e-3), // milli, not mega: the classic SPICE trap
        ("1mil", 25.4e-6),
        ("10u", 10e-6),
        ("100n", 100e-9),
        ("1p", 1e-12),
        ("1f", 1e-15),
        ("10uF", 10e-6),
        ("1kohm", 1e3),
        ("1megohm", 1e6),
        ("3.3V", 3.3),
        ("1e-3k", 1.0),
    ];
    for (text, want) in cases {
        let got = parse_value(text).unwrap_or_else(|e| panic!("{text:?}: {e}"));
        assert!(
            (got - want).abs() <= rel * want.abs(),
            "{text:?} parsed as {got:e}, expected {want:e}"
        );
    }
}

#[test]
#[ignore = "stage 1: parser and linear DC not implemented yet"]
fn malformed_values_are_errors() {
    for text in ["", "k", "abc", "1.2.3", "--1", "e3"] {
        assert!(
            parse_value(text).is_err(),
            "{text:?} should be rejected, got {:?}",
            parse_value(text)
        );
    }
}
