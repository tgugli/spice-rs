# spice-rs

- Check everything with `scripts/check.sh` (fmt, clippy -D warnings, all tests in release). CI runs the same script, and also fails any PR that changes `tests/acceptance/`, `tests/golden/`, `scripts/check.sh` or `.claude/` until the owner adds the `approved-reference-change` label. If your change needs one of those changed, say so instead of expecting CI to pass.
- Units are SI everywhere. The parser converts suffixes (`1k`, `10u`, `1meg`) at parse time, so device and analysis code only ever see plain `f64` SI values and never handle suffixes.
- Reference results come from ngspice (`tests/golden/`, generated from `tests/netlists/`). Tolerances live in `tests/acceptance/tolerances.toml`. Don't loosen a tolerance to make a test pass: a loosened tolerance hides real numerical bugs. If you think one is wrong, say so.
