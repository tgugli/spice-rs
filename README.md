# spice-rs

A SPICE-style circuit simulator in Rust, verified against ngspice.

Work in progress.

## BSIM3

The BSIM3v3.3 transistor model (`LEVEL=8` or `49`) isn't in a default build. To
have it:

    cargo build --release -p spice-cli --features bsim3

The model was developed by the UC Berkeley BSIM Research Group. It is in its
own crate, `crates/bsim3`, under Berkeley's terms and not the licence below.
Among other things they don't allow charging for Berkeley's code itself: see
[crates/bsim3/LICENSE](crates/bsim3/LICENSE).

`cargo test --workspace` turns it on. Tests of one package may not, and then
the BSIM3 tests of the corpus fail: add `--features spice-analysis/bsim3`.

With `--release` (as in `scripts/check.sh`) it also leaves a
`target/release/spice-rs` that has BSIM3 in it. To hand out one
without, run `cargo build --release` again first.

## BSIM4

The BSIM4 4.8.3 transistor model (`LEVEL=14` or `54`) is in every build. It
was developed by the UC Berkeley BSIM Research Group too. It is in
`crates/bsim4`, under the Educational Community License, Version 2.0, a
variant of the Apache License: see [crates/bsim4/LICENSE](crates/bsim4/LICENSE).

## License

Except for `crates/bsim3` and `crates/bsim4` (above), licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
