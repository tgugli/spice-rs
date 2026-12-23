# Benchmarks: spice-rs vs ngspice

`spice-bench` (`crates/bench`) compares spice-rs with ngspice for runtime
and peak memory on generated circuits that scale from tens to thousands of
nodes.

```sh
tests/golden/build-ngspice.sh                         # ngspice-47, the golden version
export PATH="$HOME/.local/ngspice-47/bin:$PATH"       # (or: sudo apt install ngspice, an older one)
cargo run --release -p spice-bench                    # default sizes, under a minute
cargo run --release -p spice-bench -- --quick         # small sizes, a few seconds
cargo run --release -p spice-bench -- --large         # adds a larger size per family, a few minutes
cargo run --release -p spice-bench -- --filter tran   # only cases whose name contains "tran"
```

It builds `spice-rs` in release mode (or takes `--spice-rs PATH`), then
writes `bench/results/<date>.md` (the report) and `<date>.json` (every
measurement). Other options: `--repeat`, `--budget`, `--timeout`,
`--ngspice PATH`, `--out DIR`. Linux or macOS. Its unit tests (circuit
generators, result parsers, the comparison, the measurement) run in
`scripts/check.sh`; the benchmark itself doesn't, since it needs ngspice.

## What it measures

- **Runtime:** wall clock from spawn to exit, median of up to `--repeat`
  runs (default 5) after one warm-up run. Long cases get fewer runs, aiming
  at `--budget` seconds (default 1) per cell, and a run longer than that is
  timed once with no warm-up. For steadier numbers on the slow cases, raise
  it (`--budget 20`). Each run is a fresh process,
  so both simulators pay their start-up, parsing and output costs, as a user
  would. The `startup` case (`tests/netlists/dc_divider.cir`) is that fixed
  cost on its own.
- **Memory:** peak resident set size (`ru_maxrss` from `wait4(2)`). Linux
  carries a process's high-water mark across `exec`, so a child reports at
  least the size of the process that spawned it. The driver holds whole
  results in memory, so it never spawns a measured program itself: it
  re-executes its own binary in a small `measure` mode, which does. The
  report gives the floor this leaves (a do-nothing `true`).
- **Transient time points:** how many points each simulator accepted, since
  step control, not per-step cost alone, decides transient runtime.

## Configurations

| column | what runs |
|---|---|
| spice-rs | `spice-rs deck.cir`, CSV to a file |
| ngspice (default) | `ngspice -b -r out.raw deck.cir`: Sparse 1.3 solver, default tolerances (reltol=1e-3) |
| ngspice KLU | the same with `.options klu` |
| ngspice KLU, golden tolerances | `.options klu reltol=1e-6 vntol=1e-9 abstol=1e-15 trtol=1`, the settings `tests/golden` was generated with, which are closest to the accuracy spice-rs is held to |

The fairest single comparison is the last column: spice-rs has to match the
golden data, which ngspice produced at those tolerances.

## Circuits

| family | what it exercises |
|---|---|
| `op_resistor_grid_N` | N×N resistor mesh: one large sparse linear solve |
| `op_resistor_cube_N` | N×N×N resistor mesh: a linear solve whose factors fill in far more than a flat mesh's |
| `op_diode_chain_N` | resistor chain with a diode clamp at every node: Newton-Raphson on N coupled nonlinear devices |
| `tran_rc_ladder_N` | N-section RC ladder driven by a pulse train: linear transient |
| `tran_rectifiers_N` | N half-wave rectifiers with RC loads on one sine: nonlinear transient with sharp turn-on edges |
| `tran_supply_grid_N` | N×N on-chip supply mesh with decoupling capacitors and pulsed current loads: linear transient on a grid |
| `tran_coupled_bus_N` | 32 parallel RC wires of N sections, capacitively coupled to their neighbours, every other one switching: linear transient on an extracted-style layout |
| `tran_inverters_N` | N chains of 10 CMOS inverters, each stage driving an RC wire: MOSFET transient |
| `tran_logic_on_grid_N` | the same chains powered from a resistive supply mesh: MOSFETs and a grid in one matrix |
| `ac_lc_ladder_N` | N-section lossy LC ladder, 1 kHz–1 GHz, 20 points/decade: complex solves |

The default suite is meant to finish in under a minute (it prints its total
time at the end), so pick a new family's default sizes to fit. A transient
must end with current still flowing from the sources that drive a load:
the sanity check below compares the last point, where the source currents of
an idle circuit are only rounding noise.

## Sanity check

A time for a wrong answer is worse than no time. So every failed run is
reported as **FAILED**, never as a number (ngspice can exit 0 after an
aborted analysis, so its output is checked too), and the last point of every
signal spice-rs printed in its timed runs must match an untimed ngspice run
at golden tolerances within 1e-3 relative
plus 1e-6 of full scale plus 1e-15 absolute. That catches an unsolved or wrong circuit; it is not
an accuracy test (that is `tests/acceptance`). A mismatch is flagged in the
report.

## Reading the numbers

Results depend on the machine; compare runs from the same machine only. The
release profile keeps `debug-assertions` and `overflow-checks` on (see the
workspace `Cargo.toml`), and the benchmark measures that build, the one the
tests run.
