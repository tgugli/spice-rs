# Benchmarks: spice-rs vs ngspice

`bench/bench.py` compares spice-rs with ngspice for runtime and peak memory
on generated circuits that scale from tens to thousands of nodes.

```sh
sudo apt install ngspice        # or your platform's package
bench/bench.py                  # default sizes, a few minutes
bench/bench.py --quick          # small sizes, under a minute
bench/bench.py --large          # adds a larger size per family
bench/bench.py --filter tran    # only cases whose name contains "tran"
```

It builds `spice-rs` and the `spice-measure` launcher (`crates/bench`) in
release mode, then writes `bench/results/<date>.md` (the report) and
`<date>.json` (every measurement). Python 3.8+ standard library only;
Linux or macOS.

## What it measures

- **Runtime:** wall clock from spawn to exit, median of up to `--repeat`
  runs (default 5) after one warm-up run. Long cases get fewer runs, aiming
  at `--budget` seconds (default 20) per cell. Each run is a fresh process,
  so both simulators pay their start-up, parsing and output costs, as a user
  would. The `startup` case (`tests/netlists/dc_divider.cir`) is that fixed
  cost on its own.
- **Memory:** peak resident set size (`ru_maxrss` from `wait4(2)`), taken by
  `spice-measure`, a small launcher. Linux carries a process's high-water
  mark across `exec`, so a child started straight from Python would report
  at least the interpreter's size; the report gives the launcher's floor
  (a do-nothing `true`).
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
| `op_diode_chain_N` | resistor chain with a diode clamp at every node: Newton-Raphson on N coupled nonlinear devices |
| `tran_rc_ladder_N` | N-section RC ladder driven by a pulse train: linear transient |
| `tran_rectifiers_N` | N half-wave rectifiers with RC loads on one sine: nonlinear transient with sharp turn-on edges |
| `ac_lc_ladder_N` | N-section lossy LC ladder, 1 kHz–1 GHz, 20 points/decade: complex solves |

## Sanity check

A time for a wrong answer is worse than no time. So every failed run is
reported as **FAILED**, never as a number (ngspice can exit 0 after an
aborted analysis, so its output is checked too), and every case is first run
once, untimed, through both simulators: the last point of every signal
spice-rs prints must match ngspice at golden tolerances within 1e-3 relative
plus 1e-6 of full scale. That catches an unsolved or wrong circuit; it is not
an accuracy test (that is `tests/acceptance`). A mismatch is flagged in the
report.

## Reading the numbers

Results depend on the machine; compare runs from the same machine only. The
release profile keeps `debug-assertions` and `overflow-checks` on (see the
workspace `Cargo.toml`), and the benchmark measures that build, the one the
tests run.
