# spice-rs

A SPICE-style circuit simulator in Rust, verified against ngspice.

Work in progress.

## Steps, iterations and timing

Every run prints the steps and iterations each analysis took to stderr:

    .op: 9 Newton iterations
    .tran: 4986 time steps (redone: 990 inaccurate), 16117 Newton iterations; DC start: 9 Newton iterations

A DC sweep's line has its number of points, and gmin or source steps are there
if any were needed. `.options noacct` in the netlist turns this off.

`spice-rs --timing circuit.cir`, or `.options acct` in the netlist as in
ngspice, prints a table of where the time went and how much work was done
instead. It goes to stderr after the run, so the results on stdout stay as they are. For 20 chains
of ten CMOS inverters with `.op` and `.tran`:

    Time (s)                           .op       .tran       total   share
    Read netlist                     0.000       0.000       0.005    0.1%
    Build circuit                    0.000       0.000       0.001    0.0%
    Devices                          0.001       2.767       2.768   29.3%
      linear parts                   0.000       0.608       0.608    6.4%
      linearize and stamp            0.000       1.240       1.240   13.1%
      currents and charges           0.001       0.640       0.641    6.8%
      limiting                       0.000       0.278       0.278    2.9%
    Matrix                           0.003       3.288       3.291   34.8%
      assemble and scale             0.002       1.568       1.570   16.6%
      order                          0.000       0.000       0.000    0.0%
      factor, new pivots             0.000       0.000       0.000    0.0%
      factor, same pivots            0.000       0.463       0.463    4.9%
      solve and refine               0.001       1.257       1.258   13.3%
    Accuracy checks                  0.000       1.287       1.287   13.6%
    Newton-Raphson                   0.000       0.535       0.535    5.7%
    Step control                     0.000       0.774       0.774    8.2%
    Results                          0.000       0.000       0.782    8.3%
    Everything else                  0.000       0.000       0.001    0.0%
    Total                            0.005       8.651       9.444  100.0%

    Work                               .op       .tran       total
    Devices                           2222        2222        2222
    Equations                         1004        1004        1004
    Matrix entries                    3386        3386        3386
    Factor entries                    4430        4430        4430
    Time steps kept                      0        4986        4986
      redone, inaccurate                 0         990         990
    Newton iterations, DC                9           9          18
    Newton iterations, tran              0       16117       16117
    Systems solved                       9       16126       16135
      orderings                          1           0           1
      factored, new pivots               1           0           1
      factored, same pivots              8       16126       16134
      refinement steps                  19       32253       32272
    Answers checked                      1        5977        5978
    Time per iteration (us)        523.030     471.414     471.443

Every moment is in exactly one row, so the rows add up to the total, and time
that nothing accounts for shows up as "Everything else". Rows that are zero
are left out. "Time per iteration" is the time inside Newton-Raphson solves
per iteration: devices, matrix, accuracy checks and convergence test.

Reading the clock costs time too. One such chain (52 nodes) took about
2% longer with the option, and a rectifier with two nodes, whose time steps
take microseconds, 30%. Without the option there is no measurable cost.

ngspice's "load time" is the "Devices" group, except that ngspice evaluates a
device once per iteration and this simulator also evaluates its currents at
the new solution. Its "reorder", "factor" and "solve time" are rows of
"Matrix", and its "trunc time" is part of "Step control".

## The fast engine

`spice-rs --engine fast circuit.cir` solves the steps of a transient run about
as ngspice does: each linear system is solved once, only the transistors whose
voltages moved are evaluated again, and an iteration ends when none has. A step
that it can't solve is left to the default engine.

CPU time in seconds on one core, with ngspice-47 (KLU) at `reltol=1e-8
vntol=1e-10 abstol=1e-13 trtol=1`, where its voltages are about as accurate:

| Circuit | ngspice | `--engine fast` | default |
|---|---|---|---|
| 200 inverters with wires, level 1, 0.3 ns | 0.68 | 0.48 | 2.12 |
| The same with BSIM4 | 1.38 | 0.66 | 3.64 |
| 2,000 inverters with wires, level 1, 0.04 ns | 1.49 | 1.93 | 7.47 |

The last one is slower because its steps are kept short enough to draw straight
lines between the points: it writes 853 of them, and ngspice 235.

BSIM4 transistors with the same model and dimensions share their evaluations: one
whose voltages are all within 10 uV of where another was evaluated starts from
that (closer where it has hardly moved), and is not evaluated itself. This pays
in circuits of many like blocks. Where few match, they stop looking for most of
the run. `--device-cache off` turns it off.

What it leaves out is the default engine's bound on the error of every solution.
An ill-conditioned circuit that the default engine refuses can get a wrong
answer without an error.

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

## Verilog-A

Models written in Verilog-A work once
[OpenVAF-Reloaded](https://github.com/OpenVAF/OpenVAF-Reloaded) is installed, a
compiler that is a separate program. Put `openvaf-r` of a
[release](https://github.com/OpenVAF/OpenVAF-Reloaded/releases) in `PATH`, or name
it with `OPENVAF`. The tests use v24.0.3mob, whose Linux build needs LLVM 18's
library (`libllvm18` on Ubuntu).

That release gets two kinds of sums in a model wrong without a message:
`(a + b) * c` for some constants, and a `ddt()` value that a contribution uses more
than once. spice-rs can't tell which models are affected, so it prints a warning in
each run with a Verilog-A model for as long as the compiler has these errors.

    .hdl "psp103.va"
    .model nch psp103va type=1
    N1 d g s b nch w=1u l=0.1u

`.hdl` names the file, whose modules are types for `.model`, and an `N` element
is an instance. Compiled models are kept in `~/.cache/spice-rs/verilog-a`.
`crates/devices/src/verilog_a.rs` says what is supported. What the compiler would
leave out of a model without an error (such as `@(cross(...))`, `@(timer(...))`,
`ac_stim`, `last_crossing`, and arrays that have to keep their values from one time
point to the next) is refused. It also loses noise that isn't just added to one
branch, such as noise times a voltage, in a `ddt`, in an indirect assignment
(`V(x): V(p) == ...`) or in two branches: such a model works, but not in `.noise`.

A chain of 20 inverters for 4 ns takes, in seconds, with ngspice-47 at the same
settings as above and the same compiled model:

| Model | ngspice | `--engine fast` | default |
|---|---|---|---|
| PSP 103 | 8.0 | 1.7 | 5.2 |
| BSIM-CMG | 3.9 | 1.6 | 6.1 |

## License

Except for `crates/bsim3` and `crates/bsim4` (above), licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
