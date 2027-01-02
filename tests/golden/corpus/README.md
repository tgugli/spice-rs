# Test corpus

Netlists for every feature spice-rs is meant to support, grouped into
implementation phases, each with reference results from ngspice and, where
it runs the netlist the same way, Xyce. Every corpus test starts out
ignored; it runs once the simulator supports every feature it uses.

All netlists here are written for this repository. The ngspice and Xyce test
suites were read for ideas about what to cover, but nothing is copied from
them, so the corpus carries this repository's license.

## Layout

- `features.toml`: every feature, the phase it belongs to, and regular
  expressions that spot it in a netlist. Phases run from what most real
  netlists need to the most specialized.
- `p<N>/<name>.cir`: a netlist of phase N, the latest phase among its
  features. `p1/inc/` holds files the phase 1 netlists include.
- `p<N>/<name>.ngspice.csv`, `p<N>/<name>.xyce.csv`: each simulator's
  result for that netlist.
- `p9/va/*.va`: the Verilog-A models of phase 9, and `p9/twin/<name>.cir`:
  each of its circuits without them (see below).
- `xcheck.csv`: for each netlist, whether the two references agree within
  `tests/acceptance/tolerances.toml`, and if not, by how much and where.
- `VERSIONS`: the simulator versions and options the references came from.
- `generate.py`: makes all of the above from the netlists.
- `tests/corpus/enabled.txt` (outside this owner-only directory): the
  features the simulator supports.

## Netlists

Comment lines after the title carry directives:

- `* features: res cap vsrc tran ...`: every feature the netlist uses. A test
  in `tests/acceptance/tests/corpus.rs` fails if the netlist's text shows a
  feature (by `features.toml`'s `detect` patterns) that this line omits.
- `* golden: v(out) i(v1)`: the vectors recorded from the main analysis.
  `.tf` and `.pz` record all of theirs and need no line.
- `* xyce: skip, <reason>`: Xyce runs the netlist but reads it differently
  from ngspice (an option it doesn't take, a function it evaluates
  differently), so its result is not a reference.
- `* ngspice: skip, <reason>`: ngspice can't give the netlist's answer, so
  Xyce's result is its only reference (`p2_off_bjt_latch`: ngspice-47 drops
  `off` and settles at the latch's metastable point). Only `v(c1)` is
  compared there, which tells the latch's two states apart: Xyce's older
  physical constants move `v(c2)`, 73 mV, by 3e-5 relative.
- `* ngspice: twin, <reason>`: for a netlist with Verilog-A models that
  ngspice can't simulate; its reference comes from its twin.

A netlist has exactly one main analysis (`.op`, `.dc`, `.tran`, `.ac`,
`.noise`, `.tf`, `.sens` or `.pz`), plus any `.meas` and `.four` cards.

## Verilog-A models

A phase 9 netlist names the Verilog-A files it uses, instantiates their
modules as `N` elements and names a module where `.model` has a type:

```
.hdl "va/diode.va"
N1 a c dm
.model dm va_diode is=1e-14 rs=5
```

- `.hdl "file"` is HSPICE's card. The file is found as an `.include`'s is.
  ngspice has no such card, so `generate.py` compiles the file and loads it
  with ngspice's `pre_osdi`.
- `N<name> nodes... model [parameter=value ...]` and `.model name module
  [parameter=value ...]` are ngspice's. As there, an instance line can set the
  parameters the module declares with `(* type = "instance" *)`, and the
  model can set any. The module's name and its parameters' are matched
  without regard to case. (ngspice-47 silently drops the first parameter of
  `module(a=1 b=2)` for such a model. The netlists here have no parentheses;
  the simulator must read both.)

Each of these netlists has a **twin**, `p9/twin/<name>.cir`: the same circuit
out of elements that ngspice has built in. ngspice loads the same compiled
model as spice-rs, so agreeing with it can't show that the compiler was right.
`generate.py` runs both and rejects the netlist if they differ by more than
half of the tolerance. Where a model does what ngspice doesn't support through
OSDI (`va_state`, `va_delay`, `va_transition`, `va_slew`, `va_cross`, `va_timer`,
`va_above`), the twin's result is the reference.

The compiler's release v24.0.3mob makes other values of some sums, without a
message: see `p9/va/sums.va`. The two netlists with them, `p9_va_sums_ac` and
`p9_va_sums_dc`, have their twins' results as references too, and wait under
`va_sums` for a release that gets them right. Then, take out their `* ngspice:`
lines, and change the release in `generate.py` and in CI.

The twins of models with events are sources that do what the model must, at
times worked out by hand from its input. They take from the standard
(Verilog-AMS 2023, 5.10) that:

- what an event guards runs once for each event, at a time point just after a
  crossing, where the input has crossed; and at the time that a `timer` is set to,
  `timer(0, period)` at 0 included;
- `cross` never happens in an operating point or a DC sweep, nor for an input
  that starts beyond its threshold. `above` does, in the solution itself, so a
  transient run and the small signals start from what it set;
- in a DC sweep, `initial_step` holds at the first point only, and `above` happens
  at the first point past a rise.

What the simulator can't do as the model says is an error
(`tests/acceptance/tests/verilog_a.rs`).

## Reference files

One block per analysis, each a `# analysis: <kind>` line, a header row of
column names and rows of numbers:

| kind    | from               | first column            | other columns |
|---------|--------------------|-------------------------|---------------|
| `op`    | `.op`              | (none)                  | `v(node)`, `i(source)`: one row |
| `dc`    | `.dc`              | `v-sweep`, `i-sweep`, `res-sweep` or `temp-sweep`; for a nested sweep, the inner sweep's value, repeated for each outer value | one row per point |
| `tran`  | `.tran`            | `time`                  | one row per time point |
| `ac`    | `.ac`              | `frequency`             | `<vec>.re`, `<vec>.im` |
| `noise` | `.noise`           | `frequency`             | `onoise_spectrum`, `inoise_spectrum` (V or A per root hertz) |
| `tf`    | `.tf`              | (none)                  | `transfer_function`, `output_impedance`, `input_impedance`; no `output_impedance` when the output is a current, which ngspice-47 gets wrong (always 1e20) |
| `sens`  | `.sens`            | (none)                  | one column per element named on the `* golden:` line: d(output)/d(element value) |
| `pz`    | `.pz`              | (none)                  | `pole(k).re`, `pole(k).im`, `zero(k).re`, `zero(k).im` |
| `meas`  | `.meas` cards      | (none)                  | one column per measurement, by name |
| `four`  | each `.four` card  | (none)                  | `<vec>.h<k>.re`, `<vec>.h<k>.im`: harmonic k as a complex number (magnitude and phase), for every harmonic of at least 1e-3 of the largest, DC included as `h0` |

The simulator is checked through `spice_analysis::AnalysisResult::table`,
which turns each result into a table with these kinds and column names. A
new analysis is checked against the corpus by adding its variant there.

## How a test passes

`check_corpus` runs the netlist and compares each block with each reference
in turn, passing if any one matches within `tolerances.toml` (op and dc use
`[dc]`, ac uses `[ac]`, tran uses `[tran]`, the rest `[corpus.<kind>]`):

- swept blocks must use the reference's scale points;
- transient results are interpolated onto the reference's time points, and
  compared against the signal's full scale;
- complex values are compared as one number, against their magnitude;
- poles and zeros are compared as sets.

Where ngspice and Xyce agree, a pass holds the simulator to both. Where they
disagree (`xcheck.csv`), it may match either, and the disagreement is for
the owner to look at: a model difference between the two, or an open
question about what the right answer is.

## Making references

```
tests/golden/corpus/generate.py [--no-xyce] [name ...]
```

needs ngspice-47 on `PATH`, the version `../generate.sh` requires (it refuses
any other; `../build-ngspice.sh` builds it), and uses Xyce if `Xyce` is on `PATH` or `XYCE`
names it. Netlists with Verilog-A models also need the
release of OpenVAF-Reloaded that `generate.py` names, as `openvaf-r` on `PATH` or
named by `OPENVAF`. For each netlist it:

1. runs ngspice with tighter options than its defaults (see `VERSIONS`),
   the netlist otherwise unchanged, and records the `* golden:` vectors;
2. rejects the netlist if ngspice fails, warns, or reports an error, or if a
   run with tighter tolerances still moves any value by more than a quarter
   of the tolerance (the result depends on the solver, not the circuit);
3. rejects it if ngspice needed gmin or source stepping and the netlist
   doesn't declare `gmin_stepping` or `source_stepping`, or the other way
   round. ngspice-47 always steps gmin when a device is `off`: a netlist
   tagged `device_off` passes this check only if ngspice, run again with the
   `off` flags taken out, finds the same answer without stepping;
4. translates the netlist to Xyce's dialect (switch model names, BSIM3's
   level, braces around B-source expressions, `.temp` and temperature
   options), runs it, and records the same vectors, unless the netlist says
   `* xyce: skip` or the analysis is one this script doesn't read from Xyce
   (`.tf`, `.sens`, `.pz`, `.four`). A netlist that says `* ngspice: skip`
   skips steps 1 to 3 and gets a Xyce reference only;
5. for a netlist with Verilog-A models, compares ngspice's result with its
   twin's;
6. rewrites `xcheck.csv` from every pair of references.

Never edit a reference by hand: change the netlist and regenerate it. CI
fails a PR that changes anything here until the owner adds the
`approved-reference-change` label.
