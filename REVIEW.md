# Review guide

- The failure that matters here is the simulator returning a plausible but wrong result without warning. Any finding of that kind is always **Important**.
- A claim about numerical behavior (accuracy, convergence, stability, sign) needs evidence: a test, or a file and line.
- If a bug is an instance of a pattern (for example, a sign convention in stamping, or a node/branch index mix-up), say so and list every place it occurs, so all cases get fixed together.
- When matrix stamping or Newton iteration changes, check convergence and results on the diode and other nonlinear golden tests.
- Skip lockfiles, generated code, and anything CI already checks (formatting, clippy).
- Style and naming are **Nits**. Report at most five.
