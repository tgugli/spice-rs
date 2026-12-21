#!/usr/bin/env python3
"""Check that regenerated golden CSVs match the committed ones.

ngspice's last digits depend on the machine it was built on (compiler,
libm, CPU), so a regenerated CSV is rarely byte-identical. This compares
each CSV in NEW_DIR with the same file in OLD_DIR using the acceptance
tolerances (tests/acceptance/tolerances.toml): op and dc use [dc], ac uses
[ac] and tran uses [tran] (the new waveform is interpolated onto the old
time points). It prints the worst difference per file as a fraction of the
tolerance, and fails if any file exceeds --max (default 0.05), is missing,
or changes shape.

Usage: tests/golden/compare.py OLD_DIR NEW_DIR [--max FRACTION]
Standard library only.
"""

import argparse
import bisect
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOL = tomllib.loads((ROOT / "tests/acceptance/tolerances.toml").read_text())


def read(path):
    lines = [l for l in path.read_text().splitlines() if l.strip()]
    return lines[0].split(","), [[float(x) for x in l.split(",")] for l in lines[1:]]


def kind_of(header):
    first = header[0]
    if first == "time":
        return "tran"
    if first == "frequency":
        return "ac"
    if first.endswith("-sweep"):
        return "dc"
    return "op"


def bound(kind, column, scale):
    if kind == "tran":
        t = TOL["tran"]
        return t["abs"] + t["rel"] * scale
    if kind == "ac":
        t = TOL["ac"]
        return t["abs"] + t["rel"] * scale
    t = TOL["dc"]
    a = t["abs_i"] if column.startswith("i(") else t["abs_v"]
    return a + t["rel"] * scale


def worst(old, new):
    """Largest |new - old| over the tolerance, with where; None on shape mismatch."""
    (ho, ro), (hn, rn) = old, new
    if ho != hn:
        return None, f"header {hn} vs {ho}"
    kind = kind_of(ho)
    if kind == "tran":
        if not rn or abs(rn[-1][0] - ro[-1][0]) > TOL["tran"]["time_rel"] * ro[-1][0]:
            return None, "tran end time differs"
        tn = [r[0] for r in rn]

        def at(t, c):
            j = bisect.bisect_left(tn, t)
            if j < len(tn) and tn[j] == t:
                return rn[j][c]
            j = min(max(j, 1), len(tn) - 1)
            t0, t1 = tn[j - 1], tn[j]
            return rn[j - 1][c] + (rn[j][c] - rn[j - 1][c]) * (t - t0) / (t1 - t0)

        rn = [[r[0]] + [at(r[0], c) for c in range(1, len(ho))] for r in ro]
    elif len(rn) != len(ro):
        return None, f"{len(rn)} rows vs {len(ro)}"
    first = 0 if kind == "op" else 1
    w, where = 0.0, ""
    for c in range(first, len(ho)):
        full = max(abs(r[c]) for r in ro)
        for i, (a, b) in enumerate(zip(ro, rn)):
            if first and kind != "tran" and abs(a[0] - b[0]) > 1e-9 * max(abs(a[0]), 1e-300):
                return None, f"sweep point {i} differs"
            scale = full if kind == "tran" else abs(a[c])
            f = abs(b[c] - a[c]) / bound(kind, ho[c], scale)
            if f > w:
                w, where = f, f"{ho[c]} row {i}"
    return w, where


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--max", type=float, default=0.05)
    args = ap.parse_args()
    old = {p.name for p in args.old.glob("*.csv")}
    new = {p.name for p in args.new.glob("*.csv")}
    bad = [f"{n}: only in {args.old}" for n in sorted(old - new)]
    bad += [f"{n}: only in {args.new}" for n in sorted(new - old)]
    for name in sorted(old & new):
        w, where = worst(read(args.old / name), read(args.new / name))
        if w is None:
            bad.append(f"{name}: {where}")
            continue
        print(f"{name}: {w:.3g} of tolerance{', at ' + where if w else ''}")
        if w > args.max:
            bad.append(f"{name}: {w:.3g} of tolerance at {where} (limit {args.max})")
    if bad:
        print("\nFAILED:\n  " + "\n  ".join(bad))
        sys.exit(1)
    print(f"\nall {len(old)} files within {args.max} of tolerance")


if __name__ == "__main__":
    main()
