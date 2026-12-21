#!/usr/bin/env python3
"""Scoreboard for the test corpus in tests/golden/corpus/.

Prints, per phase and per feature, how many corpus tests there are and how
many are enabled (every feature they use is in tests/corpus/enabled.txt).
With --run it also runs every corpus test, ignored ones included, and counts
how many pass.

Then it names the next feature to build: in the earliest phase that still
has disabled tests, the feature that would enable the most tests on its
own (tests missing only that feature), ties broken by how many tests use it.

Usage: scripts/corpus-status.py [--run]
"""

import argparse
import re
import subprocess
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "tests/golden/corpus"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="store_true", help="run the tests and count passes")
    args = ap.parse_args()

    features = tomllib.loads((CORPUS / "features.toml").read_text())
    phase_of = {f: v["phase"] for f, v in features["feature"].items()}
    enabled = {
        l.split("#")[0].strip()
        for l in (ROOT / "tests/corpus/enabled.txt").read_text().splitlines()
    } - {""}

    tests = {}
    for p in sorted(CORPUS.glob("p*/*.cir")):
        used = []
        for line in p.read_text().splitlines():
            if line.startswith("* features:"):
                used += line.split(":", 1)[1].split()
        tests[p.stem] = used

    passed = None
    if args.run:
        out = subprocess.run(
            ["cargo", "test", "--release", "-p", "spice-acceptance", "--test", "corpus",
             "--", "--include-ignored"],
            cwd=ROOT, capture_output=True, text=True,
        ).stdout
        passed = {m.group(1) for m in re.finditer(r"^test (\S+) \.\.\. ok$", out, re.M)}

    def row(label, names):
        n = len(names)
        on = sum(all(f in enabled for f in tests[t]) for t in names)
        s = f"{label:<36} {n:>5} {on:>8}"
        if passed is not None:
            s += f" {sum(t in passed for t in names):>7}"
        return s

    header = f"{'':<36} {'tests':>5} {'enabled':>8}" + ("  passing" if passed is not None else "")
    print(header)
    by_phase = defaultdict(list)
    for t, used in tests.items():
        by_phase[max((phase_of[f] for f in used), default=0)].append(t)
    for ph in sorted(by_phase):
        title = features["phase"][str(ph)]["title"]
        print(row(f"phase {ph}: {title}"[:36], by_phase[ph]))
    print(row("total", list(tests)))
    print()
    print(header)
    for f in sorted(phase_of, key=lambda f: (phase_of[f], f)):
        users = [t for t, u in tests.items() if f in u]
        mark = "*" if f in enabled else " "
        print(row(f"{mark} p{phase_of[f]} {f}", users))

    missing = {t: [f for f in u if f not in enabled] for t, u in tests.items()}
    waiting = [t for t, m in missing.items() if m]
    if not waiting:
        print("\nEvery corpus test is enabled.")
        return
    earliest = min(max(phase_of[f] for f in missing[t]) for t in waiting)
    candidates = {f for f, p in phase_of.items() if p <= earliest and f not in enabled}
    def score(f):
        alone = sum(missing[t] == [f] for t in waiting)
        users = sum(f in missing[t] for t in waiting)
        return (alone, users)
    best = max(sorted(candidates), key=score)
    alone, users = score(best)
    print(
        f"\nNext: {best} (phase {phase_of[best]}): enables {alone} tests on its own,"
        f" and {users} disabled tests use it."
    )


if __name__ == "__main__":
    sys.exit(main())
