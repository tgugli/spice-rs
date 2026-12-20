#!/usr/bin/env python3
"""Runtime and peak-memory comparison of spice-rs against ngspice.

Generates scaled benchmark circuits, runs each one through spice-rs and
through ngspice in several configurations, and writes a Markdown report and
the raw measurements as JSON.

Every run is a separate process, started by the small spice-measure
launcher (crates/bench), timed from spawn to exit (wall clock) and measured
with wait4(2): user + system CPU time and peak resident set size
(ru_maxrss). The launcher matters: Linux carries the high-water mark across
exec, so a child spawned straight from Python would report at least the
interpreter's size. Both simulators therefore pay their own start-up, parsing and
output costs, as a user running them would. The `startup` case (the
tests/netlists/dc_divider.cir netlist) shows that fixed cost on its own.

A benchmark number for a wrong answer is worse than no number, so a failed
run is reported as a failure, never as a time, and every case is checked once
(untimed) against ngspice: the last point of every signal spice-rs prints
must agree with ngspice run at the tight tolerances used for tests/golden.
This is a sanity check that the circuits are being solved, not the
acceptance test; a mismatch is flagged in the report.

Usage:
    bench/bench.py [--quick | --large] [--repeat N] [--filter SUBSTR]
                   [--spice-rs PATH] [--out DIR]

Standard library only; Linux or macOS (wait4). Needs ngspice on PATH
(Ubuntu: `apt install ngspice`).
"""

import argparse
import datetime
import json
import math
import os
import platform
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The tolerances tests/golden/generate.sh gives ngspice.
TIGHT = "reltol=1e-6 vntol=1e-9 abstol=1e-15 trtol=1"

# Simulator configurations, in report column order. `options` is appended to
# the deck as an `.options` card (ngspice only).
CONFIGS = [
    {"id": "spice-rs", "label": "spice-rs", "sim": "spice-rs"},
    {"id": "ng-sparse", "label": "ngspice (default)", "sim": "ngspice", "options": ""},
    {"id": "ng-klu", "label": "ngspice KLU", "sim": "ngspice", "options": "klu"},
    {
        "id": "ng-klu-tight",
        "label": "ngspice KLU, golden tolerances",
        "sim": "ngspice",
        "options": "klu " + TIGHT,
    },
]
REFERENCE = "ng-klu-tight"  # the configuration the sanity check compares with

DIODE_MODEL = ".model dmod D(IS=1e-14 N=1.05 RS=0.5)"


# ---------------------------------------------------------------- circuits
#
# Each generator returns (deck, nodes, elements). Decks use only what the
# spice-rs parser supports and carry no .options card, so both simulators
# read the same text.


def op_resistor_grid(n):
    """N x N mesh of 1k resistors, driven at one corner, loaded at the other:
    a large sparse linear system (one LU)."""
    lines = [f"{n}x{n} resistor mesh", "V1 in 0 DC 1", "Rin in g0_0 100"]
    for i in range(n):
        for j in range(n):
            if j + 1 < n:
                lines.append(f"Rh{i}_{j} g{i}_{j} g{i}_{j + 1} 1k")
            if i + 1 < n:
                lines.append(f"Rv{i}_{j} g{i}_{j} g{i + 1}_{j} 1k")
    lines.append(f"Rload g{n - 1}_{n - 1} 0 1k")
    lines += [".op", ".end"]
    return lines, n * n + 1, len(lines) - 3


def op_diode_chain(n):
    """Resistor chain with every node clamped to ground by a diode: N coupled
    nonlinear devices solved by Newton-Raphson."""
    lines = [f"{n}-stage diode clamp chain", "V1 n0 0 DC 5", DIODE_MODEL]
    for k in range(1, n + 1):
        lines.append(f"R{k} n{k - 1} n{k} {100 + k % 7 * 50}")
        lines.append(f"D{k} n{k} 0 dmod")
    lines += [".op", ".end"]
    # Each diode's RS adds an internal node.
    return lines, 2 * n + 1, 2 * n + 1


def tran_rc_ladder(n):
    """RC transmission-line ladder driven by a pulse train: a linear
    transient with many time points."""
    lines = [f"{n}-section RC ladder", "V1 n0 0 PULSE(0 1 0 1u 1u 0.2m 0.5m)"]
    for k in range(1, n + 1):
        lines.append(f"R{k} n{k - 1} n{k} 10")
        lines.append(f"C{k} n{k} 0 1n")
    lines += [".tran 1u 1m", ".end"]
    return lines, n + 1, 2 * n + 1


def tran_rectifiers(n):
    """N half-wave rectifiers with RC loads on one sine source: a nonlinear
    transient with sharp diode turn-on edges."""
    lines = [f"{n} half-wave rectifiers", "V1 in 0 SIN(0 5 1k)", DIODE_MODEL]
    for k in range(1, n + 1):
        lines.append(f"Rs{k} in a{k} {10 + k % 5}")
        lines.append(f"D{k} a{k} o{k} dmod")
        lines.append(f"C{k} o{k} 0 {1 + k % 3}u")
        lines.append(f"RL{k} o{k} 0 {1000 + 100 * (k % 11)}")
    lines += [".tran 10u 5m", ".end"]
    return lines, 3 * n + 1, 4 * n + 1


def ac_lc_ladder(n):
    """Lossy LC ladder filter swept from 1 kHz to 1 GHz: one complex solve
    per frequency point."""
    lines = [f"{n}-section LC ladder", "V1 in 0 AC 1", "Rs in n0 50"]
    for k in range(1, n + 1):
        lines.append(f"L{k} n{k - 1} n{k} 1u")
        lines.append(f"C{k} n{k} 0 400p")
        lines.append(f"Rp{k} n{k} 0 100k")
    lines.append(f"RL n{n} 0 50")
    lines += [".ac dec 20 1k 1g", ".end"]
    return lines, n + 2, 3 * n + 3


FAMILIES = {
    # name: (generator, quick sizes, default sizes, large sizes)
    "op_resistor_grid": (op_resistor_grid, [10, 30], [10, 30, 100], [10, 30, 100, 200]),
    "op_diode_chain": (op_diode_chain, [10, 100], [10, 100, 1000], [10, 100, 1000, 5000]),
    "tran_rc_ladder": (tran_rc_ladder, [10, 100], [10, 100, 1000], [10, 100, 1000, 3000]),
    "tran_rectifiers": (tran_rectifiers, [1, 10], [1, 10, 100], [1, 10, 100, 300]),
    "ac_lc_ladder": (ac_lc_ladder, [10, 100], [10, 100, 1000], [10, 100, 1000, 5000]),
}


def startup_case():
    src = ROOT / "tests/netlists/dc_divider.cir"
    lines = src.read_text().splitlines()
    return lines, None, None


# ---------------------------------------------------------------- running


def with_options(lines, options):
    """The deck with an `.options` card added before `.end`."""
    if not options:
        return list(lines)
    out = [l for l in lines if l.strip().lower() != ".end"]
    return out + [f".options {options}", ".end"]


def measure(argv, stdout_path, timeout, args):
    """Run argv once under spice-measure. Returns a dict with wall time, CPU
    time and peak RSS, or with `error` set if it failed or timed out."""
    report = stdout_path + ".measure.json"
    cmd = [args.measure, "--timeout", str(timeout), "--report", report, "--"] + argv
    with open(stdout_path, "wb") as out, open(stdout_path + ".err", "wb") as err:
        subprocess.run(cmd, stdout=out, stderr=err, stdin=subprocess.DEVNULL, check=True)
    m = json.loads(Path(report).read_text())
    result = {"wall": m["wall"], "cpu": m["user"] + m["sys"], "rss": m["maxrss_bytes"]}
    if m["timed_out"]:
        result["error"] = f"timed out after {timeout:.0f} s"
    elif m["exit"] != 0:
        msg = Path(stdout_path + ".err").read_text(errors="replace").strip()
        how = f"exit {m['exit']}" if m["exit"] is not None else f"signal {m['signal']}"
        result["error"] = f"{how}: {msg.splitlines()[-1] if msg else ''}"
    return result


NG_FAIL = re.compile(r"(simulation\(s\) aborted|singular matrix|timestep too small|"
                     r"no convergence|error)", re.I)


def ngspice_failure(stdout_path):
    """ngspice can exit 0 after a failed analysis, so its output is checked."""
    text = Path(stdout_path).read_text(errors="replace")
    text += Path(stdout_path + ".err").read_text(errors="replace")
    for line in text.splitlines():
        if NG_FAIL.search(line) and "warning" not in line.lower():
            return line.strip()
    return None


def ngspice_rows(stdout_path):
    m = re.search(r"No\. of Data Rows\s*:\s*(\d+)", Path(stdout_path).read_text(errors="replace"))
    return int(m.group(1)) if m else None


def run_config(cfg, lines, work, name, args):
    """Time one case in one configuration: one warm-up run, then repeats."""
    deck = work / f"{name}.{cfg['id']}.cir"
    out = str(work / f"{name}.{cfg['id']}.out")
    if cfg["sim"] == "spice-rs":
        deck.write_text("\n".join(lines) + "\n")
        argv = [args.spice_rs, str(deck)]
    else:
        deck.write_text("\n".join(with_options(lines, cfg["options"])) + "\n")
        argv = ["ngspice", "-b", "-r", str(work / f"{name}.{cfg['id']}.raw"), str(deck)]

    runs = []
    first = measure(argv, out, args.timeout, args)  # warm-up: page cache, CPU clocks
    if "error" not in first and cfg["sim"] == "ngspice":
        if (why := ngspice_failure(out)):
            first["error"] = why
    if "error" in first:
        return {"error": first["error"]}
    rows = ngspice_rows(out) if cfg["sim"] == "ngspice" else None
    # Keep long cases affordable: aim for about `budget` seconds per cell.
    repeat = max(1, min(args.repeat, math.ceil(args.budget / max(first["wall"], 1e-3))))
    for _ in range(repeat):
        r = measure(argv, out, args.timeout, args)
        if "error" in r:
            return {"error": r["error"]}
        runs.append(r)
    walls = [r["wall"] for r in runs]
    return {
        "runs": len(runs),
        "wall_median": statistics.median(walls),
        "wall_min": min(walls),
        "wall_max": max(walls),
        "cpu_median": statistics.median(r["cpu"] for r in runs),
        "rss_max": max(r["rss"] for r in runs),
        "ngspice_rows": rows,
    }


# ---------------------------------------------------------------- sanity check


def last_point_spice_rs(csv_text):
    """{signal: value} at the last row of spice-rs CSV output; AC signals
    become complex. Also returns the number of data rows."""
    rows = [r for r in csv_text.strip().splitlines() if r]
    header, last = rows[0].split(","), rows[-1].split(",")
    vals = dict(zip(header, map(float, last)))
    out = {}
    for k, v in vals.items():
        if k.endswith(".re"):
            out[k[:-3]] = complex(v, vals[k[:-3] + ".im"])
        elif not k.endswith(".im"):
            out[k] = v
    return out, len(rows) - 1


def last_point_raw(raw_text):
    """{signal: value} at the last point of an ngspice ASCII raw file, and the
    number of points."""
    lines = raw_text.splitlines()
    names, i = [], 0
    while not lines[i].startswith("Variables:"):
        i += 1
    i += 1
    while not lines[i].startswith("Values:"):
        names.append(lines[i].split()[1].lower())
        i += 1
    values = [l.split()[-1] for l in lines[i + 1:] if l.strip()]
    points = len(values) // len(names)
    last = values[-len(names):]

    def num(s):
        if "," in s:
            re_, im = s.split(",")
            return complex(float(re_), float(im))
        return float(s)

    return dict(zip(names, map(num, last))), points


def compare(ours, ref):
    """Worst disagreement over the signals both report, as a multiple of the
    allowed error: |a - b| <= 1e-3 |b| + 1e-6 * (largest |b| of that kind).
    Loose on purpose: it catches an unsolved or wrong circuit, not small
    accuracy differences (tests/acceptance does that)."""
    common = [k for k in ours if k in ref and k not in ("time", "frequency")]
    if not common:
        return None, "no signals in common"
    scale = {}
    for k in common:
        kind = k[0]
        scale[kind] = max(scale.get(kind, 0.0), abs(ref[k]))
    worst, where = 0.0, None
    for k in common:
        allowed = 1e-3 * abs(ref[k]) + 1e-6 * scale[k[0]] + 1e-15
        err = abs(ours[k] - ref[k]) / allowed
        if err > worst:
            worst, where = err, k
    return worst, where


def sanity_check(lines, work, name, args):
    """Run both simulators once, untimed, and compare their last points."""
    deck = work / f"{name}.check.cir"
    deck.write_text("\n".join(lines) + "\n")
    p = subprocess.run([args.spice_rs, str(deck)], capture_output=True, text=True,
                       timeout=args.timeout)
    if p.returncode != 0:
        return {"ok": False, "detail": "spice-rs failed: " + p.stderr.strip()}
    ours, our_points = last_point_spice_rs(p.stdout)

    raw = work / f"{name}.check.raw"
    body = [l for l in lines if l.strip().lower() != ".end"]
    body += [f".options klu {TIGHT}", ".control", "set filetype=ascii", "run",
             f"write {raw}", ".endc", ".end"]
    ngdeck = work / f"{name}.check-ng.cir"
    ngdeck.write_text("\n".join(body) + "\n")
    subprocess.run(["ngspice", "-b", str(ngdeck)], capture_output=True, timeout=args.timeout)
    if not raw.exists():
        return {"ok": False, "detail": "ngspice wrote no result"}
    ref, ref_points = last_point_raw(raw.read_text())
    worst, where = compare(ours, ref)
    if worst is None:
        return {"ok": False, "detail": where}
    return {
        "ok": worst <= 1.0,
        "worst": worst,
        "worst_signal": where,
        "spice_rs_points": our_points,
        "reference_points": ref_points,
        "detail": "" if worst <= 1.0 else
        f"{where}: spice-rs {ours[where]} vs ngspice {ref[where]}",
    }


# ---------------------------------------------------------------- report


def environment(args):
    def cmd(*a):
        try:
            return subprocess.run(a, capture_output=True, text=True, cwd=ROOT).stdout.strip()
        except OSError:
            return "?"

    cpu = platform.processor() or "?"
    try:
        for l in Path("/proc/cpuinfo").read_text().splitlines():
            if l.startswith("model name"):
                cpu = l.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    ng = cmd("ngspice", "--version")
    ng = next((l.strip("* ") for l in ng.splitlines() if "ngspice-" in l), ng)
    return {
        "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "commit": cmd("git", "rev-parse", "--short", "HEAD"),
        "dirty": bool(cmd("git", "status", "--porcelain", "--untracked-files=no")),
        "spice_rs": args.spice_rs,
        "rustc": cmd("rustc", "--version"),
        "ngspice": ng,
        "cpu": cpu,
        "cores": os.cpu_count(),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
    }


def fmt_time(s):
    if s is None:
        return "—"
    if s < 1:
        return f"{s * 1000:.0f} ms" if s >= 0.01 else f"{s * 1000:.1f} ms"
    return f"{s:.2f} s"


def fmt_mib(b):
    return f"{b / 2**20:.1f}"


def cell(r, key, fmt):
    if r is None:
        return "—"
    if "error" in r:
        return "FAILED"
    return fmt(r[key])


def ratio(a, b):
    if not a or not b or "error" in a or "error" in b:
        return "—"
    x = a["wall_median"] / b["wall_median"]
    return f"{x:.2f}×"


def report(env, results, args):
    ids = [c["id"] for c in CONFIGS]
    labels = {c["id"]: c["label"] for c in CONFIGS}
    out = ["# spice-rs vs ngspice: runtime and memory", ""]
    out += [
        f"- Date: {env['date']}; spice-rs commit `{env['commit']}`"
        + (" (uncommitted changes)" if env["dirty"] else ""),
        f"- {env['ngspice']}; {env['rustc']}",
        f"- {env['cpu']}, {env['cores']} cores; {env['os']}",
        f"- Median of up to {args.repeat} runs after one warm-up run "
        f"(fewer for cases over {args.budget:.0f} s); every run is a fresh process.",
        "- Time is wall clock, spawn to exit. Memory is peak resident set size (MiB) "
        "from wait4(2); a do-nothing process (`true`) measures "
        f"{fmt_mib(env['floor_rss'])} MiB this way, so that is the floor.",
        "- ngspice (default) uses its default solver (Sparse 1.3) and tolerances "
        "(reltol=1e-3). \"golden tolerances\" are the ones tests/golden was generated "
        f"with: `{TIGHT}`.",
        "",
        "## Runtime",
        "",
        "| case | nodes | " + " | ".join(labels[i] for i in ids)
        + " | spice-rs ÷ ngspice KLU | spice-rs ÷ KLU golden tol. |",
        "|---|---:|" + "---:|" * len(ids) + "---:|---:|",
    ]
    for r in results:
        c = r["configs"]
        out.append(
            f"| {r['name']} | {r['nodes'] or '—'} | "
            + " | ".join(cell(c.get(i), "wall_median", fmt_time) for i in ids)
            + f" | {ratio(c.get('spice-rs'), c.get('ng-klu'))}"
            + f" | {ratio(c.get('spice-rs'), c.get('ng-klu-tight'))} |"
        )
    out += [
        "",
        "## Peak memory (MiB)",
        "",
        "| case | " + " | ".join(labels[i] for i in ids) + " |",
        "|---|" + "---:|" * len(ids),
    ]
    for r in results:
        c = r["configs"]
        out.append(f"| {r['name']} | "
                   + " | ".join(cell(c.get(i), "rss_max", fmt_mib) for i in ids) + " |")

    tran = [r for r in results if r["name"].startswith("tran")]
    if tran:
        out += [
            "",
            "## Transient time points",
            "",
            "Accepted time points written by each simulator (spice-rs CSV rows; ngspice "
            "raw-file rows).",
            "",
            "| case | spice-rs | ngspice (default) | ngspice KLU, golden tolerances |",
            "|---|---:|---:|---:|",
        ]
        for r in tran:
            chk, c = r.get("check", {}), r["configs"]
            ng = c.get("ng-sparse") or {}
            tight = c.get("ng-klu-tight") or {}
            out.append(f"| {r['name']} | {chk.get('spice_rs_points', '—')} | "
                       f"{ng.get('ngspice_rows', '—')} | {tight.get('ngspice_rows', '—')} |")

    out += ["", "## Sanity check against ngspice", ""]
    bad = [r for r in results if not r.get("check", {}).get("ok", False)]
    failed = [(r["name"], i, r["configs"][i]["error"]) for r in results
              for i in ids if i in r["configs"] and "error" in r["configs"][i]]
    if not bad:
        out.append("Every case's last point agrees with ngspice (golden tolerances) within "
                   "1e-3 relative, 1e-6 of full scale.")
    for r in bad:
        out.append(f"- **{r['name']}: MISMATCH** — {r.get('check', {}).get('detail', 'not checked')}")
    if failed:
        out += ["", "## Failed runs", ""]
        out += [f"- {n}, {labels[i]}: {e}" for n, i, e in failed]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    size = ap.add_mutually_exclusive_group()
    size.add_argument("--quick", action="store_true", help="small sizes only")
    size.add_argument("--large", action="store_true", help="add a larger size per family")
    ap.add_argument("--repeat", type=int, default=5, help="timed runs per cell (default 5)")
    ap.add_argument("--budget", type=float, default=20.0,
                    help="seconds of timed runs to aim for per cell (default 20)")
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds per run")
    ap.add_argument("--filter", default="", help="only cases whose name contains this")
    ap.add_argument("--spice-rs", help="spice-rs binary (default: build target/release)")
    ap.add_argument("--out", default=str(ROOT / "bench/results"), help="report directory")
    args = ap.parse_args()

    if not shutil.which("ngspice"):
        sys.exit("ngspice not found on PATH (Ubuntu: apt install ngspice)")
    subprocess.run(["cargo", "build", "--release", "--locked", "-p", "spice-bench"]
                   + ([] if args.spice_rs else ["-p", "spice-cli"]), cwd=ROOT, check=True)
    args.measure = str(ROOT / "target/release/spice-measure")
    if not args.spice_rs:
        args.spice_rs = str(ROOT / "target/release/spice-rs")

    cases = [("startup", startup_case())]
    for fam, (gen, quick, default, large) in FAMILIES.items():
        for n in quick if args.quick else large if args.large else default:
            cases.append((f"{fam}_{n}", gen(n)))
    cases = [c for c in cases if args.filter in c[0]]

    env = environment(args)
    with tempfile.TemporaryDirectory(prefix="spice-bench-") as tmp:
        floor = [measure(["true"], str(Path(tmp) / "true"), 10, args) for _ in range(5)]
    env["floor_rss"] = max(r["rss"] for r in floor)
    results = []
    with tempfile.TemporaryDirectory(prefix="spice-bench-") as tmp:
        work = Path(tmp)
        for name, (lines, nodes, elements) in cases:
            print(f"== {name}", flush=True)
            entry = {"name": name, "nodes": nodes, "elements": elements, "configs": {}}
            entry["check"] = sanity_check(lines, work, name, args)
            if not entry["check"]["ok"]:
                print(f"   sanity check: {entry['check']['detail']}", flush=True)
            for cfg in CONFIGS:
                r = run_config(cfg, lines, work, name, args)
                entry["configs"][cfg["id"]] = r
                shown = r.get("error") or (f"{fmt_time(r['wall_median'])}, "
                                           f"{fmt_mib(r['rss_max'])} MiB")
                print(f"   {cfg['label']:32} {shown}", flush=True)
            results.append(entry)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d")
    (out / f"{stamp}.json").write_text(json.dumps({"env": env, "results": results}, indent=1))
    (out / f"{stamp}.md").write_text(report(env, results, args))
    print(f"\nwrote {out / (stamp + '.md')}")


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    main()
