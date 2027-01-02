#!/usr/bin/env python3
"""Generate the corpus references from ngspice and Xyce.

For each netlist tests/golden/corpus/p<N>/<name>.cir this writes
<name>.ngspice.csv and, where Xyce runs the netlist, <name>.xyce.csv, then
rewrites xcheck.csv, which says where the two agree. See README.md for the
file formats and the rules a reference must pass.

Usage: tests/golden/corpus/generate.py [--no-xyce] [name ...]
(default: every netlist). Needs ngspice-47 on PATH; Xyce is used if
`Xyce` is on PATH or XYCE names it. Netlists with Verilog-A models (`.hdl`)
need `openvaf-r` on PATH, or named by OPENVAF. Standard library only.
"""

import argparse
import hashlib
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TOL = tomllib.loads((ROOT / "tests/acceptance/tolerances.toml").read_text())

# The reference run, and a tighter run it must agree with. A netlist whose
# result moves between the two by more than STABLE_FRACTION of the
# tolerance is too sensitive to the solver to make a reference.
NGSPICE_OPTIONS = ".options reltol=1e-7 vntol=1e-10 abstol=1e-12 trtol=1"
# Tighter runs to try in turn, for circuits where ngspice can't finish at
# the first.
NGSPICE_TIGHT = [
    ".options reltol=1e-8 vntol=1e-11 abstol=1e-12 trtol=1",
    ".options reltol=3e-8 vntol=3e-11 abstol=1e-12 trtol=1",
]
STABLE_FRACTION = 0.25
# How far a netlist with Verilog-A models may be from the same circuit
# without them, in units of the tolerance.
TWIN_FRACTION = 0.5
XYCE_OPTIONS = [
    ".options nonlin reltol=1e-6 abstol=1e-15",
    ".options timeint reltol=1e-6 abstol=1e-12",
]

# The ngspice release every reference comes from: the one tests/golden/
# generate.sh requires, so the corpus and the goldens move together.
NGSPICE_VERSION = re.search(
    r"^REQUIRED=(\S+)", (HERE.parent / "generate.sh").read_text(), re.M
).group(1)
MAIN_KINDS = ["op", "dc", "tran", "ac", "noise", "tf", "sens", "pz"]
# ngspice log lines that make a run unusable as a reference.
PROBLEMS = re.compile(r"error|warning|singular|too small|nan\b|timestep", re.I)
STEPPING = {
    "gmin_stepping": re.compile(r"gmin stepping", re.I),
    "source_stepping": re.compile(r"source stepping", re.I),
}


# What would change a Verilog-A model's meaning, and is only a warning to
# OpenVAF: operators and events that it ignores.
VERILOG_A_DENY = ["hidden_state_operator", "unscheduled_event"]


class Reject(Exception):
    """This netlist can't have a reference from this simulator."""


# ---------------------------------------------------------------- netlists


def logical_lines(text):
    """As corpus.rs's logical_lines: statements, lowercased, joined."""
    out = []
    for line in text.splitlines()[1:]:
        t = line.strip()
        if not t or t.startswith("*"):
            continue
        t = t.lower()
        if t.startswith("+") and out:
            out[-1] += " " + t[1:].strip()
            continue
        out.append(t)
    return [" ".join(l.split()) for l in out]


def directive(text, key):
    p = f"* {key}:"
    return [l[len(p):].strip() for l in text.splitlines() if l.startswith(p)]


class Netlist:
    def __init__(self, path):
        self.path = path
        self.read(path.read_text())

    def read(self, text):
        self.name = self.path.stem
        self.text = text
        self.lines = logical_lines(self.text)
        self.features = " ".join(directive(self.text, "features")).split()
        self.vectors = " ".join(directive(self.text, "golden")).split()
        cards = [l.split()[0] for l in self.lines]
        main = [c[1:] for c in cards if c[1:] in MAIN_KINDS]
        if len(main) != 1:
            raise Reject(f"needs exactly one analysis card, has {main}")
        self.kind = main[0]
        self.meas = [l for l in self.lines if l.split()[0] in (".meas", ".measure")]
        self.four = [l for l in self.lines if l.split()[0] in (".four", ".fourier")]
        if self.kind in ("op", "dc", "tran", "ac", "noise", "sens") and not self.vectors:
            raise Reject("no `* golden:` line naming the vectors to record")
        # The Verilog-A files it names (their names keep their case).
        self.hdl = [
            self.path.parent / m.group(1)
            for l in self.text.splitlines()
            if (m := re.match(r"\s*\.hdl\s+[\"']?([^\"']+?)[\"']?\s*$", l, re.I))
        ]

    def kinds(self):
        k = [self.kind]
        if self.meas:
            k.append("meas")
        k += ["four"] * len(self.four)
        return k

    def body(self, drop_cards=()):
        """The netlist's lines without `.end` and without the named cards
        (with their continuation lines)."""
        out, dropping = [], False
        for line in self.text.splitlines():
            s = line.strip().lower()
            if s.startswith("+"):
                if not dropping:
                    out.append(line)
                continue
            first = s.split()[0] if s.split() else ""
            dropping = first in drop_cards
            if first == ".end":
                break
            if not dropping:
                out.append(line)
        return out


def twin(n):
    """The netlist of the same circuit without Verilog-A, for one that has
    it: `twin/<name>.cir` next to it, whose results are recorded alike."""
    path = n.path.parent / "twin" / n.path.name
    if not path.is_file():
        raise Reject(f"a netlist with .hdl needs the same circuit without it in {path}")
    # The directives are the netlist's own.
    t = Netlist.__new__(Netlist)
    title, _, rest = path.read_text().partition("\n")
    t.path = path
    golden = f"* golden: {' '.join(n.vectors)}\n* features: {' '.join(n.features)}\n"
    t.read(f"{title}\n{golden}{rest}")
    if t.hdl:
        raise Reject(f"{path} has .hdl itself")
    if t.kinds() != n.kinds():
        raise Reject(f"{path} runs {t.kinds()}, not {n.kinds()}")
    return t


def all_netlists():
    return sorted(HERE.glob("p*/*.cir"), key=lambda p: p.stem)


# --------------------------------------------------------------- ngspice


def run(cmd, cwd, timeout=600):
    try:
        p = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        raise Reject(f"{cmd[0]} timed out")
    return p.returncode, p.stdout + p.stderr


def parse_wrdata(path, columns):
    """wrdata with wr_singlescale and wr_vecnames: a header, then rows."""
    lines = [l.split() for l in path.read_text().splitlines() if l.strip()]
    if not lines:
        raise Reject("ngspice wrote no data")
    rows = [[float(x) for x in l] for l in lines[1:]]
    if any(len(r) != len(columns) for r in rows):
        raise Reject(f"wrdata gave {len(lines[0])} columns, wanted {len(columns)}")
    return rows


PRINT_LINE = re.compile(r"^\s*(\S+)\s*=\s*([-+0-9.eE]+)(?:\s*,\s*([-+0-9.eE]+))?\s*$")


def parse_prints(log):
    """`name = value` or `name = re,im` lines of `print`."""
    vals = {}
    for line in log.splitlines():
        m = PRINT_LINE.match(line)
        if m:
            re_, im = float(m.group(2)), m.group(3)
            vals[m.group(1).lower()] = (re_, float(im)) if im is not None else re_
    return vals


FOURIER_ROW = re.compile(r"^\s*(\d+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s")


def parse_fourier(log):
    """Each `Fourier analysis for <vec>:` table: {vec: [(k, mag, phase)]}."""
    out, cur = {}, None
    for line in log.splitlines():
        m = re.match(r"\s*Fourier analysis for (\S+):", line)
        if m:
            cur = m.group(1).lower()
            out[cur] = []
            continue
        m = FOURIER_ROW.match(line)
        if m and cur is not None:
            out[cur].append((int(m.group(1)), float(m.group(3)), float(m.group(4))))
    return out


def four_block(tables):
    """Harmonics (and the DC term) of at least 1e-3 of the largest, as
    complex numbers."""
    cols, row = [], []
    for vec, harmonics in tables.items():
        peak = max((h[1] for h in harmonics), default=0.0)
        for k, mag, ph in harmonics:
            if mag < 1e-3 * peak:
                continue
            z = complex(mag * math.cos(math.radians(ph)), mag * math.sin(math.radians(ph)))
            cols += [f"{vec}.h{k}.re", f"{vec}.h{k}.im"]
            row += [z.real, z.imag]
    return {"analysis": "four", "columns": cols, "rows": [row]}


def meas_names(meas_lines):
    return [l.split()[2] for l in meas_lines]


OFF_FLAG = re.compile(r"^([dqjm]\S*\s.*?)\s+off\b", re.I)


# The release of OpenVAF-Reloaded that makes the references: its `openvaf-r` for
# Linux on x86_64. CI installs the same (.github/workflows/ci.yml).
OPENVAF_RELEASE = "v24.0.3mob"
OPENVAF_SHA256 = "360a7662833ba171966e84e936d4f0254815b5f9caf4ab3fde94789a0bf01a01"


def openvaf():
    """The Verilog-A compiler, which has to be that release. (It can't say its
    version.)"""
    exe = os.environ.get("OPENVAF") or shutil.which("openvaf-r")
    if not exe or hashlib.sha256(Path(exe).read_bytes()).hexdigest() != OPENVAF_SHA256:
        sys.exit(
            f"Verilog-A netlists need openvaf-r of OpenVAF-Reloaded {OPENVAF_RELEASE} for Linux"
            " on x86_64, on PATH or named by OPENVAF"
        )
    return exe


def compile_verilog_a(n, work):
    """The .osdi files of n's Verilog-A files, which ngspice loads."""
    out = []
    exe = openvaf() if n.hdl else None
    for va in n.hdl:
        osdi = work / f"{va.stem}.osdi"
        deny = [a for lint in VERILOG_A_DENY for a in ("--deny", lint)]
        code, log = run([exe, *deny, str(va), "-o", str(osdi)], cwd=work)
        if code != 0:
            raise Reject(f"openvaf-r refused {va}:\n{log}")
        out.append(osdi)
    return out


def ngspice(n, options, check_stepping=True, strip_off=False):
    """Run n through ngspice with `options`; returns the blocks. Unless
    `check_stepping` is off, the run must use gmin and source stepping
    exactly when the netlist declares them, except that ngspice-47 always
    steps gmin for an `off` device: main() then checks that the answer is
    the one found with the off flags taken out (`strip_off`)."""
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        data = work / "data.txt"
        ctl = [f"pre_osdi {osdi}" for osdi in compile_verilog_a(n, work)]
        ctl += ["set wr_vecnames", "set wr_singlescale", "option numdgt=15", "run"]
        if n.kind in ("op", "dc", "tran", "ac"):
            ctl.append(f"wrdata {data} {' '.join(n.vectors)}")
        elif n.kind == "noise":
            ctl += ["setplot noise1", f"wrdata {data} {' '.join(n.vectors)}"]
        elif n.kind in ("tf", "pz", "sens"):
            ctl.append("print all")
        ctl.append("echo @@meas")
        for m in n.meas:
            ctl.append(m[1:])  # `.meas tran x ...` -> `meas tran x ...`
        if n.meas:
            ctl.append("print " + " ".join(meas_names(n.meas)))
        ctl.append("echo @@four")
        for f in n.four:
            ctl.append("fourier " + " ".join(f.split()[1:]))
        deck = work / "deck.cir"
        body = n.body(drop_cards=(".meas", ".measure", ".four", ".fourier", ".hdl"))
        if strip_off:
            body = [OFF_FLAG.sub(r"\1", l) for l in body]
        deck.write_text(
            "\n".join(
                body
                + [options, ".control"]
                + ctl
                + [".endc", ".end", ""]
            )
        )
        code, log = run(["ngspice", "-b", str(deck)], cwd=n.path.parent)
        if code != 0:
            raise Reject(f"ngspice failed:\n{log}")
        bad = [
            l
            for l in log.splitlines()
            if PROBLEMS.search(l)
            and not (n.kind == "sens" and sens_noise(l, n.vectors))
            and "init file" not in l.lower()
            and "<<NAN, error" not in l  # unset model parameters in .op listings
            and not l.startswith("GET ERROR")  # .sens probing parameters a model lacks
            and not any(r.search(l) for r in STEPPING.values())
        ]
        if bad:
            raise Reject("ngspice reported problems:\n" + "\n".join(bad))
        for feat, r in STEPPING.items():
            used = bool(r.search(log))
            if (
                check_stepping
                and feat == "gmin_stepping"
                and used
                and "device_off" in n.features
                and feat not in n.features
            ):
                n.off_stepped = True
            elif check_stepping and used != (feat in n.features):
                raise Reject(
                    f"ngspice {'used' if used else 'did not use'} {feat.replace('_', ' ')}"
                    f" but the netlist {'does not declare' if used else 'declares'} {feat}"
                )
        pre, _, post = log.partition("@@meas")
        meas_log, _, four_log = post.partition("@@four")
        blocks = []
        if n.kind in ("op", "dc", "tran", "ac", "noise"):
            blocks.append(main_block(n, data))
        elif n.kind == "tf":
            v = parse_prints(pre)
            names = {"transfer_function": None, "output_impedance": None, "input_impedance": None}
            for k, x in v.items():
                for want in names:
                    if want in k:
                        names[want] = x
            if None in names.values():
                raise Reject(f"no .tf results in the log: {v}")
            if any(re.match(r"\.tf\s+i\s*\(", l, re.I) for l in n.lines):
                # ngspice-47 gives 1e20 for the output impedance of any output
                # current: it computes 1 / MAX(1e-20, i) (tfanal.c), but i is
                # negative for a passive circuit. It is not a reference.
                del names["output_impedance"]
            blocks.append(
                {"analysis": "tf", "columns": list(names), "rows": [list(names.values())]}
            )
        elif n.kind == "pz":
            v = parse_prints(pre)
            cols, row = [], []
            for k in sorted(v, key=pz_key):
                if not re.match(r"(pole|zero)\(\d+\)$", k):
                    continue
                z = v[k] if isinstance(v[k], tuple) else (v[k], 0.0)
                cols += [f"{k}.re", f"{k}.im"]
                row += list(z)
            if not cols:
                raise Reject("no poles or zeros in the log")
            blocks.append({"analysis": "pz", "columns": cols, "rows": [row]})
        elif n.kind == "sens":
            v = parse_prints(pre)
            missing = [x for x in n.vectors if x not in v]
            if missing:
                raise Reject(f"no sensitivity for {missing}")
            blocks.append(
                {"analysis": "sens", "columns": n.vectors, "rows": [[v[x] for x in n.vectors]]}
            )
        if n.meas:
            v = parse_prints(meas_log)
            names = meas_names(n.meas)
            missing = [x for x in names if x not in v]
            if missing:
                raise Reject(f"measurements failed: {missing}\n{meas_log}")
            blocks.append({"analysis": "meas", "columns": names, "rows": [[v[x] for x in names]]})
        if n.four:
            tables = parse_fourier(four_log)
            if not tables:
                raise Reject("no Fourier tables in the log")
            blocks.append(four_block(tables))
        return blocks


def sens_noise(line, recorded):
    """`.sens` perturbs every model parameter, including ones the netlist
    leaves at a default that disables them (diode IKF, IKR, IKP in
    ngspice-47). That warns and gives NaN for those parameters alone, which
    don't matter if they aren't recorded."""
    if "model effect disabled" in line:
        return True
    m = PRINT_LINE.match(line) or re.match(r"^\s*(\S+)\s*=\s*-?nan", line)
    return bool(m) and m.group(1).lower() not in recorded


def pz_key(k):
    m = re.match(r"(\w+)\((\d+)\)", k)
    return (m.group(1), int(m.group(2))) if m else (k, 0)


def main_block(n, data):
    kind = n.kind
    lines = [l.split() for l in data.read_text().splitlines() if l.strip()]
    header = lines[0]
    rows = [[float(x) for x in l] for l in lines[1:]]
    if kind == "op":
        # wrdata repeats a scale column for .op.
        cols = list(n.vectors)
        rows = [r[1:] for r in rows]
    elif kind == "ac":
        cols = [header[0]] + [f"{v}.{p}" for v in n.vectors for p in ("re", "im")]
    else:
        cols = [header[0]] + list(n.vectors)
    if kind == "dc" and not cols[0].endswith("-sweep"):
        raise Reject(f"unexpected .dc scale {cols[0]}")
    if any(len(r) != len(cols) for r in rows):
        raise Reject(f"wrdata gave {len(rows[0])} columns, wanted {cols}")
    return {"analysis": kind, "columns": cols, "rows": rows}


# ------------------------------------------------------------------- Xyce

XYCE_PRINT = {"op": "dc", "dc": "dc", "tran": "tran", "ac": "ac", "noise": "noise"}


def xyce_vector(v, kind):
    """Our vector name as Xyce's .print wants it, one or two columns."""
    if kind == "ac":
        m = re.match(r"([vi])\((.*)\)$", v)
        return [f"{m.group(1)}r({m.group(2)})", f"{m.group(1)}i({m.group(2)})"]
    if kind == "noise":
        return [{"onoise_spectrum": "onoise", "inoise_spectrum": "inoise"}[v]]
    return [v]


# ngspice dialect to Xyce's, line by line: (pattern, replacement).
XYCE_DIALECT = [
    (re.compile(r"^(\s*\.model\s+\S+\s+)csw\b", re.I), r"\1iswitch"),
    (re.compile(r"^(\s*\.model\s+\S+\s+)sw\b", re.I), r"\1vswitch"),
    # BSIM3v3 is level 8 or 49 in ngspice, level 9 in Xyce.
    (re.compile(r"^(\s*\.model\s+\S+\s+[np]mos\b.*\blevel\s*=\s*)(?:8|49)\b", re.I), r"\g<1>9"),
]


B_EXPR = re.compile(r"^(\s*b\S*\s+\S+\s+\S+\s+)([vi])\s*=\s*(?!\{)(.*)$", re.I)


def xyce_dialect(lines):
    out = []
    for line in lines:
        line = B_EXPR.sub(r"\1\2={\3}", line)  # Xyce wants B expressions braced
        if re.match(r"\s*[begf]", line, re.I):
            line = line.replace("^", "**")  # ngspice's power operator
        for pat, rep in XYCE_DIALECT:
            line = pat.sub(rep, line)
        out.append(line)
    return out


def xyce_temperature(n):
    """ngspice's .temp and .options temp= / tnom= as Xyce's device options."""
    opts = []
    for l in n.lines:
        w = l.split()
        if w[0] == ".temp":
            opts.append(f"temp={w[1]}")
        elif w[0] in (".options", ".option"):
            opts += re.findall(r"\b(?:temp|tnom)\s*=\s*\S+", l)
    return [".options device " + " ".join(opts)] if opts else []


def xyce(n, exe, ref):
    """Xyce's blocks for n. `ref` is ngspice's, or None for a netlist only
    Xyce can make a reference for."""
    skip = directive(n.text, "xyce")
    if skip:
        raise Reject(f"netlist says: xyce: {skip[0]}")
    if n.hdl or n.path.parent.name == "twin":
        raise Reject("Xyce comparison not set up for Verilog-A models")
    if n.kind not in XYCE_PRINT or n.four:
        raise Reject(f"Xyce comparison not set up for {n.kinds()}")
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        out = work / "out.csv"
        cols = [c for v in n.vectors for c in xyce_vector(v, n.kind)]
        body = n.body(drop_cards=(".options", ".option", ".meas", ".measure", ".temp"))
        lines = xyce_dialect(body) + XYCE_OPTIONS + xyce_temperature(n)
        lines.append(f".print {XYCE_PRINT[n.kind]} format=csv precision=15 file={out} {' '.join(cols)}")
        if n.meas:
            lines += [m for m in n.meas]
        deck = work / "deck.cir"
        deck.write_text("\n".join(lines + [".end", ""]))
        code, log = run([exe, str(deck)], cwd=n.path.parent)
        if code != 0 or not out.is_file():
            raise Reject(f"Xyce failed:\n{log[-3000:]}")
        rows = []
        text = out.read_text().splitlines()
        header = [h.strip().lower() for h in text[0].split(",")]
        for l in text[1:]:
            if l.strip() and not l.startswith("End"):
                rows.append([float(x) for x in l.split(",")])
        blocks = []
        if n.kind == "op":
            blocks.append({"analysis": "op", "columns": list(n.vectors), "rows": [rows[0][-len(cols):]]})
        else:
            # Xyce's first column(s) are its scale (and an index for dc).
            scale_name = {"tran": "time", "ac": "frequency", "noise": "frequency"}.get(n.kind)
            if n.kind == "dc":
                # Xyce doesn't print the sweep value: take the swept points
                # from ngspice, which steps the same card the same way.
                if ref is None:
                    raise Reject("a .dc reference from Xyce alone has no sweep values")
                scale_name = ref[0]["columns"][0]
                scale = [r[0] for r in ref[0]["rows"]]
                if len(scale) != len(rows):
                    raise Reject(f"Xyce gave {len(rows)} sweep points, ngspice {len(scale)}")
            else:
                scale = [r[0] for r in rows]
            vals = [r[-len(cols):] for r in rows]
            if n.kind == "noise":
                # Xyce prints noise power densities (V^2/Hz), ngspice their roots.
                vals = [[math.sqrt(x) for x in v] for v in vals]
            if n.kind == "ac":
                names = [f"{v}.{p}" for v in n.vectors for p in ("re", "im")]
            else:
                names = list(n.vectors)
            blocks.append(
                {
                    "analysis": n.kind,
                    "columns": [scale_name] + names,
                    "rows": [[s] + v for s, v in zip(scale, vals)],
                }
            )
        if n.meas:
            mt = sorted(work.glob("deck.cir.m[tas]0"))
            if not mt:
                raise Reject("Xyce wrote no measurements")
            vals = {}
            for l in mt[0].read_text().splitlines():
                m = re.match(r"\s*(\S+)\s*=\s*(\S+)", l)
                if m:
                    vals[m.group(1).lower()] = float(m.group(2))
            names = meas_names(n.meas)
            if any(x not in vals for x in names):
                raise Reject(f"Xyce measurements failed: {vals}")
            blocks.append({"analysis": "meas", "columns": names, "rows": [[vals[x] for x in names]]})
        return blocks


# ------------------------------------------------------------- comparison


def bounds(kind, col):
    if kind in ("op", "dc"):
        return TOL["dc"]["rel"], TOL["dc"]["abs_i" if col.startswith("i(") else "abs_v"]
    if kind in ("ac", "tran"):
        return TOL[kind]["rel"], TOL[kind]["abs"]
    k = TOL["corpus"][kind]
    return k["rel"], k["abs"]


def interp(xs, ys, x):
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    if xs[hi] == xs[lo]:
        return ys[hi]
    w = (x - xs[lo]) / (xs[hi] - xs[lo])
    return ys[lo] + w * (ys[hi] - ys[lo])


def worst(actual, expected):
    """The largest error between two blocks of the same kind, in units of
    the tolerance (1.0 = at the limit), with where it is. A mismatch the
    comparator would reject outright (scale, shape) is infinity."""
    kind = expected["analysis"]
    ac, ec = actual["columns"], expected["columns"]
    erows, arows = expected["rows"], actual["rows"]
    if kind == "pz":
        return pz_worst(actual, expected)
    first = 0 if kind in ("op", "tf", "sens", "meas", "four") else 1
    acol = {c: [r[i] for r in arows] for i, c in enumerate(ac)}
    if any(c not in acol for c in ec):
        return math.inf, f"missing {[c for c in ec if c not in acol]}"
    if kind == "tran":
        t = acol["time"]
        sample = lambda c: [interp(t, acol[c], r[0]) for r in erows]
    else:
        if len(arows) != len(erows):
            return math.inf, f"{len(arows)} rows vs {len(erows)}"
        if first and any(
            abs(a[0] - e[0]) > 1e-9 * max(abs(x[0]) for x in erows) for a, e in zip(arows, erows)
        ):
            return math.inf, "scale differs"
        sample = lambda c: acol[c]
    w, where = 0.0, ""
    i = first
    while i < len(ec):
        name = ec[i]
        if name.endswith(".re"):
            base = name[:-3]
            rel, ab = bounds(kind, base)
            re_, im_ = sample(name), sample(base + ".im")
            for k, r in enumerate(erows):
                mag = math.hypot(r[i], r[i + 1])
                e = math.hypot(re_[k] - r[i], im_[k] - r[i + 1]) / (ab + rel * mag)
                if e > w:
                    w, where = e, f"{base} at row {k}"
            i += 2
            continue
        rel, ab = bounds(kind, name)
        got = sample(name)
        full = max(abs(r[i]) for r in erows)
        for k, r in enumerate(erows):
            scale = full if kind == "tran" else abs(r[i])
            e = abs(got[k] - r[i]) / (ab + rel * scale)
            if e > w:
                w, where = e, f"{name} at row {k}"
        i += 1
    return w, where


def pz_worst(actual, expected):
    rel, ab = bounds("pz", "")

    def roots(b, prefix):
        cols, row = b["columns"], b["rows"][0]
        return sorted(
            (row[i], row[i + 1])
            for i, c in enumerate(cols)
            if c.startswith(prefix + "(") and c.endswith(".re")
        )

    w, where = 0.0, ""
    for p in ("pole", "zero"):
        a, e = roots(actual, p), roots(expected, p)
        if len(a) != len(e):
            return math.inf, f"{len(a)} {p}s vs {len(e)}"
        for k, (x, y) in enumerate(zip(a, e)):
            err = math.hypot(x[0] - y[0], x[1] - y[1]) / (ab + rel * math.hypot(*y))
            if err > w:
                w, where = err, f"{p} {k}"
    return w, where


def blocks_worst(actual, expected):
    w, where = 0.0, ""
    for a, e in zip(actual, expected):
        x, at = worst(a, e)
        if x > w:
            w, where = x, f"{e['analysis']}: {at}"
    return w, where


# ----------------------------------------------------------------- output


def fmt(x):
    s = f"{x:.15e}"
    mant, exp = s.split("e")
    return f"{mant}e{int(exp):+03d}"


def write_reference(path, blocks):
    out = []
    for b in blocks:
        out.append(f"# analysis: {b['analysis']}")
        out.append(",".join(b["columns"]))
        out += [",".join(fmt(x) for x in r) for r in b["rows"]]
        out.append("")
    path.write_text("\n".join(out))


def read_reference(path):
    blocks = []
    for line in path.read_text().splitlines():
        if line.startswith("# analysis:"):
            blocks.append({"analysis": line.split(":", 1)[1].strip(), "columns": None, "rows": []})
        elif line.strip():
            if blocks[-1]["columns"] is None:
                blocks[-1]["columns"] = line.split(",")
            else:
                blocks[-1]["rows"].append([float(x) for x in line.split(",")])
    return blocks


def xcheck_row(n):
    ng, xy = n.path.with_suffix(".ngspice.csv"), n.path.with_suffix(".xyce.csv")
    if ng.is_file() and xy.is_file():
        w, where = blocks_worst(read_reference(xy), read_reference(ng))
        status = "agree" if w <= 1.0 else "disagree"
        return [n.name, n.path.parent.name, status, f"{w:.3g}", where]
    if ng.is_file():
        why = directive(n.text, "xyce") or (["Verilog-A"] if n.hdl else [])
        return [n.name, n.path.parent.name, "ngspice-only", "", why[0] if why else ""]
    if xy.is_file():
        why = directive(n.text, "ngspice")
        return [n.name, n.path.parent.name, "xyce-only", "", why[0] if why else ""]
    return [n.name, n.path.parent.name, "none", "", ""]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--no-xyce", action="store_true")
    args = ap.parse_args()
    if not shutil.which("ngspice"):
        sys.exit("ngspice not found")
    v = subprocess.run(["ngspice", "-v"], capture_output=True, text=True).stdout
    version = next((l.strip(" *") for l in v.splitlines() if "ngspice-" in l), "ngspice")
    found = re.search(r"ngspice-[0-9.]*", version)
    if not found or found.group(0) != NGSPICE_VERSION:
        sys.exit(
            f"generate.py needs {NGSPICE_VERSION}, found {found.group(0) if found else 'an unknown version'}"
            " (see tests/golden/build-ngspice.sh)"
        )
    xyce_exe = None if args.no_xyce else (os.environ.get("XYCE") or shutil.which("Xyce"))
    paths = all_netlists()
    if args.names:
        paths = [p for p in paths if p.stem in args.names]
        missing = set(args.names) - {p.stem for p in paths}
        if missing:
            sys.exit(f"no corpus netlists {sorted(missing)}")
    failed = []
    for p in paths:
        try:
            n = Netlist(p)
        except Reject as e:
            failed.append(p.stem)
            print(f"{p.stem}: REJECTED: {e}", file=sys.stderr)
            continue
        skip = directive(n.text, "ngspice")
        try:
            same = twin(n) if n.hdl else None
        except Reject as e:
            failed.append(p.stem)
            print(f"{p.stem}: REJECTED: {e}", file=sys.stderr)
            continue
        if skip and re.match(r"twin\b", skip[0]):
            # ngspice gives the answer only for the twin.
            if same is None:
                failed.append(p.stem)
                print(f"{p.stem}: REJECTED: `ngspice: twin` without .hdl", file=sys.stderr)
                continue
            n, same, skip = same, None, []
        if skip:
            # ngspice can't give this netlist's answer: Xyce alone, or nothing.
            p.with_suffix(".ngspice.csv").unlink(missing_ok=True)
            reason = re.sub(r"^skip\s*,\s*", "", skip[0])
            ref, msg = None, f"ngspice skipped ({reason})"
            if not xyce_exe:
                print(f"{p.stem}: {msg}; needs Xyce, left as it was")
                continue
            try:
                write_reference(p.with_suffix(".xyce.csv"), xyce(n, xyce_exe, None))
                print(f"{p.stem}: {msg}, xyce ok")
            except Reject as e:
                failed.append(p.stem)
                print(f"{p.stem}: REJECTED: {msg}, and Xyce failed: {e}", file=sys.stderr)
            continue
        try:
            ref = ngspice(n, NGSPICE_OPTIONS)
            tight, why = None, ""
            for opts in NGSPICE_TIGHT:
                try:
                    tight = ngspice(n, opts, check_stepping=False)
                    break
                except Reject as e:
                    why = str(e).splitlines()[-1]
            if tight is None:
                raise Reject(f"no tighter ngspice run finishes: {why}")
            w, where = blocks_worst(tight, ref)
            if w > STABLE_FRACTION:
                raise Reject(
                    f"unstable: a tighter ngspice run moves {where} by {w:.3g} of the tolerance"
                )
            msg = f"ngspice ok (stability {w:.2g})"
            if getattr(n, "off_stepped", False):
                # The off flags only seed the first guess here: the answer
                # must be the one ngspice finds without them, unstepped.
                plain = ngspice(n, NGSPICE_OPTIONS, check_stepping=False, strip_off=True)
                w, where = blocks_worst(plain, ref)
                if w > STABLE_FRACTION:
                    raise Reject(
                        f"off picks the answer: without the off flags {where} moves by {w:.3g}"
                        " of the tolerance, and ngspice-47 reaches it only by gmin stepping"
                    )
                msg += f", off-free run agrees ({w:.2g}) though ngspice-47 stepped gmin for off"
            if same is not None:
                # The same circuit without Verilog-A must give the same
                # answer: ngspice loads what the compiler made of the model,
                # so only this can show that the compiler is right.
                w, where = blocks_worst(ngspice(same, NGSPICE_OPTIONS), ref)
                if w > TWIN_FRACTION:
                    raise Reject(
                        f"its twin without Verilog-A differs at {where} by {w:.3g} of the tolerance"
                    )
                msg += f", twin agrees ({w:.2g})"
            write_reference(p.with_suffix(".ngspice.csv"), ref)
        except Reject as e:
            failed.append(p.stem)
            print(f"{p.stem}: REJECTED: {e}", file=sys.stderr)
            p.with_suffix(".ngspice.csv").unlink(missing_ok=True)
            continue
        xy = p.with_suffix(".xyce.csv")
        if xyce_exe:
            try:
                blocks = xyce(n, xyce_exe, ref)
                write_reference(xy, blocks)
                w, where = blocks_worst(blocks, ref)
                msg += f", xyce {'agrees' if w <= 1 else 'DISAGREES'} ({w:.3g}{', ' + where if w > 1 else ''})"
            except Reject as e:
                xy.unlink(missing_ok=True)
                msg += f", xyce skipped: {str(e).splitlines()[0]}"
        print(f"{p.stem}: {msg}")
    rows = [["name", "phase", "status", "worst", "where"]]
    for p in all_netlists():
        try:
            rows.append(xcheck_row(Netlist(p)))
        except Reject:
            rows.append([p.stem, p.parent.name, "none", "", ""])
    (HERE / "xcheck.csv").write_text("\n".join(",".join(r) for r in rows) + "\n")
    lines = [version, NGSPICE_OPTIONS]
    if xyce_exe:
        xv = subprocess.run([xyce_exe, "-v"], capture_output=True, text=True).stdout.strip()
        lines += [xv] + XYCE_OPTIONS
    else:
        # The Xyce references are still from the run before.
        old = (HERE / "VERSIONS").read_text().splitlines()
        lines += [l for l in old if l.startswith("Xyce ") or l in XYCE_OPTIONS]
    if any(p.parent.name == "p9" for p in all_netlists()):
        openvaf()
        lines.append(f"OpenVAF-Reloaded {OPENVAF_RELEASE}")
    (HERE / "VERSIONS").write_text("\n".join(lines) + "\n")
    if failed:
        sys.exit(f"{len(failed)} rejected: {' '.join(failed)}")


if __name__ == "__main__":
    main()
