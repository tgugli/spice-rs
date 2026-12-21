#!/usr/bin/env bash
# Regenerate tests/golden/*.csv from tests/netlists/*.cir with ngspice.
#
# Each netlist names the vectors to record on a "* golden: ..." line and has
# exactly one analysis card (.op, .dc, .tran or .ac). The netlist is run unchanged
# except for tighter solver tolerances, so the reference is more accurate than
# the tolerances the simulator is held to.
#
# Output CSV columns:
#   .op    one row, one column per vector
#   .dc    v-sweep (or i-sweep for a current source), then one column per
#          vector, one row per sweep value
#   .tran  time, then one column per vector
#   .ac    frequency, then <vec>.re and <vec>.im per vector
#
# Usage: tests/golden/generate.sh [name ...]   (default: every netlist)
set -euo pipefail
cd "$(dirname "$0")/../.."

OPTIONS='.options reltol=1e-6 vntol=1e-9 abstol=1e-15 trtol=1'
REQUIRED=ngspice-47   # the reference version; build it with build-ngspice.sh
command -v ngspice >/dev/null || { echo "ngspice not found (see tests/golden/build-ngspice.sh)" >&2; exit 1; }
found=$(ngspice -v 2>&1 | grep -m1 -o 'ngspice-[0-9.]*' || true)
[ "$found" = "$REQUIRED" ] || {
  echo "generate.sh needs $REQUIRED, found ${found:-an unknown version} (see tests/golden/build-ngspice.sh)" >&2; exit 1; }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

if [ "$#" -gt 0 ]; then names=("$@"); else
  names=(); for f in tests/netlists/*.cir; do n=${f##*/}; names+=("${n%.cir}"); done
fi

for name in "${names[@]}"; do
  src="tests/netlists/$name.cir"
  vecs=$(sed -n 's/^\* golden: *//p' "$src")
  [ -n "$vecs" ] || { echo "$name: no '* golden:' line" >&2; exit 1; }
  if grep -qi '^\.op' "$src"; then kind=op
  elif grep -qi '^\.dc' "$src"; then
    kind=dc
    src_letter=$(sed -n 's/^\.[dD][cC][[:space:]]\{1,\}\([vViI]\).*/\1/p' "$src" | tr 'VI' 'vi')
    [ -n "$src_letter" ] || { echo "$name: .dc must sweep a V or I source" >&2; exit 1; }
  elif grep -qi '^\.tran' "$src"; then kind=tran
  elif grep -qi '^\.ac' "$src"; then kind=ac
  else echo "$name: no .op/.dc/.tran/.ac card" >&2; exit 1; fi

  deck="$work/$name.cir"
  {
    grep -vi '^\.end *$' "$src"
    echo "$OPTIONS"
    echo ".control"
    echo "set wr_vecnames"
    echo "set wr_singlescale"
    echo "option numdgt=15"
    echo "run"
    echo "wrdata $work/$name.txt $vecs"
    echo ".endc"
    echo ".end"
  } >"$deck"

  if ! ngspice -b "$deck" >"$work/$name.log" 2>&1 || [ ! -s "$work/$name.txt" ]; then
    echo "$name: ngspice failed" >&2; cat "$work/$name.log" >&2; exit 1
  fi
  if grep -i -E 'error|warning|singular|too small' "$work/$name.log" | grep -v -i 'init file' >&2; then
    echo "$name: ngspice reported problems (above)" >&2; exit 1
  fi

  awk -v kind="$kind" -v vecs="$vecs" -v sweep="${src_letter:-v}-sweep" '
    BEGIN { n = split(vecs, v, " ") }
    NR == 1 {
      if (kind == "op") { h = v[1]; for (i = 2; i <= n; i++) h = h "," v[i] }
      else if (kind == "tran") { h = "time"; for (i = 1; i <= n; i++) h = h "," v[i] }
      else if (kind == "dc") { h = sweep; for (i = 1; i <= n; i++) h = h "," v[i] }
      else { h = "frequency"; for (i = 1; i <= n; i++) h = h "," v[i] ".re," v[i] ".im" }
      print h
      want = (kind == "ac") ? 1 + 2 * n : 1 + n
      if (NF != want) { print "unexpected column count " NF " (want " want ")" > "/dev/stderr"; exit 1 }
      next
    }
    {
      start = (kind == "op") ? 2 : 1   # .op has a duplicated leading column
      line = $start
      for (i = start + 1; i <= NF; i++) line = line "," $i
      print line
    }' "$work/$name.txt" >"tests/golden/$name.csv"
  echo "$name: $(($(wc -l <"tests/golden/$name.csv") - 1)) rows"
done

ngspice -v 2>&1 | grep -m1 -i 'ngspice-' | sed 's/^[* ]*//' >tests/golden/NGSPICE_VERSION
echo "$OPTIONS" >>tests/golden/NGSPICE_VERSION
