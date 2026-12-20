#!/usr/bin/env bash
# The single gate for this repo: formatting, lints, and the full test suite
# (unit + acceptance), in release mode. Runs every step even if an earlier one
# fails, prints a summary of failures, and exits non-zero if anything failed.
set -u
cd "$(dirname "$0")/.."

failures=()

step() {
  local name="$1"; shift
  echo "==> $name: $*"
  if ! "$@"; then
    failures+=("$name")
  fi
}

step fmt    cargo fmt --all --check
step clippy cargo clippy --workspace --all-targets --locked -- -D warnings
step test   cargo test --workspace --release --locked

echo
if [ "${#failures[@]}" -eq 0 ]; then
  echo "check.sh: all checks passed"
  exit 0
fi
echo "check.sh: FAILED (${#failures[@]}):"
for f in "${failures[@]}"; do echo "  - $f"; done
exit 1
