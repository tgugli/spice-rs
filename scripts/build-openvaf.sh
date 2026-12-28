#!/usr/bin/env bash
# Build the Verilog-A compiler that spice-rs's tests and its Verilog-A
# references use: OpenVAF-Reloaded's release v24.0.3mob with two fixes for
# models it otherwise gets wrong without a message. Installs `openvaf-r` into
# PREFIX/bin (default: ~/.local/openvaf-r), and does nothing if this version is
# there already.
#
# The fixes are open pull requests of OpenVAF-Reloaded/OpenVAF, taken by
# commit:
# - #112: `(a + b) * c` could be compiled as another value;
# - #113: a ddt() value used more than once in a contribution lost charge.
# Once a release has both, this script can download that instead.
#
# OpenVAF is a separate program under GPL-3.0. Nothing of it is part of
# spice-rs: this script fetches and builds it where it is run.
#
# Needs git, cargo (Rust 1.95 or newer), a C++ compiler, clang and LLVM 18 to 23
# with its headers (on Ubuntu: apt install build-essential clang llvm-dev
# libclang-dev). LLVM_CONFIG names the llvm-config to use, if not the one on
# PATH.
#
# Usage: scripts/build-openvaf.sh [PREFIX]
set -euo pipefail

REPO=https://github.com/OpenVAF/OpenVAF-Reloaded
BASE=041cb45b75d133da936a995e08a3a5c29741a0f4 # v24.0.3mob
FIXES_REPO=https://github.com/OpenVAF-Reloaded/OpenVAF
FIXES=(
  9246615094e41d6d89989ce5e59f18f97557145e # pull request 112
  07c3a9c55475c4ef6cd1342fdc91ff127029be56 # pull request 113
)
prefix=${1:-$HOME/.local/openvaf-r}
version="$BASE ${FIXES[*]}"

if [ -x "$prefix/bin/openvaf-r" ] && [ "$(cat "$prefix/version" 2>/dev/null)" = "$version" ]; then
  echo "$prefix/bin/openvaf-r is up to date"
  exit 0
fi

llvm_config=${LLVM_CONFIG:-llvm-config}
llvm=$("$llvm_config" --version | cut -d. -f1)
llvm_prefix=$("$llvm_config" --prefix)

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
git init -q "$work/src"
cd "$work/src"
git config user.name build
git config user.email build@localhost
git fetch -q --depth 1 "$REPO" "$BASE"
git checkout -q FETCH_HEAD
for fix in "${FIXES[@]}"; do
  # With its parent, so that git can tell what it changes.
  git fetch -q --depth 2 "$FIXES_REPO" "$fix"
  git cherry-pick "$fix" >/dev/null
done

export "LLVM_SYS_${llvm}1_PREFIX=$llvm_prefix" PATH="$llvm_prefix/bin:$PATH"
# (Not this repository's toolchain file or target directory.)
CARGO_TARGET_DIR="$work/target" cargo build --release --locked \
  --package openvaf-driver --no-default-features --features "llvm$llvm"
mkdir -p "$prefix/bin"
install -m 755 "$work/target/release/openvaf-r" "$prefix/bin/openvaf-r"
echo "$version" >"$prefix/version"
echo "Installed openvaf-r in $prefix/bin; add it to PATH."
