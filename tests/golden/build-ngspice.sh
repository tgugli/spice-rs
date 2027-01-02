#!/usr/bin/env bash
# Build the ngspice release the golden data comes from, into PREFIX
# (default: ~/.local/ngspice-47), then put PREFIX/bin on PATH and run
# generate.sh. Distribution packages lag behind (Ubuntu 24.04 ships 42), so
# this builds the release tarball from SourceForge, checked against a pinned
# SHA-256.
#
# Needs a C compiler, make and bison (on Ubuntu: apt install build-essential bison).
#
# Usage: tests/golden/build-ngspice.sh [PREFIX]
set -euo pipefail

VERSION=47
SHA256=894e649651f1838a14095e5a5439e7d3aa63e87ede14d283173fda4fcdef675f
URL="https://sourceforge.net/projects/ngspice/files/ng-spice-rework/$VERSION/ngspice-$VERSION.tar.gz/download"
prefix=${1:-$HOME/.local/ngspice-$VERSION}

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

curl -fsSL --retry 4 -o "$work/ngspice.tar.gz" "$URL"
echo "$SHA256  $work/ngspice.tar.gz" | sha256sum -c --quiet
tar xzf "$work/ngspice.tar.gz" -C "$work"
mkdir "$work/build"
cd "$work/build"
# XSPICE stays on: ngspice-47 doesn't build without it.
# OSDI is what loads the corpus's Verilog-A models.
"$work/ngspice-$VERSION/configure" --prefix="$prefix" --with-x=no --enable-xspice \
  --disable-debug --with-readline=no --enable-osdi=yes >configure.log
make -j"$(nproc)" >make.log
make install >install.log
"$prefix/bin/ngspice" -v | grep -m1 "ngspice-$VERSION"
echo "Installed ngspice-$VERSION in $prefix; add $prefix/bin to PATH."
