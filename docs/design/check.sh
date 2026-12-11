#!/usr/bin/env bash
# Builds snippets.cpp with GCC and Clang (Debug and -O2 -DNDEBUG), runs each, and compares the
# output with expected.txt. Run from the repository root: docs/design/check.sh
set -euo pipefail
dir=docs/design
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
flags=(-std=c++23 -Wall -Wextra -Wpedantic -Wshadow -Werror -Iinclude)
for cxx in g++ clang++; do
  for opt in -O0 "-O2 -DNDEBUG"; do
    # shellcheck disable=SC2086
    "$cxx" "${flags[@]}" $opt "$dir/snippets.cpp" -o "$tmp/s"
    "$tmp/s" | diff -u "$dir/expected.txt" - || { echo "FAIL: $cxx $opt"; exit 1; }
    echo "ok: $("$cxx" --version | head -1) $opt"
  done
done
