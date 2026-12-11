#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

for v in OpenBLAS Generic; do
  cmake -S . -B build/bench-$v -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTDLINALG_BUILD_TESTS=OFF \
    -DSTDLINALG_BUILD_BENCHMARKS=ON -DBLA_VENDOR=$v >/dev/null
  cmake --build build/bench-$v >/dev/null
done

r=build/results
mkdir -p $r
for s in blas1 triangular products structured; do
  build/bench-OpenBLAS/bench/bench_$s --benchmark_repetitions=3 --benchmark_out=$r/$s.json \
    --benchmark_out_format=json
  build/bench-Generic/bench/bench_$s --benchmark_filter=cblas --benchmark_repetitions=3 \
    --benchmark_out=$r/$s-netlib.json --benchmark_out_format=json
done

bench/summarize.py openblas=$r/blas1.json netlib=$r/blas1-netlib.json \
  openblas=$r/triangular.json netlib=$r/triangular-netlib.json \
  openblas=$r/products.json netlib=$r/products-netlib.json \
  openblas=$r/structured.json netlib=$r/structured-netlib.json
