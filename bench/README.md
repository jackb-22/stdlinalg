# Benchmarks

Google Benchmark timings for the hot algorithms. Each benchmark sweeps the problem size and fits the
times to the complexity the spec requires, so a wrong loop order or a hidden copy shows up as a bad
fit, not just a slow number.

## Run

```sh
cmake --preset bench && cmake --build --preset bench
./build/bench/bench/bench_blas1 --benchmark_out=blas1.json --benchmark_out_format=json
./build/bench/bench/bench_triangular --benchmark_out=triangular.json --benchmark_out_format=json
bench/summarize.py blas1.json triangular.json
```

If CMake finds a system BLAS and `cblas.h`, the `cblas_*` baselines are built too. Choose one with
`-DBLA_VENDOR=OpenBLAS` (tuned) or `-DBLA_VENDOR=Generic` (Netlib reference).

## Results

Intel i7-10810U, one thread, GCC 16.2, Release. Measured 2026-12-07, without a system BLAS.

| Benchmark | Fit | RMS | Largest n | Rate | Residual / ε |
| --- | --- | --- | --- | --- | --- |
| `blas1/add` | O(N) | 27% | 4194304 | 13.7 GiB/s |  |
| `blas1/two_norm` | O(N) | 6% | 4194304 | 5.1 GiB/s |  |
| `blas1/two_norm_naive` | O(N) | 8% | 4194304 | 6.2 GiB/s |  |
| `blas1/idx_abs_max` | O(N) | 11% | 4194304 | 5.7 GiB/s |  |
| `matrix_add/column_major` | O(N^2) | 6% | 4096 | 13.3 GiB/s |  |
| `matrix_add/column_major_row_loop` | O(N^2) | 4% | 4096 | 0.3 GiB/s |  |
| `transposed_view` | O(1) | 1% | 4096 | 0.5 ns |  |
| `trmv<std::layout_left>` | O(N^2) | 10% | 4096 | 2.79 GFLOP/s |  |
| `trmv<std::layout_right>` | O(N^2) | 4% | 4096 | 1.57 GFLOP/s |  |
| `trsv<std::layout_left>` | O(N^2) | 8% | 4096 | 2.75 GFLOP/s |  |
| `trsv<std::layout_right>` | O(N^2) | 4% | 4096 | 1.59 GFLOP/s |  |
| `trsm<false, std::layout_left>` | O(N^3) | 0% | 1024 | 5.51 GFLOP/s | 0.46 |
| `trsm<false, std::layout_right>` | O(N^3) | 6% | 1024 | 4.83 GFLOP/s | 2.20 |
| `trsm<true, std::layout_left>` | O(N^3) | 5% | 1024 | 5.07 GFLOP/s | 0.50 |
| `trsm<true, std::layout_right>` | O(N^3) | 2% | 1024 | 5.10 GFLOP/s | 0.47 |

- **Fit** is Google Benchmark's least-squares fit to the named complexity, and **RMS** its error.
  `add`'s 27% is the cache hierarchy, not the algorithm: throughput falls from L1 to DRAM.
- `transposed` is O(1), and it is why `add` on a column-major matrix runs at 13.3 GiB/s against
  0.3 GiB/s for a row loop.
- `vector_two_norm` never overflows or underflows, at about 18% over a naive sum of squares.
- `trmv` and `trsv` walk column-major matrices by column: 0.11 → 2.8 GFLOP/s at n = 4096.
- `trsm` reaches 4.8–5.5 GFLOP/s for every side and layout. Its residual
  max ‖A x − b‖ / ‖b‖, in units of machine epsilon, is computed with our own
  `triangular_matrix_vector_product`, `add`, `vector_two_norm` and `vector_idx_abs_max`.
