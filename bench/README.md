# Benchmarks

Google Benchmark timings for the algorithms, against Netlib reference BLAS (the same textbook loops)
and OpenBLAS (blocked and vectorized).

## Run

```sh
bench/run.sh
```

It builds the suite twice, against OpenBLAS and against Netlib (`openblas` and `cblas` packages),
runs both, and prints the table below. Close browsers and anything else busy first. Without a system
BLAS, `cmake --preset bench && cmake --build --preset bench` builds the suite without baselines.

## Results

Intel i7-10810U, one thread (OpenBLAS pinned to one), GCC 16.2, Release. Measured 2026-12-08.

| Benchmark | Best fit | Slope | Largest n | Rate | Residual / ε |
| --- | --- | --- | --- | --- | --- |
| `blas1/add` | O(N) | 1.35 | 4194304 | 15.5 GiB/s |  |
| `blas1/two_norm` | O(NlgN) | 1.03 | 4194304 | 5.2 GiB/s |  |
| `blas1/two_norm_naive` | O(N) | 1.04 | 4194304 | 6.2 GiB/s |  |
| `blas1/idx_abs_max` | O(N) | 1.00 | 4194304 | 5.4 GiB/s |  |
| `blas1/openblas_daxpy` | O(NlgN) | 1.42 | 4194304 | 15.4 GiB/s |  |
| `blas1/openblas_dnrm2` | O(NlgN) | 1.15 | 4194304 | 12.1 GiB/s |  |
| `blas1/openblas_idamax` | O(N^2) | 1.23 | 4194304 | 8.6 GiB/s |  |
| `matrix_add/column_major` | O(N^2) | 1.96 | 6400 | 14.9 GiB/s |  |
| `matrix_add/column_major_row_loop` | O(N^3) | 3.13 | 6400 | 0.6 GiB/s |  |
| `transposed_view` | O(1) | 0.01 | 6400 | 0.5 ns |  |
| `blas1/netlib_daxpy` | O(NlgN) | 1.35 | 4194304 | 16.9 GiB/s |  |
| `blas1/netlib_dnrm2` | O(NlgN) | 1.03 | 4194304 | 5.8 GiB/s |  |
| `blas1/netlib_idamax` | O(NlgN) | 1.05 | 4194304 | 5.7 GiB/s |  |
| `trmv<std::layout_left>` | O(N^2) | 2.39 | 6400 | 2.08 GFLOP/s |  |
| `trmv<std::layout_right>` | O(N^2) | 1.75 | 6400 | 1.33 GFLOP/s |  |
| `trsv<std::layout_left>` | O(N^2) | 1.86 | 6400 | 2.40 GFLOP/s |  |
| `trsv<std::layout_right>` | O(N^2) | 1.88 | 6400 | 1.38 GFLOP/s |  |
| `trsm<false, std::layout_left>` | O(N^3) | 3.01 | 800 | 4.54 GFLOP/s | 4.23 |
| `trsm<false, std::layout_right>` | O(N^3) | 2.94 | 800 | 5.81 GFLOP/s | 4.23 |
| `trsm<true, std::layout_left>` | O(N^3) | 2.96 | 800 | 5.70 GFLOP/s | 4.23 |
| `trsm<true, std::layout_right>` | O(N^3) | 2.99 | 800 | 4.67 GFLOP/s | 4.25 |
| `openblas_dtrmv` | O(N^2) | 2.26 | 6400 | 3.81 GFLOP/s |  |
| `openblas_dtrsv` | O(N^2) | 2.56 | 6400 | 3.62 GFLOP/s |  |
| `openblas_dtrsm` | O(N^3) | 2.78 | 800 | 35.19 GFLOP/s |  |
| `netlib_dtrmv` | O(N^2) | 2.00 | 6400 | 2.27 GFLOP/s |  |
| `netlib_dtrsv` | O(N^2) | 2.07 | 6400 | 1.84 GFLOP/s |  |
| `netlib_dtrsm` | O(N^3) | 2.95 | 800 | 3.22 GFLOP/s |  |
| `gemv<std::layout_left>` | O(N^2) | 2.00 | 6400 | 3.69 GFLOP/s |  |
| `gemv<std::layout_right>` | O(N^2) | 2.00 | 6400 | 1.39 GFLOP/s |  |
| `gemm<std::layout_left>` | O(N^3) | 3.02 | 800 | 5.65 GFLOP/s |  |
| `gemm<std::layout_right>` | O(N^3) | 3.04 | 800 | 5.74 GFLOP/s |  |
| `openblas_dgemv` | O(N^2) | 2.21 | 6400 | 3.66 GFLOP/s |  |
| `openblas_dgemm` | O(N^3) | 2.95 | 800 | 36.66 GFLOP/s |  |
| `netlib_dgemv` | O(N^2) | 2.00 | 6400 | 1.64 GFLOP/s |  |
| `netlib_dgemm` | O(N^3) | 2.99 | 800 | 1.94 GFLOP/s |  |

- **Slope** is the least-squares slope of log(time) against log(n) over the largest half of the
  sizes: 1 is linear, 2 quadratic, 3 cubic. **Best fit** is Google Benchmark's choice among
  O(1), O(lg N), O(N), O(N lg N), O(N²) and O(N³); it can't separate neighbours like O(N) and
  O(N lg N) over these ranges, so read the slope. Rates are at the largest size.
- `matrix_vector_product` on column-major input matches OpenBLAS `dgemv` and runs 2.2× Netlib;
  `matrix_product` is cubic and 2.9× Netlib. Products are measured 2026-12-09 on the same machine.
- `trsm` is cubic (slope 2.94–3.01) for every side and layout, and 1.4–1.8× faster than Netlib.
  OpenBLAS is 6–8× faster again, through blocking into matrix products and SIMD.
- Its **residual** is the worst ‖A x − b‖ / ‖b‖ over the columns, in units of machine epsilon,
  computed in `long double` with our own `triangular_matrix_vector_product`, `add`,
  `vector_two_norm` and `vector_idx_abs_max`.
- `trmv` and `trsv` walk column-major matrices by column, as reference BLAS does, and match it.
  Slopes above 2 on column-major input are memory bandwidth: every size in the fit is past the
  12 MiB L3.
- `add` writes y = x + y in place, like `daxpy`, and matches both libraries. BLAS 1 slopes above 1
  are the drop from L2/L3 to DRAM bandwidth, not extra work.
- `transposed` is O(1). Through it, `add` on a column-major matrix runs at 14.9 GiB/s against
  0.6 GiB/s for a row loop.
- `bench_structured` times `symv`, `ger` (n = 6400), `trmm`, `syrk` and `symm` (n = 800), all
  column-major. Median of 3 runs, 2026-12-10: against Netlib, `symv` 0.97×, `ger` 1.30×, `trmm`
  1.69×, `syrk` 0.39×, `symm` 0.50×. `ger` is 1.13× OpenBLAS. `syrk` and `symm` form each result
  element as a dot product along a row of a column-major matrix, which strides across memory.
- `vector_two_norm` uses the same algorithm as Netlib's `dnrm2` and runs at its speed, 1.2× the
  time of a naive sum of squares that overflows past 1e154. Its tests check the overflow, underflow
  and mixed-magnitude cases.
