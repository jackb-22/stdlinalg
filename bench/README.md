# Benchmarks

Google Benchmark timings for the algorithms, against Netlib reference BLAS (the same textbook loops)
and OpenBLAS (blocked and vectorized).

## Run

```sh
bench/run.sh
```

It builds the suite twice, against OpenBLAS and against Netlib (`openblas` and `cblas` packages),
runs each benchmark three times, and prints the table below from the medians. Close browsers and
anything else busy first. Without a system BLAS, `cmake --preset bench && cmake --build --preset
bench` builds the suite without baselines.

## Results

Intel Core i7-10810U, Arch Linux, one thread (OpenBLAS pinned to one), GCC 16.2.1, Release
(`-O3 -DNDEBUG`, no `-march`). Medians of three repetitions, measured 2026-12-10. These are the
runs that the design document reports, where the Clang 22 results are also given.

| Benchmark | Best fit | Slope | Largest n | Rate | Residual / ε |
| --- | --- | --- | --- | --- | --- |
| `blas1/add` | O(N) | 1.43 | 4194304 | 11.1 GiB/s |  |
| `blas1/two_norm` | O(NlgN) | 1.04 | 4194304 | 4.9 GiB/s |  |
| `blas1/two_norm_naive` | O(NlgN) | 1.02 | 4194304 | 6.8 GiB/s |  |
| `blas1/idx_abs_max` | O(NlgN) | 1.05 | 4194304 | 5.9 GiB/s |  |
| `blas1/openblas_daxpy` | O(NlgN) | 1.30 | 4194304 | 15.4 GiB/s |  |
| `blas1/openblas_dnrm2` | O(NlgN) | 1.25 | 4194304 | 10.4 GiB/s |  |
| `blas1/openblas_idamax` | O(N^2) | 1.14 | 4194304 | 9.8 GiB/s |  |
| `matrix_add/column_major` | O(N^2) | 1.99 | 6400 | 15.5 GiB/s |  |
| `matrix_add/column_major_row_loop` | O(N^3) | 3.21 | 6400 | 0.5 GiB/s |  |
| `transposed_view` | O(1) | -0.18 | 6400 | 0.6 ns |  |
| `blas1/netlib_daxpy` | O(NlgN) | 1.33 | 4194304 | 14.9 GiB/s |  |
| `blas1/netlib_dnrm2` | O(NlgN) | 1.02 | 4194304 | 6.3 GiB/s |  |
| `blas1/netlib_idamax` | O(NlgN) | 1.04 | 4194304 | 6.2 GiB/s |  |
| `trmv<std::layout_left>` | O(N^2) | 2.13 | 6400 | 3.01 GFLOP/s |  |
| `trmv<std::layout_right>` | O(N^2) | 2.07 | 6400 | 1.69 GFLOP/s |  |
| `trsv<std::layout_left>` | O(N^2) | 2.12 | 6400 | 3.03 GFLOP/s |  |
| `trsv<std::layout_right>` | O(N^2) | 2.13 | 6400 | 1.57 GFLOP/s |  |
| `trsm<false, std::layout_left>` | O(N^3) | 2.97 | 800 | 5.67 GFLOP/s | 4.23 |
| `trsm<false, std::layout_right>` | O(N^3) | 2.97 | 800 | 6.61 GFLOP/s | 4.23 |
| `trsm<true, std::layout_left>` | O(N^3) | 2.97 | 800 | 6.57 GFLOP/s | 4.23 |
| `trsm<true, std::layout_right>` | O(N^3) | 2.99 | 800 | 5.30 GFLOP/s | 4.25 |
| `openblas_dtrmv` | O(N^2) | 2.52 | 6400 | 3.83 GFLOP/s |  |
| `openblas_dtrsv` | O(N^2) | 2.57 | 6400 | 3.81 GFLOP/s |  |
| `openblas_dtrsm` | O(N^3) | 2.75 | 800 | 38.55 GFLOP/s |  |
| `netlib_dtrmv` | O(N^2) | 2.11 | 6400 | 2.38 GFLOP/s |  |
| `netlib_dtrsv` | O(N^2) | 2.13 | 6400 | 1.85 GFLOP/s |  |
| `netlib_dtrsm` | O(N^3) | 2.95 | 800 | 3.33 GFLOP/s |  |
| `gemv<std::layout_left>` | O(N^2) | 2.10 | 6400 | 3.42 GFLOP/s |  |
| `gemv<std::layout_right>` | O(N^2) | 2.03 | 6400 | 1.64 GFLOP/s |  |
| `gemm<std::layout_left>` | O(N^3) | 2.96 | 800 | 8.52 GFLOP/s |  |
| `gemm<std::layout_right>` | O(N^3) | 2.98 | 800 | 7.86 GFLOP/s |  |
| `openblas_dgemv` | O(N^2) | 2.34 | 6400 | 3.67 GFLOP/s |  |
| `openblas_dgemm` | O(N^3) | 2.96 | 800 | 48.02 GFLOP/s |  |
| `netlib_dgemv` | O(N^2) | 2.02 | 6400 | 1.83 GFLOP/s |  |
| `netlib_dgemm` | O(N^3) | 2.99 | 800 | 3.16 GFLOP/s |  |
| `symv` | O(N^2) | 2.06 | 6400 | 2.97 GFLOP/s |  |
| `ger` | O(N^2) | 2.18 | 6400 | 2.95 GFLOP/s |  |
| `trmm` | O(N^3) | 2.83 | 800 | 5.64 GFLOP/s |  |
| `syrk` | O(N^3) | 3.39 | 800 | 1.19 GFLOP/s |  |
| `symm` | O(N^3) | 3.03 | 800 | 1.87 GFLOP/s |  |
| `openblas_dsymv` | O(N^2) | 2.38 | 6400 | 6.30 GFLOP/s |  |
| `openblas_dger` | O(N^2) | 2.19 | 6400 | 2.61 GFLOP/s |  |
| `openblas_dtrmm` | O(N^3) | 2.87 | 800 | 42.21 GFLOP/s |  |
| `openblas_dsyrk` | O(N^3) | 3.00 | 800 | 36.07 GFLOP/s |  |
| `openblas_dsymm` | O(N^3) | 2.96 | 800 | 45.74 GFLOP/s |  |
| `netlib_dsymv` | O(N^2) | 2.03 | 6400 | 3.07 GFLOP/s |  |
| `netlib_dger` | O(N^2) | 2.03 | 6400 | 2.26 GFLOP/s |  |
| `netlib_dtrmm` | O(N^3) | 2.95 | 800 | 3.33 GFLOP/s |  |
| `netlib_dsyrk` | O(N^3) | 2.99 | 800 | 3.05 GFLOP/s |  |
| `netlib_dsymm` | O(N^3) | 3.06 | 800 | 3.75 GFLOP/s |  |

- **Slope** is the least-squares slope of log(time) against log(n) over the largest half of the
  sizes: 1 is linear, 2 quadratic, 3 cubic. **Best fit** is Google Benchmark's choice among
  O(1), O(lg N), O(N), O(N lg N), O(N²) and O(N³); it can't separate neighbours like O(N) and
  O(N lg N) over these ranges, so read the slope. Rates are at the largest size.
- `matrix_vector_product` on column-major input runs at 1.9× Netlib and within 7% of OpenBLAS.
  On row-major input its inner loop is a running sum the compiler may not reorder, and it runs at
  half that speed. `matrix_product` is cubic and 2.7× Netlib; OpenBLAS is 5.6× faster again.
- `trsm` is cubic (slope 2.97–2.99) for every side and layout, and 1.6–2.0× faster than Netlib.
  OpenBLAS is 5.8–7.3× faster again, through blocking into matrix products and SIMD.
- Its **residual** is the worst ‖A x − b‖ / ‖b‖ over the columns, in units of machine epsilon,
  computed in `long double` with our own `triangular_matrix_vector_product`, `add`,
  `vector_two_norm` and `vector_idx_abs_max`.
- `trmv` and `trsv` walk column-major matrices by column, as reference BLAS does, and run at
  1.3× and 1.6× Netlib; OpenBLAS is 1.27× and 1.26× faster. Slopes above 2 on column-major input
  are memory bandwidth: every size in the fit is past the 12 MiB L3.
- `symv`, `ger` (n = 6400), `trmm`, `syrk` and `symm` (n = 800) take column-major input. Against
  Netlib: `symv` 0.97×, `ger` 1.30×, `trmm` 1.69×, `syrk` 0.39×, `symm` 0.50×; `ger` is also
  1.13× OpenBLAS. `syrk` and `symm` form each element of the result as a dot product along a row
  of a column-major matrix, which strides across memory: their loop order is the known fix.
- `add` writes y = x + y in place, like `daxpy`. At the largest size it runs at 11.1 GiB/s against
  about 15 GiB/s for both libraries. BLAS 1 slopes above 1 are the drop from L2/L3 to DRAM
  bandwidth, not extra work.
- `transposed` is O(1), about 0.6 ns at every size. Through it, `add` on a column-major matrix
  runs at 15.5 GiB/s against 0.5 GiB/s for a row loop.
- `vector_two_norm` uses Blue's scaled sum of squares, the algorithm of Netlib's `dnrm2`, and runs
  at 0.78× its speed and 1.4× the time of a naive sum of squares that overflows past 1e154. Its
  tests check the overflow, underflow and mixed-magnitude cases.
