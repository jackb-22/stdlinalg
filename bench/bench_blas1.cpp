#include <stdlinalg.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mdspan>

#include "common.hpp"

using V = std::mdspan<double, std::dextents<std::size_t, 1>>;
using M = std::mdspan<double, std::dextents<std::size_t, 2>, std::layout_left>;

template <class F>
void blas1(benchmark::State& s, F f, int vectors) {
  auto n = std::size_t(s.range(0));
  auto x = random_vector(n, 1), y = random_vector(n, 2), z = random_vector(n, 3);
  for (auto _ : s) {
    benchmark::DoNotOptimize(f(V(x.data(), n), V(y.data(), n), V(z.data(), n)));
    benchmark::ClobberMemory();
  }
  s.SetComplexityN(s.range(0));
  s.SetBytesProcessed(std::int64_t(s.iterations()) * vectors * std::int64_t(n * sizeof(double)));
}

void sizes(benchmark::Benchmark* b) {
  b->RangeMultiplier(4)->Range(1 << 8, 1 << 22)->Complexity(benchmark::oN);
}

BENCHMARK_CAPTURE(blas1, add, [](V x, V y, V z) { stdlinalg::add(x, y, z); return z[0]; }, 3)
    ->Apply(sizes);
BENCHMARK_CAPTURE(blas1, two_norm, [](V x, V, V) { return stdlinalg::vector_two_norm(x); }, 1)
    ->Apply(sizes);
BENCHMARK_CAPTURE(blas1, two_norm_naive,
                  [](V x, V, V) {
                    double s = 0;
                    for (std::size_t i = 0; i < x.extent(0); i++) {
                      s += x[i] * x[i];
                    }
                    return std::sqrt(s);
                  },
                  1)
    ->Apply(sizes);
BENCHMARK_CAPTURE(blas1, idx_abs_max, [](V x, V, V) { return stdlinalg::vector_idx_abs_max(x); }, 1)
    ->Apply(sizes);

#ifdef STDLINALG_BENCH_CBLAS
BENCHMARK_CAPTURE(blas1, cblas_daxpy,
                  [](V x, V y, V) {
                    cblas_daxpy(int(x.extent(0)), 1.0, x.data_handle(), 1, y.data_handle(), 1);
                    return y[0];
                  },
                  3)
    ->Apply(sizes);
BENCHMARK_CAPTURE(blas1, cblas_dnrm2,
                  [](V x, V, V) { return cblas_dnrm2(int(x.extent(0)), x.data_handle(), 1); }, 1)
    ->Apply(sizes);
BENCHMARK_CAPTURE(blas1, cblas_idamax,
                  [](V x, V, V) { return cblas_idamax(int(x.extent(0)), x.data_handle(), 1); }, 1)
    ->Apply(sizes);
#endif

template <class F>
void matrix_add(benchmark::State& s, F f) {
  auto n = std::size_t(s.range(0));
  auto x = random_vector(n * n, 1), y = random_vector(n * n, 2), z = random_vector(n * n, 3);
  for (auto _ : s) {
    f(M(x.data(), n, n), M(y.data(), n, n), M(z.data(), n, n));
    benchmark::ClobberMemory();
  }
  s.SetComplexityN(s.range(0));
  s.SetBytesProcessed(std::int64_t(s.iterations()) * 3 * std::int64_t(n * n * sizeof(double)));
}

BENCHMARK_CAPTURE(matrix_add, column_major, [](M x, M y, M z) { stdlinalg::add(x, y, z); })
    ->RangeMultiplier(2)
    ->Range(64, 4096)
    ->Complexity(benchmark::oNSquared);
BENCHMARK_CAPTURE(matrix_add, column_major_row_loop,
                  [](M x, M y, M z) {
                    for (std::size_t i = 0; i < z.extent(0); i++) {
                      for (std::size_t j = 0; j < z.extent(1); j++) {
                        z[i, j] = x[i, j] + y[i, j];
                      }
                    }
                  })
    ->RangeMultiplier(2)
    ->Range(64, 4096)
    ->Complexity(benchmark::oNSquared);

void transposed_view(benchmark::State& s) {
  auto n = std::size_t(s.range(0));
  auto a = random_vector(n * n);
  M A(a.data(), n, n);
  for (auto _ : s) {
    benchmark::DoNotOptimize(stdlinalg::transposed(A));
  }
  s.SetComplexityN(s.range(0));
}
BENCHMARK(transposed_view)->RangeMultiplier(4)->Range(64, 4096)->Complexity(benchmark::o1);
