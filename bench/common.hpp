#pragma once

#include <stdlinalg/detail/mdspan.hpp>

#include <benchmark/benchmark.h>
#include <cstddef>
#include <random>
#include <vector>

#ifdef STDLINALG_BENCH_CBLAS
#include <cblas.h>
#endif

// One thread, like the library; OpenMP builds of OpenBLAS ignore OPENBLAS_NUM_THREADS
#ifdef STDLINALG_BENCH_OPENBLAS
inline const bool single_threaded = (openblas_set_num_threads(1), true);
#endif

inline std::vector<double> random_vector(std::size_t n, unsigned seed = 1) {
  std::mt19937 g(seed);
  std::uniform_real_distribution<double> u(-1, 1);
  std::vector<double> v(n);
  for (auto& x : v) {
    x = u(g);
  }
  return v;
}

// Well-conditioned triangular test matrix: small off-diagonal, dominant diagonal
template <class Layout>
auto triangular(std::vector<double>& a, std::size_t n) {
  a = random_vector(n * n);
  stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<std::size_t, 2>, Layout>
      A(a.data(), n, n);
  for (std::size_t i = 0; i < n; i++) {
    for (std::size_t j = 0; j < n; j++) {
      stdlinalg::detail::at(A, i, j) =
          i == j ? stdlinalg::detail::at(A, i, j) + 2 : stdlinalg::detail::at(A, i, j) / double(n);
    }
  }
  return A;
}

inline void flops(benchmark::State& s, double per_iteration) {
  s.counters["FLOP/s"] =
      benchmark::Counter(per_iteration, benchmark::Counter::kIsIterationInvariantRate);
}

// Non-power-of-two sizes, so strides don't alias in the cache
inline void quadratic(benchmark::Benchmark* b) {
  for (int n : {200, 400, 800, 1600, 3200, 6400}) {
    b->Arg(n);
  }
  b->Complexity(benchmark::oAuto);
}

inline void cubic(benchmark::Benchmark* b) {
  for (int n : {50, 100, 200, 400, 800}) {
    b->Arg(n);
  }
  b->Complexity(benchmark::oAuto);
}
