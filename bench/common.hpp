#pragma once

#include <benchmark/benchmark.h>
#include <cstddef>
#include <mdspan>
#include <random>
#include <vector>

#ifdef STDLINALG_BENCH_CBLAS
#include <cblas.h>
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
  std::mdspan<double, std::dextents<std::size_t, 2>, Layout> A(a.data(), n, n);
  for (std::size_t i = 0; i < n; i++) {
    for (std::size_t j = 0; j < n; j++) {
      A[i, j] = i == j ? A[i, j] + 2 : A[i, j] / double(n);
    }
  }
  return A;
}

inline void flops(benchmark::State& s, double per_iteration) {
  s.counters["FLOP/s"] =
      benchmark::Counter(per_iteration, benchmark::Counter::kIsIterationInvariantRate);
}
