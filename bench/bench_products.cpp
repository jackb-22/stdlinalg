#include <stdlinalg.hpp>

#include <cstddef>
#include <mdspan>
#include <vector>

#include "common.hpp"

using V = std::mdspan<double, std::dextents<std::size_t, 1>>;
template <class Layout>
using M = std::mdspan<double, std::dextents<std::size_t, 2>, Layout>;

template <class Layout>
void gemv(benchmark::State& s) {
  auto n = std::size_t(s.range(0));
  std::vector<double> a = random_vector(n * n), x = random_vector(n, 2), y(n);
  M<Layout> A(a.data(), n, n);
  for (auto _ : s) {
    stdlinalg::matrix_vector_product(A, V(x.data(), n), V(y.data(), n));
    benchmark::ClobberMemory();
  }
  s.SetComplexityN(s.range(0));
  flops(s, 2 * double(n) * double(n));
}

template <class Layout>
void gemm(benchmark::State& s) {
  auto n = std::size_t(s.range(0));
  std::vector<double> a = random_vector(n * n), b = random_vector(n * n, 2), c(n * n);
  M<Layout> A(a.data(), n, n), B(b.data(), n, n), C(c.data(), n, n);
  for (auto _ : s) {
    stdlinalg::matrix_product(A, B, C);
    benchmark::ClobberMemory();
  }
  s.SetComplexityN(s.range(0));
  flops(s, 2 * double(n) * double(n) * double(n));
}

BENCHMARK(gemv<std::layout_left>)->Apply(quadratic);
BENCHMARK(gemv<std::layout_right>)->Apply(quadratic);
BENCHMARK(gemm<std::layout_left>)->Apply(cubic);
BENCHMARK(gemm<std::layout_right>)->Apply(cubic);

#ifdef STDLINALG_BENCH_CBLAS
template <bool Matrix>
void cblas(benchmark::State& s) {
  auto n = std::size_t(s.range(0));
  int N = int(n);
  std::vector<double> a = random_vector(n * n), b = random_vector(Matrix ? n * n : n, 2),
                      c(b.size());
  for (auto _ : s) {
    if constexpr (Matrix) {
      cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, N, N, N, 1.0, a.data(), N, b.data(), N,
                  0.0, c.data(), N);
    } else {
      cblas_dgemv(CblasColMajor, CblasNoTrans, N, N, 1.0, a.data(), N, b.data(), 1, 0.0, c.data(),
                  1);
    }
    benchmark::ClobberMemory();
  }
  s.SetComplexityN(s.range(0));
  flops(s, Matrix ? 2 * double(n) * double(n) * double(n) : 2 * double(n) * double(n));
}

BENCHMARK(cblas<false>)->Name("cblas_dgemv")->Apply(quadratic);
BENCHMARK(cblas<true>)->Name("cblas_dgemm")->Apply(cubic);
#endif
