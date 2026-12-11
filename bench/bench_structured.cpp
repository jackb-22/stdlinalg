#include <stdlinalg.hpp>

#include <cstddef>
#include <mdspan>
#include <vector>

#include "common.hpp"

using V = std::mdspan<double, std::dextents<std::size_t, 1>>;
using M = std::mdspan<double, std::dextents<std::size_t, 2>, std::layout_left>;

void symv(benchmark::State& s) {
  auto n = std::size_t(s.range(0));
  std::vector<double> a = random_vector(n * n), x = random_vector(n, 2), y(n);
  M A(a.data(), n, n);
  for (auto _ : s) {
    stdlinalg::symmetric_matrix_vector_product(A, stdlinalg::upper_triangle, V(x.data(), n),
                                               V(y.data(), n));
    benchmark::ClobberMemory();
  }
  s.SetComplexityN(s.range(0));
  flops(s, 2 * double(n) * double(n));
}

void ger(benchmark::State& s) {
  auto n = std::size_t(s.range(0));
  std::vector<double> a = random_vector(n * n), x = random_vector(n, 2), y = random_vector(n, 3);
  M A(a.data(), n, n);
  for (auto _ : s) {
    stdlinalg::matrix_rank_1_update(V(x.data(), n), V(y.data(), n), A);
    benchmark::ClobberMemory();
  }
  s.SetComplexityN(s.range(0));
  flops(s, 2 * double(n) * double(n));
}

void trmm(benchmark::State& s) {
  auto n = std::size_t(s.range(0));
  std::vector<double> a, b = random_vector(n * n, 2), c(n * n);
  auto A = triangular<std::layout_left>(a, n);
  M B(b.data(), n, n), C(c.data(), n, n);
  for (auto _ : s) {
    stdlinalg::triangular_matrix_product(A, stdlinalg::upper_triangle, stdlinalg::explicit_diagonal,
                                         B, C);
    benchmark::ClobberMemory();
  }
  s.SetComplexityN(s.range(0));
  flops(s, double(n) * double(n) * double(n));
}

void syrk(benchmark::State& s) {
  auto n = std::size_t(s.range(0));
  std::vector<double> a = random_vector(n * n), c(n * n);
  M A(a.data(), n, n), C(c.data(), n, n);
  for (auto _ : s) {
    stdlinalg::symmetric_matrix_rank_k_update(1.0, A, C, stdlinalg::upper_triangle);
    benchmark::ClobberMemory();
  }
  s.SetComplexityN(s.range(0));
  flops(s, double(n) * double(n + 1) * double(n));
}

void symm(benchmark::State& s) {
  auto n = std::size_t(s.range(0));
  std::vector<double> a = random_vector(n * n), b = random_vector(n * n, 2), c(n * n);
  M A(a.data(), n, n), B(b.data(), n, n), C(c.data(), n, n);
  for (auto _ : s) {
    stdlinalg::symmetric_matrix_product(A, stdlinalg::upper_triangle, B, C);
    benchmark::ClobberMemory();
  }
  s.SetComplexityN(s.range(0));
  flops(s, 2 * double(n) * double(n) * double(n));
}

BENCHMARK(symv)->Apply(quadratic);
BENCHMARK(ger)->Apply(quadratic);
BENCHMARK(trmm)->Apply(cubic);
BENCHMARK(syrk)->Apply(cubic);
BENCHMARK(symm)->Apply(cubic);

#ifdef STDLINALG_BENCH_CBLAS
void cblas_symv(benchmark::State& s) {
  auto n = std::size_t(s.range(0));
  int N = int(n);
  std::vector<double> a = random_vector(n * n), x = random_vector(n, 2), y(n);
  for (auto _ : s) {
    cblas_dsymv(CblasColMajor, CblasUpper, N, 1.0, a.data(), N, x.data(), 1, 0.0, y.data(), 1);
    benchmark::ClobberMemory();
  }
  s.SetComplexityN(s.range(0));
  flops(s, 2 * double(n) * double(n));
}

void cblas_ger(benchmark::State& s) {
  auto n = std::size_t(s.range(0));
  int N = int(n);
  std::vector<double> a = random_vector(n * n), x = random_vector(n, 2), y = random_vector(n, 3);
  for (auto _ : s) {
    cblas_dger(CblasColMajor, N, N, 1.0, x.data(), 1, y.data(), 1, a.data(), N);
    benchmark::ClobberMemory();
  }
  s.SetComplexityN(s.range(0));
  flops(s, 2 * double(n) * double(n));
}

void cblas_trmm(benchmark::State& s) {
  auto n = std::size_t(s.range(0));
  int N = int(n);
  std::vector<double> a, b0 = random_vector(n * n, 2), b(n * n);
  triangular<std::layout_left>(a, n);
  for (auto _ : s) {
    b = b0;  // dtrmm works in place; the n^2 copy is timed (under 4% at n = 50)
    cblas_dtrmm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, N, N, 1.0,
                a.data(), N, b.data(), N);
    benchmark::ClobberMemory();
  }
  s.SetComplexityN(s.range(0));
  flops(s, double(n) * double(n) * double(n));
}

void cblas_syrk(benchmark::State& s) {
  auto n = std::size_t(s.range(0));
  int N = int(n);
  std::vector<double> a = random_vector(n * n), c(n * n);
  for (auto _ : s) {
    cblas_dsyrk(CblasColMajor, CblasUpper, CblasNoTrans, N, N, 1.0, a.data(), N, 0.0, c.data(), N);
    benchmark::ClobberMemory();
  }
  s.SetComplexityN(s.range(0));
  flops(s, double(n) * double(n + 1) * double(n));
}

void cblas_symm(benchmark::State& s) {
  auto n = std::size_t(s.range(0));
  int N = int(n);
  std::vector<double> a = random_vector(n * n), b = random_vector(n * n, 2), c(n * n);
  for (auto _ : s) {
    cblas_dsymm(CblasColMajor, CblasLeft, CblasUpper, N, N, 1.0, a.data(), N, b.data(), N, 0.0,
                c.data(), N);
    benchmark::ClobberMemory();
  }
  s.SetComplexityN(s.range(0));
  flops(s, 2 * double(n) * double(n) * double(n));
}

BENCHMARK(cblas_symv)->Name("cblas_dsymv")->Apply(quadratic);
BENCHMARK(cblas_ger)->Name("cblas_dger")->Apply(quadratic);
BENCHMARK(cblas_trmm)->Name("cblas_dtrmm")->Apply(cubic);
BENCHMARK(cblas_syrk)->Name("cblas_dsyrk")->Apply(cubic);
BENCHMARK(cblas_symm)->Name("cblas_dsymm")->Apply(cubic);
#endif
