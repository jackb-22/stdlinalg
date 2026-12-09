#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>

#include "common.hpp"

using stdlinalg::explicit_diagonal;
using stdlinalg::lower_triangle;
using V = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<std::size_t, 1>>;
template <class Layout>
using M = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<std::size_t, 2>,
                                         Layout>;

template <class Layout>
void trmv(benchmark::State& s) {
  auto n = std::size_t(s.range(0));
  std::vector<double> a, x = random_vector(n, 2), y(n);
  auto A = triangular<Layout>(a, n);
  for (auto _ : s) {
    stdlinalg::triangular_matrix_vector_product(A, lower_triangle, explicit_diagonal,
                                                V(x.data(), n), V(y.data(), n));
    benchmark::ClobberMemory();
  }
  s.SetComplexityN(s.range(0));
  flops(s, double(n) * double(n));
}

template <class Layout>
void trsv(benchmark::State& s) {
  auto n = std::size_t(s.range(0));
  std::vector<double> a, b = random_vector(n, 2), x(n);
  auto A = triangular<Layout>(a, n);
  for (auto _ : s) {
    stdlinalg::triangular_matrix_vector_solve(A, lower_triangle, explicit_diagonal, V(b.data(), n),
                                              V(x.data(), n));
    benchmark::ClobberMemory();
  }
  s.SetComplexityN(s.range(0));
  flops(s, double(n) * double(n));
}

// Worst ||A x_k - b_k|| / ||b_k|| over the columns of A X = B, measured with our own
// triangular_matrix_vector_product, add, vector_two_norm and vector_idx_abs_max
template <class A, class Triangle, class X>
double residual(A a, Triangle t, X x, X b) {
  using W =
      stdlinalg::detail::mds::mdspan<long double, stdlinalg::detail::mds::dextents<std::size_t, 1>>;
  std::size_t n = x.extent(0), m = x.extent(1);
  std::vector<long double> xk(n), bk(n), r(n), worst(m);
  for (std::size_t k = 0; k < m; k++) {
    for (std::size_t i = 0; i < n; i++) {
      xk[i] = stdlinalg::detail::at(x, i, k);
      bk[i] = -stdlinalg::detail::at(b, i, k);
    }
    stdlinalg::triangular_matrix_vector_product(a, t, explicit_diagonal, W(xk.data(), n),
                                                W(r.data(), n));
    stdlinalg::add(W(r.data(), n), W(bk.data(), n), W(r.data(), n));
    worst[k] =
        stdlinalg::vector_two_norm(W(r.data(), n)) / stdlinalg::vector_two_norm(W(bk.data(), n));
  }
  return double(stdlinalg::detail::at(worst, stdlinalg::vector_idx_abs_max(W(worst.data(), m)))) /
         std::numeric_limits<double>::epsilon();
}

template <bool Right, class Layout>
void trsm(benchmark::State& s) {
  auto n = std::size_t(s.range(0));
  std::vector<double> a, b = random_vector(n * n, 2), x(n * n);
  auto A = triangular<Layout>(a, n);
  M<Layout> B(b.data(), n, n), X(x.data(), n, n);
  for (auto _ : s) {
    if constexpr (Right) {
      stdlinalg::triangular_matrix_matrix_right_solve(A, lower_triangle, explicit_diagonal, B, X);
    } else {
      stdlinalg::triangular_matrix_matrix_left_solve(A, lower_triangle, explicit_diagonal, B, X);
    }
    benchmark::ClobberMemory();
  }
  s.SetComplexityN(s.range(0));
  flops(s, double(n) * double(n) * double(n));
  if constexpr (Right) {
    using stdlinalg::transposed;
    s.counters["residual/eps"] =
        residual(transposed(A), stdlinalg::upper_triangle, transposed(X), transposed(B));
  } else {
    s.counters["residual/eps"] = residual(A, lower_triangle, X, B);
  }
}

BENCHMARK(trmv<stdlinalg::detail::mds::layout_left>)->Apply(quadratic);
BENCHMARK(trmv<stdlinalg::detail::mds::layout_right>)->Apply(quadratic);
BENCHMARK(trsv<stdlinalg::detail::mds::layout_left>)->Apply(quadratic);
BENCHMARK(trsv<stdlinalg::detail::mds::layout_right>)->Apply(quadratic);
BENCHMARK(trsm<false, stdlinalg::detail::mds::layout_left>)->Apply(cubic);
BENCHMARK(trsm<false, stdlinalg::detail::mds::layout_right>)->Apply(cubic);
BENCHMARK(trsm<true, stdlinalg::detail::mds::layout_left>)->Apply(cubic);
BENCHMARK(trsm<true, stdlinalg::detail::mds::layout_right>)->Apply(cubic);

#ifdef STDLINALG_BENCH_CBLAS
template <int Op>
void cblas(benchmark::State& s) {
  auto n = std::size_t(s.range(0));
  int N = int(n);
  std::vector<double> a, b = random_vector(Op == 2 ? n * n : n, 2), x(b.size());
  auto A = triangular<stdlinalg::detail::mds::layout_left>(a, n);
  for (auto _ : s) {
    std::ranges::copy(b, x.begin());
    if constexpr (Op == 0) {
      cblas_dtrmv(CblasColMajor, CblasLower, CblasNoTrans, CblasNonUnit, N, A.data_handle(), N,
                  x.data(), 1);
    } else if constexpr (Op == 1) {
      cblas_dtrsv(CblasColMajor, CblasLower, CblasNoTrans, CblasNonUnit, N, A.data_handle(), N,
                  x.data(), 1);
    } else {
      cblas_dtrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasNonUnit, N, N, 1.0,
                  A.data_handle(), N, x.data(), N);
    }
    benchmark::ClobberMemory();
  }
  s.SetComplexityN(s.range(0));
  flops(s, Op == 2 ? double(n) * double(n) * double(n) : double(n) * double(n));
}

BENCHMARK(cblas<0>)->Name("cblas_dtrmv")->Apply(quadratic);
BENCHMARK(cblas<1>)->Name("cblas_dtrsv")->Apply(quadratic);
BENCHMARK(cblas<2>)->Name("cblas_dtrsm")->Apply(cubic);
#endif
