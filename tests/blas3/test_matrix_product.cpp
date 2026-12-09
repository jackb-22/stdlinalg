#include <stdlinalg.hpp>

#include <cstddef>
#include <mdspan>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::matrix_product;
using stdlinalg::transposed;

template <class T>
class Gemm : public ::testing::Test {};
TYPED_TEST_SUITE(Gemm, test::ValueTypes);

// Plain triple loop, row-major result
template <class A, class B>
auto reference(A a, B b) {
  using T = typename B::value_type;
  int m = int(a.extent(0)), p = int(a.extent(1)), n = int(b.extent(1));
  std::vector<T> c(std::size_t(m * n));
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      for (int k = 0; k < p; k++) {
        c[std::size_t(i * n + j)] += a[i, k] * b[k, j];
      }
    }
  }
  return c;
}

template <class T, class LA, class LB, class LC>
void check(int m, int p, int n) {
  auto [a, A] = test::make<T, LA>(std::dextents<int, 2>(m, p), 1);
  auto [b, B] = test::make<T, LB>(std::dextents<int, 2>(p, n), 2);
  auto [e, E] = test::make<T, LC>(std::dextents<int, 2>(m, n), 3);
  auto [c, C] = test::make<T, LC>(std::dextents<int, 2>(m, n), 4);
  auto r = reference(A, B);
  auto R = std::mdspan(r.data(), m, n);

  matrix_product(A, B, C);  // C starts random: must be overwritten
  EXPECT_LINALG_NEAR(C, R, p);

  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      R[i, j] += E[i, j];
    }
  }
  matrix_product(A, B, E, C);
  EXPECT_LINALG_NEAR(C, R, p);
  matrix_product(A, B, E, E);  // C aliases E
  EXPECT_LINALG_NEAR(E, R, p);
}

template <class T>
void check_layouts(int m, int p, int n) {
  using L = std::layout_left;
  using R = std::layout_right;
  using S = std::layout_stride;
  check<T, L, L, L>(m, p, n);
  check<T, R, R, R>(m, p, n);
  check<T, S, S, S>(m, p, n);
  check<T, R, L, L>(m, p, n);
  check<T, L, S, R>(m, p, n);
}

TYPED_TEST(Gemm, MatchesReference) {
  check_layouts<TypeParam>(5, 3, 4);
  check_layouts<TypeParam>(2, 7, 6);
  check_layouts<TypeParam>(8, 8, 8);
  check_layouts<TypeParam>(1, 1, 1);
}

TYPED_TEST(Gemm, Empty) {
  check_layouts<TypeParam>(0, 3, 4);  // C has no rows
  check_layouts<TypeParam>(3, 4, 0);  // C has no columns
  check_layouts<TypeParam>(3, 0, 4);  // inner dimension 0: C = 0 and C = E
}

TYPED_TEST(Gemm, TransposedOperands) {
  auto [a, A] = test::make<TypeParam, std::layout_right>(std::dextents<int, 2>(3, 5), 1);
  auto [b, B] = test::make<TypeParam, std::layout_left>(std::dextents<int, 2>(4, 3), 2);
  auto [c, C] = test::make<TypeParam, std::layout_right>(std::dextents<int, 2>(5, 4), 3);
  auto r = reference(transposed(A), transposed(B));
  matrix_product(transposed(A), transposed(B), C);
  EXPECT_LINALG_NEAR(C, std::mdspan(r.data(), 5, 4), 3);
}

TEST(Gemm, StaticExtentsAndConstInputs) {
  std::vector<double> a{1, 2, 3, 4, 5, 6}, b{1, 0, 0, 1, 1, 1}, e{10, 20, 30, 40}, c(4);
  std::mdspan<const double, std::extents<int, 2, 3>> A(a.data());
  std::mdspan<const double, std::extents<int, 3, 2>> B(b.data());
  std::mdspan<const double, std::dextents<std::size_t, 2>> E(e.data(), 2, 2);
  std::mdspan<double, std::extents<int, 2, 2>> C(c.data());
  matrix_product(A, B, C);
  EXPECT_EQ(c, (std::vector<double>{4, 5, 10, 11}));
  matrix_product(A, B, E, C);
  EXPECT_EQ(c, (std::vector<double>{14, 25, 40, 51}));
}

// Noncommutative elements: each term is A[i, k] * B[k, j], in that order
template <class LA, class LC>
void check_order() {
  using test::mat2;
  std::vector<mat2> a(12), b(20), e(15), c(15);
  std::mdspan<mat2, std::dextents<int, 2>, LA> A(a.data(), 3, 4);
  std::mdspan<mat2, std::dextents<int, 2>> B(b.data(), 4, 5);
  std::mdspan<mat2, std::dextents<int, 2>, LC> E(e.data(), 3, 5), C(c.data(), 3, 5);
  test::fill_mat2(A, 1);
  test::fill_mat2(B, 2);
  test::fill_mat2(E, 3);
  auto r = reference(A, B);
  matrix_product(A, B, C);
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 5; j++) {
      EXPECT_EQ((C[i, j]), r[std::size_t(i * 5 + j)]);
    }
  }
  std::vector<mat2> e0 = e;
  matrix_product(A, B, E, E);  // C aliases E
  std::mdspan<mat2, std::dextents<int, 2>, LC> E0(e0.data(), 3, 5);
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 5; j++) {
      EXPECT_EQ((E[i, j]), (E0[i, j]) + r[std::size_t(i * 5 + j)]);
    }
  }
}

TEST(Gemm, KeepsProductOrder) {
  check_order<std::layout_left, std::layout_left>();
  check_order<std::layout_right, std::layout_left>();
  check_order<std::layout_left, std::layout_right>();
  check_order<std::layout_right, std::layout_right>();
}
