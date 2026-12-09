#include <stdlinalg.hpp>

#include <cstddef>
#include <mdspan>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::matrix_vector_product;
using stdlinalg::transposed;

template <class T>
class Gemv : public ::testing::Test {};
TYPED_TEST_SUITE(Gemv, test::ValueTypes);

template <class A, class X>
auto reference(A a, X x) {
  std::vector<typename X::value_type> y(std::size_t(a.extent(0)));
  for (int i = 0; i < int(a.extent(0)); i++) {
    for (int j = 0; j < int(a.extent(1)); j++) {
      y[std::size_t(i)] += a[i, j] * x[j];
    }
  }
  return y;
}

template <class T, class Layout>
void check(int m, int n) {
  auto [a, A] = test::make<T, Layout>(std::dextents<int, 2>(m, n), 1);
  auto [x, X] = test::make<T, std::layout_stride>(std::dextents<int, 1>(n), 2);
  auto [y, Y] = test::make<T>(std::dextents<int, 1>(m), 3);
  auto [z, Z] = test::make<T>(std::dextents<int, 1>(m), 4);
  auto r = reference(A, X);
  auto R = std::mdspan(r.data(), m);

  matrix_vector_product(A, X, Z);  // z starts random: must be overwritten
  EXPECT_LINALG_NEAR(Z, R, n);

  for (int i = 0; i < m; i++) {
    r[std::size_t(i)] += Y[i];
  }
  matrix_vector_product(A, X, Y, Z);
  EXPECT_LINALG_NEAR(Z, R, n);
  matrix_vector_product(A, X, Y, Y);  // z aliases y
  EXPECT_LINALG_NEAR(Y, R, n);
}

template <class T>
void check_shapes(int m, int n) {
  check<T, std::layout_left>(m, n);
  check<T, std::layout_right>(m, n);
  check<T, std::layout_stride>(m, n);
}

TYPED_TEST(Gemv, MatchesReference) {
  check_shapes<TypeParam>(5, 3);  // tall
  check_shapes<TypeParam>(3, 7);  // wide
  check_shapes<TypeParam>(6, 6);
  check_shapes<TypeParam>(1, 1);
}

TYPED_TEST(Gemv, Empty) {
  check_shapes<TypeParam>(0, 4);  // y is empty
  check_shapes<TypeParam>(4, 0);  // x is empty: y = 0 and z = y
}

TYPED_TEST(Gemv, TransposedMatrix) {
  auto [a, A] = test::make<TypeParam, std::layout_right>(std::dextents<int, 2>(3, 5), 1);
  auto [x, X] = test::make<TypeParam>(std::dextents<int, 1>(3), 2);
  auto [y, Y] = test::make<TypeParam>(std::dextents<int, 1>(5), 3);
  auto r = reference(transposed(A), X);
  matrix_vector_product(transposed(A), X, Y);
  EXPECT_LINALG_NEAR(Y, std::mdspan(r.data(), 5), 3);
}

TEST(Gemv, StaticExtentsAndConstInputs) {
  std::vector<double> a{1, 2, 3, 4, 5, 6}, x{1, 0, -1}, y{10, 20}, z(2);
  std::mdspan<const double, std::extents<int, 2, 3>> A(a.data());
  std::mdspan<const double, std::extents<int, 3>> X(x.data());
  std::mdspan<const double, std::dextents<std::size_t, 1>> Y(y.data(), 2);
  std::mdspan<double, std::extents<int, 2>> Z(z.data());
  matrix_vector_product(A, X, Z);
  EXPECT_EQ(z, (std::vector<double>{-2, -2}));
  matrix_vector_product(A, X, Y, Z);
  EXPECT_EQ(z, (std::vector<double>{8, 18}));
}

// Noncommutative elements: each term is A[i, j] * x[j], in that order
template <class Layout>
void check_order() {
  using test::mat2;
  std::vector<mat2> a(12), x(4), y(3), z(3);
  std::mdspan<mat2, std::dextents<int, 2>, Layout> A(a.data(), 3, 4);
  auto X = std::mdspan(x.data(), 4);
  auto Y = std::mdspan(y.data(), 3);
  test::fill_mat2(A, 1);
  test::fill_mat2(X, 2);
  test::fill_mat2(Y, 3);
  auto ref = reference(A, X);
  matrix_vector_product(A, X, std::mdspan(z.data(), 3));
  EXPECT_EQ(z, ref);
  for (std::size_t i = 0; i < 3; i++) {
    ref[i] += y[i];
  }
  matrix_vector_product(A, X, Y, Y);
  EXPECT_EQ(y, ref);
}

TEST(Gemv, KeepsProductOrder) {
  check_order<std::layout_left>();
  check_order<std::layout_right>();
}
