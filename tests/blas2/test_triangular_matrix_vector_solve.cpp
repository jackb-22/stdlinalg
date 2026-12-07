#include <stdlinalg.hpp>

#include <algorithm>
#include <mdspan>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::triangular_matrix_vector_product;
using stdlinalg::triangular_matrix_vector_solve;

template <class T>
class Trsv : public ::testing::Test {};
TYPED_TEST_SUITE(Trsv, test::ValueTypes);

template <class A>
void condition(A a) {
  using T = typename A::value_type;
  for (int i = 0; i < a.extent(0); i++) {
    for (int j = 0; j < a.extent(1); j++) {
      a[i, j] = i == j ? a[i, j] + T(2) : a[i, j] / test::real_t<T>(a.extent(0));
    }
  }
}

template <class T, class Layout, class Extents>
void check(Extents e, auto t, auto d) {
  int n = int(e.extent(0));
  auto [a, A] = test::make<T, Layout>(e, 1);
  auto [b, B] = test::make<T, std::layout_stride>(std::dextents<int, 1>(n), 2);
  auto [x, X] = test::make<T>(std::dextents<int, 1>(n), 3);
  condition(A);
  test::poison_unused(A, t, d);

  triangular_matrix_vector_solve(A, t, d, B, X);
  triangular_matrix_vector_product(A, t, d, X);
  EXPECT_LINALG_NEAR(X, B);

  std::vector<T> c(b);
  auto C = std::mdspan(c.data(), B.mapping());
  triangular_matrix_vector_solve(A, t, d, C);
  triangular_matrix_vector_product(A, t, d, C);
  EXPECT_LINALG_NEAR(C, B);
}

template <class T, class Extents>
void check_all(Extents e) {
  using stdlinalg::explicit_diagonal, stdlinalg::implicit_unit_diagonal;
  using stdlinalg::lower_triangle, stdlinalg::upper_triangle;
  auto layouts = [&](auto t, auto d) {
    check<T, std::layout_left>(e, t, d);
    check<T, std::layout_right>(e, t, d);
    check<T, std::layout_stride>(e, t, d);
  };
  layouts(lower_triangle, explicit_diagonal);
  layouts(lower_triangle, implicit_unit_diagonal);
  layouts(upper_triangle, explicit_diagonal);
  layouts(upper_triangle, implicit_unit_diagonal);
}

TYPED_TEST(Trsv, MultipliesBack) {
  check_all<TypeParam>(std::dextents<int, 2>(12, 12));
  check_all<TypeParam>(std::extents<int, 4, 4>{});
  check_all<TypeParam>(std::dextents<int, 2>(1, 1));
  check_all<TypeParam>(std::dextents<int, 2>(0, 0));
}

TEST(Trsv, UsesTheGivenDivide) {
  std::vector<double> a{2, 0, 1, 4}, b{2, 9}, x(2);
  auto A = std::mdspan(a.data(), 2, 2);
  int calls = 0;
  auto divide = [&](double p, double q) {
    calls++;
    return p * (1 / q);
  };
  triangular_matrix_vector_solve(A, stdlinalg::lower_triangle, stdlinalg::explicit_diagonal,
                                 std::mdspan(b.data(), 2), std::mdspan(x.data(), 2), divide);
  EXPECT_EQ(calls, 2);
  EXPECT_EQ(x, (std::vector<double>{1, 2}));

  triangular_matrix_vector_solve(A, stdlinalg::lower_triangle, stdlinalg::explicit_diagonal,
                                 std::mdspan(b.data(), 2), divide);
  EXPECT_EQ(calls, 4);
  EXPECT_EQ(b, x);
}
