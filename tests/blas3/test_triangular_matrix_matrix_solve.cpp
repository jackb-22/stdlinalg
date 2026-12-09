#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::triangular_matrix_matrix_left_solve;
using stdlinalg::triangular_matrix_matrix_right_solve;

template <class T>
class Trsm : public ::testing::Test {};
TYPED_TEST_SUITE(Trsm, test::ValueTypes);

template <class A>
auto tri(A a, auto t, auto d, int i, int j) {
  using T = typename A::value_type;
  bool lower = std::is_same_v<decltype(t), stdlinalg::lower_triangle_t>;
  bool unit = std::is_same_v<decltype(d), stdlinalg::implicit_unit_diagonal_t>;
  if (i == j) {
    return unit ? T(1) : stdlinalg::detail::at(a, i, j);
  }
  return (lower ? j < i : j > i) ? stdlinalg::detail::at(a, i, j) : T(0);
}

template <class A>
void condition(A a) {
  using T = typename A::value_type;
  for (int i = 0; i < a.extent(0); i++) {
    for (int j = 0; j < a.extent(1); j++) {
      if (i != j && stdlinalg::detail::is_layout_blas_packed<typename A::layout_type> && i > j) {
        continue;
      }
      stdlinalg::detail::at(a, i, j) =
          i == j ? stdlinalg::detail::at(a, i, j) + T(2)
                 : stdlinalg::detail::at(a, i, j) / test::real_t<T>(a.extent(0));
    }
  }
}

template <bool Right, class A, class X>
auto multiply_back(A a, auto t, auto d, X x) {
  int m = int(x.extent(0)), n = int(x.extent(1)), p = int(a.extent(0));
  std::vector<typename X::value_type> r(std::size_t(m * n));
  auto R = stdlinalg::detail::mds::mdspan(r.data(), m, n);
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      for (int k = 0; k < p; k++) {
        stdlinalg::detail::at(R, i, j) += Right
                                              ? stdlinalg::detail::at(x, i, k) * tri(a, t, d, k, j)
                                              : tri(a, t, d, i, k) * stdlinalg::detail::at(x, k, j);
      }
    }
  }
  return r;
}

template <class S, class D>
void copy(S s, D d) {
  for (int i = 0; i < s.extent(0); i++) {
    for (int j = 0; j < s.extent(1); j++) {
      stdlinalg::detail::at(d, i, j) = stdlinalg::detail::at(s, i, j);
    }
  }
}

template <class T, class Layout, class XLayout>
void check(int n, int m, auto t, auto d) {
  auto [a, A] = test::make<T, Layout>(stdlinalg::detail::mds::dextents<int, 2>(n, n), 1);
  condition(A);
  test::poison_unused(A, t, d);
  auto [bl, BL] = test::make<T, stdlinalg::detail::mds::layout_left>(
      stdlinalg::detail::mds::dextents<int, 2>(n, m), 2);
  auto [br, BR] = test::make<T, stdlinalg::detail::mds::layout_right>(
      stdlinalg::detail::mds::dextents<int, 2>(m, n), 3);
  auto [xl, XL] = test::make<T, XLayout>(stdlinalg::detail::mds::dextents<int, 2>(n, m), 4);
  auto [xr, XR] = test::make<T, XLayout>(stdlinalg::detail::mds::dextents<int, 2>(m, n), 5);

  triangular_matrix_matrix_left_solve(A, t, d, BL, XL);
  auto l = multiply_back<false>(A, t, d, XL);
  EXPECT_LINALG_NEAR(stdlinalg::detail::mds::mdspan(l.data(), n, m), BL);

  triangular_matrix_matrix_right_solve(A, t, d, BR, XR);
  auto r = multiply_back<true>(A, t, d, XR);
  EXPECT_LINALG_NEAR(stdlinalg::detail::mds::mdspan(r.data(), m, n), BR);

  auto [cl, CL] = test::make<T, XLayout>(stdlinalg::detail::mds::dextents<int, 2>(n, m), 6);
  auto [cr, CR] = test::make<T, XLayout>(stdlinalg::detail::mds::dextents<int, 2>(m, n), 7);
  copy(BL, CL);
  copy(BR, CR);
  triangular_matrix_matrix_left_solve(A, t, d, CL);
  EXPECT_LINALG_NEAR(CL, XL);
  triangular_matrix_matrix_right_solve(A, t, d, CR);
  EXPECT_LINALG_NEAR(CR, XR);
}

template <class T>
void check_all(int n, int m) {
  using stdlinalg::explicit_diagonal, stdlinalg::implicit_unit_diagonal;
  using stdlinalg::lower_triangle, stdlinalg::upper_triangle;
  auto layouts = [&](auto t, auto d) {
    check<T, stdlinalg::detail::mds::layout_left, stdlinalg::detail::mds::layout_right>(n, m, t, d);
    check<T, stdlinalg::detail::mds::layout_right, stdlinalg::detail::mds::layout_left>(n, m, t, d);
    check<T, stdlinalg::detail::mds::layout_stride, stdlinalg::detail::mds::layout_stride>(n, m, t,
                                                                                           d);
    check<T, stdlinalg::detail::mds::layout_left, stdlinalg::detail::mds::layout_left>(n, m, t, d);
    check<T, stdlinalg::detail::mds::layout_right, stdlinalg::detail::mds::layout_right>(n, m, t,
                                                                                         d);
  };
  layouts(lower_triangle, explicit_diagonal);
  layouts(lower_triangle, implicit_unit_diagonal);
  layouts(upper_triangle, explicit_diagonal);
  layouts(upper_triangle, implicit_unit_diagonal);
}

TYPED_TEST(Trsm, MultipliesBack) {
  check_all<TypeParam>(8, 5);
  check_all<TypeParam>(5, 8);
  check_all<TypeParam>(1, 3);
  check_all<TypeParam>(0, 3);
  check_all<TypeParam>(4, 0);
}

TYPED_TEST(Trsm, PackedLayouts) {
  using stdlinalg::column_major_t, stdlinalg::row_major_t;
  using stdlinalg::explicit_diagonal, stdlinalg::implicit_unit_diagonal;
  using stdlinalg::layout_blas_packed, stdlinalg::lower_triangle, stdlinalg::lower_triangle_t;
  using stdlinalg::upper_triangle, stdlinalg::upper_triangle_t;
  check<TypeParam, layout_blas_packed<upper_triangle_t, column_major_t>,
        stdlinalg::detail::mds::layout_left>(5, 3, upper_triangle, explicit_diagonal);
  check<TypeParam, layout_blas_packed<upper_triangle_t, row_major_t>,
        stdlinalg::detail::mds::layout_right>(5, 3, upper_triangle, implicit_unit_diagonal);
  check<TypeParam, layout_blas_packed<lower_triangle_t, column_major_t>,
        stdlinalg::detail::mds::layout_right>(5, 3, lower_triangle, implicit_unit_diagonal);
  check<TypeParam, layout_blas_packed<lower_triangle_t, row_major_t>,
        stdlinalg::detail::mds::layout_left>(5, 3, lower_triangle, explicit_diagonal);
}

TEST(Trsm, StaticExtentsAndDivide) {
  std::vector<double> a{2, 0, 1, 4}, b{2, 4, 9, 18}, x(4);
  stdlinalg::detail::mds::mdspan<const double, stdlinalg::detail::mds::extents<int, 2, 2>> A(
      a.data());
  stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::extents<int, 2, 2>> B(b.data()),
      X(x.data());
  int calls = 0;
  auto divide = [&](double p, double q) {
    calls++;
    return p / q;
  };
  triangular_matrix_matrix_left_solve(A, stdlinalg::lower_triangle, stdlinalg::explicit_diagonal, B,
                                      X, divide);
  EXPECT_EQ(calls, 4);
  EXPECT_EQ(x, (std::vector<double>{1, 2, 2, 4}));

  triangular_matrix_matrix_right_solve(A, stdlinalg::lower_triangle, stdlinalg::explicit_diagonal,
                                       B, divide);
  EXPECT_EQ(calls, 8);
  EXPECT_EQ(b, (std::vector<double>{0.5, 1, 2.25, 4.5}));
}

template <bool Right, class A, class X, class B>
void product(A a, auto t, auto d, X x, B b) {
  bool lower = std::is_same_v<decltype(t), stdlinalg::lower_triangle_t>;
  bool unit = std::is_same_v<decltype(d), stdlinalg::implicit_unit_diagonal_t>;
  auto in = [&](int i, int j) { return i == j || (lower ? j < i : j > i); };
  for (int i = 0; i < b.extent(0); i++) {
    for (int j = 0; j < b.extent(1); j++) {
      test::mat2 s{};
      for (int k = 0; k < a.extent(0); k++) {
        if (Right && in(k, j)) {
          s += k == j && unit ? stdlinalg::detail::at(x, i, k)
                              : stdlinalg::detail::at(x, i, k) * stdlinalg::detail::at(a, k, j);
        } else if (!Right && in(i, k)) {
          s += i == k && unit ? stdlinalg::detail::at(x, k, j)
                              : stdlinalg::detail::at(a, i, k) * stdlinalg::detail::at(x, k, j);
        }
      }
      stdlinalg::detail::at(b, i, j) = s;
    }
  }
}

template <class Layout, class XLayout>
void check_order(auto t, auto d) {
  using M =
      stdlinalg::detail::mds::mdspan<test::mat2, stdlinalg::detail::mds::dextents<int, 2>, XLayout>;
  std::vector<test::mat2> a(16), x(12), b(12), r(12);
  stdlinalg::detail::mds::mdspan<test::mat2, stdlinalg::detail::mds::dextents<int, 2>, Layout> A(
      a.data(), 4, 4);
  test::fill_mat2(A, 1);
  for (bool right : {false, true}) {
    M X(x.data(), right ? 3 : 4, right ? 4 : 3), B(b.data(), X.extents()), R(r.data(), X.extents());
    test::fill_mat2(X, 2);
    if (right) {
      product<true>(A, t, d, X, B);
      triangular_matrix_matrix_right_solve(A, t, d, B, R, test::right_divide);
      EXPECT_EQ(r, x);
      triangular_matrix_matrix_right_solve(A, t, d, B, test::right_divide);
    } else {
      product<false>(A, t, d, X, B);
      triangular_matrix_matrix_left_solve(A, t, d, B, R, test::left_divide);
      EXPECT_EQ(r, x);
      triangular_matrix_matrix_left_solve(A, t, d, B, test::left_divide);
    }
    EXPECT_EQ(b, x);
  }
}

TEST(Trsm, KeepsProductOrder) {
  using stdlinalg::explicit_diagonal, stdlinalg::implicit_unit_diagonal;
  using stdlinalg::lower_triangle, stdlinalg::upper_triangle;
  auto all = [](auto t, auto d) {
    check_order<stdlinalg::detail::mds::layout_left, stdlinalg::detail::mds::layout_left>(t, d);
    check_order<stdlinalg::detail::mds::layout_left, stdlinalg::detail::mds::layout_right>(t, d);
    check_order<stdlinalg::detail::mds::layout_right, stdlinalg::detail::mds::layout_left>(t, d);
    check_order<stdlinalg::detail::mds::layout_right, stdlinalg::detail::mds::layout_right>(t, d);
  };
  all(lower_triangle, explicit_diagonal);
  all(lower_triangle, implicit_unit_diagonal);
  all(upper_triangle, explicit_diagonal);
  all(upper_triangle, implicit_unit_diagonal);
}
