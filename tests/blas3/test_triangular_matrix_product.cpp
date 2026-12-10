#include <stdlinalg.hpp>

#include <complex>
#include <cstddef>
#include <mdspan>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::explicit_diagonal;
using stdlinalg::implicit_unit_diagonal;
using stdlinalg::lower_triangle;
using stdlinalg::triangular_matrix_left_product;
using stdlinalg::triangular_matrix_product;
using stdlinalg::triangular_matrix_right_product;
using stdlinalg::upper_triangle;

template <class T>
class Trmm : public ::testing::Test {};
TYPED_TEST_SUITE(Trmm, test::ValueTypes);

template <class T>
using matrix = std::mdspan<T, std::dextents<int, 2>>;

// One times anything, including a matrix of numbers
template <class T>
T one() {
  if constexpr (std::is_same_v<T, test::mat2>) {
    return {1, 0, 0, 1};
  } else {
    return T(1);
  }
}

// The triangular matrix that t and d say a is, with its zeros and ones written out
template <class A>
auto written_out(A a, auto t, auto d) {
  using T = typename A::value_type;
  constexpr bool lower = std::is_same_v<decltype(t), stdlinalg::lower_triangle_t>;
  constexpr bool unit = std::is_same_v<decltype(d), stdlinalg::implicit_unit_diagonal_t>;
  std::vector<T> f(std::size_t(a.extent(0) * a.extent(1)));
  matrix<T> F(f.data(), int(a.extent(0)), int(a.extent(1)));
  for (int i = 0; i < F.extent(0); i++) {
    for (int j = 0; j < F.extent(1); j++) {
      if (i == j) {
        F[i, j] = unit ? one<T>() : T(a[i, j]);
      } else if (lower ? j < i : j > i) {
        F[i, j] = a[i, j];
      }
    }
  }
  return f;
}

// e + a b, for matrices that are not special in any way
template <class T, class A, class B, class E>
auto reference(A a, B b, E e) {
  std::vector<T> c(std::size_t(a.extent(0) * b.extent(1)));
  matrix<T> C(c.data(), int(a.extent(0)), int(b.extent(1)));
  for (int i = 0; i < C.extent(0); i++) {
    for (int j = 0; j < C.extent(1); j++) {
      C[i, j] = e[i, j];
      for (int k = 0; k < int(b.extent(0)); k++) {
        C[i, j] += a[i, k] * b[k, j];
      }
    }
  }
  return c;
}

template <class S, class D>
void copy(S s, D d) {
  for (int i = 0; i < int(s.extent(0)); i++) {
    for (int j = 0; j < int(s.extent(1)); j++) {
      d[i, j] = s[i, j];
    }
  }
}

// All six functions, for a triangular n x n matrix A. The other matrices are n x m when they go
// on its right, and m x n when they go on its left.
template <class T, class LayoutA, class LayoutB, class LayoutC, class Extents>
void check(Extents en, int m, auto t, auto d) {
  const int n = int(en.extent(0));
  auto [a, A] = test::make<T, LayoutA>(en, 1);
  test::poison_unused(A, t, d);  // NaN wherever A must not be read
  auto f = written_out(A, t, d);
  matrix<T> F(f.data(), n, n);

  for (bool left : {true, false}) {
    SCOPED_TRACE(left ? "triangular matrix on the left" : "triangular matrix on the right");
    const std::dextents<int, 2> e =
        left ? std::dextents<int, 2>(n, m) : std::dextents<int, 2>(m, n);
    auto [b, B] = test::make<T, LayoutB>(e, 2);
    auto [x, X] = test::make<T>(e, 3);
    auto [c, C] = test::make<T, LayoutC>(e, 4);
    std::vector<T> zero(x.size());
    matrix<T> Zero(zero.data(), e);

    auto product = left ? reference<T>(F, B, Zero) : reference<T>(B, F, Zero);
    matrix<T> P(product.data(), e);
    if (left) {
      triangular_matrix_product(A, t, d, B, C);
    } else {
      triangular_matrix_product(B, A, t, d, C);
    }
    EXPECT_LINALG_NEAR(C, P, n);

    auto sum = left ? reference<T>(F, B, X) : reference<T>(B, F, X);
    matrix<T> Sum(sum.data(), e);
    if (left) {
      triangular_matrix_product(A, t, d, B, X, C);
    } else {
      triangular_matrix_product(B, A, t, d, X, C);
    }
    EXPECT_LINALG_NEAR(C, Sum, n);

    copy(X, C);
    if (left) {
      triangular_matrix_product(A, t, d, B, C, C);  // C aliases E
    } else {
      triangular_matrix_product(B, A, t, d, C, C);
    }
    EXPECT_LINALG_NEAR(C, Sum, n);

    copy(B, C);
    if (left) {
      triangular_matrix_left_product(A, t, d, C);
    } else {
      triangular_matrix_right_product(A, t, d, C);
    }
    EXPECT_LINALG_NEAR(C, P, n);
  }
}

template <class T, class Extents>
void check_all(Extents e, int m) {
  using std::layout_left, std::layout_right, std::layout_stride;
  auto layouts = [&](auto t, auto d) {
    check<T, layout_left, layout_left, layout_left>(e, m, t, d);
    check<T, layout_right, layout_right, layout_right>(e, m, t, d);
    check<T, layout_stride, layout_stride, layout_stride>(e, m, t, d);
    check<T, layout_left, layout_right, layout_stride>(e, m, t, d);
    check<T, layout_stride, layout_left, layout_right>(e, m, t, d);
    check<T, layout_right, layout_stride, layout_left>(e, m, t, d);
  };
  layouts(lower_triangle, explicit_diagonal);
  layouts(lower_triangle, implicit_unit_diagonal);
  layouts(upper_triangle, explicit_diagonal);
  layouts(upper_triangle, implicit_unit_diagonal);
}

TYPED_TEST(Trmm, MatchesReference) {
  check_all<TypeParam>(std::dextents<int, 2>(6, 6), 4);
  check_all<TypeParam>(std::dextents<int, 2>(4, 4), 7);
  check_all<TypeParam>(std::extents<int, 3, 3>{}, 3);
  check_all<TypeParam>(std::dextents<int, 2>(1, 1), 3);
  check_all<TypeParam>(std::dextents<int, 2>(5, 5), 1);
}

TYPED_TEST(Trmm, Empty) {
  check_all<TypeParam>(std::dextents<int, 2>(0, 0), 3);
  check_all<TypeParam>(std::dextents<int, 2>(3, 3), 0);
  check_all<TypeParam>(std::dextents<int, 2>(0, 0), 0);
}

// [[2, 0], [3, 4]] and [[1, 0], [3, 1]], whose top right corner is not read
TEST(Trmm, KnownProducts) {
  std::vector<double> a{2, -9, 3, 4}, b{1, 10, 100, 1000}, e{1, 2, 3, 4}, c{-7, -7, -7, -7};
  std::mdspan<const double, std::extents<int, 2, 2>> A(a.data()), B(b.data()), E(e.data());
  std::mdspan<double, std::extents<int, 2, 2>> C(c.data());
  using V = std::vector<double>;

  triangular_matrix_product(A, lower_triangle, explicit_diagonal, B, C);
  EXPECT_EQ(c, (V{2, 20, 403, 4030}));  // what C held before does not matter
  triangular_matrix_product(A, lower_triangle, implicit_unit_diagonal, B, C);
  EXPECT_EQ(c, (V{1, 10, 103, 1030}));
  triangular_matrix_product(B, A, lower_triangle, explicit_diagonal, C);
  EXPECT_EQ(c, (V{32, 40, 3200, 4000}));
  triangular_matrix_product(B, A, lower_triangle, implicit_unit_diagonal, C);
  EXPECT_EQ(c, (V{31, 10, 3100, 1000}));

  triangular_matrix_product(A, lower_triangle, explicit_diagonal, B, E, C);
  EXPECT_EQ(c, (V{3, 22, 406, 4034}));
  triangular_matrix_product(B, A, lower_triangle, explicit_diagonal, E, C);
  EXPECT_EQ(c, (V{33, 42, 3203, 4004}));

  c = b;
  triangular_matrix_left_product(A, lower_triangle, explicit_diagonal, C);
  EXPECT_EQ(c, (V{2, 20, 403, 4030}));
  c = b;
  triangular_matrix_right_product(A, lower_triangle, explicit_diagonal, C);
  EXPECT_EQ(c, (V{32, 40, 3200, 4000}));
}

// A real triangular matrix times a complex matrix, as views, with different index types
TEST(Trmm, MixedTypesAndViews) {
  using cd = std::complex<double>;
  std::vector<double> a{2, 3, 0, 4};  // upper triangular
  std::vector<cd> b{{1, 1}, {0, 2}}, c(2);
  std::mdspan<const double, std::extents<std::size_t, 2, 2>> A(a.data());
  std::mdspan<const cd, std::extents<int, 2, 1>> B(b.data());
  std::mdspan<cd, std::extents<short, 2, 1>> C(c.data());
  triangular_matrix_product(A, upper_triangle, explicit_diagonal, B, C);
  EXPECT_EQ(c, (std::vector<cd>{{2, 8}, {0, 8}}));
  triangular_matrix_product(stdlinalg::scaled(2.0, A), upper_triangle, explicit_diagonal,
                            stdlinalg::conjugated(B), C);
  EXPECT_EQ(c, (std::vector<cd>{{4, -16}, {0, -16}}));

  // The transpose of the product: C^T = B^T A^T, with A^T lower triangular and on the right
  std::vector<cd> r(2);
  std::mdspan<cd, std::extents<short, 1, 2>> R(r.data());
  triangular_matrix_product(stdlinalg::transposed(B), stdlinalg::transposed(A), lower_triangle,
                            explicit_diagonal, R);
  EXPECT_EQ(r, (std::vector<cd>{{2, 8}, {0, 8}}));
}

// Noncommutative elements: each term is an element of the left matrix times one of the right
template <class Layout>
void check_order(auto t, auto d) {
  using test::mat2;
  std::vector<mat2> a(16), b(16), c(16), e(16);
  std::mdspan<mat2, std::dextents<int, 2>, Layout> A(a.data(), 4, 4), B(b.data(), 4, 4),
      C(c.data(), 4, 4), E(e.data(), 4, 4);
  test::fill_mat2(A, 1);
  test::fill_mat2(B, 2);
  test::fill_mat2(E, 3);
  auto f = written_out(A, t, d);
  matrix<mat2> F(f.data(), 4, 4);

  auto expect = [&](std::vector<mat2> r) {
    matrix<mat2> R(r.data(), 4, 4);
    for (int i = 0; i < 4; i++) {
      for (int j = 0; j < 4; j++) {
        EXPECT_EQ((C[i, j]), (R[i, j])) << i << ", " << j;
      }
    }
  };
  triangular_matrix_product(A, t, d, B, E, C);
  expect(reference<mat2>(F, B, E));
  triangular_matrix_product(B, A, t, d, E, C);
  expect(reference<mat2>(B, F, E));
}

TEST(Trmm, KeepsProductOrder) {
  check_order<std::layout_left>(lower_triangle, explicit_diagonal);
  check_order<std::layout_left>(upper_triangle, implicit_unit_diagonal);
  check_order<std::layout_right>(lower_triangle, implicit_unit_diagonal);
  check_order<std::layout_right>(upper_triangle, explicit_diagonal);
}

template <class... Args>
concept can_trmm = requires(Args... args) { triangular_matrix_product(args...); };
template <class... Args>
concept can_left = requires(Args... args) { triangular_matrix_left_product(args...); };
template <class... Args>
concept can_right = requires(Args... args) { triangular_matrix_right_product(args...); };

using mat = matrix<double>;
using const_mat = matrix<const double>;
using vec = std::mdspan<double, std::dextents<int, 1>>;
using lower_t = stdlinalg::lower_triangle_t;
using unit_t = stdlinalg::implicit_unit_diagonal_t;

static_assert(can_trmm<const_mat, lower_t, unit_t, const_mat, mat>);
static_assert(can_trmm<const_mat, const_mat, lower_t, unit_t, mat>);
static_assert(can_trmm<const_mat, lower_t, unit_t, const_mat, const_mat, mat>);
static_assert(can_trmm<const_mat, const_mat, lower_t, unit_t, const_mat, mat>);
static_assert(can_left<const_mat, lower_t, unit_t, mat> &&
              can_right<const_mat, lower_t, unit_t, mat>);

static_assert(!can_trmm<mat, unit_t, lower_t, mat, mat>);        // t and d swapped
static_assert(!can_trmm<mat, mat, unit_t, lower_t, mat>);        // t and d swapped
static_assert(!can_trmm<mat, lower_t, unit_t, vec, vec>);        // not matrices
static_assert(!can_trmm<mat, lower_t, unit_t, mat, const_mat>);  // C is read-only
static_assert(!can_left<mat, lower_t, unit_t, const_mat>);       // C is read-only
static_assert(!can_right<mat, lower_t, unit_t, const_mat>);      // C is read-only
static_assert(!can_left<mat, lower_t, mat> && !can_right<mat, unit_t, mat>);
