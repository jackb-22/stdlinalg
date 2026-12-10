#include <stdlinalg.hpp>

#include <complex>
#include <cstddef>
#include <mdspan>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::lower_triangle;
using stdlinalg::symmetric_matrix_vector_product;
using stdlinalg::upper_triangle;

template <class T>
class Symv : public ::testing::Test {};
TYPED_TEST_SUITE(Symv, test::ValueTypes);

// y = S x, where S is the symmetric matrix that triangle t of a describes. Nothing is conjugated,
// also if it is complex.
template <class A, class X>
auto reference(A a, auto t, X x) {
  using T = typename X::value_type;
  constexpr bool lower = std::is_same_v<decltype(t), stdlinalg::lower_triangle_t>;
  std::vector<T> y(std::size_t(x.extent(0)));
  for (int i = 0; i < int(a.extent(0)); i++) {
    for (int j = 0; j < int(a.extent(1)); j++) {
      const bool stored = lower ? j <= i : j >= i;
      y[std::size_t(i)] += T(stored ? a[i, j] : a[j, i]) * x[j];
    }
  }
  return y;
}

template <class T, class Layout, class Extents>
void check(Extents e, auto t) {
  const int n = int(e.extent(0));
  auto [a, A] = test::make<T, Layout>(e, 1);
  test::poison_unused(A, t, stdlinalg::explicit_diagonal);  // NaN outside t
  auto [x, X] = test::make<T, std::layout_stride>(std::dextents<int, 1>(n), 2);
  auto [y, Y] = test::make<T>(std::dextents<int, 1>(n), 3);
  auto [z, Z] = test::make<T, std::layout_stride>(std::dextents<int, 1>(n), 4);
  auto r = reference(A, t, X);
  auto R = std::mdspan(r.data(), n);

  symmetric_matrix_vector_product(A, t, X, Z);
  EXPECT_LINALG_NEAR(Z, R, n);

  for (int i = 0; i < n; i++) {
    r[std::size_t(i)] += Y[i];
  }
  symmetric_matrix_vector_product(A, t, X, Y, Z);
  EXPECT_LINALG_NEAR(Z, R, n);
  symmetric_matrix_vector_product(A, t, X, Y, Y);  // z aliases y
  EXPECT_LINALG_NEAR(Y, R, n);
}

template <class T, class Extents>
void check_all(Extents e) {
  auto layouts = [&](auto t) {
    check<T, std::layout_left>(e, t);
    check<T, std::layout_right>(e, t);
    check<T, std::layout_stride>(e, t);
  };
  layouts(lower_triangle);
  layouts(upper_triangle);
}

TYPED_TEST(Symv, MatchesReference) {
  check_all<TypeParam>(std::dextents<int, 2>(9, 9));
  check_all<TypeParam>(std::extents<int, 4, 4>{});
  check_all<TypeParam>(std::dextents<int, 2>(1, 1));
  check_all<TypeParam>(std::dextents<int, 2>(0, 0));
}

// [[1, 2, 3], [2, 4, 5], [3, 5, 6]] times [1, 10, 100]
template <class Layout>
void check_known(auto t, std::vector<double> a) {
  std::mdspan<const double, std::dextents<int, 2>, Layout> A(a.data(), 3, 3);
  std::vector<double> x{1, 10, 100}, y{1, 2, 3}, z{-7, -7, -7};
  auto X = std::mdspan(x.data(), 3), Y = std::mdspan(y.data(), 3), Z = std::mdspan(z.data(), 3);
  symmetric_matrix_vector_product(A, t, X, Z);  // what z held before does not matter
  EXPECT_EQ(z, (std::vector<double>{321, 542, 653}));
  symmetric_matrix_vector_product(A, t, X, Y, Z);
  EXPECT_EQ(z, (std::vector<double>{322, 544, 656}));
}

TEST(Symv, KnownProduct) {
  check_known<std::layout_right>(upper_triangle, {1, 2, 3, -9, 4, 5, -9, -9, 6});
  check_known<std::layout_right>(lower_triangle, {1, -9, -9, 2, 4, -9, 3, 5, 6});
  check_known<std::layout_left>(upper_triangle, {1, -9, -9, 2, 4, -9, 3, 5, 6});
  check_known<std::layout_left>(lower_triangle, {1, 2, 3, -9, 4, 5, -9, -9, 6});
}

// Unlike the Hermitian product, this uses a complex matrix as it is: the mirrored elements are not
// conjugated, and the imaginary part of the diagonal counts
TEST(Symv, ComplexIsNotConjugated) {
  using C = std::complex<double>;
  std::vector<C> a{{1, 1}, {2, 3}, {0, 0}, {0, -1}}, x{{1, 0}, {0, 1}}, y(2);
  symmetric_matrix_vector_product(std::mdspan(a.data(), 2, 2), upper_triangle,
                                  std::mdspan(x.data(), 2), std::mdspan(y.data(), 2));
  // [[1+i, 2+3i], [2+3i, -i]] times [1, i]
  EXPECT_EQ(y, (std::vector<C>{{-2, 3}, {3, 3}}));
}

// A real matrix times a complex vector, with extents and index types of every kind
TEST(Symv, MixedTypesAndViews) {
  using C = std::complex<double>;
  std::vector<double> a{1, 2, 0, 3};
  std::vector<C> x{{1, 1}, {0, 2}}, y{{10, 0}, {0, 20}}, z(2);
  std::mdspan<const double, std::extents<std::size_t, 2, 2>> A(a.data());
  std::mdspan<const C, std::extents<int, 2>> X(x.data());
  std::mdspan<const C, std::dextents<std::size_t, 1>> Y(y.data(), 2);
  std::mdspan<C, std::extents<short, 2>> Z(z.data());
  symmetric_matrix_vector_product(A, upper_triangle, X, Z);  // [[1, 2], [2, 3]]
  EXPECT_EQ(z, (std::vector<C>{{1, 5}, {2, 8}}));
  symmetric_matrix_vector_product(A, upper_triangle, X, Y, Z);
  EXPECT_EQ(z, (std::vector<C>{{11, 5}, {2, 28}}));
  symmetric_matrix_vector_product(stdlinalg::scaled(2.0, A), upper_triangle,
                                  stdlinalg::conjugated(X), Z);
  EXPECT_EQ(z, (std::vector<C>{{2, -10}, {4, -16}}));
  symmetric_matrix_vector_product(stdlinalg::transposed(A), lower_triangle, X, Z);
  EXPECT_EQ(z, (std::vector<C>{{1, 5}, {2, 8}}));
}

// Noncommutative elements: each term is A[i, j] * x[j], in that order
template <class Layout>
void check_order(auto t) {
  using test::mat2;
  std::vector<mat2> a(16), x(4), y(4);
  std::mdspan<mat2, std::dextents<int, 2>, Layout> A(a.data(), 4, 4);
  auto X = std::mdspan(x.data(), 4);
  test::fill_mat2(A, 1);
  test::fill_mat2(X, 2);
  symmetric_matrix_vector_product(A, t, X, std::mdspan(y.data(), 4));
  EXPECT_EQ(y, reference(A, t, X));
}

TEST(Symv, KeepsProductOrder) {
  check_order<std::layout_left>(lower_triangle);
  check_order<std::layout_left>(upper_triangle);
  check_order<std::layout_right>(lower_triangle);
  check_order<std::layout_right>(upper_triangle);
}

template <class A, class Triangle, class... Vectors>
concept can_symv =
    requires(A a, Triangle t, Vectors... v) { symmetric_matrix_vector_product(a, t, v...); };

template <class T, std::size_t Rank>
using view = std::mdspan<T, std::dextents<int, Rank>>;
using mat = view<double, 2>;
using vec = view<double, 1>;
using const_vec = view<const double, 1>;
using lower_t = stdlinalg::lower_triangle_t;

static_assert(can_symv<mat, lower_t, vec, vec> &&
              can_symv<mat, lower_t, const_vec, const_vec, vec>);
static_assert(!can_symv<vec, lower_t, vec, vec>);                         // A is not a matrix
static_assert(!can_symv<mat, lower_t, mat, vec>);                         // x is not a vector
static_assert(!can_symv<mat, lower_t, vec, const_vec>);                   // y is read-only
static_assert(!can_symv<mat, stdlinalg::explicit_diagonal_t, vec, vec>);  // t is not a triangle
