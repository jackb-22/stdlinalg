#include <stdlinalg.hpp>

#include <complex>
#include <cstddef>
#include <mdspan>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::scale;

template <class T>
class Scale : public ::testing::Test {};
TYPED_TEST_SUITE(Scale, test::ValueTypes);

// x starts as a copy of r, so multiplying r with a plain loop gives the expected x
template <class Layout, class T, class Scalar, class Extents>
void check(Extents e, Scalar alpha) {
  auto [x, X] = test::make<T, Layout>(e);
  auto [r, R] = test::make<T, Layout>(e);
  if constexpr (Extents::rank() == 1) {
    for (int i = 0; i < e.extent(0); i++) {
      R[i] = alpha * R[i];
    }
  } else {
    for (int i = 0; i < e.extent(0); i++) {
      for (int j = 0; j < e.extent(1); j++) {
        R[i, j] = alpha * R[i, j];
      }
    }
  }
  scale(alpha, X);
  // The whole storage, not just the view: layout_stride leaves gaps that must not change
  EXPECT_LINALG_NEAR(std::mdspan(x.data(), x.size()), std::mdspan(r.data(), r.size()));
}

template <class T, class Extents>
void check_layouts(Extents e) {
  auto with = [&](auto alpha) {
    check<std::layout_left, T>(e, alpha);
    check<std::layout_right, T>(e, alpha);
    check<std::layout_stride, T>(e, alpha);
  };
  with(test::real_t<T>(-2.5));  // a real scalar, also on complex objects
  with(T(0));
  if constexpr (requires(T t) { t.imag(); }) {
    with(T(0.5f, -2));
  }
}

TYPED_TEST(Scale, Vectors) {
  check_layouts<TypeParam>(std::dextents<int, 1>(7));
  check_layouts<TypeParam>(std::extents<int, 5>{});
  check_layouts<TypeParam>(std::dextents<int, 1>(0));
}

TYPED_TEST(Scale, Matrices) {
  check_layouts<TypeParam>(std::dextents<int, 2>(4, 6));
  check_layouts<TypeParam>(std::dextents<int, 2>(6, 4));
  check_layouts<TypeParam>(std::extents<int, 3, 2>{});
  check_layouts<TypeParam>(std::dextents<int, 2>(0, 3));
  check_layouts<TypeParam>(std::dextents<int, 2>(3, 0));
}

TEST(Scale, RealAndComplexScalars) {
  using C = std::complex<double>;
  std::vector<C> z{{1, 2}, {-3, 4}};
  auto Z = std::mdspan(z.data(), 2);
  scale(2.0, Z);
  EXPECT_EQ(z, (std::vector<C>{{2, 4}, {-6, 8}}));
  scale(C(0, 1), Z);
  EXPECT_EQ(z, (std::vector<C>{{-4, 2}, {-8, -6}}));
}

// With numbers alpha * x and x * alpha agree, so only a noncommutative type can tell them apart
template <class Layout>
void check_order(auto extents) {
  using test::mat2;
  const mat2 alpha{1, 2, 3, 4};
  typename Layout::template mapping<decltype(extents)> m(extents);
  std::vector<mat2> x(std::size_t(m.required_span_size()));
  std::mdspan X(x.data(), m);
  test::fill_mat2(X, 3);
  std::vector<mat2> r;
  for (mat2 v : x) {
    r.push_back(alpha * v);
  }
  scale(alpha, X);
  EXPECT_EQ(x, r);
}

TEST(Scale, AlphaMultipliesFromTheLeft) {
  check_order<std::layout_right>(std::dextents<int, 1>(4));
  check_order<std::layout_left>(std::dextents<int, 2>(3, 2));
  check_order<std::layout_right>(std::dextents<int, 2>(3, 2));
}

// Passing an element of x as alpha must not change alpha halfway through
TEST(Scale, AlphaMayBeAnElementOfX) {
  std::vector<double> x{2, 3, 4};
  auto X = std::mdspan<double, std::extents<std::size_t, 3>>(x.data());
  scale(X[0], X);
  EXPECT_EQ(x, (std::vector<double>{4, 6, 8}));
}

template <class Scalar, class X>
concept can_scale = requires(Scalar alpha, X x) { scale(alpha, x); };

template <class T, std::size_t Rank>
using view = std::mdspan<T, std::dextents<int, Rank>>;

static_assert(can_scale<double, view<double, 1>>);
static_assert(can_scale<float, view<double, 2>>);
static_assert(!can_scale<double, view<double, 3>>);        // not a vector or a matrix
static_assert(!can_scale<double, view<const double, 1>>);  // elements cannot be written
static_assert(!can_scale<double, decltype(stdlinalg::scaled(2.0, view<double, 1>()))>);
static_assert(!can_scale<view<double, 1>, view<double, 1>>);  // alpha must be a scalar
static_assert(!can_scale<double, std::vector<double>>);       // x must be an mdspan
