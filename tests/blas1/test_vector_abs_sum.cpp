#include <stdlinalg.hpp>

#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <mdspan>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::vector_abs_sum;

template <class T>
class AbsSum : public ::testing::Test {};
TYPED_TEST_SUITE(AbsSum, test::ValueTypes);

template <class V>
double reference(V v) {
  double s = 0;
  for (int i = 0; i < int(v.extent(0)); i++) {
    s += std::abs(double(std::real(v[i]))) + std::abs(double(std::imag(v[i])));
  }
  return s;
}

template <class T, class Layout, class Extents>
void check(Extents e) {
  using R = test::real_t<T>;
  auto [x, X] = test::make<T, Layout>(e);
  R r = R(reference(X));
  static_assert(std::is_same_v<decltype(vector_abs_sum(X)), T>);
  static_assert(std::is_same_v<decltype(vector_abs_sum(X, R(0))), R>);
  EXPECT_LINALG_NEAR(vector_abs_sum(X), T(r), X.extent(0));
  EXPECT_LINALG_NEAR(vector_abs_sum(X, R(-3)), R(-3) + r, X.extent(0));
  EXPECT_LINALG_NEAR(vector_abs_sum(X, T(4)), T(4) + r, X.extent(0));
}

template <class T, class Extents>
void check_layouts(Extents e) {
  check<T, std::layout_left>(e);
  check<T, std::layout_right>(e);
  check<T, std::layout_stride>(e);
}

TYPED_TEST(AbsSum, MatchesReference) {
  check_layouts<TypeParam>(std::dextents<int, 1>(100));
  check_layouts<TypeParam>(std::dextents<int, 1>(1));
  check_layouts<TypeParam>(std::extents<int, 5>{});
}

TYPED_TEST(AbsSum, EmptyIsInit) {
  std::mdspan<TypeParam, std::dextents<int, 1>> X(nullptr, 0);
  EXPECT_EQ(vector_abs_sum(X), TypeParam(0));
  EXPECT_EQ(vector_abs_sum(X, TypeParam(-5)), TypeParam(-5));
  std::mdspan<TypeParam, std::extents<int, 0>> S(nullptr);
  EXPECT_EQ(vector_abs_sum(S, TypeParam(-5)), TypeParam(-5));
}

// init comes back untouched, not rounded through the type the sum is computed in
TEST(AbsSum, EmptyDoesNotRoundInit) {
  const long long init = (1LL << 53) + 1;  // not representable as a double
  EXPECT_EQ(vector_abs_sum(std::mdspan<double, std::dextents<int, 1>>(nullptr, 0), init), init);
}

// The BLAS convention: |3| + |4| = 7, where the modulus would be 5
TEST(AbsSum, ComplexIsRealPlusImaginary) {
  using C = std::complex<double>;
  std::vector<C> z{{3, 4}, {-5, 12}, {0, -1}};
  auto Z = std::mdspan(z.data(), 3);
  EXPECT_EQ(vector_abs_sum(Z, 0.0), 25.0);
  EXPECT_EQ(vector_abs_sum(Z), C(25, 0));
  EXPECT_EQ(vector_abs_sum(Z, C(1, 2)), C(26, 2));
}

// Only the elements lose their sign
TEST(AbsSum, InitKeepsItsSign) {
  std::vector<double> x{1, -2, 3};
  EXPECT_EQ(vector_abs_sum(std::mdspan(x.data(), 3), -10.0), -4.0);
}

TEST(AbsSum, Integers) {
  std::vector<int> x{1, -2, 3};
  EXPECT_EQ(vector_abs_sum(std::mdspan(x.data(), 3)), 6);
  std::vector<unsigned> u{1, 2, 3};
  EXPECT_EQ(vector_abs_sum(std::mdspan(u.data(), 3)), 6u);
  std::vector<signed char> c{-128, -128};
  EXPECT_EQ(vector_abs_sum(std::mdspan(c.data(), 2), 0), 256);
}

// Remarks: a higher-precision Scalar is used for the intermediate sums
TEST(AbsSum, AccumulatesInScalarPrecision) {
  std::vector<float> f(9, 1.0f);
  f[0] = 1e8f;  // in float, 1e8 + 1 == 1e8
  EXPECT_EQ(vector_abs_sum(std::mdspan(f.data(), 9), 0.0), 1e8 + 8);

  const float max = std::numeric_limits<float>::max();
  std::vector<std::complex<float>> z{{max, max}};  // in float, max + max is infinite
  EXPECT_EQ(vector_abs_sum(std::mdspan(z.data(), 1), 0.0), 2 * double(max));
}

// The sum is 0 + 0.5 + 0.5 + 0.5 in double; only the result is converted to int
TEST(AbsSum, ConvertsToScalarOnlyAtTheEnd) {
  std::vector<double> x{0.5, -0.5, 0.5};
  EXPECT_EQ(vector_abs_sum(std::mdspan(x.data(), 3), 0), 1);
}

TYPED_TEST(AbsSum, PropagatesNanAndInf) {
  using R = test::real_t<TypeParam>;
  using L = std::numeric_limits<R>;
  std::vector<TypeParam> x{TypeParam(1), TypeParam(-L::infinity()), TypeParam(2)};
  auto X = std::mdspan(x.data(), 3);
  EXPECT_EQ(vector_abs_sum(X, R(0)), L::infinity());
  x[0] = TypeParam(L::quiet_NaN());
  EXPECT_TRUE(std::isnan(vector_abs_sum(X, R(0))));
}

TEST(AbsSum, ConstInputsAndViews) {
  std::vector<double> x{1, -2, 3};
  std::mdspan<const double, std::extents<std::size_t, 3>> X(x.data());
  EXPECT_EQ(vector_abs_sum(X), 6.0);
  EXPECT_EQ(vector_abs_sum(stdlinalg::scaled(-2.0, X)), 12.0);
  std::vector<std::complex<double>> z{{3, -4}};
  EXPECT_EQ(vector_abs_sum(stdlinalg::conjugated(std::mdspan(z.data(), 1)), 0.0), 7.0);
}

template <class V, class... Scalar>
concept can_abs_sum = requires(V v, Scalar... init) { vector_abs_sum(v, init...); };

template <std::size_t Rank>
using view = std::mdspan<double, std::dextents<int, Rank>>;

static_assert(can_abs_sum<view<1>> && can_abs_sum<view<1>, float>);
static_assert(!can_abs_sum<view<2>> && !can_abs_sum<view<2>, float>);  // not a vector
static_assert(!can_abs_sum<view<1>, view<1>>);                         // init must be a scalar
static_assert(!can_abs_sum<std::vector<double>>);                      // v must be an mdspan
