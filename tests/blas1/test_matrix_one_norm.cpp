#include <stdlinalg.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <mdspan>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::matrix_one_norm;

template <class T>
class OneNorm : public ::testing::Test {};
TYPED_TEST_SUITE(OneNorm, test::ValueTypes);

template <class M>
double reference(M a) {
  double norm = 0;
  for (int j = 0; j < int(a.extent(1)); j++) {
    double sum = 0;
    for (int i = 0; i < int(a.extent(0)); i++) {
      sum += double(std::abs(a[i, j]));
    }
    norm = std::max(norm, sum);
  }
  return norm;
}

template <class T, class Layout, class Extents>
void check(Extents e) {
  using R = test::real_t<T>;
  auto [a, A] = test::make<T, Layout>(e);
  R r = R(reference(A));
  static_assert(std::is_same_v<decltype(matrix_one_norm(A)), R>);
  static_assert(std::is_same_v<decltype(matrix_one_norm(A, T(0))), T>);
  EXPECT_LINALG_NEAR(matrix_one_norm(A), r, A.extent(0));
  EXPECT_LINALG_NEAR(matrix_one_norm(A, R(-3)), R(-3) + r, A.extent(0));
  EXPECT_LINALG_NEAR(matrix_one_norm(A, T(4)), T(4) + r, A.extent(0));
}

template <class T, class Extents>
void check_layouts(Extents e) {
  check<T, std::layout_left>(e);
  check<T, std::layout_right>(e);
  check<T, std::layout_stride>(e);
}

TYPED_TEST(OneNorm, MatchesReference) {
  check_layouts<TypeParam>(std::dextents<int, 2>(7, 5));
  check_layouts<TypeParam>(std::dextents<int, 2>(5, 7));
  check_layouts<TypeParam>(std::dextents<int, 2>(1, 6));
  check_layouts<TypeParam>(std::dextents<int, 2>(6, 1));
  check_layouts<TypeParam>(std::extents<int, 3, 4>{});
}

// Columns sum to 5, 7, 9; rows to 6, 15
TEST(OneNorm, IsTheLargestColumnSum) {
  std::vector<double> a{1, -2, 3, -4, 5, -6};
  auto A = std::mdspan(a.data(), 2, 3);
  EXPECT_EQ(matrix_one_norm(A), 9.0);
  EXPECT_EQ(matrix_one_norm(A, -10.0), -1.0);  // init is added with its sign
}

// The largest column may come first, in the middle or last
TEST(OneNorm, LooksAtEveryColumn) {
  for (std::size_t k = 0; k < 3; k++) {
    std::vector<double> a{1, 1, 1};
    a[k] = -8;
    EXPECT_EQ(matrix_one_norm(std::mdspan(a.data(), 1, 3)), 8.0) << k;
  }
}

TYPED_TEST(OneNorm, EmptyIsInit) {
  using R = test::real_t<TypeParam>;
  for (auto e :
       {std::dextents<int, 2>(3, 0), std::dextents<int, 2>(0, 3), std::dextents<int, 2>(0, 0)}) {
    auto [a, A] = test::make<TypeParam>(e);
    EXPECT_EQ(matrix_one_norm(A), R(0));
    EXPECT_EQ(matrix_one_norm(A, R(-5)), R(-5));
  }
  // Exactly init: adding a norm of zero would turn -0.0 into 0.0
  auto [a, A] = test::make<TypeParam>(std::dextents<int, 2>(3, 0));
  EXPECT_TRUE(std::signbit(matrix_one_norm(A, R(-0.0))));
}

// Unlike vector_abs_sum, a complex element counts as its modulus: |3 + 4i| = 5, not 7
TEST(OneNorm, ComplexUsesTheModulus) {
  using C = std::complex<double>;
  std::vector<C> z{{3, 4}, {0, 1}, {-5, 12}, {0, 0}};
  auto Z = std::mdspan(z.data(), 2, 2);
  EXPECT_EQ(matrix_one_norm(Z), 18.0);
  EXPECT_EQ(matrix_one_norm(Z, C(1, 2)), C(19, 2));
}

TEST(OneNorm, Integers) {
  std::vector<int> a{1, -2, 3, -4};
  EXPECT_EQ(matrix_one_norm(std::mdspan(a.data(), 2, 2)), 6);
  std::vector<unsigned char> b{200, 200};  // 400 does not fit in an unsigned char
  EXPECT_EQ(matrix_one_norm(std::mdspan(b.data(), 2, 1), 0), 400);
}

// Remarks: a higher-precision Scalar is used for the intermediate sums
TEST(OneNorm, AccumulatesInScalarPrecision) {
  std::vector<float> f(9, 1.0f);
  f[0] = 1e8f;  // in float, 1e8 + 1 == 1e8
  auto F = std::mdspan(f.data(), 9, 1);
  EXPECT_EQ(matrix_one_norm(F, 0.0), 1e8 + 8);
  EXPECT_EQ(matrix_one_norm(F, std::complex<double>()), std::complex<double>(1e8 + 8));

  const float max = std::numeric_limits<float>::max();
  std::vector<std::complex<float>> z{{max, max}};  // its modulus is infinite in float
  EXPECT_DOUBLE_EQ(matrix_one_norm(std::mdspan(z.data(), 1, 1), 0.0), std::sqrt(2.0) * double(max));
}

// The norm is 1.5; only the result is converted to int
TEST(OneNorm, ConvertsToScalarOnlyAtTheEnd) {
  std::vector<double> a{0.5, -0.5, 0.5};
  EXPECT_EQ(matrix_one_norm(std::mdspan(a.data(), 3, 1), 0), 1);
}

// std::max would drop a NaN, depending on which column it is in
TYPED_TEST(OneNorm, PropagatesNan) {
  using L = std::numeric_limits<test::real_t<TypeParam>>;
  for (std::size_t k = 0; k < 6; k++) {
    std::vector<TypeParam> a(6, TypeParam(1));
    a[k] = TypeParam(L::quiet_NaN());
    EXPECT_TRUE(std::isnan(matrix_one_norm(std::mdspan(a.data(), 2, 3)))) << k;
  }
}

TYPED_TEST(OneNorm, PropagatesInf) {
  using L = std::numeric_limits<test::real_t<TypeParam>>;
  std::vector<TypeParam> a{TypeParam(1), TypeParam(-L::infinity()), TypeParam(2), TypeParam(3)};
  EXPECT_EQ(matrix_one_norm(std::mdspan(a.data(), 2, 2)), L::infinity());
}

TEST(OneNorm, ConstInputsAndViews) {
  std::vector<double> a{1, -2, 3, -4, 5, -6};
  std::mdspan<const double, std::extents<std::size_t, 2, 3>> A(a.data());
  EXPECT_EQ(matrix_one_norm(A), 9.0);
  EXPECT_EQ(matrix_one_norm(stdlinalg::scaled(-2.0, A)), 18.0);
  EXPECT_EQ(matrix_one_norm(stdlinalg::transposed(A)), 15.0);
}

template <class M, class... Scalar>
concept can_one_norm = requires(M A, Scalar... init) { matrix_one_norm(A, init...); };

template <std::size_t Rank>
using view = std::mdspan<double, std::dextents<int, Rank>>;

static_assert(can_one_norm<view<2>> && can_one_norm<view<2>, float>);
static_assert(!can_one_norm<view<1>> && !can_one_norm<view<1>, float>);  // not a matrix
static_assert(!can_one_norm<view<2>, view<2>>);                          // init must be a scalar
