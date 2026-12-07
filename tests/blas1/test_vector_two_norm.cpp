#include <stdlinalg.hpp>

#include <cmath>
#include <complex>
#include <limits>
#include <mdspan>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::vector_two_norm;

template <class T>
class TwoNorm : public ::testing::Test {};
TYPED_TEST_SUITE(TwoNorm, test::ValueTypes);

template <class V>
long double reference(V v) {
  long double s = 0;
  for (int i = 0; i < v.extent(0); i++) {
    s += std::norm(std::complex<long double>(v[i]));
  }
  return std::sqrt(s);
}

TYPED_TEST(TwoNorm, MatchesReference) {
  using R = test::real_t<TypeParam>;
  auto check = [](auto v) {
    static_assert(std::is_same_v<decltype(vector_two_norm(v)), R>);
    EXPECT_LINALG_NEAR(vector_two_norm(v), R(reference(v)), v.extent(0));
  };
  check(test::make<TypeParam, std::layout_right>(std::dextents<int, 1>(100)).view);
  check(test::make<TypeParam, std::layout_stride>(std::dextents<int, 1>(37)).view);
  check(test::make<TypeParam>(std::extents<int, 5>{}).view);
  EXPECT_EQ(vector_two_norm(test::make<TypeParam>(std::dextents<int, 1>(0)).view), R(0));
}

TYPED_TEST(TwoNorm, NeitherOverflowsNorUnderflows) {
  using R = test::real_t<TypeParam>;
  using L = std::numeric_limits<R>;
  for (R big : {L::max() / 4, R(3) * std::sqrt(L::max())}) {
    std::vector<TypeParam> v(4, TypeParam(big));
    EXPECT_LINALG_NEAR(vector_two_norm(std::mdspan(v.data(), 4)), 2 * big);
  }
  for (R tiny : {L::denorm_min() * 8, L::min()}) {
    std::vector<TypeParam> v(4, TypeParam(tiny));
    EXPECT_LINALG_NEAR(vector_two_norm(std::mdspan(v.data(), 4)), 2 * tiny);
  }
}

TYPED_TEST(TwoNorm, MixesMagnitudes) {
  using R = test::real_t<TypeParam>;
  using L = std::numeric_limits<R>;
  std::vector<TypeParam> v{TypeParam(3), TypeParam(L::min()), TypeParam(4)};
  EXPECT_LINALG_NEAR(vector_two_norm(std::mdspan(v.data(), 3)), R(5));
  v[1] = TypeParam(L::max() / 8);
  EXPECT_LINALG_NEAR(vector_two_norm(std::mdspan(v.data(), 3)), L::max() / 8);
}

TYPED_TEST(TwoNorm, PropagatesNanAndInf) {
  using L = std::numeric_limits<test::real_t<TypeParam>>;
  std::vector<TypeParam> v{TypeParam(1), TypeParam(L::infinity())};
  EXPECT_TRUE(std::isinf(vector_two_norm(std::mdspan(v.data(), 2))));
  v[0] = TypeParam(L::quiet_NaN());
  EXPECT_TRUE(std::isnan(vector_two_norm(std::mdspan(v.data(), 2))));
}

TEST(TwoNorm, InitAndComplexParts) {
  std::vector<std::complex<double>> z{{3, 4}, {0, 12}};
  EXPECT_DOUBLE_EQ(vector_two_norm(std::mdspan(z.data(), 2)), 13.0);
  EXPECT_DOUBLE_EQ(vector_two_norm(std::mdspan(z.data(), 2), 84.0), 85.0);

  std::vector<float> f(1000, 1e-3f);
  auto d = vector_two_norm(std::mdspan(f.data(), 1000), 0.0);
  static_assert(std::is_same_v<decltype(d), double>);
  EXPECT_NEAR(d, std::sqrt(1000.0) * double(1e-3f), 1e-12);
}
