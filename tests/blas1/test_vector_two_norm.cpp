#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::vector_two_norm;

template <class T>
class TwoNorm : public ::testing::Test {};
TYPED_TEST_SUITE(TwoNorm, test::ValueTypes);

// Scaled by the largest |v_i| so no square overflows or underflows. An unscaled sum of squares
// only works where long double is wider than double (x86 Linux), not on MSVC or Apple Silicon.
template <class V>
long double reference(V v) {
  long double m = 0;
  for (typename V::index_type i = 0; i < v.extent(0); i++) {
    m = std::max(m, std::abs(std::complex<long double>(v[i])));
  }
  if (m == 0 || !std::isfinite(m)) {
    return m;
  }
  long double s = 0;
  for (typename V::index_type i = 0; i < v.extent(0); i++) {
    s += std::norm(std::complex<long double>(v[i]) / m);
  }
  return m * std::sqrt(s);
}

TYPED_TEST(TwoNorm, MatchesReference) {
  using R = test::real_t<TypeParam>;
  auto check = [](auto v) {
    static_assert(std::is_same_v<decltype(vector_two_norm(v)), R>);
    EXPECT_LINALG_NEAR(vector_two_norm(v), R(reference(v)), v.extent(0));
  };
  check(test::make<TypeParam, stdlinalg::detail::mds::layout_right>(
            stdlinalg::detail::mds::dextents<int, 1>(100))
            .view);
  check(test::make<TypeParam, stdlinalg::detail::mds::layout_stride>(
            stdlinalg::detail::mds::dextents<int, 1>(37))
            .view);
  check(test::make<TypeParam>(stdlinalg::detail::mds::extents<int, 5>{}).view);
  EXPECT_EQ(
      vector_two_norm(test::make<TypeParam>(stdlinalg::detail::mds::dextents<int, 1>(0)).view),
      R(0));
}

// A ratio fails on 0, inf and nan, which an absolute tolerance would let through
template <class T>
void expect_norm(std::vector<T> v) {
  auto V = stdlinalg::detail::mds::mdspan(v.data(), v.size());
  EXPECT_NEAR(double((long double)vector_two_norm(V) / reference(V)), 1.0, 1e-5);
}

TYPED_TEST(TwoNorm, NeitherOverflowsNorUnderflows) {
  using R = test::real_t<TypeParam>;
  using L = std::numeric_limits<R>;
  for (R x : {L::max() / 4, R(3) * std::sqrt(L::max()), L::denorm_min() * 8, L::min()}) {
    expect_norm(std::vector<TypeParam>(4, TypeParam(x)));
  }
}

TYPED_TEST(TwoNorm, CombinesMagnitudes) {
  using R = test::real_t<TypeParam>;
  using L = std::numeric_limits<R>;
  R tsml = std::ldexp(R(1), (L::min_exponent - 1) / 2);
  R tbig = std::ldexp(R(1), (L::max_exponent - L::digits + 1) / 2);
  auto t = [](R x) { return TypeParam(x); };
  expect_norm(std::vector{t(tsml * 2), t(tsml / 2), t(tsml * 3)});
  expect_norm(std::vector{t(tbig * 4), t(tbig / 2), t(1)});
  expect_norm(std::vector{t(tbig * 4), t(tsml / 2), t(1)});
  expect_norm(std::vector{t(tsml / 2), t(tsml / 4)});
  expect_norm(std::vector{t(3), t(L::min()), t(4)});
}

TYPED_TEST(TwoNorm, PropagatesNanAndInf) {
  using L = std::numeric_limits<test::real_t<TypeParam>>;
  std::vector<TypeParam> v{TypeParam(1), TypeParam(L::infinity())};
  EXPECT_TRUE(std::isinf(vector_two_norm(stdlinalg::detail::mds::mdspan(v.data(), 2))));
  v[0] = TypeParam(L::quiet_NaN());
  EXPECT_TRUE(std::isnan(vector_two_norm(stdlinalg::detail::mds::mdspan(v.data(), 2))));
}

TEST(TwoNorm, InitAndComplexParts) {
  std::vector<std::complex<double>> z{{3, 4}, {0, 12}};
  EXPECT_DOUBLE_EQ(vector_two_norm(stdlinalg::detail::mds::mdspan(z.data(), 2)), 13.0);
  EXPECT_DOUBLE_EQ(vector_two_norm(stdlinalg::detail::mds::mdspan(z.data(), 2), 84.0), 85.0);

  std::vector<float> f(1000, 1e-3f);
  auto d = vector_two_norm(stdlinalg::detail::mds::mdspan(f.data(), 1000), 0.0);
  static_assert(std::is_same_v<decltype(d), double>);
  EXPECT_NEAR(d, std::sqrt(1000.0) * double(1e-3f), 1e-12);
}
