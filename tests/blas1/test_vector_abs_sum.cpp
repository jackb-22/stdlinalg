#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <cmath>
#include <complex>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "support/adl_decoy.hpp"
#include "support/test_support.hpp"

using stdlinalg::vector_abs_sum;

template <class T>
class VectorAbsSum : public ::testing::Test {};
TYPED_TEST_SUITE(VectorAbsSum, test::ValueTypes);

template <class T>
auto ref_asum(auto v, T init) {
  using V = typename decltype(v)::value_type;
  using R = test::real_t<T>;
  T sum = init;
  for (int i = 0; i < v.extent(0); i++) {
    if constexpr (std::is_arithmetic_v<V>) {
      sum += static_cast<R>(std::abs(v[i]));
    } else {
      sum += static_cast<R>(std::abs(v[i].real())) + static_cast<R>(std::abs(v[i].imag()));
    }
  }
  return sum;
}

TYPED_TEST(VectorAbsSum, MatchesReference) {
  for (int n : {0, 1, 7}) {
    auto [v, V] = test::make<TypeParam, stdlinalg::detail::mds::layout_stride>(
        stdlinalg::detail::mds::dextents<int, 1>(n), 1);
    auto r1 = vector_abs_sum(V);
    static_assert(std::is_same_v<decltype(r1), TypeParam>);
    EXPECT_LINALG_NEAR(r1, ref_asum(V, TypeParam{}), n);

    TypeParam init(2.5f);
    auto r2 = vector_abs_sum(V, init);
    EXPECT_LINALG_NEAR(r2, ref_asum(V, init), n);
  }

  auto [s, S] = test::make<TypeParam>(stdlinalg::detail::mds::extents<int, 5>{}, 2);
  EXPECT_LINALG_NEAR(vector_abs_sum(S), ref_asum(S, TypeParam{}), 5);
}

TEST(VectorAbsSumExtra, ComplexUsesL1MagnitudeAndComplexDefaultReturn) {
  std::vector<std::complex<double>> a{{3.0, -4.0}, {-1.0, 2.0}};
  stdlinalg::detail::mds::mdspan<std::complex<double>, stdlinalg::detail::mds::dextents<int, 1>> V(
      a.data(), 2);
  auto r_default = vector_abs_sum(V);
  static_assert(std::is_same_v<decltype(r_default), std::complex<double>>);
  EXPECT_DOUBLE_EQ(r_default.real(), 10.0);
  EXPECT_DOUBLE_EQ(r_default.imag(), 0.0);

  auto r_real = vector_abs_sum(V, 1.5);
  static_assert(std::is_same_v<decltype(r_real), double>);
  EXPECT_DOUBLE_EQ(r_real, 11.5);
}

TEST(VectorAbsSumExtra, IntegralInput) {
  std::vector<int> a{-3, 4, -5};
  stdlinalg::detail::mds::mdspan<int, stdlinalg::detail::mds::dextents<int, 1>> V(a.data(), 3);
  EXPECT_EQ(vector_abs_sum(V), 12);
  EXPECT_EQ(vector_abs_sum(V, 5), 17);
}

TEST(VectorAbsSumExtra, ScalarPrecisionRemarks) {
  std::vector<float> a{1.0f, 0x1p-24f, 0x1p-24f};
  stdlinalg::detail::mds::mdspan<float, stdlinalg::detail::mds::dextents<int, 1>> V(a.data(), 3);
  double got = vector_abs_sum(V, 0.0);
  EXPECT_DOUBLE_EQ(got, 1.0 + 0x1p-23);

  std::vector<std::complex<float>> c{{1.0f, 0x1p-24f}, {0x1p-24f, 0.0f}};
  stdlinalg::detail::mds::mdspan<std::complex<float>, stdlinalg::detail::mds::dextents<int, 1>> C(
      c.data(), 2);
  double got_c = vector_abs_sum(C, 0.0);
  EXPECT_DOUBLE_EQ(got_c, 1.0 + 0x1p-23);
}

TEST(VectorAbsSumExtra, AdlNotHijacked) {
  user::hijacks = 0;
  std::vector<double> a{-1.0, 2.0, -3.0};
  user::VR V(a.data(), 3);
  double r = vector_abs_sum(V);
  EXPECT_EQ(user::hijacks, 0);
  EXPECT_DOUBLE_EQ(r, 6.0);
}
