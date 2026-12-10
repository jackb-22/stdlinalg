#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::matrix_frob_norm;

template <class T>
class FrobNorm : public ::testing::Test {};
TYPED_TEST_SUITE(FrobNorm, test::ValueTypes);

// Scaled by the largest |A[i, j]| so no square overflows or underflows, on every platform
// (long double is no wider than double on MSVC and Apple Silicon)
template <class M>
long double reference(M a) {
  long double m = 0;
  for (int i = 0; i < int(a.extent(0)); i++) {
    for (int j = 0; j < int(a.extent(1)); j++) {
      m = std::max(m, std::abs(std::complex<long double>(stdlinalg::detail::at(a, i, j))));
    }
  }
  if (m == 0 || !std::isfinite(m)) {
    return m;
  }
  long double s = 0;
  for (int i = 0; i < int(a.extent(0)); i++) {
    for (int j = 0; j < int(a.extent(1)); j++) {
      s += std::norm(std::complex<long double>(stdlinalg::detail::at(a, i, j)) / m);
    }
  }
  return m * std::sqrt(s);
}

template <class T, class Layout, class Extents>
void check(Extents e) {
  using R = test::real_t<T>;
  auto [a, A] = test::make<T, Layout>(e, 1);
  static_assert(std::is_same_v<decltype(matrix_frob_norm(A)), R>);
  EXPECT_LINALG_NEAR(matrix_frob_norm(A), R(reference(A)), double(A.size()));
}

template <class T, class Extents>
void check_layouts(Extents e) {
  check<T, stdlinalg::detail::mds::layout_left>(e);
  check<T, stdlinalg::detail::mds::layout_right>(e);
  check<T, stdlinalg::detail::mds::layout_stride>(e);
}

TYPED_TEST(FrobNorm, MatchesReference) {
  check_layouts<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(7, 5));
  check_layouts<TypeParam>(stdlinalg::detail::mds::extents<int, 3, 4>{});
  check_layouts<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(1, 1));
}

TYPED_TEST(FrobNorm, EmptyIsAbsInit) {
  using R = test::real_t<TypeParam>;
  auto [a, A] = test::make<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(0, 3));
  EXPECT_EQ(matrix_frob_norm(A), R(0));
  EXPECT_EQ(matrix_frob_norm(A, R(-5)), R(5));
}

// A 2x2 matrix of equal entries x has norm exactly 2|x|. Squaring x directly would overflow or
// underflow for all of these.
TYPED_TEST(FrobNorm, NeitherOverflowsNorUnderflows) {
  using R = test::real_t<TypeParam>;
  using L = std::numeric_limits<R>;
  for (R x : {L::max() / 4, R(3) * std::sqrt(L::max()), L::denorm_min() * 8, L::min()}) {
    std::vector<TypeParam> v(4, TypeParam(x));
    auto A = stdlinalg::detail::mds::mdspan(v.data(), 2, 2);
    EXPECT_NEAR(double(matrix_frob_norm(A) / (R(2) * x)), 1.0, 1e-5) << x;
  }
}

TYPED_TEST(FrobNorm, PropagatesNanAndInf) {
  using L = std::numeric_limits<test::real_t<TypeParam>>;
  std::vector<TypeParam> v{TypeParam(1), TypeParam(L::infinity()), TypeParam(2), TypeParam(3)};
  EXPECT_TRUE(std::isinf(matrix_frob_norm(stdlinalg::detail::mds::mdspan(v.data(), 2, 2))));
  v[0] = TypeParam(L::quiet_NaN());
  EXPECT_TRUE(std::isnan(matrix_frob_norm(stdlinalg::detail::mds::mdspan(v.data(), 2, 2))));
}

TEST(FrobNorm, InitAndComplexParts) {
  std::vector<std::complex<double>> z{{3, 4}, {0, 12}};
  auto Z = stdlinalg::detail::mds::mdspan(z.data(), 1, 2);
  EXPECT_DOUBLE_EQ(matrix_frob_norm(Z), 13.0);
  EXPECT_DOUBLE_EQ(matrix_frob_norm(Z, 84.0), 85.0);
  EXPECT_DOUBLE_EQ(matrix_frob_norm(Z, std::complex<double>(0, 84)).real(), 85.0);
}

// Remarks: a higher-precision Scalar is used for the intermediate sums
TEST(FrobNorm, AccumulatesInScalarPrecision) {
  std::vector<float> f(1000, 1e-3f);
  auto d = matrix_frob_norm(stdlinalg::detail::mds::mdspan(f.data(), 10, 100), 0.0);
  static_assert(std::is_same_v<decltype(d), double>);
  EXPECT_NEAR(d, std::sqrt(1000.0) * double(1e-3f), 1e-12);
}

TEST(FrobNorm, ConstInputAndStaticExtents) {
  std::vector<double> v{1, 2, 2, 4};
  stdlinalg::detail::mds::mdspan<const double, stdlinalg::detail::mds::extents<std::size_t, 2, 2>>
      A(v.data());
  EXPECT_DOUBLE_EQ(matrix_frob_norm(A), 5.0);
}
