#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "support/adl_decoy.hpp"
#include "support/test_support.hpp"

using stdlinalg::matrix_one_norm;

template <class T>
class MatrixOneNorm : public ::testing::Test {};
TYPED_TEST_SUITE(MatrixOneNorm, test::ValueTypes);

template <class A, class Scalar>
Scalar ref_one_norm(A a, Scalar init) {
  if (a.extent(1) == 0) {
    return init;
  }
  using R = test::real_t<Scalar>;
  R best = 0;
  for (int j = 0; j < a.extent(1); j++) {
    R s = 0;
    for (int i = 0; i < a.extent(0); i++) {
      s += static_cast<R>(std::abs(stdlinalg::detail::at(a, i, j)));
    }
    best = std::max(best, s);
  }
  return static_cast<Scalar>(init + best);
}

template <class T, class Layout, class Extents>
void check_layout(Extents e) {
  auto [a, A] = test::make<T, Layout>(e, 1);
  auto r1 = matrix_one_norm(A);
  static_assert(std::is_same_v<decltype(r1), test::real_t<T>>);
  EXPECT_LINALG_NEAR(r1, ref_one_norm(A, test::real_t<T>{}), e.extent(0));

  test::real_t<T> init(3.5f);
  EXPECT_LINALG_NEAR(matrix_one_norm(A, init), ref_one_norm(A, init), e.extent(0));
}

TYPED_TEST(MatrixOneNorm, MatchesReference) {
  for (auto e : {stdlinalg::detail::mds::dextents<int, 2>(3, 5),
                 stdlinalg::detail::mds::dextents<int, 2>(5, 3)}) {
    check_layout<TypeParam, stdlinalg::detail::mds::layout_left>(e);
    check_layout<TypeParam, stdlinalg::detail::mds::layout_right>(e);
    check_layout<TypeParam, stdlinalg::detail::mds::layout_stride>(e);
  }
  check_layout<TypeParam, stdlinalg::detail::mds::layout_right>(
      stdlinalg::detail::mds::extents<int, 3, 2>{});
}

TYPED_TEST(MatrixOneNorm, EmptyExtents) {
  auto [a03, A03] = test::make<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(0, 3));
  auto [a30, A30] = test::make<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(3, 0));
  test::real_t<TypeParam> init(4.0f);
  EXPECT_EQ(matrix_one_norm(A03, init), init);
  EXPECT_EQ(matrix_one_norm(A30, init), init);
}

TEST(MatrixOneNormExtra, ComplexModulusAndNan) {
  std::vector<std::complex<double>> a{{3.0, 4.0}, {0.0, 1.0}, {1.0, 0.0}, {2.0, 0.0}};
  stdlinalg::detail::mds::mdspan<std::complex<double>, stdlinalg::detail::mds::dextents<int, 2>> A(
      a.data(), 2, 2);
  EXPECT_DOUBLE_EQ(matrix_one_norm(A), 6.0);

  std::vector<double> b{1.0, std::numeric_limits<double>::quiet_NaN(), 2.0, 3.0};
  stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 2>> B(b.data(), 2,
                                                                                     2);
  EXPECT_TRUE(std::isnan(matrix_one_norm(B)));
}

TEST(MatrixOneNormExtra, PrecisionPromotion) {
  std::vector<float> a{1.0f, 0x1p-24f, 0x1p-24f};
  stdlinalg::detail::mds::mdspan<float, stdlinalg::detail::mds::dextents<int, 2>> A(a.data(), 3, 1);
  EXPECT_DOUBLE_EQ(matrix_one_norm(A, 0.0), 1.0 + 0x1p-23);
}

TEST(MatrixOneNormExtra, AdlNotHijacked) {
  user::hijacks = 0;
  std::vector<double> a{1.0, -2.0, 3.0, 4.0};
  user::MR A(a.data(), 2, 2);
  double r = matrix_one_norm(A);
  EXPECT_EQ(user::hijacks, 0);
  EXPECT_DOUBLE_EQ(r, 6.0);
}
