#include <stdlinalg/detail/mdspan.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

template <class T>
class Support : public ::testing::Test {};
TYPED_TEST_SUITE(Support, test::ValueTypes);

TYPED_TEST(Support, MakeIsSeededAndBounded) {
  auto [a, A] = test::make<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(3, 4), 7);
  auto [b, B] = test::make<TypeParam>(stdlinalg::detail::mds::extents<int, 3, 4>{}, 7);
  EXPECT_EQ(a, b);
  EXPECT_NE(a, test::make<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(3, 4), 8).data);
  for (auto x : a) {
    EXPECT_LE(std::abs(x), std::sqrt(2.0));
  }
  EXPECT_EQ((stdlinalg::detail::at(A, 2, 3)), (stdlinalg::detail::at(B, 2, 3)));
}

TYPED_TEST(Support, NearScalesWithSize) {
  using R = test::real_t<TypeParam>;
  TypeParam x(1), y = x + TypeParam(40 * std::numeric_limits<R>::epsilon());
  EXPECT_FALSE(test::near(x, y));
  EXPECT_LINALG_NEAR(x, y, 4);
}

TEST(Support, LayoutsShareIndexing) {
  stdlinalg::detail::mds::dextents<int, 2> e(3, 2);
  auto [l, L] = test::make<double, stdlinalg::detail::mds::layout_left>(e);
  auto [r, R] = test::make<double, stdlinalg::detail::mds::layout_right>(e);
  auto [s, S] = test::make<double, stdlinalg::detail::mds::layout_stride>(e);
  EXPECT_EQ(L.stride(1), 3);
  EXPECT_EQ(R.stride(0), 2);
  EXPECT_EQ(S.stride(0), 2);
  EXPECT_EQ(S.stride(1), 6);
  EXPECT_EQ(s.size(), 11u);
  EXPECT_EQ((stdlinalg::detail::at(L, 2, 1)), l[5]);
  EXPECT_EQ((stdlinalg::detail::at(R, 2, 1)), r[5]);
  EXPECT_EQ((stdlinalg::detail::at(S, 2, 1)), s[10]);
}

TEST(Support, NearComparesElementwise) {
  auto [a, A] = test::make<double>(stdlinalg::detail::mds::dextents<int, 2>(2, 3));
  auto [b, B] = test::make<double>(stdlinalg::detail::mds::dextents<int, 2>(2, 3));
  EXPECT_LINALG_NEAR(A, B);
  stdlinalg::detail::at(B, 1, 2) += 1e-3;
  EXPECT_FALSE(test::near(A, B));
  EXPECT_FALSE(test::near(A, stdlinalg::detail::mds::mdspan(b.data(), 3, 2)));
  auto [x, X] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(4));
  EXPECT_LINALG_NEAR(X, stdlinalg::detail::mds::mdspan(x.data(), 4));
}

TEST(Support, NearRejectsNanAndInf) {
  double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(test::near(nan, 1.0));
  EXPECT_FALSE(test::near(1.0, nan));
  double inf = std::numeric_limits<double>::infinity();
  EXPECT_FALSE(test::near(inf, 1e300));
  EXPECT_LINALG_NEAR(inf, inf);
}

TEST(Support, StrideBuilderHandlesEmptyExtents) {
  auto [z, Z] = test::make<double, stdlinalg::detail::mds::layout_stride>(
      stdlinalg::detail::mds::dextents<int, 2>(0, 3));
  EXPECT_GT(Z.stride(0), 0);
  EXPECT_GT(Z.stride(1), 0);
}

TEST(Support, PoisonCountsEveryCombination) {
  using namespace stdlinalg;
  auto count = [](auto t, auto d) {
    auto [a, A] = test::make<double>(stdlinalg::detail::mds::dextents<int, 2>(4, 4));
    test::poison_unused(A, t, d);
    return std::ranges::count_if(a, [](double x) { return std::isnan(x); });
  };
  EXPECT_EQ(count(upper_triangle, explicit_diagonal), 6);
  EXPECT_EQ(count(lower_triangle, explicit_diagonal), 6);
  EXPECT_EQ(count(upper_triangle, implicit_unit_diagonal), 10);
  EXPECT_EQ(count(lower_triangle, implicit_unit_diagonal), 10);
}

TEST(Support, Mat2IsNoncommutativeWithExactInverses) {
  test::mat2 x{1, 2, 0, 1}, y{0, 1, 1, 0};
  EXPECT_NE(x * y, y * x);
  EXPECT_EQ(test::left_divide(x * y, x), y);
  EXPECT_EQ(test::right_divide(y * x, x), y);
}

TEST(Support, PoisonUnused) {
  auto [a, A] = test::make<std::complex<double>>(stdlinalg::detail::mds::dextents<int, 2>(3, 3));
  test::poison_unused(A, stdlinalg::upper_triangle, stdlinalg::implicit_unit_diagonal);
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      EXPECT_EQ(std::isnan((stdlinalg::detail::at(A, i, j)).real()), i >= j);
    }
  }
  auto [b, B] = test::make<float, stdlinalg::detail::mds::layout_left>(
      stdlinalg::detail::mds::dextents<int, 2>(3, 3));
  test::poison_unused(B, stdlinalg::lower_triangle, stdlinalg::explicit_diagonal);
  EXPECT_TRUE(std::isnan(stdlinalg::detail::at(B, 0, 1)));
  EXPECT_FALSE(std::isnan(stdlinalg::detail::at(B, 1, 1)));
  EXPECT_FALSE(std::isnan(stdlinalg::detail::at(B, 2, 0)));
}

TEST(Support, IntegralAndRowStride) {
  auto [i, I] =
      test::make<int, test::layout_stride_row>(stdlinalg::detail::mds::dextents<int, 2>(3, 2));
  EXPECT_EQ(I.stride(1), 2);
  EXPECT_EQ(I.stride(0), 4);
  EXPECT_EQ(i.size(), 11u);
}

TEST(SupportDeath, PreconditionDeathTriggers) {
  EXPECT_PRECONDITION_DEATH(STDLINALG_PRECONDITION(false));
}
