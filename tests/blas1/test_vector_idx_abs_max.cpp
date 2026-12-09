#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <complex>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::vector_idx_abs_max;

template <class T>
class IdxAbsMax : public ::testing::Test {};
TYPED_TEST_SUITE(IdxAbsMax, test::ValueTypes);

template <class V>
std::size_t reference(V v) {
  auto m = [&](int k) { return std::abs(std::real(v[k])) + std::abs(std::imag(v[k])); };
  int idx = 0;
  for (int i = 1; i < v.extent(0); i++) {
    if (m(i) > m(idx)) {
      idx = i;
    }
  }
  return std::size_t(idx);
}

TYPED_TEST(IdxAbsMax, MatchesReference) {
  for (unsigned seed = 1; seed <= 10; seed++) {
    auto [a, A] = test::make<TypeParam, stdlinalg::detail::mds::layout_right>(
        stdlinalg::detail::mds::dextents<int, 1>(50), seed);
    auto [s, S] = test::make<TypeParam, stdlinalg::detail::mds::layout_stride>(
        stdlinalg::detail::mds::dextents<int, 1>(50), seed);
    EXPECT_EQ(vector_idx_abs_max(A), reference(A));
    EXPECT_EQ(vector_idx_abs_max(S), reference(S));
  }
  auto [b, B] = test::make<TypeParam>(stdlinalg::detail::mds::extents<int, 4>{});
  EXPECT_EQ(vector_idx_abs_max(B), reference(B));
}

TYPED_TEST(IdxAbsMax, EmptyReturnsMax) {
  auto [a, A] = test::make<TypeParam>(stdlinalg::detail::mds::dextents<int, 1>(0));
  static_assert(std::is_same_v<decltype(vector_idx_abs_max(A)), unsigned>);
  EXPECT_EQ(vector_idx_abs_max(A), std::numeric_limits<unsigned>::max());
}

TYPED_TEST(IdxAbsMax, FirstOfTies) {
  std::vector<TypeParam> v{TypeParam(1), TypeParam(-3), TypeParam(2), TypeParam(3)};
  EXPECT_EQ(vector_idx_abs_max(stdlinalg::detail::mds::mdspan(v.data(), 4)), 1u);
}

TEST(IdxAbsMax, ComplexUsesOneNorm) {
  std::vector<std::complex<double>> z{{3, 3}, {0, 5}};
  EXPECT_EQ(vector_idx_abs_max(stdlinalg::detail::mds::mdspan(z.data(), 2)), 0u);
}

TYPED_TEST(IdxAbsMax, AllZerosReturnsZero) {
  std::vector<TypeParam> v(3);
  EXPECT_EQ(vector_idx_abs_max(stdlinalg::detail::mds::mdspan(v.data(), 3)), 0u);
}

TEST(IdxAbsMax, NanMatchesReferenceBlas) {
  double nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> v{1, nan, 2};
  EXPECT_EQ(vector_idx_abs_max(stdlinalg::detail::mds::mdspan(v.data(), 3)), 2u);
}

TEST(IdxAbsMax, Integers) {
  std::vector<int> v{4, -9, 9, 1};
  EXPECT_EQ(vector_idx_abs_max(stdlinalg::detail::mds::mdspan(v.data(), 4)), 1u);
  std::vector<int> m{1, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()};
  EXPECT_EQ(vector_idx_abs_max(stdlinalg::detail::mds::mdspan(m.data(), 3)), 1u);
  std::vector<unsigned> u{3, std::numeric_limits<unsigned>::max(), 7};
  EXPECT_EQ(vector_idx_abs_max(stdlinalg::detail::mds::mdspan(u.data(), 3)), 1u);
}
