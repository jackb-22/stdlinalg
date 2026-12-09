#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <complex>
#include <cstddef>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::conjugated;
using stdlinalg::transposed;

template <class T>
class Copy : public ::testing::Test {};
TYPED_TEST_SUITE(Copy, test::ValueTypes);

// Reference loop: y[i...] = f(x[i...]) element by element
template <class X, class Y, class F>
void reference(X x, Y y, F f) {
  if constexpr (X::rank() == 1) {
    for (int i = 0; i < int(x.extent(0)); i++) {
      y[i] = f(x[i]);
    }
  } else {
    for (int i = 0; i < int(x.extent(0)); i++) {
      for (int j = 0; j < int(x.extent(1)); j++) {
        stdlinalg::detail::at(y, i, j) = f(stdlinalg::detail::at(x, i, j));
      }
    }
  }
}

inline constexpr auto identity = [](auto v) { return v; };

template <class T, class L1, class L2, class Extents>
void check(Extents e) {
  auto [x, X] = test::make<T, L1>(e, 1);
  auto [y, Y] = test::make<T, L2>(e, 2);  // random contents: copy must overwrite every element
  auto [r, R] = test::make<T, L2>(e, 3);
  reference(X, R, identity);
  stdlinalg::copy(X, Y);
  EXPECT_LINALG_NEAR(Y, R);
}

template <class T, class Extents>
void check_layouts(Extents e) {
  using L = stdlinalg::detail::mds::layout_left;
  using R = stdlinalg::detail::mds::layout_right;
  using S = stdlinalg::detail::mds::layout_stride;
  check<T, L, L>(e);
  check<T, R, R>(e);
  check<T, S, S>(e);
  check<T, L, R>(e);
  check<T, R, L>(e);
  check<T, S, L>(e);
  check<T, R, S>(e);
}

TYPED_TEST(Copy, Vectors) {
  check_layouts<TypeParam>(stdlinalg::detail::mds::dextents<int, 1>(7));
  check_layouts<TypeParam>(stdlinalg::detail::mds::extents<int, 5>{});
  check_layouts<TypeParam>(stdlinalg::detail::mds::dextents<int, 1>(0));
}

TYPED_TEST(Copy, Matrices) {
  check_layouts<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(4, 6));
  check_layouts<TypeParam>(stdlinalg::detail::mds::extents<int, 3, 2>{});
  check_layouts<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(0, 3));
  check_layouts<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(3, 0));
}

TYPED_TEST(Copy, FromConjugatedView) {
  auto [x, X] = test::make<TypeParam, stdlinalg::detail::mds::layout_left>(
      stdlinalg::detail::mds::dextents<int, 2>(3, 4), 1);
  auto [y, Y] = test::make<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(3, 4), 2);
  auto [r, R] = test::make<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(3, 4), 3);
  reference(X, R, [](TypeParam v) {
    if constexpr (std::is_arithmetic_v<TypeParam>) {
      return v;
    } else {
      return std::conj(v);
    }
  });
  stdlinalg::copy(conjugated(X), Y);
  EXPECT_LINALG_NEAR(Y, R);
}

TYPED_TEST(Copy, FromTransposedView) {
  auto [x, X] = test::make<TypeParam, stdlinalg::detail::mds::layout_right>(
      stdlinalg::detail::mds::dextents<int, 2>(4, 3), 1);
  auto [y, Y] = test::make<TypeParam, stdlinalg::detail::mds::layout_left>(
      stdlinalg::detail::mds::dextents<int, 2>(3, 4), 2);
  auto [r, R] = test::make<TypeParam, stdlinalg::detail::mds::layout_left>(
      stdlinalg::detail::mds::dextents<int, 2>(3, 4), 3);
  reference(transposed(X), R, identity);
  stdlinalg::copy(transposed(X), Y);
  EXPECT_LINALG_NEAR(Y, R);
}

TEST(Copy, ConstInputMixedExtentsAndElementTypes) {
  std::vector<float> x{1.5f, -2.25f, 3};
  std::vector<double> y(3);
  stdlinalg::copy(
      stdlinalg::detail::mds::mdspan<const float, stdlinalg::detail::mds::extents<int, 3>>(
          x.data()),
      stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<std::size_t, 1>>(
          y.data(), 3));
  EXPECT_EQ(y, (std::vector<double>{1.5, -2.25, 3}));
}

// Only elements inside y's mapping are written
TEST(Copy, LeavesGapsInStridedOutputAlone) {
  std::vector<double> x{1, 2, 3, 4, 5, 6};
  std::vector<double> y(12, -1);
  auto Y = test::mapping<stdlinalg::detail::mds::layout_stride>(
      stdlinalg::detail::mds::dextents<int, 2>(2, 3));
  stdlinalg::copy(stdlinalg::detail::mds::mdspan(x.data(), 2, 3),
                  stdlinalg::detail::mds::mdspan(y.data(), Y));
  int written = 0;
  for (double v : y) {
    written += v != -1;
  }
  EXPECT_EQ(written, 6);
}
