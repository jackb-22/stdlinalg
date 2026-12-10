#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::add;

template <class T>
class Add : public ::testing::Test {};
TYPED_TEST_SUITE(Add, test::ValueTypes);

template <class T, class L1, class L2, class L3, class Extents>
void check(Extents e) {
  auto [x, X] = test::make<T, L1>(e, 1);
  auto [y, Y] = test::make<T, L2>(e, 2);
  auto [z, Z] = test::make<T, L3>(e, 3);
  auto [r, R] = test::make<T, L3>(e, 3);
  if constexpr (Extents::rank() == 1) {
    for (int i = 0; i < e.extent(0); i++) {
      R[i] = X[i] + Y[i];
    }
  } else {
    for (int i = 0; i < e.extent(0); i++) {
      for (int j = 0; j < e.extent(1); j++) {
        stdlinalg::detail::at(R, i, j) =
            stdlinalg::detail::at(X, i, j) + stdlinalg::detail::at(Y, i, j);
      }
    }
  }
  add(X, Y, Z);
  EXPECT_LINALG_NEAR(Z, R);
  add(X, Y, Y);
  EXPECT_LINALG_NEAR(Y, R);
  auto [w, W] = test::make<T, L1>(e, 1);
  auto [v, Y2] = test::make<T, L2>(e, 2);
  add(W, Y2, W);
  EXPECT_LINALG_NEAR(W, R);
}

template <class T, class Extents>
void check_layouts(Extents e) {
  using L = stdlinalg::detail::mds::layout_left;
  using R = stdlinalg::detail::mds::layout_right;
  using S = stdlinalg::detail::mds::layout_stride;
  check<T, L, L, L>(e);
  check<T, R, R, R>(e);
  check<T, S, S, S>(e);
  check<T, R, S, L>(e);
  check<T, L, R, S>(e);
}

TYPED_TEST(Add, Vectors) {
  check_layouts<TypeParam>(stdlinalg::detail::mds::dextents<int, 1>(7));
  check_layouts<TypeParam>(stdlinalg::detail::mds::extents<int, 5>{});
  check_layouts<TypeParam>(stdlinalg::detail::mds::dextents<int, 1>(0));
}

TYPED_TEST(Add, Matrices) {
  check_layouts<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(4, 6));
  check_layouts<TypeParam>(stdlinalg::detail::mds::extents<int, 3, 2>{});
  check_layouts<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(0, 3));
}

TEST(Add, ConstInputsAndMixedExtents) {
  std::vector<double> x{1, 2, 3}, y{10, 20, 30}, z(3);
  add(stdlinalg::detail::mds::mdspan<const double, stdlinalg::detail::mds::extents<int, 3>>(
          x.data()),
      stdlinalg::detail::mds::mdspan<const double, stdlinalg::detail::mds::dextents<int, 1>>(
          y.data(), 3),
      stdlinalg::detail::mds::mdspan(z.data(), 3));
  EXPECT_EQ(z, (std::vector<double>{11, 22, 33}));
}

TEST(AddDeath, MismatchedExtents) {
  auto [x, X] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(3));
  auto [y, Y] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(4));
  auto [z, Z] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(3));
  EXPECT_PRECONDITION_DEATH(add(X, Y, Z));
}
