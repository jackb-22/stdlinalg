#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <vector>
#include <version>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

namespace user {

template <class T>
struct acc {
  using offset_policy = acc;
  using element_type = T;
  using reference = T&;
  using data_handle_type = T*;

  constexpr acc() noexcept = default;

  template <class U>
    requires std::is_convertible_v<U (*)[], T (*)[]>
  constexpr acc(acc<U>) noexcept {}

  constexpr reference access(data_handle_type p, std::size_t i) const noexcept { return p[i]; }
  constexpr data_handle_type offset(data_handle_type p, std::size_t i) const noexcept {
    return p + i;
  }
};

inline int hijacks = 0;

using MR = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 2>,
                                          stdlinalg::detail::mds::layout_right, acc<double>>;
using ML = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 2>,
                                          stdlinalg::detail::mds::layout_left, acc<double>>;

inline void swap_elements(MR x, MR y) {
  ++hijacks;
  stdlinalg::swap_elements(x, y);
}

inline auto transposed(ML a) {
  ++hijacks;
  return stdlinalg::transposed(a);
}

}  // namespace user

using stdlinalg::swap_elements;

template <class T>
class Swap : public ::testing::Test {};
TYPED_TEST_SUITE(Swap, test::ValueTypes);

TYPED_TEST(Swap, Vector) {
  auto [x, X] = test::make<TypeParam>(stdlinalg::detail::mds::dextents<int, 1>(6), 1);
  auto [y, Y] = test::make<TypeParam>(stdlinalg::detail::mds::dextents<int, 1>(6), 2);
  auto rx = x;
  auto ry = y;
  swap_elements(X, Y);
  EXPECT_EQ(x, ry);
  EXPECT_EQ(y, rx);
}

TYPED_TEST(Swap, StaticAndMixedExtents) {
  auto [x, X] = test::make<TypeParam>(stdlinalg::detail::mds::extents<int, 5>{}, 1);
  auto [y, Y] = test::make<TypeParam>(stdlinalg::detail::mds::dextents<std::size_t, 1>(5), 2);
  auto rx = x;
  auto ry = y;
  swap_elements(X, Y);
  EXPECT_EQ(x, ry);
  EXPECT_EQ(y, rx);
}

template <class T, class L1, class L2>
void check_matrix(int r, int c) {
  auto [x, X] = test::make<T, L1>(stdlinalg::detail::mds::dextents<int, 2>(r, c), 1);
  auto [y, Y] = test::make<T, L2>(stdlinalg::detail::mds::dextents<int, 2>(r, c), 2);
  std::vector<T> rx(std::size_t(r * c)), ry(std::size_t(r * c));
  stdlinalg::detail::mds::mdspan<T, stdlinalg::detail::mds::dextents<int, 2>> RX(rx.data(), r, c),
      RY(ry.data(), r, c);
  for (int i = 0; i < r; i++) {
    for (int j = 0; j < c; j++) {
      stdlinalg::detail::at(RX, i, j) = stdlinalg::detail::at(X, i, j);
      stdlinalg::detail::at(RY, i, j) = stdlinalg::detail::at(Y, i, j);
    }
  }
  swap_elements(X, Y);
  EXPECT_LINALG_NEAR(X, RY);
  EXPECT_LINALG_NEAR(Y, RX);
}

TYPED_TEST(Swap, MatrixLayouts) {
  check_matrix<TypeParam, stdlinalg::detail::mds::layout_left, stdlinalg::detail::mds::layout_left>(
      3, 4);
  check_matrix<TypeParam, stdlinalg::detail::mds::layout_right,
               stdlinalg::detail::mds::layout_right>(3, 4);
  check_matrix<TypeParam, stdlinalg::detail::mds::layout_left,
               stdlinalg::detail::mds::layout_right>(3, 4);
  check_matrix<TypeParam, stdlinalg::detail::mds::layout_stride,
               stdlinalg::detail::mds::layout_right>(3, 4);
}

TYPED_TEST(Swap, Padded) {
#if !defined(STDLINALG_USE_EXPERIMENTAL_MDSPAN) && defined(__cpp_lib_submdspan) && \
    __cpp_lib_submdspan >= 202403L
  check_matrix<TypeParam, std::layout_left_padded<4>, std::layout_left_padded<4>>(3, 4);
  check_matrix<TypeParam, std::layout_right_padded<6>, stdlinalg::detail::mds::layout_left>(3, 4);
#else
  GTEST_SKIP() << "standard library has no padded layouts";
#endif
}

TYPED_TEST(Swap, Empty) {
  auto [x0, X0] = test::make<TypeParam>(stdlinalg::detail::mds::dextents<int, 1>(0), 1);
  auto [y0, Y0] = test::make<TypeParam>(stdlinalg::detail::mds::dextents<int, 1>(0), 2);
  swap_elements(X0, Y0);

  check_matrix<TypeParam, stdlinalg::detail::mds::layout_left,
               stdlinalg::detail::mds::layout_right>(0, 3);
  check_matrix<TypeParam, stdlinalg::detail::mds::layout_right,
               stdlinalg::detail::mds::layout_left>(3, 0);
}

TYPED_TEST(Swap, TwiceIsIdentity) {
  auto [x, X] = test::make<TypeParam, stdlinalg::detail::mds::layout_left>(
      stdlinalg::detail::mds::dextents<int, 2>(4, 3), 5);
  auto [y, Y] = test::make<TypeParam, stdlinalg::detail::mds::layout_right>(
      stdlinalg::detail::mds::dextents<int, 2>(4, 3), 6);
  auto x_orig = x;
  auto y_orig = y;
  swap_elements(X, Y);
  swap_elements(X, Y);
  EXPECT_EQ(x, x_orig);
  EXPECT_EQ(y, y_orig);
}

TEST(SwapExtra, MixedValueTypes) {
  std::vector<float> xf{1.0f, 2.5f, -3.0f, 4.25f};
  std::vector<double> yd{10.0, -20.5, 30.0, -40.25};
  stdlinalg::detail::mds::mdspan<float, stdlinalg::detail::mds::dextents<int, 1>> X(xf.data(), 4);
  stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 1>> Y(yd.data(), 4);
  swap_elements(X, Y);
  EXPECT_EQ(xf, (std::vector<float>{10.0f, -20.5f, 30.0f, -40.25f}));
  EXPECT_EQ(yd, (std::vector<double>{1.0, 2.5, -3.0, 4.25}));
}

TEST(SwapExtra, Mat2) {
  std::vector<test::mat2> a(6), b(6);
  stdlinalg::detail::mds::mdspan<test::mat2, stdlinalg::detail::mds::dextents<int, 2>,
                                 stdlinalg::detail::mds::layout_left>
      A(a.data(), 2, 3);
  stdlinalg::detail::mds::mdspan<test::mat2, stdlinalg::detail::mds::dextents<int, 2>,
                                 stdlinalg::detail::mds::layout_right>
      B(b.data(), 2, 3);
  test::fill_mat2(A, 1);
  test::fill_mat2(B, 2);
  auto a0 = a;
  auto b0 = b;
  swap_elements(A, B);
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 3; j++) {
      EXPECT_EQ((stdlinalg::detail::at(A, i, j)), b0[std::size_t(i) * 3 + std::size_t(j)]);
      EXPECT_EQ((stdlinalg::detail::at(B, i, j)), a0[std::size_t(j) * 2 + std::size_t(i)]);
    }
  }
}

template <class A, class B>
concept can_swap = requires(A a, B b) { swap_elements(a, b); };

TEST(SwapExtra, Constraints) {
  using V = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 1>>;
  using CV = stdlinalg::detail::mds::mdspan<const double, stdlinalg::detail::mds::dextents<int, 1>>;
  using M = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 2>>;
  using T3 = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 3>>;
  static_assert(can_swap<V, V>);
  static_assert(can_swap<M, M>);
  static_assert(!can_swap<V, M>);
  static_assert(!can_swap<CV, V>);
  static_assert(!can_swap<V, CV>);
  static_assert(!can_swap<T3, T3>);
}

TEST(SwapExtra, AdlNotHijacked) {
  user::hijacks = 0;
  std::vector<double> a{1, 2, 3, 4}, b{5, 6, 7, 8};
  user::ML A(a.data(), 2, 2), B(b.data(), 2, 2);
  swap_elements(A, B);
  EXPECT_EQ(user::hijacks, 0);
  EXPECT_EQ(a, (std::vector<double>{5, 6, 7, 8}));
  EXPECT_EQ(b, (std::vector<double>{1, 2, 3, 4}));
}

#ifndef NDEBUG
TEST(SwapDeath, ExtentsMismatch) {
  auto [x, X] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(3));
  auto [y, Y] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(4));
  EXPECT_DEATH(swap_elements(X, Y), "extents");

  auto [m1, M1] = test::make<double>(stdlinalg::detail::mds::dextents<int, 2>(2, 3));
  auto [m2, M2] = test::make<double>(stdlinalg::detail::mds::dextents<int, 2>(3, 2));
  EXPECT_DEATH(swap_elements(M1, M2), "extents");
}

#endif
