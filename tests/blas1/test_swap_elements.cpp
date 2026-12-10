#include <stdlinalg.hpp>

#include <mdspan>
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

using MR = std::mdspan<double, std::dextents<int, 2>, std::layout_right, acc<double>>;
using ML = std::mdspan<double, std::dextents<int, 2>, std::layout_left, acc<double>>;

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
  auto [x, X] = test::make<TypeParam>(std::dextents<int, 1>(6), 1);
  auto [y, Y] = test::make<TypeParam>(std::dextents<int, 1>(6), 2);
  auto rx = x;
  auto ry = y;
  swap_elements(X, Y);
  EXPECT_EQ(x, ry);
  EXPECT_EQ(y, rx);
}

TYPED_TEST(Swap, StaticAndMixedExtents) {
  auto [x, X] = test::make<TypeParam>(std::extents<int, 5>{}, 1);
  auto [y, Y] = test::make<TypeParam>(std::dextents<std::size_t, 1>(5), 2);
  auto rx = x;
  auto ry = y;
  swap_elements(X, Y);
  EXPECT_EQ(x, ry);
  EXPECT_EQ(y, rx);
}

template <class T, class L1, class L2>
void check_matrix(int r, int c) {
  auto [x, X] = test::make<T, L1>(std::dextents<int, 2>(r, c), 1);
  auto [y, Y] = test::make<T, L2>(std::dextents<int, 2>(r, c), 2);
  std::vector<T> rx(std::size_t(r * c)), ry(std::size_t(r * c));
  std::mdspan<T, std::dextents<int, 2>> RX(rx.data(), r, c), RY(ry.data(), r, c);
  for (int i = 0; i < r; i++) {
    for (int j = 0; j < c; j++) {
      RX[i, j] = X[i, j];
      RY[i, j] = Y[i, j];
    }
  }
  swap_elements(X, Y);
  EXPECT_LINALG_NEAR(X, RY);
  EXPECT_LINALG_NEAR(Y, RX);
}

TYPED_TEST(Swap, MatrixLayouts) {
  check_matrix<TypeParam, std::layout_left, std::layout_left>(3, 4);
  check_matrix<TypeParam, std::layout_right, std::layout_right>(3, 4);
  check_matrix<TypeParam, std::layout_left, std::layout_right>(3, 4);
  check_matrix<TypeParam, std::layout_stride, std::layout_right>(3, 4);
}

TYPED_TEST(Swap, Padded) {
#if defined(__cpp_lib_submdspan) && __cpp_lib_submdspan >= 202403L
  check_matrix<TypeParam, std::layout_left_padded<4>, std::layout_left_padded<4>>(3, 4);
  check_matrix<TypeParam, std::layout_right_padded<6>, std::layout_left>(3, 4);
#else
  GTEST_SKIP() << "standard library has no padded layouts";
#endif
}

TYPED_TEST(Swap, Empty) {
  auto [x0, X0] = test::make<TypeParam>(std::dextents<int, 1>(0), 1);
  auto [y0, Y0] = test::make<TypeParam>(std::dextents<int, 1>(0), 2);
  swap_elements(X0, Y0);

  check_matrix<TypeParam, std::layout_left, std::layout_right>(0, 3);
  check_matrix<TypeParam, std::layout_right, std::layout_left>(3, 0);
}

TYPED_TEST(Swap, TwiceIsIdentity) {
  auto [x, X] = test::make<TypeParam, std::layout_left>(std::dextents<int, 2>(4, 3), 5);
  auto [y, Y] = test::make<TypeParam, std::layout_right>(std::dextents<int, 2>(4, 3), 6);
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
  std::mdspan<float, std::dextents<int, 1>> X(xf.data(), 4);
  std::mdspan<double, std::dextents<int, 1>> Y(yd.data(), 4);
  swap_elements(X, Y);
  EXPECT_EQ(xf, (std::vector<float>{10.0f, -20.5f, 30.0f, -40.25f}));
  EXPECT_EQ(yd, (std::vector<double>{1.0, 2.5, -3.0, 4.25}));
}

TEST(SwapExtra, Mat2) {
  std::vector<test::mat2> a(6), b(6);
  std::mdspan<test::mat2, std::dextents<int, 2>, std::layout_left> A(a.data(), 2, 3);
  std::mdspan<test::mat2, std::dextents<int, 2>, std::layout_right> B(b.data(), 2, 3);
  test::fill_mat2(A, 1);
  test::fill_mat2(B, 2);
  auto a0 = a;
  auto b0 = b;
  swap_elements(A, B);
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 3; j++) {
      EXPECT_EQ((A[i, j]), b0[std::size_t(i) * 3 + std::size_t(j)]);
      EXPECT_EQ((B[i, j]), a0[std::size_t(j) * 2 + std::size_t(i)]);
    }
  }
}

template <class A, class B>
concept can_swap = requires(A a, B b) { swap_elements(a, b); };

TEST(SwapExtra, Constraints) {
  using V = std::mdspan<double, std::dextents<int, 1>>;
  using CV = std::mdspan<const double, std::dextents<int, 1>>;
  using M = std::mdspan<double, std::dextents<int, 2>>;
  using T3 = std::mdspan<double, std::dextents<int, 3>>;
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
  user::ML::mapping_type m(std::dextents<int, 2>(2, 2));
  user::ML A(a.data(), m, user::acc<double>()), B(b.data(), m, user::acc<double>());
  ASSERT_EQ(A.extents(), m.extents());
  ASSERT_EQ(B.extents(), m.extents());
  swap_elements(A, B);
  EXPECT_EQ(user::hijacks, 0);
  EXPECT_EQ(a, (std::vector<double>{5, 6, 7, 8}));
  EXPECT_EQ(b, (std::vector<double>{1, 2, 3, 4}));
}

// Temporary: shows which mdspan constructors keep their extents with an empty custom accessor.
namespace diag {

template <class T>
struct acc_user_ctor {
  using offset_policy = acc_user_ctor;
  using element_type = T;
  using reference = T&;
  using data_handle_type = T*;

  constexpr acc_user_ctor() noexcept {}

  constexpr reference access(data_handle_type p, std::size_t i) const noexcept { return p[i]; }
  constexpr data_handle_type offset(data_handle_type p, std::size_t i) const noexcept {
    return p + i;
  }
};

}  // namespace diag

TEST(SwapExtra, MsvcDiag) {
  using E = std::dextents<int, 2>;
  using Plain = std::mdspan<double, E, std::layout_left>;
  using UserCtor = std::mdspan<double, E, std::layout_left, diag::acc_user_ctor<double>>;
  std::vector<double> a(258 * 4);
  E e(258, 4);

  EXPECT_EQ(sizeof(user::ML), sizeof(Plain));

  user::ML pack(a.data(), 258, 4);
  EXPECT_EQ(pack.extent(0), 258) << "pack";
  EXPECT_EQ(pack.extent(1), 4) << "pack";
  EXPECT_EQ(pack.data_handle(), a.data()) << "pack";

  user::ML from_extents(a.data(), e);
  EXPECT_EQ(from_extents.extent(0), 258) << "extents";
  EXPECT_EQ(from_extents.extent(1), 4) << "extents";
  EXPECT_EQ(from_extents.data_handle(), a.data()) << "extents";

  user::ML from_mapping(a.data(), user::ML::mapping_type(e));
  EXPECT_EQ(from_mapping.extent(0), 258) << "mapping";
  EXPECT_EQ(from_mapping.extent(1), 4) << "mapping";
  EXPECT_EQ(from_mapping.data_handle(), a.data()) << "mapping";

  user::ML from_accessor(a.data(), user::ML::mapping_type(e), user::acc<double>());
  EXPECT_EQ(from_accessor.extent(0), 258) << "accessor";
  EXPECT_EQ(from_accessor.extent(1), 4) << "accessor";
  EXPECT_EQ(from_accessor.data_handle(), a.data()) << "accessor";

  user::ML copied = from_accessor;
  EXPECT_EQ(copied.extent(0), 258) << "copy";
  EXPECT_EQ(copied.extent(1), 4) << "copy";
  EXPECT_EQ(copied.data_handle(), a.data()) << "copy";

  auto t = stdlinalg::transposed(from_accessor);
  EXPECT_EQ(t.extent(0), 4) << "transposed";
  EXPECT_EQ(t.extent(1), 258) << "transposed";
  EXPECT_EQ(t.data_handle(), a.data()) << "transposed";

  UserCtor user_ctor(a.data(), 258, 4);
  EXPECT_EQ(user_ctor.extent(0), 258) << "user-provided default constructor";
  EXPECT_EQ(user_ctor.extent(1), 4) << "user-provided default constructor";
  EXPECT_EQ(user_ctor.data_handle(), a.data()) << "user-provided default constructor";
}

#ifndef NDEBUG
TEST(SwapDeath, ExtentsMismatch) {
  auto [x, X] = test::make<double>(std::dextents<int, 1>(3));
  auto [y, Y] = test::make<double>(std::dextents<int, 1>(4));
  EXPECT_DEATH(swap_elements(X, Y), "extents");

  auto [m1, M1] = test::make<double>(std::dextents<int, 2>(2, 3));
  auto [m2, M2] = test::make<double>(std::dextents<int, 2>(3, 2));
  EXPECT_DEATH(swap_elements(M1, M2), "extents");
}

#endif
