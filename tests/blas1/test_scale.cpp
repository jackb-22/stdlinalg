#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <complex>
#include <execution>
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

inline auto transposed(ML a) {
  ++hijacks;
  return stdlinalg::transposed(a);
}

}  // namespace user

using stdlinalg::scale;

template <class T>
class Scale : public ::testing::Test {};
TYPED_TEST_SUITE(Scale, test::ValueTypes);

TYPED_TEST(Scale, VectorAndLayouts) {
  TypeParam alpha(2.5f);
  for (int n : {0, 1, 7}) {
    auto [x, X] = test::make<TypeParam>(stdlinalg::detail::mds::dextents<int, 1>(n), 1);
    auto [r, R] = test::make<TypeParam>(stdlinalg::detail::mds::dextents<int, 1>(n), 1);
    for (int i = 0; i < n; i++) {
      R[i] = alpha * R[i];
    }
    scale(alpha, X);
    EXPECT_LINALG_NEAR(X, R);
  }

  auto [xs, XS] = test::make<TypeParam, stdlinalg::detail::mds::layout_stride>(
      stdlinalg::detail::mds::extents<int, 5>{}, 2);
  auto [rs, RS] = test::make<TypeParam, stdlinalg::detail::mds::layout_stride>(
      stdlinalg::detail::mds::extents<int, 5>{}, 2);
  for (int i = 0; i < 5; i++) {
    RS[i] = alpha * RS[i];
  }
  scale(alpha, XS);
  EXPECT_LINALG_NEAR(XS, RS);
}

template <class T, class Layout, class Extents>
void check_matrix(Extents e, T alpha) {
  auto [x, X] = test::make<T, Layout>(e, 3);
  auto [r, R] = test::make<T, Layout>(e, 3);
  for (int i = 0; i < e.extent(0); i++) {
    for (int j = 0; j < e.extent(1); j++) {
      stdlinalg::detail::at(R, i, j) = alpha * stdlinalg::detail::at(R, i, j);
    }
  }
  scale(alpha, X);
  EXPECT_LINALG_NEAR(X, R);
}

TYPED_TEST(Scale, MatrixLayoutsAndEmpty) {
  TypeParam alpha(-1.5f);
  check_matrix<TypeParam, stdlinalg::detail::mds::layout_left>(
      stdlinalg::detail::mds::dextents<int, 2>(3, 4), alpha);
  check_matrix<TypeParam, stdlinalg::detail::mds::layout_right>(
      stdlinalg::detail::mds::dextents<int, 2>(3, 4), alpha);
  check_matrix<TypeParam, stdlinalg::detail::mds::layout_stride>(
      stdlinalg::detail::mds::dextents<int, 2>(3, 4), alpha);
  check_matrix<TypeParam, stdlinalg::detail::mds::layout_left>(
      stdlinalg::detail::mds::dextents<int, 2>(0, 4), alpha);
  check_matrix<TypeParam, stdlinalg::detail::mds::layout_right>(
      stdlinalg::detail::mds::dextents<int, 2>(3, 0), alpha);
}

TEST(ScaleExtra, RealAlphaComplexTarget) {
  std::vector<std::complex<double>> v{{1.0, 2.0}, {-3.0, 4.0}};
  stdlinalg::detail::mds::mdspan<std::complex<double>, stdlinalg::detail::mds::dextents<int, 1>> V(
      v.data(), 2);
  scale(2.0, V);
  EXPECT_EQ(v[0], (std::complex<double>{2.0, 4.0}));
  EXPECT_EQ(v[1], (std::complex<double>{-6.0, 8.0}));
}

TEST(ScaleExtra, Mat2KeepsLeftOrder) {
  test::mat2 alpha{1, 2, 0, 1};
  std::vector<test::mat2> a(6), r_left(6), r_right(6);
  stdlinalg::detail::mds::mdspan<test::mat2, stdlinalg::detail::mds::dextents<int, 2>,
                                 stdlinalg::detail::mds::layout_left>
      A(a.data(), 2, 3);
  stdlinalg::detail::mds::mdspan<test::mat2, stdlinalg::detail::mds::dextents<int, 2>,
                                 stdlinalg::detail::mds::layout_left>
      RL(r_left.data(), 2, 3);
  stdlinalg::detail::mds::mdspan<test::mat2, stdlinalg::detail::mds::dextents<int, 2>,
                                 stdlinalg::detail::mds::layout_left>
      RR(r_right.data(), 2, 3);
  test::fill_mat2(A, 4);
  test::fill_mat2(RL, 4);
  test::fill_mat2(RR, 4);
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 3; j++) {
      stdlinalg::detail::at(RL, i, j) = alpha * stdlinalg::detail::at(RL, i, j);
      stdlinalg::detail::at(RR, i, j) = stdlinalg::detail::at(RR, i, j) * alpha;
    }
  }
  scale(alpha, A);
  EXPECT_EQ(a, r_left);
  EXPECT_NE(a, r_right);
}

template <class S, class Obj>
concept can_scale = requires(S s, Obj o) { scale(s, o); };

TEST(ScaleExtra, Constraints) {
  using V = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 1>>;
  using CV = stdlinalg::detail::mds::mdspan<const double, stdlinalg::detail::mds::dextents<int, 1>>;
  using T3 = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 3>>;
  static_assert(can_scale<double, V>);
  static_assert(!can_scale<double, CV>);
  static_assert(!can_scale<double, T3>);
#ifdef __cpp_lib_execution
  static_assert(!can_scale<std::execution::sequenced_policy, V>);
#endif
}

TEST(ScaleExtra, AdlNotHijacked) {
  user::hijacks = 0;
  std::vector<double> a{1, 2, 3, 4};
  user::ML A(a.data(), 2, 2);
  scale(3.0, A);
  EXPECT_EQ(user::hijacks, 0);
  EXPECT_EQ(a, (std::vector<double>{3, 6, 9, 12}));
}
