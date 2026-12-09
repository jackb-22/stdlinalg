#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <cmath>
#include <complex>
#include <execution>
#include <vector>
#include <version>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

template <class Pol, class V>
concept can_policy_two_norm = requires(Pol p, V v) { stdlinalg::vector_two_norm(p, v); };

template <class Pol, class S, class V>
concept can_policy_scale = requires(Pol p, S s, V v) { stdlinalg::scale(p, s, v); };

template <class Pol, class V>
concept can_policy_scale_two_arg = requires(Pol p, V v) { stdlinalg::scale(p, v); };

TEST(PolicyBlas1Negative, NonPolicyRejected) {
  using V = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 1>>;
  static_assert(!can_policy_two_norm<int, V>);
  static_assert(!can_policy_scale<int, double, V>);
}

#if defined(__cpp_lib_execution)
template <class P>
class PolicyBlas1 : public ::testing::Test {};
TYPED_TEST_SUITE(PolicyBlas1, test::PolicyTypes);

TYPED_TEST(PolicyBlas1, AllOverloadsMatchSequential) {
  const auto& p = TypeParam::get();
  auto pr = TypeParam::get();

  // swap_elements
  {
    auto [x, X] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(5), 1);
    auto [y, Y] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(5), 2);
    auto [rx, RX] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(5), 1);
    auto [ry, RY] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(5), 2);
    stdlinalg::swap_elements(p, X, Y);
    stdlinalg::swap_elements(RX, RY);
    EXPECT_EQ(x, rx);
    EXPECT_EQ(y, ry);
    stdlinalg::swap_elements(std::move(pr), X, Y);
  }

  // scale, copy, add
  {
    auto [x, X] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(5), 1);
    auto [y, Y] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(5), 2);
    auto [z, Z] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(5), 3);
    auto [rx, RX] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(5), 1);
    auto [ry, RY] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(5), 2);
    auto [rz, RZ] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(5), 3);

    stdlinalg::scale(p, 2.0, X);
    stdlinalg::scale(2.0, RX);
    EXPECT_EQ(x, rx);

    stdlinalg::copy(p, X, Y);
    stdlinalg::copy(RX, RY);
    EXPECT_EQ(y, ry);

    stdlinalg::add(p, X, Y, Z);
    stdlinalg::add(RX, RY, RZ);
    EXPECT_EQ(z, rz);
  }

  // dot, dotc, norms, iamax
  {
    auto [x, X] = test::make<std::complex<double>>(stdlinalg::detail::mds::dextents<int, 1>(5), 1);
    auto [y, Y] = test::make<std::complex<double>>(stdlinalg::detail::mds::dextents<int, 1>(5), 2);
    std::complex<double> init{1.0, -0.5};
    EXPECT_EQ(stdlinalg::dot(p, X, Y), stdlinalg::dot(X, Y));
    EXPECT_EQ(stdlinalg::dot(p, X, Y, init), stdlinalg::dot(X, Y, init));
    EXPECT_EQ(stdlinalg::dotc(p, X, Y), stdlinalg::dotc(X, Y));
    EXPECT_EQ(stdlinalg::dotc(p, X, Y, init), stdlinalg::dotc(X, Y, init));
    EXPECT_EQ(stdlinalg::vector_two_norm(p, X), stdlinalg::vector_two_norm(X));
    EXPECT_EQ(stdlinalg::vector_two_norm(p, X, 2.0), stdlinalg::vector_two_norm(X, 2.0));
    EXPECT_EQ(stdlinalg::vector_abs_sum(p, X), stdlinalg::vector_abs_sum(X));
    EXPECT_EQ(stdlinalg::vector_abs_sum(p, X, 2.0), stdlinalg::vector_abs_sum(X, 2.0));
    EXPECT_EQ(stdlinalg::vector_idx_abs_max(p, X), stdlinalg::vector_idx_abs_max(X));

    auto [m, M] =
        test::make<std::complex<double>>(stdlinalg::detail::mds::dextents<int, 2>(3, 4), 4);
    EXPECT_EQ(stdlinalg::matrix_frob_norm(p, M), stdlinalg::matrix_frob_norm(M));
    EXPECT_EQ(stdlinalg::matrix_frob_norm(p, M, 1.0), stdlinalg::matrix_frob_norm(M, 1.0));
    EXPECT_EQ(stdlinalg::matrix_one_norm(p, M), stdlinalg::matrix_one_norm(M));
    EXPECT_EQ(stdlinalg::matrix_one_norm(p, M, 1.0), stdlinalg::matrix_one_norm(M, 1.0));
    EXPECT_EQ(stdlinalg::matrix_inf_norm(p, M), stdlinalg::matrix_inf_norm(M));
    EXPECT_EQ(stdlinalg::matrix_inf_norm(p, M, 1.0), stdlinalg::matrix_inf_norm(M, 1.0));
  }

  // apply_givens_rotation (real and complex s)
  {
    auto [x, X] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(4), 1);
    auto [y, Y] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(4), 2);
    auto [rx, RX] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(4), 1);
    auto [ry, RY] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(4), 2);
    stdlinalg::apply_givens_rotation(p, X, Y, 0.6, 0.8);
    stdlinalg::apply_givens_rotation(RX, RY, 0.6, 0.8);
    EXPECT_EQ(x, rx);
    EXPECT_EQ(y, ry);

    auto [cx, CX] =
        test::make<std::complex<double>>(stdlinalg::detail::mds::dextents<int, 1>(4), 3);
    auto [cy, CY] =
        test::make<std::complex<double>>(stdlinalg::detail::mds::dextents<int, 1>(4), 4);
    auto [rcx, RCX] =
        test::make<std::complex<double>>(stdlinalg::detail::mds::dextents<int, 1>(4), 3);
    auto [rcy, RCY] =
        test::make<std::complex<double>>(stdlinalg::detail::mds::dextents<int, 1>(4), 4);
    std::complex<double> cs{0.48, 0.64};
    stdlinalg::apply_givens_rotation(p, CX, CY, 0.6, cs);
    stdlinalg::apply_givens_rotation(RCX, RCY, 0.6, cs);
    EXPECT_EQ(cx, rcx);
    EXPECT_EQ(cy, rcy);
  }

  static_assert(!can_policy_scale_two_arg<
                decltype(p),
                stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 1>>>);
}
#else
TEST(PolicyBlas1, SkippedWithoutExecutionHeader) {
  GTEST_SKIP() << "__cpp_lib_execution not defined";
}
#endif
