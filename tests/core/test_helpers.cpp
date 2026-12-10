#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <array>
#include <complex>
#include <execution>
#include <memory>
#include <type_traits>
#include <vector>
#include <version>

#include <gtest/gtest.h>

namespace d = stdlinalg::detail;
using std::complex;

using V = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 1>>;
using CV = stdlinalg::detail::mds::mdspan<const double, stdlinalg::detail::mds::dextents<int, 1>>;
using M = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 2>>;
using CM = stdlinalg::detail::mds::mdspan<const double, stdlinalg::detail::mds::dextents<int, 2>>;
using T3 = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 3>>;
using S3 = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::extents<int, 3>>;
using S4 = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::extents<int, 4>>;

static_assert(d::is_mdspan<V> && !d::is_mdspan<double> && !d::is_mdspan<std::array<double, 3>>);

static_assert(d::in_vector<V> && d::in_vector<CV> && !d::in_vector<M> && !d::in_vector<double>);
static_assert(d::out_vector<V> && !d::out_vector<CV> && !d::out_vector<M>);
static_assert(d::inout_vector<V> && !d::inout_vector<CV>);

static_assert(d::in_matrix<M> && d::in_matrix<CM> && !d::in_matrix<V> && !d::in_matrix<T3>);
static_assert(d::out_matrix<M> && !d::out_matrix<CM> && !d::out_matrix<V>);
static_assert(d::inout_matrix<M> && !d::inout_matrix<CM>);
static_assert(d::possibly_packed_out_matrix<M> && !d::possibly_packed_out_matrix<CM>);

static_assert(d::in_object<V> && d::in_object<M> && !d::in_object<T3>);
static_assert(d::out_object<V> && d::out_object<M> && !d::out_object<CM> && !d::out_object<T3>);
static_assert(d::inout_object<V> && !d::inout_object<CV>);

static_assert(d::scalar<double> && d::scalar<complex<float>> && d::scalar<int>);
static_assert(!d::scalar<V> && !d::scalar<std::unique_ptr<double>>);
#ifdef __cpp_lib_execution
static_assert(!d::scalar<std::execution::sequenced_policy>);
#endif

static_assert(d::compatible_static_extents<V, S3>(0, 0) &&
              !d::compatible_static_extents<S3, S4>(0, 0));
static_assert(d::possibly_addable<S3, V, S3>() && !d::possibly_addable<S3, S4, V>());

using S23 = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::extents<int, 2, 3>>;
using S32 = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::extents<int, 3, 2>>;
using S2 = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::extents<int, 2>>;
static_assert(d::possibly_multipliable<S23, S3, S2>() && !d::possibly_multipliable<S23, S2, S2>());
static_assert(d::possibly_multipliable<S2, S23, S3>() && !d::possibly_multipliable<S3, S23, S3>());
static_assert(d::possibly_multipliable<S23, S32, M>() && !d::possibly_multipliable<S23, S23, M>());

TEST(Helpers, AbsIfNeeded) {
  EXPECT_EQ(d::abs_if_needed(-2.5), 2.5);
  EXPECT_EQ(d::abs_if_needed(-3), 3);
  EXPECT_EQ(d::abs_if_needed(7u), 7u);
  EXPECT_EQ(d::abs_if_needed(complex<double>(3, -4)), 5.0);
  static_assert(std::is_same_v<decltype(d::abs_if_needed(7u)), unsigned>);
}

TEST(Helpers, ConjRealImagIfNeeded) {
  complex<double> z(1, -2);
  EXPECT_EQ(d::conj_if_needed(z), complex<double>(1, 2));
  EXPECT_EQ(d::real_if_needed(z), 1.0);
  EXPECT_EQ(d::imag_if_needed(z), -2.0);

  EXPECT_EQ(d::conj_if_needed(3.0), 3.0);
  EXPECT_EQ(d::real_if_needed(3.0), 3.0);
  EXPECT_EQ(d::imag_if_needed(3.0), 0.0);
  static_assert(std::is_same_v<decltype(d::conj_if_needed(3.0)), double>);
  static_assert(std::is_same_v<decltype(d::imag_if_needed(3.0f)), float>);
}

namespace user {
struct num {
  double v;
};
num abs(num x) {
  return {x.v < 0 ? -x.v : x.v};
}
num conj(const num& x) {
  return {-x.v};
}
}  // namespace user

TEST(Helpers, FindUserOverloadsByAdl) {
  EXPECT_EQ(d::abs_if_needed(user::num{-2}).v, 2);
  EXPECT_EQ(d::conj_if_needed(user::num{3}).v, -3);
  EXPECT_EQ(d::real_if_needed(user::num{3}).v, 3);
  static_assert(!std::is_invocable_v<decltype(d::abs_if_needed), std::vector<int>>);
}

TEST(Helpers, AddableAndMultipliable) {
  std::array<double, 6> a{};
  M m23(a.data(), 2, 3), m32(a.data(), 3, 2);
  V v2(a.data(), 2), v3(a.data(), 3);

  EXPECT_TRUE(d::addable(v3, v3, v3));
  EXPECT_FALSE(d::addable(v2, v3, v3));
  EXPECT_FALSE(d::addable(v3, v2, v3));
  EXPECT_TRUE(d::addable(m23, m23, m23));
  EXPECT_FALSE(d::addable(m23, m32, m23));
  EXPECT_FALSE(d::addable(m32, m23, m23));

  EXPECT_TRUE(d::multipliable(m23, v3, v2));
  EXPECT_FALSE(d::multipliable(m23, v2, v2));
  EXPECT_TRUE(d::multipliable(v2, m23, v3));
  EXPECT_FALSE(d::multipliable(v3, m23, v3));
  EXPECT_TRUE(d::multipliable(m23, m32, M(a.data(), 2, 2)));
  EXPECT_FALSE(d::multipliable(m23, m23, M(a.data(), 2, 3)));
}
