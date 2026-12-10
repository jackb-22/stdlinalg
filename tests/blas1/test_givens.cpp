#include <stdlinalg.hpp>

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <mdspan>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::apply_givens_rotation;
using stdlinalg::setup_givens_rotation;
using stdlinalg::setup_givens_rotation_result;

template <class T>
class Givens : public ::testing::Test {};
TYPED_TEST_SUITE(Givens, test::ValueTypes);

template <class T>
constexpr bool is_complex = requires(T t) { t.imag(); };

// std::complex gets conjugated; real numbers are used as they are
template <class T>
T conj(T x) {
  if constexpr (is_complex<T>) {
    return std::conj(x);
  } else {
    return x;
  }
}

template <class T>
T times_power_of_2(T x, int e) {
  if constexpr (is_complex<T>) {
    return T(std::ldexp(x.real(), e), std::ldexp(x.imag(), e));
  } else {
    return std::ldexp(x, e);
  }
}

// The defining property. a and b are given as multiples of 2^e, where a and b are moderate, so
// the check itself can neither overflow nor underflow. Dividing r by 2^e must then give back the
// first component; the second must be zero.
template <class T>
void check(T a, T b, int e = 0) {
  using R = test::real_t<T>;
  const R tol = 8 * std::numeric_limits<R>::epsilon();
  auto [c, s, r] = setup_givens_rotation(times_power_of_2(a, e), times_power_of_2(b, e));
  SCOPED_TRACE(::testing::Message() << "a = " << a << ", b = " << b << ", scaled by 2^" << e);

  EXPECT_NEAR(c * c + std::abs(s) * std::abs(s), R(1), tol);
  EXPECT_GE(c, R(0));
  const R norm = std::hypot(std::abs(a), std::abs(b));
  EXPECT_LE(std::abs(c * a + s * b - times_power_of_2(r, -e)), tol * norm);
  EXPECT_LE(std::abs(-conj(s) * a + c * b), tol * norm);
  EXPECT_LE(std::abs(std::abs(times_power_of_2(r, -e)) - norm), tol * norm);
}

// Moderate values, including zeros and every sign
template <class T>
std::vector<T> values() {
  std::vector<T> v{T(0), T(1), T(-1), T(3), T(-4), T(0.125f), T(1000), T(1e-3f)};
  if constexpr (is_complex<T>) {
    for (T x : {T(0, 1), T(0, -2), T(3, 4), T(-5, 12), T(1, -1000), T(-1e-3f, 1)}) {
      v.push_back(x);
    }
  }
  return v;
}

TYPED_TEST(Givens, ZeroesTheSecondComponent) {
  for (TypeParam a : values<TypeParam>()) {
    for (TypeParam b : values<TypeParam>()) {
      check(a, b);
    }
  }
  auto [x, X] = test::make<TypeParam>(std::dextents<int, 2>(100, 2));
  for (int i = 0; i < 100; i++) {
    check(X[i, 0], X[i, 1]);
  }
}

// Squaring a or b would overflow or underflow at these scales
TYPED_TEST(Givens, SurvivesExtremeScales) {
  using L = std::numeric_limits<test::real_t<TypeParam>>;
  for (int e : {L::max_exponent - 12, L::max_exponent / 2, L::min_exponent / 2,
                L::min_exponent + L::digits + 12}) {
    for (TypeParam a : values<TypeParam>()) {
      for (TypeParam b : values<TypeParam>()) {
        check(a, b, e);
      }
    }
  }
}

// When one is negligible, the result is as if it were zero
TYPED_TEST(Givens, VeryDifferentMagnitudes) {
  using R = test::real_t<TypeParam>;
  using L = std::numeric_limits<R>;
  for (TypeParam z : values<TypeParam>()) {
    if (z == TypeParam(0)) {
      continue;
    }
    const TypeParam tiny = times_power_of_2(z, L::min_exponent + 12);
    const TypeParam huge = times_power_of_2(z, L::max_exponent - 12);
    auto p = setup_givens_rotation(huge, tiny);
    EXPECT_EQ(p.c, R(1));
    EXPECT_EQ(std::abs(p.s), R(0));
    EXPECT_LINALG_NEAR(p.r / std::abs(huge), huge / std::abs(huge));

    auto q = setup_givens_rotation(tiny, huge);
    EXPECT_LE(q.c, L::min());
    EXPECT_NEAR(std::abs(q.s), R(1), 8 * L::epsilon());
    // r keeps the direction of a, however small a is
    EXPECT_LINALG_NEAR(q.r / std::abs(huge), tiny / std::abs(tiny));
  }
}

// The smallest and largest numbers there are, which have no accurate norm: sqrt(2) times the
// smallest rounds to it, and sqrt(2) times the largest is infinite. c and s are still accurate.
TYPED_TEST(Givens, SmallestAndLargestNumbers) {
  using R = test::real_t<TypeParam>;
  using L = std::numeric_limits<R>;
  for (R x : {L::denorm_min(), L::min(), L::max()}) {
    auto [c, s, r] = setup_givens_rotation(TypeParam(x), TypeParam(-x));
    EXPECT_NEAR(c, 1 / std::sqrt(R(2)), 4 * L::epsilon());
    EXPECT_LINALG_NEAR(s, TypeParam(-1 / std::sqrt(R(2))));
    EXPECT_EQ(std::abs(r), x * std::sqrt(R(2)));
  }
}

TYPED_TEST(Givens, ZeroInputs) {
  using T = TypeParam;
  using R = test::real_t<T>;
  auto same = [](auto x, R c, T s, T r) {
    EXPECT_EQ(x.c, c);
    EXPECT_EQ(x.s, s);
    EXPECT_EQ(x.r, r);
  };
  same(setup_givens_rotation(T(0), T(0)), R(1), T(0), T(0));
  same(setup_givens_rotation(T(-2), T(0)), R(1), T(0), T(-2));
  same(setup_givens_rotation(T(0), T(2)), R(0), T(1), T(2));
  same(setup_givens_rotation(T(0), T(-2)), R(0), T(-1), T(2));
  same(setup_givens_rotation(T(R(-0.0)), T(2)), R(0), T(1), T(2));
}

TEST(Givens, KnownRotations) {
  auto near = [](auto x, double c, double s, double r) {
    EXPECT_DOUBLE_EQ(x.c, c);
    EXPECT_DOUBLE_EQ(x.s, s);
    EXPECT_DOUBLE_EQ(x.r, r);
  };
  near(setup_givens_rotation(3.0, 4.0), 0.6, 0.8, 5);
  near(setup_givens_rotation(4.0, 3.0), 0.8, 0.6, 5);
  near(setup_givens_rotation(3.0, -4.0), 0.6, -0.8, 5);
  near(setup_givens_rotation(-3.0, 4.0), 0.6, -0.8, -5);  // r has the sign of a
  near(setup_givens_rotation(-3.0, -4.0), 0.6, 0.8, -5);
}

TEST(Givens, KnownComplexRotation) {
  using C = std::complex<double>;
  // |a| = 5 and |b| = 12, so c = 5/13 and |r| = 13, in the direction of a = 3 + 4i
  auto [c, s, r] = setup_givens_rotation(C(3, 4), C(0, 12));
  EXPECT_DOUBLE_EQ(c, 5.0 / 13);
  EXPECT_LINALG_NEAR(r, C(3, 4) * 13.0 / 5.0);
  EXPECT_LINALG_NEAR(s, C(4, -3) * 12.0 / 65.0);
}

TYPED_TEST(Givens, PropagatesNan) {
  using R = test::real_t<TypeParam>;
  const TypeParam nan(std::numeric_limits<R>::quiet_NaN());
  EXPECT_TRUE(std::isnan(std::abs(setup_givens_rotation(nan, TypeParam(1)).r)));
  EXPECT_TRUE(std::isnan(std::abs(setup_givens_rotation(TypeParam(1), nan).r)));
}

// x and y rotated by plain loops over copies of them
template <class T, class Layout, class S, class Extents>
void check_apply(Extents e, test::real_t<T> c, S s) {
  auto [x, X] = test::make<T, Layout>(e, 1);
  auto [y, Y] = test::make<T>(std::dextents<std::size_t, 1>(std::size_t(e.extent(0))), 2);
  auto [u, U] = test::make<T, Layout>(e, 1);
  auto [v, V] = test::make<T>(Y.extents(), 2);
  for (int i = 0; i < int(e.extent(0)); i++) {
    const T a = U[i], b = V[std::size_t(i)];
    U[i] = c * a + s * b;
    V[std::size_t(i)] = -conj(s) * a + c * b;
  }
  apply_givens_rotation(X, Y, c, s);
  // The whole storage of x, as layout_stride leaves gaps that must not change
  EXPECT_LINALG_NEAR(std::mdspan(x.data(), x.size()), std::mdspan(u.data(), u.size()));
  EXPECT_LINALG_NEAR(Y, V);
}

template <class T, class Extents>
void check_apply_layouts(Extents e) {
  using R = test::real_t<T>;
  auto with = [&](auto s) {
    check_apply<T, std::layout_left>(e, R(0.6f), s);
    check_apply<T, std::layout_right>(e, R(0.6f), s);
    check_apply<T, std::layout_stride>(e, R(0.6f), s);
  };
  with(R(-0.8f));  // a real sine, also on complex vectors
  if constexpr (is_complex<T>) {
    with(T(0.48f, -0.64f));
  }
}

TYPED_TEST(Givens, AppliesTheRotation) {
  check_apply_layouts<TypeParam>(std::dextents<int, 1>(9));
  check_apply_layouts<TypeParam>(std::dextents<int, 1>(1));
  check_apply_layouts<TypeParam>(std::dextents<int, 1>(0));
  check_apply_layouts<TypeParam>(std::extents<int, 4>{});
}

// A quarter turn turns x into y, and y into -conj(s) x
TEST(Givens, QuarterTurn) {
  std::vector<double> x{1, 2}, y{3, 4};
  apply_givens_rotation(std::mdspan(x.data(), 2), std::mdspan(y.data(), 2), 0.0, 1.0);
  EXPECT_EQ(x, (std::vector<double>{3, 4}));
  EXPECT_EQ(y, (std::vector<double>{-1, -2}));

  using C = std::complex<double>;
  std::vector<C> z{{1, 0}}, w{{2, 0}};
  apply_givens_rotation(std::mdspan(z.data(), 1), std::mdspan(w.data(), 1), 0.0, C(0, 1));
  EXPECT_EQ(z[0], C(0, 2));  // i * 2
  EXPECT_EQ(w[0], C(0, 1));  // -conj(i) * 1
}

// Both halves together, as they are used: rotating a row pair zeroes an entry of the matrix
TYPED_TEST(Givens, EliminatesAMatrixEntry) {
  auto [a, A] = test::make<TypeParam, std::layout_stride>(std::dextents<int, 2>(2, 5));
  std::layout_stride::mapping<std::dextents<int, 1>> row(std::dextents<int, 1>(5),
                                                         std::array{A.stride(1)});
  auto [c, s, r] = setup_givens_rotation(A[0, 0], A[1, 0]);
  apply_givens_rotation(std::mdspan(&A[0, 0], row), std::mdspan(&A[1, 0], row), c, s);
  EXPECT_LINALG_NEAR(A[0, 0], r);
  EXPECT_LINALG_NEAR(A[1, 0], TypeParam(0));
}

using cd = std::complex<double>;
static_assert(noexcept(setup_givens_rotation(1.0, 2.0)));
static_assert(noexcept(setup_givens_rotation(std::declval<cd>(), std::declval<cd>())));
static_assert(std::is_same_v<decltype(setup_givens_rotation(1.0f, 2.0f)),
                             setup_givens_rotation_result<float>>);
static_assert(std::is_same_v<decltype(setup_givens_rotation(cd(1), cd(2))),
                             setup_givens_rotation_result<cd>>);
static_assert(std::is_same_v<decltype(setup_givens_rotation_result<cd>::c), double>);
static_assert(std::is_same_v<decltype(setup_givens_rotation_result<cd>::s), cd>);
static_assert(std::is_same_v<decltype(setup_givens_rotation_result<cd>::r), cd>);

template <class A, class B>
concept can_setup = requires(A a, B b) { setup_givens_rotation(a, b); };
static_assert(can_setup<double, double> && can_setup<cd, cd>);
static_assert(!can_setup<int, int>);       // complex<int> is unspecified
static_assert(!can_setup<double, float>);  // both must have one type
static_assert(!can_setup<double, cd>);

template <class X, class Y, class C, class S>
concept can_apply = requires(X x, Y y, C c, S s) { apply_givens_rotation(x, y, c, s); };

template <class T, std::size_t Rank>
using view = std::mdspan<T, std::dextents<int, Rank>>;

static_assert(can_apply<view<double, 1>, view<double, 1>, double, double>);
static_assert(can_apply<view<cd, 1>, view<cd, 1>, double, double>);
static_assert(can_apply<view<cd, 1>, view<cd, 1>, double, cd>);
static_assert(!can_apply<view<cd, 1>, view<cd, 1>, cd, cd>);  // c must be real
static_assert(!can_apply<view<double, 1>, view<const double, 1>, double, double>);  // read-only
static_assert(!can_apply<view<double, 2>, view<double, 2>, double, double>);        // not vectors
