#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <cmath>
#include <complex>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::apply_givens_rotation;
using stdlinalg::setup_givens_rotation;
using stdlinalg::setup_givens_rotation_result;

static_assert(
    std::is_same_v<decltype(setup_givens_rotation_result<std::complex<float>>::c), float>);
static_assert(std::is_same_v<decltype(setup_givens_rotation_result<std::complex<float>>::s),
                             std::complex<float>>);
static_assert(noexcept(setup_givens_rotation(1.0, 2.0)));
static_assert(noexcept(setup_givens_rotation(std::declval<std::complex<double>>(),
                                             std::declval<std::complex<double>>())));

TEST(GivensSetup, Real) {
  struct pair {
    double a, b;
  };
  for (auto [a, b] :
       {pair{3, 4}, pair{-3, 4}, pair{3, -4}, pair{0, 5}, pair{0, -5}, pair{5, 0}, pair{-5, 0},
        pair{0, 0}, pair{1e300, 1e300}, pair{1e-300, 1e-300}, pair{1e-300, 1.0}}) {
    auto res = setup_givens_rotation(a, b);
    EXPECT_TRUE(std::isfinite(res.c));
    EXPECT_TRUE(std::isfinite(res.s));
    EXPECT_TRUE(std::isfinite(res.r));
    EXPECT_GE(res.c, 0.0);
    EXPECT_NEAR(res.c * res.c + res.s * res.s, 1.0, 1e-14);
    if (a != 0.0 || b != 0.0) {
      double scale = std::max(std::abs(a), std::abs(b));
      EXPECT_NEAR((res.c * (a / scale) + res.s * (b / scale)), res.r / scale, 1e-14);
      EXPECT_NEAR((-res.s * (a / scale) + res.c * (b / scale)), 0.0, 1e-14);
    } else {
      EXPECT_EQ(res.c, 1.0);
      EXPECT_EQ(res.s, 0.0);
      EXPECT_EQ(res.r, 0.0);
    }
    if (a != 0.0) {
      EXPECT_EQ(std::signbit(res.r), std::signbit(a));
    }
  }
}

TEST(GivensSetup, Complex) {
  using C = std::complex<double>;
  struct pair {
    C a, b;
  };
  for (auto [a, b] :
       {pair{{3, 4}, {1, -2}}, pair{{0, 0}, {3, -4}}, pair{{3, -4}, {0, 0}}, pair{{0, 0}, {0, 0}},
        pair{{1e300, -1e300}, {1e300, 1e300}}, pair{{1e-300, 1e-300}, {1e-300, -1e-300}},
        pair{{1e-300, 0}, {1.0, -2.0}}, pair{{1e-200, 0}, {1e200, -1e200}}}) {
    auto res = setup_givens_rotation(a, b);
    EXPECT_TRUE(std::isfinite(res.c));
    EXPECT_TRUE(std::isfinite(res.s.real()) && std::isfinite(res.s.imag()));
    EXPECT_TRUE(std::isfinite(res.r.real()) && std::isfinite(res.r.imag()));
    EXPECT_GE(res.c, 0.0);
    EXPECT_NEAR(res.c * res.c + std::norm(res.s), 1.0, 1e-14);
    if (a != C(0) || b != C(0)) {
      double scale = std::max(
          {std::abs(a.real()), std::abs(a.imag()), std::abs(b.real()), std::abs(b.imag())});
      C as = a / scale;
      C bs = b / scale;
      C rs = res.r / scale;
      EXPECT_NEAR(std::abs((res.c * as + res.s * bs) - rs), 0.0, 1e-14);
      EXPECT_NEAR(std::abs(-std::conj(res.s) * as + res.c * bs), 0.0, 1e-14);
      if (a != C(0)) {
        C unit_a = a / std::abs(a);
        C unit_r = res.r / std::abs(res.r);
        EXPECT_NEAR(std::abs(unit_a - unit_r), 0.0, 1e-14);
      }
    }
  }
}

TEST(GivensApply, RealAndComplexAndStrided) {
  auto [x, X] = test::make<double, stdlinalg::detail::mds::layout_stride>(
      stdlinalg::detail::mds::dextents<int, 1>(6), 1);
  auto [y, Y] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(6), 2);
  auto x_orig = x;
  auto y_orig = y;
  auto g = setup_givens_rotation(3.0, 4.0);
  apply_givens_rotation(X, Y, g.c, g.s);
  apply_givens_rotation(X, Y, g.c, -g.s);
  EXPECT_LINALG_NEAR(X, stdlinalg::detail::mds::mdspan(x_orig.data(), X.mapping()));
  EXPECT_LINALG_NEAR(Y, stdlinalg::detail::mds::mdspan(y_orig.data(), Y.mapping()));

  using C = std::complex<double>;
  auto [cx, CX] = test::make<C>(stdlinalg::detail::mds::extents<int, 4>{}, 3);
  auto [cy, CY] = test::make<C, stdlinalg::detail::mds::layout_stride>(
      stdlinalg::detail::mds::extents<int, 4>{}, 4);
  auto cx0 = cx;
  auto cy0 = cy;
  auto cg = setup_givens_rotation(C{1, 2}, C{-3, 4});
  apply_givens_rotation(CX, CY, cg.c, cg.s);
  apply_givens_rotation(CX, CY, cg.c, -cg.s);
  EXPECT_LINALG_NEAR(CX, stdlinalg::detail::mds::mdspan(cx0.data(), CX.mapping()));
  EXPECT_LINALG_NEAR(CY, stdlinalg::detail::mds::mdspan(cy0.data(), CY.mapping()));

  // Real c,s applied to complex vectors (ZDROT)
  apply_givens_rotation(CX, CY, g.c, g.s);
  apply_givens_rotation(CX, CY, g.c, -g.s);
  EXPECT_LINALG_NEAR(CX, stdlinalg::detail::mds::mdspan(cx0.data(), CX.mapping()));
  EXPECT_LINALG_NEAR(CY, stdlinalg::detail::mds::mdspan(cy0.data(), CY.mapping()));

  auto [e1, E1] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(0), 1);
  auto [e2, E2] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(0), 2);
  apply_givens_rotation(E1, E2, 1.0, 0.0);
}

template <class V1, class V2, class C, class S>
concept can_apply = requires(V1 v1, V2 v2, C c, S s) { apply_givens_rotation(v1, v2, c, s); };

TEST(GivensApply, ConstraintsAndDeath) {
  using VF = stdlinalg::detail::mds::mdspan<float, stdlinalg::detail::mds::dextents<int, 1>>;
  using VC = stdlinalg::detail::mds::mdspan<std::complex<double>,
                                            stdlinalg::detail::mds::dextents<int, 1>>;
  static_assert(can_apply<VF, VF, float, float>);
  static_assert(!can_apply<VF, VC, float, std::complex<double>>);

  auto [x, X] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(3));
  auto [y, Y] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(4));
  EXPECT_PRECONDITION_DEATH(apply_givens_rotation(X, Y, 1.0, 0.0));
}
