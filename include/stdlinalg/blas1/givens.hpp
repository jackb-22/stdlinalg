#pragma once

#include <stdlinalg/detail/execution.hpp>
#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/macros.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <concepts>
#include <limits>
#include <type_traits>
#include <utility>

namespace stdlinalg {

template <class Real>
struct setup_givens_rotation_result {
  Real c;
  Real s;
  Real r;
};

template <class Real>
struct setup_givens_rotation_result<std::complex<Real>> {
  Real c;
  std::complex<Real> s;
  std::complex<Real> r;
};

namespace detail {

template <class T>
concept givens_real = std::floating_point<T> && std::is_same_v<T, std::remove_cv_t<T>>;

template <class X, class Y, class Real, class S>
void apply_givens_impl(X x, Y y, Real c, S s, S ms) {
  static_assert(compatible_static_extents<X, Y>(0, 0));
  STDLINALG_PRECONDITION(std::cmp_equal(x.extent(0), y.extent(0)));
  for (typename X::index_type i = 0; i < x.extent(0); i++) {
    typename X::value_type xi = x[i];
    typename Y::value_type yi = y[i];
    x[i] = c * xi + s * yi;
    y[i] = ms * xi + c * yi;
  }
}

}  // namespace detail

// [linalg.algs.blas1.givens]
template <detail::givens_real Real>
setup_givens_rotation_result<Real> setup_givens_rotation(Real a, Real b) noexcept {
  using L = std::numeric_limits<Real>;
  const Real safmin = L::min();
  const Real safmax = Real(1) / safmin;
  const Real rtmin = std::sqrt(safmin);
  const Real rtmax = std::sqrt(safmax / Real(2));
  const Real f = a;
  const Real g = b;
  const Real f1 = std::abs(f);
  const Real g1 = std::abs(g);

  if (g == Real(0)) {
    return {Real(1), Real(0), f};
  }
  if (f == Real(0)) {
    return {Real(0), std::copysign(Real(1), g), g1};
  }
  if (f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax) {
    const Real d = std::sqrt(f * f + g * g);
    const Real r = std::copysign(d, f);
    return {f1 / d, g / r, r};
  }
  const Real u = std::min(safmax, std::max({safmin, f1, g1}));
  const Real fs = f / u;
  const Real gs = g / u;
  const Real d = std::sqrt(fs * fs + gs * gs);
  const Real r = std::copysign(d, f);
  return {std::abs(fs) / d, gs / r, r * u};
}

template <detail::givens_real Real>
setup_givens_rotation_result<std::complex<Real>> setup_givens_rotation(
    std::complex<Real> a, std::complex<Real> b) noexcept {
  using C = std::complex<Real>;
  using L = std::numeric_limits<Real>;
  const Real safmin = L::min();
  const Real safmax = Real(1) / safmin;
  const Real rtmin = std::sqrt(safmin);
  const Real rtmax = std::sqrt(safmax / Real(4));
  auto abssq = [](C t) { return t.real() * t.real() + t.imag() * t.imag(); };
  auto maxabs = [](C t) { return std::max(std::abs(t.real()), std::abs(t.imag())); };

  const C f = a;
  const C g = b;
  if (g == C(0)) {
    return {Real(1), C(0), f};
  }
  if (f == C(0)) {
    const Real g1 = maxabs(g);
    if (g1 > rtmin && g1 < rtmax) {
      const Real d = std::sqrt(abssq(g));
      return {Real(0), std::conj(g) / d, C(d)};
    }
    const Real u = std::min(safmax, std::max(safmin, g1));
    const C gs = g / u;
    const Real d = std::sqrt(abssq(gs));
    return {Real(0), std::conj(gs) / d, C(d * u)};
  }

  const Real f1 = maxabs(f);
  const Real g1 = maxabs(g);
  if (f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax) {
    const Real f2 = abssq(f);
    const Real g2 = abssq(g);
    const Real h2 = f2 + g2;
    const Real d =
        (f2 > rtmin && h2 < rtmax) ? std::sqrt(f2 * h2) : std::sqrt(f2) * std::sqrt(h2);
    const Real p = Real(1) / d;
    return {f2 * p, std::conj(g) * (f * p), f * (h2 * p)};
  }

  const Real u = std::min(safmax, std::max({safmin, f1, g1}));
  const C gs = g / u;
  const Real g2 = abssq(gs);
  Real w{};
  Real f2{};
  Real h2{};
  C fs{};
  if (f1 / u < rtmin) {
    const Real v = std::min(safmax, std::max(safmin, f1));
    w = v / u;
    fs = f / v;
    f2 = abssq(fs);
    h2 = f2 * w * w + g2;
  } else {
    w = Real(1);
    fs = f / u;
    f2 = abssq(fs);
    h2 = f2 + g2;
  }
  const Real d = (f2 > rtmin && h2 < rtmax) ? std::sqrt(f2 * h2) : std::sqrt(f2) * std::sqrt(h2);
  const Real p = Real(1) / d;
  return {(f2 * p) * w, std::conj(gs) * (fs * p), (fs * (h2 * p)) * u};
}

template <detail::inout_vector InOutVec1, detail::inout_vector InOutVec2,
          detail::givens_real Real>
void apply_givens_rotation(InOutVec1 x, InOutVec2 y, Real c, Real s) {
  detail::apply_givens_impl(x, y, c, s, Real(-s));
}

template <detail::inout_vector InOutVec1, detail::inout_vector InOutVec2,
          detail::givens_real Real>
void apply_givens_rotation(InOutVec1 x, InOutVec2 y, Real c, std::complex<Real> s) {
  detail::apply_givens_impl(x, y, c, s, -std::conj(s));
}

template <detail::execution_policy ExecutionPolicy, detail::inout_vector InOutVec1,
          detail::inout_vector InOutVec2, detail::givens_real Real>
void apply_givens_rotation(ExecutionPolicy&& exec, InOutVec1 x, InOutVec2 y, Real c, Real s) {
  (void)exec;
  stdlinalg::apply_givens_rotation(x, y, c, s);
}

template <detail::execution_policy ExecutionPolicy, detail::inout_vector InOutVec1,
          detail::inout_vector InOutVec2, detail::givens_real Real>
void apply_givens_rotation(ExecutionPolicy&& exec, InOutVec1 x, InOutVec2 y, Real c,
                           std::complex<Real> s) {
  (void)exec;
  stdlinalg::apply_givens_rotation(x, y, c, s);
}

}  // namespace stdlinalg
