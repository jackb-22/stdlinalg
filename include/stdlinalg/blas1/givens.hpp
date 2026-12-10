#pragma once

#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/macros.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <concepts>
#include <utility>

namespace stdlinalg {

// [linalg.algs.blas1.givens.lartg]
// The rotation's cosine c and sine s, and the result r of rotating (a, b) into (r, 0). Only c is
// always real.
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

// A nonzero number split into modulus * phase * 2^exponent. The phase is its sign, or for a
// complex number its direction, so |phase| = 1. The modulus is at least 1 and less than 3, so
// unlike the number itself it can be squared without overflow or underflow.
template <class Real, class T>
struct scaled_polar {
  Real modulus;
  T phase;
  int exponent;
};

template <std::floating_point Real>
scaled_polar<Real, Real> to_scaled_polar(Real x) noexcept {
  const int e = std::isfinite(x) ? std::ilogb(x) : 0;
  return {std::ldexp(std::abs(x), -e), x < 0 ? Real(-1) : Real(1), e};
}

template <std::floating_point Real>
scaled_polar<Real, std::complex<Real>> to_scaled_polar(std::complex<Real> z) noexcept {
  const Real larger = std::max(std::abs(z.real()), std::abs(z.imag()));
  const int e = std::isfinite(larger) ? std::ilogb(larger) : 0;
  const Real re = std::ldexp(z.real(), -e), im = std::ldexp(z.imag(), -e);
  const Real modulus = std::sqrt(re * re + im * im);
  return {modulus, {re / modulus, im / modulus}, e};
}

// x * 2^e
template <std::floating_point Real>
Real times_power_of_2(Real x, int e) noexcept {
  return std::ldexp(x, e);
}

template <std::floating_point Real>
std::complex<Real> times_power_of_2(std::complex<Real> z, int e) noexcept {
  return {std::ldexp(z.real(), e), std::ldexp(z.imag(), e)};
}

template <class Real, class T>
setup_givens_rotation_result<T> lartg(T a, T b) noexcept {
  if (b == T(0)) {
    return {Real(1), T(0), a};  // nothing to zero out
  }
  const auto q = to_scaled_polar(b);
  if (a == T(0)) {
    return {Real(0), conj_if_needed(q.phase), T(times_power_of_2(q.modulus, q.exponent))};
  }
  const auto p = to_scaled_polar(a);
  // f and g are |a| and |b|, both divided by the same power of 2. That cancels out of c and s.
  const int e = std::max(p.exponent, q.exponent);
  const Real f = times_power_of_2(p.modulus, p.exponent - e);
  const Real g = times_power_of_2(q.modulus, q.exponent - e);
  const Real h = std::sqrt(f * f + g * g);
  return {f / h, (g / h) * (p.phase * conj_if_needed(q.phase)), times_power_of_2(h * p.phase, e)};
}

// Replaces (x[i], y[i]) with (c x[i] + s y[i], -conj(s) x[i] + c y[i])
template <class InOutVec1, class InOutVec2, class Real, class S>
void rot(InOutVec1 x, InOutVec2 y, Real c, S s) {
  static_assert(compatible_static_extents<InOutVec1, InOutVec2>(0, 0));
  STDLINALG_PRECONDITION(std::cmp_equal(x.extent(0), y.extent(0)));
  const S minus_conj_s = -conj_if_needed(s);
  for (typename InOutVec1::index_type i = 0; i < x.extent(0); i++) {
    // Both results need both inputs, so read them before overwriting either.
    const typename InOutVec1::value_type xi = x[i];
    const typename InOutVec2::value_type yi = y[i];
    x[i] = c * xi + s * yi;
    y[i] = minus_conj_s * xi + c * yi;
  }
}

}  // namespace detail

// [linalg.algs.blas1.givens.lartg]
// Computes the Givens rotation that zeroes b (LAPACK xLARTG):
//
//   [    c     s ] [ a ]   [ r ]
//   [ -conj(s) c ] [ b ] = [ 0 ],  with c^2 + |s|^2 = 1
//
// |r| is the Euclidean norm of (a, b). As in LAPACK 3.10, c >= 0 and r has the sign (if complex,
// the direction) of a. In the complex case no other r is possible, up to sign, since c is real.
template <std::floating_point Real>
setup_givens_rotation_result<Real> setup_givens_rotation(Real a, Real b) noexcept {
  return detail::lartg<Real>(a, b);
}

template <std::floating_point Real>
setup_givens_rotation_result<std::complex<Real>> setup_givens_rotation(
    std::complex<Real> a, std::complex<Real> b) noexcept {
  return detail::lartg<Real>(a, b);
}

// [linalg.algs.blas1.givens.rot]
// Applies a Givens rotation to x and y in place, as if they were the two rows of a matrix: x
// becomes c x + s y, and y becomes -conj(s) x + c y (BLAS xROT).
template <detail::inout_vector InOutVec1, detail::inout_vector InOutVec2, std::floating_point Real>
void apply_givens_rotation(InOutVec1 x, InOutVec2 y, Real c, Real s) {
  detail::rot(x, y, c, s);
}

template <detail::inout_vector InOutVec1, detail::inout_vector InOutVec2, std::floating_point Real>
void apply_givens_rotation(InOutVec1 x, InOutVec2 y, Real c, std::complex<Real> s) {
  detail::rot(x, y, c, s);
}

}  // namespace stdlinalg
