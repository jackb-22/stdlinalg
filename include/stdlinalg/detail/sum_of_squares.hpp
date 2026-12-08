#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <type_traits>

namespace stdlinalg::detail {

// The norms' Mandates: value types must be floating-point or a specialization of complex
template <class T>
constexpr bool floating_or_complex = std::is_floating_point_v<T>;

template <class T>
constexpr bool floating_or_complex<std::complex<T>> = true;

constexpr int floor_half(int n) noexcept {
  return n >= 0 ? n / 2 : -((-n + 1) / 2);
}

constexpr int ceil_half(int n) noexcept {
  return -floor_half(-n);
}

template <class T>
constexpr T pow2(int e) noexcept {
  T r = 1;
  for (; e > 0; --e) {
    r *= 2;
  }
  for (; e < 0; ++e) {
    r /= 2;
  }
  return r;
}

// Blue's algorithm, as in reference BLAS xNRM2 (Anderson, ACM TOMS 43(3), 2017)
template <class T>
struct sum_of_squares {
  using L = std::numeric_limits<T>;
  static_assert(L::radix == 2);
  static constexpr T tsml = pow2<T>(ceil_half(L::min_exponent - 1));
  static constexpr T tbig = pow2<T>(floor_half(L::max_exponent - L::digits + 1));
  static constexpr T ssml = pow2<T>(-floor_half(L::min_exponent - L::digits));
  static constexpr T sbig = pow2<T>(-ceil_half(L::max_exponent + L::digits - 1));

  T big{}, med{}, sml{};

  void add(T a) {
    if (a > tbig) {
      big += (a * sbig) * (a * sbig);
    } else if (a < tsml) {
      sml += (a * ssml) * (a * ssml);
    } else {
      med += a * a;
    }
  }

  T root() const {
    if (big > 0) {
      return std::sqrt(big + med * sbig * sbig) / sbig;
    }
    if (sml > 0 && med == 0) {
      return std::sqrt(sml) / ssml;
    }
    if (sml > 0) {
      T a = std::sqrt(med), b = std::sqrt(sml) / ssml;
      T lo = std::min(a, b), hi = std::max(a, b);
      return hi * std::sqrt(1 + (lo / hi) * (lo / hi));
    }
    return std::sqrt(med);
  }
};

}  // namespace stdlinalg::detail
