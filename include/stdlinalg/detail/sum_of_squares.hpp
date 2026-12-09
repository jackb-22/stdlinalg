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

// Blue's algorithm, as in reference BLAS xNRM2 (Anderson, ACM TOMS 43(3), 2017)
template <class T>
struct sum_of_squares {
  using L = std::numeric_limits<T>;
  static_assert(L::radix == 2);
  static inline const T tsml = std::ldexp(T(1), int(std::ceil((L::min_exponent - 1) / 2.0)));
  static inline const T tbig =
      std::ldexp(T(1), int(std::floor((L::max_exponent - L::digits + 1) / 2.0)));
  static inline const T ssml =
      std::ldexp(T(1), -int(std::floor((L::min_exponent - L::digits) / 2.0)));
  static inline const T sbig =
      std::ldexp(T(1), -int(std::ceil((L::max_exponent + L::digits - 1) / 2.0)));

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
