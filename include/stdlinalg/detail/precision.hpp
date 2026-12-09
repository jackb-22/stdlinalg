#pragma once

#include <complex>
#include <limits>
#include <type_traits>
#include <utility>

namespace stdlinalg::detail {

template <class T>
constexpr bool is_complex = false;

template <class R>
constexpr bool is_complex<std::complex<R>> = true;

template <class T>
constexpr bool floating_or_complex = std::is_floating_point_v<T>;

template <class R>
constexpr bool floating_or_complex<std::complex<R>> = true;

template <class T>
struct real_part {
  using type = T;
};

template <class R>
struct real_part<std::complex<R>> {
  using type = R;
};

template <class T>
using real_part_t = typename real_part<T>::type;

template <class Scalar, class... V>
constexpr bool promote_terms = floating_or_complex<Scalar> && (floating_or_complex<V> && ...) &&
                               ((std::numeric_limits<real_part_t<Scalar>>::digits >
                                 std::numeric_limits<real_part_t<V>>::digits) ||
                                ...);

template <class Scalar, class... V>
using promoted_t = std::conditional_t<(is_complex<Scalar> || ... || is_complex<V>),
                                      std::complex<real_part_t<Scalar>>, real_part_t<Scalar>>;

template <class Scalar, class... V, class T>
constexpr decltype(auto) promote(T&& v) {
  if constexpr (promote_terms<Scalar, V...>) {
    return promoted_t<Scalar, V...>(std::forward<T>(v));
  } else {
    return std::forward<T>(v);
  }
}

template <class T>
constexpr bool is_nan(const T& v) {
  if constexpr (std::is_floating_point_v<T>) {
    return v != v;
  } else {
    return false;
  }
}

}  // namespace stdlinalg::detail
