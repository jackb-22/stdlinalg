#pragma once

#include <stdlinalg/detail/helpers.hpp>

#include <type_traits>
#include <utility>

namespace stdlinalg {

// [linalg.algs.blas1.asum]
// init + the sum of |v[i]| (BLAS xASUM). Complex elements count as |re| + |im|.
template <detail::in_vector InVec, detail::scalar Scalar>
Scalar vector_abs_sum(InVec v, Scalar init) {
  using T = typename InVec::value_type;
  // Not Scalar, which would drop the fractions if init is an int
  using Sum = decltype(init + detail::abs_if_needed(detail::real_if_needed(std::declval<T>())) +
                       detail::abs_if_needed(detail::imag_if_needed(std::declval<T>())));
  static_assert(std::is_convertible_v<Sum, Scalar>);

  if (v.extent(0) == 0) {
    return init;
  }
  Sum sum = static_cast<Sum>(init);
  for (typename InVec::index_type i = 0; i < v.extent(0); i++) {
    const T x = v[i];
    sum = sum + detail::abs_if_needed(detail::real_if_needed(x));
    if constexpr (!std::is_arithmetic_v<T>) {
      // Added separately: |re| + |im| may overflow T but not Sum
      sum = sum + detail::abs_if_needed(detail::imag_if_needed(x));
    }
  }
  return static_cast<Scalar>(sum);
}

// Sum of absolute values with result type InVec::value_type, even if it is complex.
template <detail::in_vector InVec>
auto vector_abs_sum(InVec v) {
  return stdlinalg::vector_abs_sum(v, typename InVec::value_type{});
}

}  // namespace stdlinalg
