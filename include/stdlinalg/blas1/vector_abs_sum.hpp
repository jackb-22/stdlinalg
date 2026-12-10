#pragma once

#include <stdlinalg/detail/helpers.hpp>

#include <type_traits>
#include <utility>

namespace stdlinalg {

// [linalg.algs.blas1.asum]
// init + the sum of |v[i]| (BLAS SASUM, DASUM, SCASUM, DZASUM). As in the BLAS, a complex element
// counts as |re| + |im| rather than as its modulus.
template <detail::in_vector InVec, detail::scalar Scalar>
Scalar vector_abs_sum(InVec v, Scalar init) {
  using T = typename InVec::value_type;
  // Accumulating in this type instead of in Scalar keeps the fractions when init is an int and
  // the elements are not, and is still as precise as Scalar when Scalar is the wider of the two.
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
      // Added separately because |re| + |im| on its own could overflow the elements' precision.
      sum = sum + detail::abs_if_needed(detail::imag_if_needed(x));
    }
  }
  return static_cast<Scalar>(sum);
}

// Sum of absolute values with result type InVec::value_type. The result is therefore complex,
// with a zero imaginary part, when the elements are.
template <detail::in_vector InVec>
auto vector_abs_sum(InVec v) {
  return stdlinalg::vector_abs_sum(v, typename InVec::value_type{});
}

}  // namespace stdlinalg
