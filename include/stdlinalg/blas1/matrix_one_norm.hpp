#pragma once

#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/sum_of_squares.hpp>

#include <cmath>
#include <complex>
#include <type_traits>
#include <utility>

namespace stdlinalg {

namespace detail {

// Zero, in the type used to add up absolute values of T for a result of type Scalar: at least as
// wide as both, so that the sum is no less precise than Scalar and small integers do not wrap.
template <class T, class Scalar>
constexpr auto abs_sum_zero() {
  using Abs = std::remove_cvref_t<decltype(abs_if_needed(std::declval<T>()))>;
  using Real = std::remove_cvref_t<decltype(real_if_needed(std::declval<Scalar>()))>;
  if constexpr (std::is_arithmetic_v<Abs> && std::is_arithmetic_v<Real>) {
    return std::common_type_t<decltype(Abs{} + Abs{}), Real>{};
  } else {
    return Abs{};
  }
}

// abs-if-needed(a) as a Sum
template <class Sum, class T>
Sum abs_as(const T& a) {
  if constexpr (floating_or_complex<T> && !std::is_floating_point_v<T> &&
                std::is_floating_point_v<Sum>) {
    return std::abs(std::complex<Sum>(a));  // widened first: |a| may overflow T but not Sum
  } else {
    return static_cast<Sum>(abs_if_needed(a));
  }
}

}  // namespace detail

// [linalg.algs.blas1.matonenorm]
// init + the one norm of A, which is the largest of its columns' sums of |A[i, j]|.
template <detail::in_matrix InMat, detail::scalar Scalar>
Scalar matrix_one_norm(InMat A, Scalar init) {
  using T = typename InMat::value_type;
  using I = typename InMat::index_type;
  using Sum = decltype(detail::abs_sum_zero<T, Scalar>());
  static_assert(std::is_convertible_v<decltype(detail::abs_if_needed(std::declval<T>())), Scalar>);

  if (A.extent(1) == 0) {
    return init;
  }
  Sum norm{};
  for (I j = 0; j < A.extent(1); j++) {
    Sum sum{};
    for (I i = 0; i < A.extent(0); i++) {
      sum = sum + detail::abs_as<Sum>(T(A[i, j]));
    }
    if constexpr (std::is_floating_point_v<Sum>) {
      if (std::isnan(sum)) {  // norm < sum is false for NaN, which would hide it
        norm = sum;
        break;
      }
    }
    if (norm < sum) {
      norm = sum;
    }
  }
  return static_cast<Scalar>(init + static_cast<Scalar>(norm));
}

// One norm with result type decltype(abs-if-needed(A[i, j])).
template <detail::in_matrix InMat>
auto matrix_one_norm(InMat A) {
  using Abs = std::remove_cvref_t<decltype(detail::abs_if_needed(
      std::declval<typename InMat::value_type>()))>;
  return stdlinalg::matrix_one_norm(A, Abs{});
}

}  // namespace stdlinalg
