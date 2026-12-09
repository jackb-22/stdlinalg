#pragma once

#include <stdlinalg/detail/execution.hpp>
#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/mdspan.hpp>
#include <stdlinalg/detail/precision.hpp>
#include <stdlinalg/detail/sum_of_squares.hpp>
#include <stdlinalg/transposed.hpp>

#include <type_traits>
#include <utility>

namespace stdlinalg {

// [linalg.algs.blas1.matfrobnorm]
// sqrt(|init|^2 + sum of |A[i, j]|^2), scaled so that no intermediate square overflows or
// underflows.
template <detail::in_matrix InMat, detail::scalar Scalar>
Scalar matrix_frob_norm(InMat A, Scalar init) {
  using T = typename InMat::value_type;
  static_assert(detail::floating_or_complex<T> && detail::floating_or_complex<Scalar>);
  using Abs = decltype(detail::abs_if_needed(std::declval<T>()));
  using InitAbs = decltype(detail::abs_if_needed(init));
  static_assert(std::is_convertible_v<decltype(std::declval<InitAbs>() * std::declval<InitAbs>() +
                                               std::declval<Abs>() * std::declval<Abs>()),
                                      Scalar>);

  if constexpr (std::is_same_v<typename InMat::layout_type, detail::mds::layout_left>) {
    return stdlinalg::matrix_frob_norm(stdlinalg::transposed(A),
                                       init);  // walk column-major storage contiguously
  } else {
    using R = std::common_type_t<Abs, InitAbs>;
    detail::sum_of_squares<R> s;
    s.add(R(detail::abs_if_needed(init)));
    using I = typename InMat::index_type;
    for (I i = 0; i < A.extent(0); i++) {
      for (I j = 0; j < A.extent(1); j++) {
        s.add(R(detail::abs_if_needed(detail::real_if_needed(detail::at(A, i, j)))));
        s.add(R(detail::abs_if_needed(detail::imag_if_needed(detail::at(A, i, j)))));
      }
    }
    return Scalar(s.root());
  }
}

// Frobenius norm with result type decltype(abs-if-needed(A[i, j]) * abs-if-needed(A[i, j])).
template <detail::in_matrix InMat>
auto matrix_frob_norm(InMat A) {
  using Abs = decltype(detail::abs_if_needed(std::declval<typename InMat::value_type>()));
  return stdlinalg::matrix_frob_norm(A, decltype(std::declval<Abs>() * std::declval<Abs>()){});
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat, detail::scalar Scalar>
Scalar matrix_frob_norm(ExecutionPolicy&& exec, InMat A, Scalar init) {
  (void)exec;
  return stdlinalg::matrix_frob_norm(A, init);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat>
auto matrix_frob_norm(ExecutionPolicy&& exec, InMat A) {
  using Abs = decltype(detail::abs_if_needed(std::declval<typename InMat::value_type>()));
  return stdlinalg::matrix_frob_norm(std::forward<ExecutionPolicy>(exec), A,
                                     decltype(std::declval<Abs>() * std::declval<Abs>()){});
}

}  // namespace stdlinalg
