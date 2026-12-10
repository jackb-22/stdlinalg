#pragma once

#include <stdlinalg/detail/execution.hpp>
#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/mdspan.hpp>
#include <stdlinalg/detail/precision.hpp>

#include <type_traits>
#include <utility>

namespace stdlinalg {

// [linalg.algs.blas1.matonenorm]
template <detail::in_matrix InMat, detail::scalar Scalar>
Scalar matrix_one_norm(InMat A, Scalar init) {
  using V = typename InMat::value_type;
  using R = decltype(detail::abs_if_needed(std::declval<V>()));
  static_assert(std::is_convertible_v<R, Scalar>);

  if (A.extent(1) == 0) {
    return init;
  }

  using P = std::conditional_t<detail::promote_terms<Scalar, V>, detail::real_part_t<Scalar>, R>;
  using I = typename InMat::index_type;
  P best{};
  bool first = true;
  for (I j = 0; j < A.extent(1); j++) {
    P s{};
    for (I i = 0; i < A.extent(0); i++) {
      s += P(detail::abs_if_needed(stdlinalg::detail::at(A, i, j)));
    }
    if (first || best < s || detail::is_nan(s)) {
      best = s;
      first = false;
    }
  }
  return static_cast<Scalar>(init + best);
}

template <detail::in_matrix InMat>
auto matrix_one_norm(InMat A) {
  using T = decltype(detail::abs_if_needed(std::declval<typename InMat::value_type>()));
  return stdlinalg::matrix_one_norm(A, T{});
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat, detail::scalar Scalar>
Scalar matrix_one_norm(ExecutionPolicy&& exec, InMat A, Scalar init) {
  (void)exec;
  return stdlinalg::matrix_one_norm(A, init);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat>
auto matrix_one_norm(ExecutionPolicy&& exec, InMat A) {
  using T = decltype(detail::abs_if_needed(std::declval<typename InMat::value_type>()));
  return stdlinalg::matrix_one_norm(std::forward<ExecutionPolicy>(exec), A, T{});
}

}  // namespace stdlinalg
