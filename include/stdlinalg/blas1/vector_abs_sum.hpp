#pragma once

#include <stdlinalg/detail/execution.hpp>
#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/precision.hpp>

#include <type_traits>
#include <utility>

namespace stdlinalg {

// [linalg.algs.blas1.asum]
template <detail::in_vector InVec, detail::scalar Scalar>
Scalar vector_abs_sum(InVec v, Scalar init) {
  using V = typename InVec::value_type;
  static_assert(
      std::is_convertible_v<decltype(init +
                                     detail::abs_if_needed(
                                         detail::real_if_needed(std::declval<V>())) +
                                     detail::abs_if_needed(
                                         detail::imag_if_needed(std::declval<V>()))),
                            Scalar>);

  using R = detail::real_part_t<Scalar>;
  using VR = detail::real_part_t<V>;
  Scalar sum = init;
  for (typename InVec::index_type i = 0; i < v.extent(0); i++) {
    if constexpr (std::is_arithmetic_v<V>) {
      sum += detail::promote<R, VR>(detail::abs_if_needed(v[i]));
    } else {
      sum += detail::promote<R, VR>(detail::abs_if_needed(detail::real_if_needed(v[i]))) +
             detail::promote<R, VR>(detail::abs_if_needed(detail::imag_if_needed(v[i])));
    }
  }
  return sum;
}

template <detail::in_vector InVec>
auto vector_abs_sum(InVec v) {
  return stdlinalg::vector_abs_sum(v, typename InVec::value_type{});
}

template <detail::execution_policy ExecutionPolicy, detail::in_vector InVec, detail::scalar Scalar>
Scalar vector_abs_sum(ExecutionPolicy&& exec, InVec v, Scalar init) {
  (void)exec;
  return stdlinalg::vector_abs_sum(v, init);
}

template <detail::execution_policy ExecutionPolicy, detail::in_vector InVec>
auto vector_abs_sum(ExecutionPolicy&& exec, InVec v) {
  return stdlinalg::vector_abs_sum(std::forward<ExecutionPolicy>(exec), v,
                                   typename InVec::value_type{});
}

}  // namespace stdlinalg
