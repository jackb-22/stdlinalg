#pragma once

#include <stdlinalg/conjugated.hpp>
#include <stdlinalg/detail/execution.hpp>
#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/macros.hpp>
#include <stdlinalg/detail/precision.hpp>

#include <utility>

namespace stdlinalg {

// [linalg.algs.blas1.dot]
// Non-conjugated dot product init + sum of v1[i] * v2[i], accumulated in Scalar (BLAS xDOT, xDOTU).
template <detail::in_vector InVec1, detail::in_vector InVec2, detail::scalar Scalar>
Scalar dot(InVec1 v1, InVec2 v2, Scalar init) {
  static_assert(detail::compatible_static_extents<InVec1, InVec2>(0, 0));
  STDLINALG_PRECONDITION(std::cmp_equal(v1.extent(0), v2.extent(0)));
  using V1 = typename InVec1::value_type;
  using V2 = typename InVec2::value_type;
  Scalar sum = init;
  for (typename InVec1::index_type i = 0; i < v1.extent(0); i++) {
    sum += detail::promote<Scalar, V1, V2>(v1[i]) * detail::promote<Scalar, V1, V2>(v2[i]);
  }
  return sum;
}

// Non-conjugated dot product with result type decltype(v1[i] * v2[i]).
template <detail::in_vector InVec1, detail::in_vector InVec2>
auto dot(InVec1 v1, InVec2 v2) {
  using T = decltype(std::declval<typename InVec1::value_type>() *
                     std::declval<typename InVec2::value_type>());
  return stdlinalg::dot(v1, v2, T{});
}

// Conjugated dot product init + sum of conj(v1[i]) * v2[i] (BLAS xDOTC).
template <detail::in_vector InVec1, detail::in_vector InVec2, detail::scalar Scalar>
Scalar dotc(InVec1 v1, InVec2 v2, Scalar init) {
  return stdlinalg::dot(stdlinalg::conjugated(v1), v2, init);
}

// Conjugated dot product with result type decltype(conj-if-needed(v1[i]) * v2[i]).
template <detail::in_vector InVec1, detail::in_vector InVec2>
auto dotc(InVec1 v1, InVec2 v2) {
  using T = decltype(detail::conj_if_needed(std::declval<typename InVec1::value_type>()) *
                     std::declval<typename InVec2::value_type>());
  return stdlinalg::dotc(v1, v2, T{});
}

template <detail::execution_policy ExecutionPolicy, detail::in_vector InVec1,
          detail::in_vector InVec2, detail::scalar Scalar>
Scalar dot(ExecutionPolicy&& exec, InVec1 v1, InVec2 v2, Scalar init) {
  (void)exec;
  return stdlinalg::dot(v1, v2, init);
}

template <detail::execution_policy ExecutionPolicy, detail::in_vector InVec1,
          detail::in_vector InVec2>
auto dot(ExecutionPolicy&& exec, InVec1 v1, InVec2 v2) {
  using T = decltype(std::declval<typename InVec1::value_type>() *
                     std::declval<typename InVec2::value_type>());
  return stdlinalg::dot(std::forward<ExecutionPolicy>(exec), v1, v2, T{});
}

template <detail::execution_policy ExecutionPolicy, detail::in_vector InVec1,
          detail::in_vector InVec2, detail::scalar Scalar>
Scalar dotc(ExecutionPolicy&& exec, InVec1 v1, InVec2 v2, Scalar init) {
  (void)exec;
  return stdlinalg::dotc(v1, v2, init);
}

template <detail::execution_policy ExecutionPolicy, detail::in_vector InVec1,
          detail::in_vector InVec2>
auto dotc(ExecutionPolicy&& exec, InVec1 v1, InVec2 v2) {
  using T = decltype(detail::conj_if_needed(std::declval<typename InVec1::value_type>()) *
                     std::declval<typename InVec2::value_type>());
  return stdlinalg::dotc(std::forward<ExecutionPolicy>(exec), v1, v2, T{});
}

}  // namespace stdlinalg
