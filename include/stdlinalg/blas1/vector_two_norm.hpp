#pragma once

#include <stdlinalg/detail/execution.hpp>
#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/precision.hpp>
#include <stdlinalg/detail/sum_of_squares.hpp>

#include <complex>
#include <type_traits>
#include <utility>

namespace stdlinalg {

// [linalg.algs.blas1.nrm2]
template <detail::in_vector InVec, detail::scalar Scalar>
Scalar vector_two_norm(InVec v, Scalar init) {
  using T = typename InVec::value_type;
  static_assert(detail::floating_or_complex<T> && detail::floating_or_complex<Scalar>);
  using A = decltype(detail::abs_if_needed(std::declval<T>()));
  using B = decltype(detail::abs_if_needed(init));
  static_assert(std::is_convertible_v<decltype(std::declval<B>() * std::declval<B>() +
                                               std::declval<A>() * std::declval<A>()),
                                      Scalar>);

  using R = std::common_type_t<A, B>;
  detail::sum_of_squares<R> s;
  s.add(R(detail::abs_if_needed(init)));
  for (typename InVec::index_type i = 0; i < v.extent(0); i++) {
    s.add(R(detail::abs_if_needed(detail::real_if_needed(v[i]))));
    s.add(R(detail::abs_if_needed(detail::imag_if_needed(v[i]))));
  }
  return Scalar(s.root());
}

template <detail::in_vector InVec>
auto vector_two_norm(InVec v) {
  using A = decltype(detail::abs_if_needed(std::declval<typename InVec::value_type>()));
  return stdlinalg::vector_two_norm(v, decltype(std::declval<A>() * std::declval<A>()){});
}

template <detail::execution_policy ExecutionPolicy, detail::in_vector InVec, detail::scalar Scalar>
Scalar vector_two_norm(ExecutionPolicy&& exec, InVec v, Scalar init) {
  (void)exec;
  return stdlinalg::vector_two_norm(v, init);
}

template <detail::execution_policy ExecutionPolicy, detail::in_vector InVec>
auto vector_two_norm(ExecutionPolicy&& exec, InVec v) {
  using A = decltype(detail::abs_if_needed(std::declval<typename InVec::value_type>()));
  return stdlinalg::vector_two_norm(std::forward<ExecutionPolicy>(exec), v,
                                    decltype(std::declval<A>() * std::declval<A>()){});
}

}  // namespace stdlinalg
