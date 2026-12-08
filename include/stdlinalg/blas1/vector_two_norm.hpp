#pragma once

#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/sum_of_squares.hpp>

#include <complex>
#include <type_traits>
#include <utility>

namespace stdlinalg {

namespace detail {

template <class T>
constexpr bool floating_or_complex = std::is_floating_point_v<T>;

template <class T>
constexpr bool floating_or_complex<std::complex<T>> = true;

}  // namespace detail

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
  return vector_two_norm(v, decltype(std::declval<A>() * std::declval<A>()){});
}

}  // namespace stdlinalg
