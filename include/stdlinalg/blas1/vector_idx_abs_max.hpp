#pragma once

#include <stdlinalg/detail/execution.hpp>
#include <stdlinalg/detail/helpers.hpp>

#include <concepts>
#include <limits>
#include <type_traits>
#include <utility>

namespace stdlinalg {

// [linalg.algs.blas1.iamax]
template <detail::in_vector InVec>
typename InVec::size_type vector_idx_abs_max(InVec v) {
  using V = typename InVec::value_type;
  auto mag = [](const V& x) {
    if constexpr (std::signed_integral<V>) {
      using U = std::make_unsigned_t<V>;
      return x < 0 ? U(U(0) - U(x)) : U(x);
    } else {
      return detail::abs_if_needed(detail::real_if_needed(x)) +
             detail::abs_if_needed(detail::imag_if_needed(x));
    }
  };
  using T = decltype(mag(std::declval<V>()));
  static_assert(requires { std::declval<T>() < std::declval<T>(); });

  using S = typename InVec::size_type;
  if (v.extent(0) == 0) {
    return std::numeric_limits<S>::max();
  }
  S idx = 0;
  T best = mag(v[0]);
  for (typename InVec::index_type i = 1; i < v.extent(0); i++) {
    T a = mag(v[i]);
    if (best < a) {
      idx = S(i);
      best = a;
    }
  }
  return idx;
}

template <detail::execution_policy ExecutionPolicy, detail::in_vector InVec>
typename InVec::size_type vector_idx_abs_max(ExecutionPolicy&& exec, InVec v) {
  (void)exec;
  return stdlinalg::vector_idx_abs_max(v);
}

}  // namespace stdlinalg
