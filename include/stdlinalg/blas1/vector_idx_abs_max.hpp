#pragma once

#include <stdlinalg/detail/helpers.hpp>

#include <limits>
#include <utility>

namespace stdlinalg {

// [linalg.algs.blas1.iamax]
template <detail::in_vector InVec>
typename InVec::size_type vector_idx_abs_max(InVec v) {
  auto mag = [](const auto& x) {
    return detail::abs_if_needed(detail::real_if_needed(x)) +
           detail::abs_if_needed(detail::imag_if_needed(x));
  };
  using T = decltype(mag(std::declval<typename InVec::value_type>()));
  static_assert(requires(T a) { a < a; });

  using S = typename InVec::size_type;
  S idx = std::numeric_limits<S>::max();
  T best{};
  for (typename InVec::index_type i = 0; i < v.extent(0); i++) {
    T a = mag(v[i]);
    if (i == 0 || best < a) {
      idx = S(i);
      best = a;
    }
  }
  return idx;
}

}  // namespace stdlinalg
