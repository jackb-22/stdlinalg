#pragma once

#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/mdspan.hpp>
#include <stdlinalg/tags.hpp>

#include <type_traits>

namespace stdlinalg::detail {

template <class Triangle, class I>
constexpr bool in_triangle(I i, I j) noexcept {
  if constexpr (std::is_same_v<Triangle, lower_triangle_t>) {
    return i >= j;
  } else {
    return i <= j;
  }
}

template <class Layout>
constexpr bool column_oriented = std::is_same_v<Layout, stdlinalg::detail::mds::layout_left>;

template <class T>
constexpr bool column_oriented<layout_blas_packed<T, column_major_t>> = true;

enum class structure { symmetric, hermitian };

// Reads (i, j) using only indices inside Triangle; callers must ensure in_triangle or mirror.
template <structure S, class Triangle, class M, class I>
constexpr typename M::value_type offdiag_at(const M& m, I i, I j) {
  if (in_triangle<Triangle>(i, j)) {
    return stdlinalg::detail::at(m, i, j);
  }
  if constexpr (S == structure::hermitian) {
    return conj_if_needed(stdlinalg::detail::at(m, j, i));
  } else {
    return stdlinalg::detail::at(m, j, i);
  }
}

// Reads diagonal element; Hermitian keeps the diagonal real to avoid imaginary NaN contamination.
template <structure S, class M, class I>
constexpr decltype(auto) diag_at(const M& m, I i) {
  if constexpr (S == structure::hermitian) {
    return real_if_needed(stdlinalg::detail::at(m, i, i));
  } else {
    return typename M::value_type(stdlinalg::detail::at(m, i, i));
  }
}

template <class Out, class I, class V>
constexpr void store_herm_diag(const Out& A, I i, const V& v) {
  if constexpr (std::is_assignable_v<typename Out::reference, decltype(real_if_needed(v))>) {
    stdlinalg::detail::at(A, i, i) = real_if_needed(v);
  } else {
    stdlinalg::detail::at(A, i, i) = v;
  }
}

}  // namespace stdlinalg::detail
