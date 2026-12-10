#pragma once

#include <utility>
#include <version>

#if !defined(STDLINALG_USE_EXPERIMENTAL_MDSPAN) && defined(__cpp_lib_mdspan) && \
    __cpp_lib_mdspan >= 202207L
#include <mdspan>
#define STDLINALG_MDSPAN_BRACKET 1
namespace stdlinalg::detail::mds {
using std::default_accessor;
using std::dextents;
using std::dynamic_extent;
using std::extents;
using std::layout_left;
using std::layout_right;
using std::layout_stride;
using std::mdspan;
}  // namespace stdlinalg::detail::mds
#elif __has_include(<experimental/mdspan>)
#include <experimental/mdspan>
#if defined(MDSPAN_USE_BRACKET_OPERATOR) && MDSPAN_USE_BRACKET_OPERATOR
#define STDLINALG_MDSPAN_BRACKET 1
#else
#define STDLINALG_MDSPAN_BRACKET 0
#endif
namespace stdlinalg::detail::mds {
using std::experimental::default_accessor;
using std::experimental::dextents;
using std::experimental::dynamic_extent;
using std::experimental::extents;
using std::experimental::layout_left;
using std::experimental::layout_right;
using std::experimental::layout_stride;
using std::experimental::mdspan;
}  // namespace stdlinalg::detail::mds
#else
#error "stdlinalg requires C++23 <mdspan> or Kokkos <experimental/mdspan> for C++20"
#endif

namespace stdlinalg::detail {

template <class M, class I0, class I1>
constexpr decltype(auto) at(M&& m, I0 i, I1 j) {
#if STDLINALG_MDSPAN_BRACKET
  return std::forward<M>(m)[i, j];
#else
  return std::forward<M>(m)(i, j);
#endif
}

}  // namespace stdlinalg::detail
