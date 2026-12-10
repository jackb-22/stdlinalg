#pragma once

#include <stdlinalg/detail/execution.hpp>
#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/macros.hpp>
#include <stdlinalg/detail/mdspan.hpp>
#include <stdlinalg/transposed.hpp>

#include <cstddef>
#include <type_traits>
#include <utility>

namespace stdlinalg {

// [linalg.algs.blas1.copy]
// Assigns each element of x to the corresponding element of y (BLAS xCOPY).
template <detail::in_object InObj, detail::out_object OutObj>
  requires(InObj::rank() == OutObj::rank())
void copy(InObj x, OutObj y) {
  static_assert([]<std::size_t... R>(std::index_sequence<R...>) {
    return (detail::compatible_static_extents<InObj, OutObj>(R, R) && ...);
  }(std::make_index_sequence<InObj::rank()>{}));
  STDLINALG_PRECONDITION(x.extents() == y.extents());
  using I = typename OutObj::index_type;
  if constexpr (OutObj::rank() == 1) {
    for (I i = 0; i < y.extent(0); i++) {
      y[i] = x[i];
    }
  } else if constexpr (std::is_same_v<typename OutObj::layout_type,
                                      stdlinalg::detail::mds::layout_left>) {
    stdlinalg::copy(stdlinalg::transposed(x), stdlinalg::transposed(y));
  } else {
    for (I i = 0; i < y.extent(0); i++) {
      for (I j = 0; j < y.extent(1); j++) {
        stdlinalg::detail::at(y, i, j) = stdlinalg::detail::at(x, i, j);
      }
    }
  }
}

template <detail::execution_policy ExecutionPolicy, detail::in_object InObj,
          detail::out_object OutObj>
  requires(InObj::rank() == OutObj::rank())
void copy(ExecutionPolicy&& exec, InObj x, OutObj y) {
  (void)exec;
  stdlinalg::copy(x, y);
}

}  // namespace stdlinalg
