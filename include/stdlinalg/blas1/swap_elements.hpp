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

// [linalg.algs.blas1.swap]
template <detail::inout_object InOutObj1, detail::inout_object InOutObj2>
  requires(InOutObj1::rank() == InOutObj2::rank())
void swap_elements(InOutObj1 x, InOutObj2 y) {
  [&]<std::size_t... R>(std::index_sequence<R...>) {
    static_assert((detail::compatible_static_extents<InOutObj1, InOutObj2>(R, R) && ...));
  }(std::make_index_sequence<InOutObj1::rank()>{});
  STDLINALG_PRECONDITION(x.extents() == y.extents());

  using I = typename InOutObj1::index_type;
  using T1 = typename InOutObj1::value_type;
  using T2 = typename InOutObj2::value_type;
  if constexpr (InOutObj1::rank() == 1) {
    for (I i = 0; i < x.extent(0); i++) {
      T1 t = x[i];
      x[i] = static_cast<T1>(y[i]);
      y[i] = static_cast<T2>(t);
    }
  } else if constexpr (std::is_same_v<typename InOutObj1::layout_type,
                                      stdlinalg::detail::mds::layout_left> &&
                       std::is_same_v<typename InOutObj2::layout_type,
                                      stdlinalg::detail::mds::layout_left>) {
    stdlinalg::swap_elements(stdlinalg::transposed(x), stdlinalg::transposed(y));
  } else {
    for (I i = 0; i < x.extent(0); i++) {
      for (I j = 0; j < x.extent(1); j++) {
        T1 t = stdlinalg::detail::at(x, i, j);
        stdlinalg::detail::at(x, i, j) = static_cast<T1>(stdlinalg::detail::at(y, i, j));
        stdlinalg::detail::at(y, i, j) = static_cast<T2>(t);
      }
    }
  }
}

template <detail::execution_policy ExecutionPolicy, detail::inout_object InOutObj1,
          detail::inout_object InOutObj2>
  requires(InOutObj1::rank() == InOutObj2::rank())
void swap_elements(ExecutionPolicy&& exec, InOutObj1 x, InOutObj2 y) {
  (void)exec;
  stdlinalg::swap_elements(x, y);
}

}  // namespace stdlinalg
