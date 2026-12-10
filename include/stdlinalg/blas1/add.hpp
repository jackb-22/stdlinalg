#pragma once

#include <stdlinalg/detail/execution.hpp>
#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/macros.hpp>
#include <stdlinalg/detail/mdspan.hpp>
#include <stdlinalg/transposed.hpp>

#include <type_traits>

namespace stdlinalg {

// [linalg.algs.blas1.add]
template <detail::in_object InObj1, detail::in_object InObj2, detail::out_object OutObj>
  requires(InObj1::rank() == OutObj::rank() && InObj2::rank() == OutObj::rank())
void add(InObj1 x, InObj2 y, OutObj z) {
  static_assert(detail::possibly_addable<InObj1, InObj2, OutObj>());
  STDLINALG_PRECONDITION(detail::addable(x, y, z));
  using I = typename OutObj::index_type;
  if constexpr (OutObj::rank() == 1) {
    for (I i = 0; i < z.extent(0); i++) {
      z[i] = x[i] + y[i];
    }
  } else if constexpr (std::is_same_v<typename OutObj::layout_type,
                                      stdlinalg::detail::mds::layout_left>) {
    stdlinalg::add(stdlinalg::transposed(x), stdlinalg::transposed(y), stdlinalg::transposed(z));
  } else {
    for (I i = 0; i < z.extent(0); i++) {
      for (I j = 0; j < z.extent(1); j++) {
        stdlinalg::detail::at(z, i, j) =
            stdlinalg::detail::at(x, i, j) + stdlinalg::detail::at(y, i, j);
      }
    }
  }
}

template <detail::execution_policy ExecutionPolicy, detail::in_object InObj1,
          detail::in_object InObj2, detail::out_object OutObj>
  requires(InObj1::rank() == OutObj::rank() && InObj2::rank() == OutObj::rank())
void add(ExecutionPolicy&& exec, InObj1 x, InObj2 y, OutObj z) {
  (void)exec;
  stdlinalg::add(x, y, z);
}

}  // namespace stdlinalg
