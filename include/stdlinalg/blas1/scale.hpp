#pragma once

#include <stdlinalg/detail/execution.hpp>
#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/mdspan.hpp>
#include <stdlinalg/transposed.hpp>

#include <type_traits>

namespace stdlinalg {

// [linalg.algs.blas1.scale]
template <detail::scalar Scalar, detail::inout_object InOutObj>
void scale(Scalar alpha, InOutObj x) {
  using I = typename InOutObj::index_type;
  if constexpr (InOutObj::rank() == 1) {
    for (I i = 0; i < x.extent(0); i++) {
      x[i] = alpha * x[i];
    }
  } else if constexpr (std::is_same_v<typename InOutObj::layout_type,
                                      stdlinalg::detail::mds::layout_left>) {
    stdlinalg::scale(alpha, stdlinalg::transposed(x));
  } else {
    for (I i = 0; i < x.extent(0); i++) {
      for (I j = 0; j < x.extent(1); j++) {
        stdlinalg::detail::at(x, i, j) = alpha * stdlinalg::detail::at(x, i, j);
      }
    }
  }
}

template <detail::execution_policy ExecutionPolicy, detail::scalar Scalar,
          detail::inout_object InOutObj>
void scale(ExecutionPolicy&& exec, Scalar alpha, InOutObj x) {
  (void)exec;
  stdlinalg::scale(alpha, x);
}

}  // namespace stdlinalg
