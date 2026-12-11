#pragma once

#include <stdlinalg/detail/helpers.hpp>

#include <mdspan>
#include <type_traits>

namespace stdlinalg {

// [linalg.algs.blas1.scal]
// x = alpha * x (BLAS xSCAL).
template <detail::scalar Scalar, detail::inout_object InOutObj>
void scale(Scalar alpha, InOutObj x) {
  using I = typename InOutObj::index_type;
  // Not x[i] *= alpha, as multiplication may not commute
  if constexpr (InOutObj::rank() == 1) {
    for (I i = 0; i < x.extent(0); i++) {
      x[i] = alpha * x[i];
    }
  } else if constexpr (std::is_same_v<typename InOutObj::layout_type, std::layout_left>) {
    for (I j = 0; j < x.extent(1); j++) {
      for (I i = 0; i < x.extent(0); i++) {
        x[i, j] = alpha * x[i, j];
      }
    }
  } else {
    for (I i = 0; i < x.extent(0); i++) {
      for (I j = 0; j < x.extent(1); j++) {
        x[i, j] = alpha * x[i, j];
      }
    }
  }
}

}  // namespace stdlinalg
