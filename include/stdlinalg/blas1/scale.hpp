#pragma once

#include <stdlinalg/detail/helpers.hpp>

#include <mdspan>
#include <type_traits>

namespace stdlinalg {

// [linalg.algs.blas1.scal]
// Multiplies every element of x by alpha, in place: x = alpha * x (BLAS xSCAL).
template <detail::scalar Scalar, detail::inout_object InOutObj>
void scale(Scalar alpha, InOutObj x) {
  using I = typename InOutObj::index_type;
  // Written out rather than as x[i] *= alpha so that alpha stays on the left, as in the spec.
  // That matters for element types whose multiplication does not commute, such as matrices.
  if constexpr (InOutObj::rank() == 1) {
    for (I i = 0; i < x.extent(0); i++) {
      x[i] = alpha * x[i];
    }
  } else if constexpr (std::is_same_v<typename InOutObj::layout_type, std::layout_left>) {
    // Columns are contiguous in memory, so finish one column before starting the next.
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
