#pragma once

#include <stdlinalg/detail/execution.hpp>
#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/macros.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <type_traits>

namespace stdlinalg {

namespace detail {

// z = y + A x, or z = A x without y. Row i of z depends only on y[i], so z may alias y.
// Column-major A is walked by columns to keep reads contiguous.
template <class InMat, class InVec, class OutVec, class... Y>
void gemv(InMat A, InVec x, OutVec z, Y... y) {
  using I = typename InMat::index_type;
  using T = typename OutVec::value_type;
  if constexpr (std::is_same_v<typename InMat::layout_type, stdlinalg::detail::mds::layout_left>) {
    for (I i = 0; i < A.extent(0); i++) {
      T s{};
      ((s = y[i]), ...);
      z[i] = s;
    }
    for (I j = 0; j < A.extent(1); j++) {
      typename InVec::value_type xj = x[j];
      for (I i = 0; i < A.extent(0); i++) {
        z[i] += stdlinalg::detail::at(A, i, j) * xj;
      }
    }
  } else {
    for (I i = 0; i < A.extent(0); i++) {
      T s{};
      ((s = y[i]), ...);
      for (I j = 0; j < A.extent(1); j++) {
        s += stdlinalg::detail::at(A, i, j) * x[j];
      }
      z[i] = s;
    }
  }
}

}  // namespace detail

// [linalg.algs.blas2.gemv]
// Overwriting matrix-vector product y = A x (BLAS xGEMV).
template <detail::in_matrix InMat, detail::in_vector InVec, detail::out_vector OutVec>
void matrix_vector_product(InMat A, InVec x, OutVec y) {
  static_assert(detail::possibly_multipliable<InMat, InVec, OutVec>());
  STDLINALG_PRECONDITION(detail::multipliable(A, x, y));
  detail::gemv(A, x, y);
}

// Updating matrix-vector product z = y + A x; z may alias y.
template <detail::in_matrix InMat, detail::in_vector InVec1, detail::in_vector InVec2,
          detail::out_vector OutVec>
void matrix_vector_product(InMat A, InVec1 x, InVec2 y, OutVec z) {
  static_assert(detail::possibly_multipliable<InMat, InVec1, InVec2>());
  static_assert(detail::possibly_addable<InVec2, InVec2, OutVec>());
  STDLINALG_PRECONDITION(detail::multipliable(A, x, y) && detail::addable(y, y, z));
  detail::gemv(A, x, z, y);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat,
          detail::in_vector InVec, detail::out_vector OutVec>
void matrix_vector_product(ExecutionPolicy&& exec, InMat A, InVec x, OutVec y) {
  (void)exec;
  stdlinalg::matrix_vector_product(A, x, y);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat,
          detail::in_vector InVec1, detail::in_vector InVec2, detail::out_vector OutVec>
void matrix_vector_product(ExecutionPolicy&& exec, InMat A, InVec1 x, InVec2 y, OutVec z) {
  (void)exec;
  stdlinalg::matrix_vector_product(A, x, y, z);
}

}  // namespace stdlinalg
