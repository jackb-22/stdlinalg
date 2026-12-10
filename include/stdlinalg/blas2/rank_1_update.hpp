#pragma once

#include <stdlinalg/conjugated.hpp>
#include <stdlinalg/detail/execution.hpp>
#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/macros.hpp>
#include <stdlinalg/detail/mdspan.hpp>
#include <stdlinalg/detail/structured.hpp>

#include <utility>

namespace stdlinalg {

namespace detail {

template <class InVec1, class InVec2, class OutMat, class... E>
void rank1(InVec1 x, InVec2 y, OutMat A, E... e) {
  static_assert(possibly_multipliable<OutMat, InVec2, InVec1>());
  static_assert((possibly_addable<OutMat, E, OutMat>() && ...));
  STDLINALG_PRECONDITION(multipliable(A, y, x) && (addable(A, e, A) && ...));

  using I = typename OutMat::index_type;
  I m = A.extent(0);
  I n = A.extent(1);
  if constexpr (column_oriented<typename OutMat::layout_type>) {
    for (I j = 0; j < n; j++) {
      typename InVec2::value_type yj = y[j];
      for (I i = 0; i < m; i++) {
        if constexpr (sizeof...(E) == 0) {
          stdlinalg::detail::at(A, i, j) = x[i] * yj;
        } else {
          ((stdlinalg::detail::at(A, i, j) = stdlinalg::detail::at(e, i, j) + x[i] * yj), ...);
        }
      }
    }
  } else {
    for (I i = 0; i < m; i++) {
      typename InVec1::value_type xi = x[i];
      for (I j = 0; j < n; j++) {
        if constexpr (sizeof...(E) == 0) {
          stdlinalg::detail::at(A, i, j) = xi * y[j];
        } else {
          ((stdlinalg::detail::at(A, i, j) = stdlinalg::detail::at(e, i, j) + xi * y[j]), ...);
        }
      }
    }
  }
}

}  // namespace detail

// [linalg.algs.blas2.rank1]
template <detail::in_vector InVec1, detail::in_vector InVec2, detail::out_matrix OutMat>
void matrix_rank_1_update(InVec1 x, InVec2 y, OutMat A) {
  detail::rank1(x, y, A);
}

template <detail::in_vector InVec1, detail::in_vector InVec2, detail::in_matrix InMat,
          detail::out_matrix OutMat>
void matrix_rank_1_update(InVec1 x, InVec2 y, InMat E, OutMat A) {
  detail::rank1(x, y, A, E);
}

template <detail::in_vector InVec1, detail::in_vector InVec2, detail::out_matrix OutMat>
void matrix_rank_1_update_c(InVec1 x, InVec2 y, OutMat A) {
  stdlinalg::matrix_rank_1_update(x, stdlinalg::conjugated(y), A);
}

template <detail::in_vector InVec1, detail::in_vector InVec2, detail::in_matrix InMat,
          detail::out_matrix OutMat>
void matrix_rank_1_update_c(InVec1 x, InVec2 y, InMat E, OutMat A) {
  stdlinalg::matrix_rank_1_update(x, stdlinalg::conjugated(y), E, A);
}

template <detail::execution_policy ExecutionPolicy, detail::in_vector InVec1,
          detail::in_vector InVec2, detail::out_matrix OutMat>
void matrix_rank_1_update(ExecutionPolicy&& exec, InVec1 x, InVec2 y, OutMat A) {
  (void)exec;
  stdlinalg::matrix_rank_1_update(x, y, A);
}

template <detail::execution_policy ExecutionPolicy, detail::in_vector InVec1,
          detail::in_vector InVec2, detail::in_matrix InMat, detail::out_matrix OutMat>
void matrix_rank_1_update(ExecutionPolicy&& exec, InVec1 x, InVec2 y, InMat E, OutMat A) {
  (void)exec;
  stdlinalg::matrix_rank_1_update(x, y, E, A);
}

template <detail::execution_policy ExecutionPolicy, detail::in_vector InVec1,
          detail::in_vector InVec2, detail::out_matrix OutMat>
void matrix_rank_1_update_c(ExecutionPolicy&& exec, InVec1 x, InVec2 y, OutMat A) {
  (void)exec;
  stdlinalg::matrix_rank_1_update_c(x, y, A);
}

template <detail::execution_policy ExecutionPolicy, detail::in_vector InVec1,
          detail::in_vector InVec2, detail::in_matrix InMat, detail::out_matrix OutMat>
void matrix_rank_1_update_c(ExecutionPolicy&& exec, InVec1 x, InVec2 y, InMat E, OutMat A) {
  (void)exec;
  stdlinalg::matrix_rank_1_update_c(x, y, E, A);
}

}  // namespace stdlinalg
