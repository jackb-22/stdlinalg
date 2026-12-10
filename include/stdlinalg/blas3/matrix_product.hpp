#pragma once

#include <stdlinalg/detail/execution.hpp>
#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/macros.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <type_traits>

namespace stdlinalg {

namespace detail {

// C = E + A B, or C = A B without E. Column-major C is built one column at a time, anything else
// one row at a time, so the innermost loop walks C contiguously. Each element of C depends only on
// the same element of E, so C may alias E. Every term is A[i, k] * B[k, j], in that order.
template <class InMat1, class InMat2, class OutMat, class... E>
void gemm(InMat1 A, InMat2 B, OutMat C, E... e) {
  using I = typename OutMat::index_type;
  using T = typename OutMat::value_type;
  const I m = C.extent(0), n = C.extent(1), p = static_cast<I>(A.extent(1));
  if constexpr (std::is_same_v<typename OutMat::layout_type, stdlinalg::detail::mds::layout_left>) {
    for (I j = 0; j < n; j++) {
      for (I i = 0; i < m; i++) {
        T c{};
        ((c = stdlinalg::detail::at(e, i, j)), ...);
        stdlinalg::detail::at(C, i, j) = c;
      }
      for (I k = 0; k < p; k++) {
        typename InMat2::value_type bkj = stdlinalg::detail::at(B, k, j);
        for (I i = 0; i < m; i++) {
          stdlinalg::detail::at(C, i, j) += stdlinalg::detail::at(A, i, k) * bkj;
        }
      }
    }
  } else {
    for (I i = 0; i < m; i++) {
      for (I j = 0; j < n; j++) {
        T c{};
        ((c = stdlinalg::detail::at(e, i, j)), ...);
        stdlinalg::detail::at(C, i, j) = c;
      }
      for (I k = 0; k < p; k++) {
        typename InMat1::value_type aik = stdlinalg::detail::at(A, i, k);
        for (I j = 0; j < n; j++) {
          stdlinalg::detail::at(C, i, j) += aik * stdlinalg::detail::at(B, k, j);
        }
      }
    }
  }
}

}  // namespace detail

// [linalg.algs.blas3.gemm]
// Overwriting matrix-matrix product C = A B (BLAS xGEMM).
template <detail::in_matrix InMat1, detail::in_matrix InMat2, detail::out_matrix OutMat>
void matrix_product(InMat1 A, InMat2 B, OutMat C) {
  static_assert(detail::possibly_multipliable<InMat1, InMat2, OutMat>());
  STDLINALG_PRECONDITION(detail::multipliable(A, B, C));
  detail::gemm(A, B, C);
}

// Updating matrix-matrix product C = E + A B; C may alias E.
template <detail::in_matrix InMat1, detail::in_matrix InMat2, detail::in_matrix InMat3,
          detail::out_matrix OutMat>
void matrix_product(InMat1 A, InMat2 B, InMat3 E, OutMat C) {
  static_assert(detail::possibly_multipliable<InMat1, InMat2, OutMat>());
  static_assert(detail::possibly_addable<InMat3, InMat3, OutMat>());
  STDLINALG_PRECONDITION(detail::multipliable(A, B, C) && detail::addable(E, E, C));
  detail::gemm(A, B, C, E);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat1,
          detail::in_matrix InMat2, detail::out_matrix OutMat>
void matrix_product(ExecutionPolicy&& exec, InMat1 A, InMat2 B, OutMat C) {
  (void)exec;
  stdlinalg::matrix_product(A, B, C);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat1,
          detail::in_matrix InMat2, detail::in_matrix InMat3, detail::out_matrix OutMat>
void matrix_product(ExecutionPolicy&& exec, InMat1 A, InMat2 B, InMat3 E, OutMat C) {
  (void)exec;
  stdlinalg::matrix_product(A, B, E, C);
}

}  // namespace stdlinalg
