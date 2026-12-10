#pragma once

#include <stdlinalg/detail/execution.hpp>
#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/macros.hpp>
#include <stdlinalg/detail/mdspan.hpp>
#include <stdlinalg/detail/structured.hpp>
#include <stdlinalg/detail/triangular.hpp>

#include <utility>

namespace stdlinalg {

namespace detail {

template <bool Right, structure S, class InMat1, class InMat2, class Triangle, class OutMat,
          class... E>
void xxmm(InMat1 A, InMat2 B, Triangle, OutMat C, E... e) {
  static_assert(possibly_multipliable<InMat1, InMat2, OutMat>());
  static_assert((possibly_addable<E, E, OutMat>() && ...));
  if constexpr (Right) {
    static_assert(packed_triangle_is<typename InMat2::layout_type, Triangle>);
    static_assert(compatible_static_extents<InMat2, InMat2>(0, 1));
    STDLINALG_PRECONDITION(std::cmp_equal(B.extent(0), B.extent(1)) && multipliable(A, B, C) &&
                           (addable(e, e, C) && ...));
  } else {
    static_assert(packed_triangle_is<typename InMat1::layout_type, Triangle>);
    static_assert(compatible_static_extents<InMat1, InMat1>(0, 1));
    STDLINALG_PRECONDITION(std::cmp_equal(A.extent(0), A.extent(1)) && multipliable(A, B, C) &&
                           (addable(e, e, C) && ...));
  }

  using I = typename OutMat::index_type;
  using K = typename InMat1::index_type;
  I m = C.extent(0);
  I n = C.extent(1);
  K inner = A.extent(1);

  auto cell = [&](I i, I j) {
    typename OutMat::value_type acc{};
    ((acc = stdlinalg::detail::at(e, i, j)), ...);
    for (K k = 0; k < inner; k++) {
      if constexpr (Right) {
        if (std::cmp_equal(k, j)) {
          acc += stdlinalg::detail::at(A, i, k) * diag_at<S>(B, k);
        } else {
          acc += stdlinalg::detail::at(A, i, k) * offdiag_at<S, Triangle>(B, k, j);
        }
      } else {
        if (std::cmp_equal(i, k)) {
          acc += diag_at<S>(A, i) * stdlinalg::detail::at(B, k, j);
        } else {
          acc += offdiag_at<S, Triangle>(A, i, k) * stdlinalg::detail::at(B, k, j);
        }
      }
    }
    stdlinalg::detail::at(C, i, j) = acc;
  };

  if constexpr (column_oriented<typename OutMat::layout_type>) {
    for (I j = 0; j < n; j++) {
      for (I i = 0; i < m; i++) {
        cell(i, j);
      }
    }
  } else {
    for (I i = 0; i < m; i++) {
      for (I j = 0; j < n; j++) {
        cell(i, j);
      }
    }
  }
}

}  // namespace detail

// [linalg.algs.blas3.xxmm]
template <detail::in_matrix InMat1, detail::triangle Triangle, detail::in_matrix InMat2,
          detail::out_matrix OutMat>
void symmetric_matrix_product(InMat1 A, Triangle t, InMat2 B, OutMat C) {
  detail::xxmm<false, detail::structure::symmetric>(A, B, t, C);
}

template <detail::in_matrix InMat1, detail::in_matrix InMat2, detail::triangle Triangle,
          detail::out_matrix OutMat>
void symmetric_matrix_product(InMat1 A, InMat2 B, Triangle t, OutMat C) {
  detail::xxmm<true, detail::structure::symmetric>(A, B, t, C);
}

template <detail::in_matrix InMat1, detail::triangle Triangle, detail::in_matrix InMat2,
          detail::in_matrix InMat3, detail::out_matrix OutMat>
void symmetric_matrix_product(InMat1 A, Triangle t, InMat2 B, InMat3 E, OutMat C) {
  detail::xxmm<false, detail::structure::symmetric>(A, B, t, C, E);
}

template <detail::in_matrix InMat1, detail::in_matrix InMat2, detail::triangle Triangle,
          detail::in_matrix InMat3, detail::out_matrix OutMat>
void symmetric_matrix_product(InMat1 A, InMat2 B, Triangle t, InMat3 E, OutMat C) {
  detail::xxmm<true, detail::structure::symmetric>(A, B, t, C, E);
}

template <detail::in_matrix InMat1, detail::triangle Triangle, detail::in_matrix InMat2,
          detail::out_matrix OutMat>
void hermitian_matrix_product(InMat1 A, Triangle t, InMat2 B, OutMat C) {
  detail::xxmm<false, detail::structure::hermitian>(A, B, t, C);
}

template <detail::in_matrix InMat1, detail::in_matrix InMat2, detail::triangle Triangle,
          detail::out_matrix OutMat>
void hermitian_matrix_product(InMat1 A, InMat2 B, Triangle t, OutMat C) {
  detail::xxmm<true, detail::structure::hermitian>(A, B, t, C);
}

template <detail::in_matrix InMat1, detail::triangle Triangle, detail::in_matrix InMat2,
          detail::in_matrix InMat3, detail::out_matrix OutMat>
void hermitian_matrix_product(InMat1 A, Triangle t, InMat2 B, InMat3 E, OutMat C) {
  detail::xxmm<false, detail::structure::hermitian>(A, B, t, C, E);
}

template <detail::in_matrix InMat1, detail::in_matrix InMat2, detail::triangle Triangle,
          detail::in_matrix InMat3, detail::out_matrix OutMat>
void hermitian_matrix_product(InMat1 A, InMat2 B, Triangle t, InMat3 E, OutMat C) {
  detail::xxmm<true, detail::structure::hermitian>(A, B, t, C, E);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat1,
          detail::triangle Triangle, detail::in_matrix InMat2, detail::out_matrix OutMat>
void symmetric_matrix_product(ExecutionPolicy&& exec, InMat1 A, Triangle t, InMat2 B, OutMat C) {
  (void)exec;
  stdlinalg::symmetric_matrix_product(A, t, B, C);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat1,
          detail::in_matrix InMat2, detail::triangle Triangle, detail::out_matrix OutMat>
void symmetric_matrix_product(ExecutionPolicy&& exec, InMat1 A, InMat2 B, Triangle t, OutMat C) {
  (void)exec;
  stdlinalg::symmetric_matrix_product(A, B, t, C);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat1,
          detail::triangle Triangle, detail::in_matrix InMat2, detail::in_matrix InMat3,
          detail::out_matrix OutMat>
void symmetric_matrix_product(ExecutionPolicy&& exec, InMat1 A, Triangle t, InMat2 B, InMat3 E,
                              OutMat C) {
  (void)exec;
  stdlinalg::symmetric_matrix_product(A, t, B, E, C);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat1,
          detail::in_matrix InMat2, detail::triangle Triangle, detail::in_matrix InMat3,
          detail::out_matrix OutMat>
void symmetric_matrix_product(ExecutionPolicy&& exec, InMat1 A, InMat2 B, Triangle t, InMat3 E,
                              OutMat C) {
  (void)exec;
  stdlinalg::symmetric_matrix_product(A, B, t, E, C);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat1,
          detail::triangle Triangle, detail::in_matrix InMat2, detail::out_matrix OutMat>
void hermitian_matrix_product(ExecutionPolicy&& exec, InMat1 A, Triangle t, InMat2 B, OutMat C) {
  (void)exec;
  stdlinalg::hermitian_matrix_product(A, t, B, C);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat1,
          detail::in_matrix InMat2, detail::triangle Triangle, detail::out_matrix OutMat>
void hermitian_matrix_product(ExecutionPolicy&& exec, InMat1 A, InMat2 B, Triangle t, OutMat C) {
  (void)exec;
  stdlinalg::hermitian_matrix_product(A, B, t, C);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat1,
          detail::triangle Triangle, detail::in_matrix InMat2, detail::in_matrix InMat3,
          detail::out_matrix OutMat>
void hermitian_matrix_product(ExecutionPolicy&& exec, InMat1 A, Triangle t, InMat2 B, InMat3 E,
                              OutMat C) {
  (void)exec;
  stdlinalg::hermitian_matrix_product(A, t, B, E, C);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat1,
          detail::in_matrix InMat2, detail::triangle Triangle, detail::in_matrix InMat3,
          detail::out_matrix OutMat>
void hermitian_matrix_product(ExecutionPolicy&& exec, InMat1 A, InMat2 B, Triangle t, InMat3 E,
                              OutMat C) {
  (void)exec;
  stdlinalg::hermitian_matrix_product(A, B, t, E, C);
}

}  // namespace stdlinalg
