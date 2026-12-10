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

template <structure S, class Scalar, class InVec, class OutMat, class Triangle, class... E>
void sym_her_rank1(Scalar alpha, InVec x, OutMat A, Triangle, E... e) {
  static_assert(packed_triangle_is<typename OutMat::layout_type, Triangle>);
  static_assert(compatible_static_extents<OutMat, OutMat>(0, 1));
  static_assert(compatible_static_extents<OutMat, InVec>(0, 0));
  static_assert((possibly_addable<OutMat, E, OutMat>() && ...));
  STDLINALG_PRECONDITION(std::cmp_equal(A.extent(0), A.extent(1)) &&
                         std::cmp_equal(A.extent(0), x.extent(0)) && (addable(A, e, A) && ...));

  using I = typename OutMat::index_type;
  I n = A.extent(0);
  auto a = [&] {
    if constexpr (S == structure::hermitian) {
      return real_if_needed(alpha);
    } else {
      return alpha;
    }
  }();

  auto update_cell = [&](I i, I j) {
    if (i == j) {
      if constexpr (S == structure::hermitian) {
        auto val = [&] {
          auto prod = a * x[i] * conj_if_needed(x[i]);
          if constexpr (sizeof...(E) == 0) {
            return prod;
          } else {
            return (..., (real_if_needed(stdlinalg::detail::at(e, i, i)) + prod));
          }
        }();
        store_herm_diag(A, i, val);
      } else {
        auto prod = a * x[i] * x[i];
        if constexpr (sizeof...(E) == 0) {
          stdlinalg::detail::at(A, i, i) = prod;
        } else {
          ((stdlinalg::detail::at(A, i, i) = stdlinalg::detail::at(e, i, i) + prod), ...);
        }
      }
    } else {
      auto yj = [&] {
        if constexpr (S == structure::hermitian) {
          return conj_if_needed(x[j]);
        } else {
          return x[j];
        }
      }();
      auto prod = a * x[i] * yj;
      if constexpr (sizeof...(E) == 0) {
        stdlinalg::detail::at(A, i, j) = prod;
      } else {
        ((stdlinalg::detail::at(A, i, j) = stdlinalg::detail::at(e, i, j) + prod), ...);
      }
    }
  };

  constexpr bool lower = std::is_same_v<Triangle, lower_triangle_t>;
  if constexpr (column_oriented<typename OutMat::layout_type>) {
    for (I j = 0; j < n; j++) {
      I lo = lower ? j : 0;
      I hi = lower ? n : j + 1;
      for (I i = lo; i < hi; i++) {
        update_cell(i, j);
      }
    }
  } else {
    for (I i = 0; i < n; i++) {
      I lo = lower ? 0 : i;
      I hi = lower ? i + 1 : n;
      for (I j = lo; j < hi; j++) {
        update_cell(i, j);
      }
    }
  }
}

}  // namespace detail

// [linalg.algs.blas2.symherrank1]
template <detail::scalar Scalar, detail::in_vector InVec, detail::possibly_packed_out_matrix OutMat,
          detail::triangle Triangle>
void symmetric_matrix_rank_1_update(Scalar alpha, InVec x, OutMat A, Triangle t) {
  detail::sym_her_rank1<detail::structure::symmetric>(alpha, x, A, t);
}

template <detail::scalar Scalar, detail::in_vector InVec, detail::in_matrix InMat,
          detail::possibly_packed_out_matrix OutMat, detail::triangle Triangle>
void symmetric_matrix_rank_1_update(Scalar alpha, InVec x, InMat E, OutMat A, Triangle t) {
  detail::sym_her_rank1<detail::structure::symmetric>(alpha, x, A, t, E);
}

template <detail::scalar Scalar, detail::in_vector InVec, detail::possibly_packed_out_matrix OutMat,
          detail::triangle Triangle>
void hermitian_matrix_rank_1_update(Scalar alpha, InVec x, OutMat A, Triangle t) {
  detail::sym_her_rank1<detail::structure::hermitian>(alpha, x, A, t);
}

template <detail::scalar Scalar, detail::in_vector InVec, detail::in_matrix InMat,
          detail::possibly_packed_out_matrix OutMat, detail::triangle Triangle>
void hermitian_matrix_rank_1_update(Scalar alpha, InVec x, InMat E, OutMat A, Triangle t) {
  detail::sym_her_rank1<detail::structure::hermitian>(alpha, x, A, t, E);
}

template <detail::execution_policy ExecutionPolicy, detail::scalar Scalar, detail::in_vector InVec,
          detail::possibly_packed_out_matrix OutMat, detail::triangle Triangle>
void symmetric_matrix_rank_1_update(ExecutionPolicy&& exec, Scalar alpha, InVec x, OutMat A,
                                    Triangle t) {
  (void)exec;
  stdlinalg::symmetric_matrix_rank_1_update(alpha, x, A, t);
}

template <detail::execution_policy ExecutionPolicy, detail::scalar Scalar, detail::in_vector InVec,
          detail::in_matrix InMat, detail::possibly_packed_out_matrix OutMat,
          detail::triangle Triangle>
void symmetric_matrix_rank_1_update(ExecutionPolicy&& exec, Scalar alpha, InVec x, InMat E,
                                    OutMat A, Triangle t) {
  (void)exec;
  stdlinalg::symmetric_matrix_rank_1_update(alpha, x, E, A, t);
}

template <detail::execution_policy ExecutionPolicy, detail::scalar Scalar, detail::in_vector InVec,
          detail::possibly_packed_out_matrix OutMat, detail::triangle Triangle>
void hermitian_matrix_rank_1_update(ExecutionPolicy&& exec, Scalar alpha, InVec x, OutMat A,
                                    Triangle t) {
  (void)exec;
  stdlinalg::hermitian_matrix_rank_1_update(alpha, x, A, t);
}

template <detail::execution_policy ExecutionPolicy, detail::scalar Scalar, detail::in_vector InVec,
          detail::in_matrix InMat, detail::possibly_packed_out_matrix OutMat,
          detail::triangle Triangle>
void hermitian_matrix_rank_1_update(ExecutionPolicy&& exec, Scalar alpha, InVec x, InMat E,
                                    OutMat A, Triangle t) {
  (void)exec;
  stdlinalg::hermitian_matrix_rank_1_update(alpha, x, E, A, t);
}

}  // namespace stdlinalg
