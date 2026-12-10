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

template <structure S, class InVec1, class InVec2, class OutMat, class Triangle, class... E>
void sym_her_rank2(InVec1 x, InVec2 y, OutMat A, Triangle, E... e) {
  static_assert(packed_triangle_is<typename OutMat::layout_type, Triangle>);
  static_assert((packed_triangle_is<typename E::layout_type, Triangle> && ...));
  static_assert(compatible_static_extents<OutMat, OutMat>(0, 1));
  static_assert(possibly_multipliable<OutMat, InVec1, InVec2>());
  static_assert((possibly_addable<OutMat, E, OutMat>() && ...));
  STDLINALG_PRECONDITION(std::cmp_equal(A.extent(0), A.extent(1)) && multipliable(A, x, y) &&
                         (addable(A, e, A) && ...));

  using I = typename OutMat::index_type;
  I n = A.extent(0);

  auto update_cell = [&](I i, I j) {
    auto sum_terms = [&] {
      if constexpr (S == structure::hermitian) {
        return x[i] * conj_if_needed(y[j]) + y[i] * conj_if_needed(x[j]);
      } else {
        return x[i] * y[j] + y[i] * x[j];
      }
    }();
    if (i == j) {
      if constexpr (S == structure::hermitian) {
        auto val = [&] {
          if constexpr (sizeof...(E) == 0) {
            return sum_terms;
          } else {
            return (..., (real_if_needed(stdlinalg::detail::at(e, i, i)) + sum_terms));
          }
        }();
        store_herm_diag(A, i, val);
      } else {
        if constexpr (sizeof...(E) == 0) {
          stdlinalg::detail::at(A, i, i) = sum_terms;
        } else {
          ((stdlinalg::detail::at(A, i, i) = stdlinalg::detail::at(e, i, i) + sum_terms), ...);
        }
      }
    } else {
      if constexpr (sizeof...(E) == 0) {
        stdlinalg::detail::at(A, i, j) = sum_terms;
      } else {
        ((stdlinalg::detail::at(A, i, j) = stdlinalg::detail::at(e, i, j) + sum_terms), ...);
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

// [linalg.algs.blas2.rank2]
template <detail::in_vector InVec1, detail::in_vector InVec2,
          detail::possibly_packed_out_matrix OutMat, detail::triangle Triangle>
void symmetric_matrix_rank_2_update(InVec1 x, InVec2 y, OutMat A, Triangle t) {
  detail::sym_her_rank2<detail::structure::symmetric>(x, y, A, t);
}

template <detail::in_vector InVec1, detail::in_vector InVec2, detail::in_matrix InMat,
          detail::possibly_packed_out_matrix OutMat, detail::triangle Triangle>
void symmetric_matrix_rank_2_update(InVec1 x, InVec2 y, InMat E, OutMat A, Triangle t) {
  detail::sym_her_rank2<detail::structure::symmetric>(x, y, A, t, E);
}

template <detail::in_vector InVec1, detail::in_vector InVec2,
          detail::possibly_packed_out_matrix OutMat, detail::triangle Triangle>
void hermitian_matrix_rank_2_update(InVec1 x, InVec2 y, OutMat A, Triangle t) {
  detail::sym_her_rank2<detail::structure::hermitian>(x, y, A, t);
}

template <detail::in_vector InVec1, detail::in_vector InVec2, detail::in_matrix InMat,
          detail::possibly_packed_out_matrix OutMat, detail::triangle Triangle>
void hermitian_matrix_rank_2_update(InVec1 x, InVec2 y, InMat E, OutMat A, Triangle t) {
  detail::sym_her_rank2<detail::structure::hermitian>(x, y, A, t, E);
}

template <detail::execution_policy ExecutionPolicy, detail::in_vector InVec1,
          detail::in_vector InVec2, detail::possibly_packed_out_matrix OutMat,
          detail::triangle Triangle>
void symmetric_matrix_rank_2_update(ExecutionPolicy&& exec, InVec1 x, InVec2 y, OutMat A,
                                    Triangle t) {
  (void)exec;
  stdlinalg::symmetric_matrix_rank_2_update(x, y, A, t);
}

template <detail::execution_policy ExecutionPolicy, detail::in_vector InVec1,
          detail::in_vector InVec2, detail::in_matrix InMat,
          detail::possibly_packed_out_matrix OutMat, detail::triangle Triangle>
void symmetric_matrix_rank_2_update(ExecutionPolicy&& exec, InVec1 x, InVec2 y, InMat E, OutMat A,
                                    Triangle t) {
  (void)exec;
  stdlinalg::symmetric_matrix_rank_2_update(x, y, E, A, t);
}

template <detail::execution_policy ExecutionPolicy, detail::in_vector InVec1,
          detail::in_vector InVec2, detail::possibly_packed_out_matrix OutMat,
          detail::triangle Triangle>
void hermitian_matrix_rank_2_update(ExecutionPolicy&& exec, InVec1 x, InVec2 y, OutMat A,
                                    Triangle t) {
  (void)exec;
  stdlinalg::hermitian_matrix_rank_2_update(x, y, A, t);
}

template <detail::execution_policy ExecutionPolicy, detail::in_vector InVec1,
          detail::in_vector InVec2, detail::in_matrix InMat,
          detail::possibly_packed_out_matrix OutMat, detail::triangle Triangle>
void hermitian_matrix_rank_2_update(ExecutionPolicy&& exec, InVec1 x, InVec2 y, InMat E, OutMat A,
                                    Triangle t) {
  (void)exec;
  stdlinalg::hermitian_matrix_rank_2_update(x, y, E, A, t);
}

}  // namespace stdlinalg
