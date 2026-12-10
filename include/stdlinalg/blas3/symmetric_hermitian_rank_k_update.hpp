#pragma once

#include <stdlinalg/detail/execution.hpp>
#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/macros.hpp>
#include <stdlinalg/detail/mdspan.hpp>
#include <stdlinalg/detail/structured.hpp>
#include <stdlinalg/detail/triangular.hpp>
#include <stdlinalg/transposed.hpp>

#include <type_traits>
#include <utility>

namespace stdlinalg {

namespace detail {

template <structure S, class Scalar, class InMat, class OutMat, class Triangle, class... E>
void sym_her_rankk(Scalar alpha, InMat A, OutMat C, Triangle, E... e) {
  using AT = decltype(stdlinalg::transposed(std::declval<InMat>()));
  static_assert(packed_triangle_is<typename OutMat::layout_type, Triangle>);
  static_assert((packed_triangle_is<typename E::layout_type, Triangle> && ...));
  static_assert(possibly_multipliable<InMat, AT, OutMat>());
  static_assert((possibly_addable<OutMat, E, OutMat>() && ...));
  STDLINALG_PRECONDITION(multipliable(A, stdlinalg::transposed(A), C) && (addable(C, e, C) && ...));

  using IC = typename OutMat::index_type;
  using KA = typename InMat::index_type;
  IC n = C.extent(0);
  KA k_dim = A.extent(1);
  auto a = [&] {
    if constexpr (S == structure::hermitian) {
      return real_if_needed(alpha);
    } else {
      return alpha;
    }
  }();

  auto update_cell = [&](IC i, IC j) {
    using VA = typename InMat::value_type;
    using ProdT =
        std::conditional_t<S == structure::hermitian,
                           decltype(std::declval<VA>() * conj_if_needed(std::declval<VA>())),
                           decltype(std::declval<VA>() * std::declval<VA>())>;
    ProdT acc{};
    for (KA k = 0; k < k_dim; k++) {
      if constexpr (S == structure::hermitian) {
        acc += stdlinalg::detail::at(A, i, k) * conj_if_needed(stdlinalg::detail::at(A, j, k));
      } else {
        acc += stdlinalg::detail::at(A, i, k) * stdlinalg::detail::at(A, j, k);
      }
    }
    auto scaled_acc = a * acc;
    if constexpr (S == structure::hermitian) {
      if (i == j) {
        auto val = [&] {
          if constexpr (sizeof...(E) == 0) {
            return scaled_acc;
          } else {
            return (..., (real_if_needed(stdlinalg::detail::at(e, i, i)) + scaled_acc));
          }
        }();
        store_herm_diag(C, i, val);
        return;
      }
    }
    if constexpr (sizeof...(E) == 0) {
      stdlinalg::detail::at(C, i, j) = scaled_acc;
    } else {
      ((stdlinalg::detail::at(C, i, j) = stdlinalg::detail::at(e, i, j) + scaled_acc), ...);
    }
  };

  constexpr bool lower = std::is_same_v<Triangle, lower_triangle_t>;
  if constexpr (column_oriented<typename OutMat::layout_type>) {
    for (IC j = 0; j < n; j++) {
      IC lo = lower ? j : IC(0);
      IC hi = lower ? n : IC(j + 1);
      for (IC i = lo; i < hi; i++) {
        update_cell(i, j);
      }
    }
  } else {
    for (IC i = 0; i < n; i++) {
      IC lo = lower ? IC(0) : i;
      IC hi = lower ? IC(i + 1) : n;
      for (IC j = lo; j < hi; j++) {
        update_cell(i, j);
      }
    }
  }
}

}  // namespace detail

// [linalg.algs.blas3.rankk]
template <detail::scalar Scalar, detail::in_matrix InMat, detail::possibly_packed_out_matrix OutMat,
          detail::triangle Triangle>
void symmetric_matrix_rank_k_update(Scalar alpha, InMat A, OutMat C, Triangle t) {
  detail::sym_her_rankk<detail::structure::symmetric>(alpha, A, C, t);
}

template <detail::scalar Scalar, detail::in_matrix InMat1, detail::in_matrix InMat2,
          detail::possibly_packed_out_matrix OutMat, detail::triangle Triangle>
void symmetric_matrix_rank_k_update(Scalar alpha, InMat1 A, InMat2 E, OutMat C, Triangle t) {
  detail::sym_her_rankk<detail::structure::symmetric>(alpha, A, C, t, E);
}

template <detail::scalar Scalar, detail::in_matrix InMat, detail::possibly_packed_out_matrix OutMat,
          detail::triangle Triangle>
void hermitian_matrix_rank_k_update(Scalar alpha, InMat A, OutMat C, Triangle t) {
  detail::sym_her_rankk<detail::structure::hermitian>(alpha, A, C, t);
}

template <detail::scalar Scalar, detail::in_matrix InMat1, detail::in_matrix InMat2,
          detail::possibly_packed_out_matrix OutMat, detail::triangle Triangle>
void hermitian_matrix_rank_k_update(Scalar alpha, InMat1 A, InMat2 E, OutMat C, Triangle t) {
  detail::sym_her_rankk<detail::structure::hermitian>(alpha, A, C, t, E);
}

template <detail::execution_policy ExecutionPolicy, detail::scalar Scalar, detail::in_matrix InMat,
          detail::possibly_packed_out_matrix OutMat, detail::triangle Triangle>
void symmetric_matrix_rank_k_update(ExecutionPolicy&& exec, Scalar alpha, InMat A, OutMat C,
                                    Triangle t) {
  (void)exec;
  stdlinalg::symmetric_matrix_rank_k_update(alpha, A, C, t);
}

template <detail::execution_policy ExecutionPolicy, detail::scalar Scalar, detail::in_matrix InMat1,
          detail::in_matrix InMat2, detail::possibly_packed_out_matrix OutMat,
          detail::triangle Triangle>
void symmetric_matrix_rank_k_update(ExecutionPolicy&& exec, Scalar alpha, InMat1 A, InMat2 E,
                                    OutMat C, Triangle t) {
  (void)exec;
  stdlinalg::symmetric_matrix_rank_k_update(alpha, A, E, C, t);
}

template <detail::execution_policy ExecutionPolicy, detail::scalar Scalar, detail::in_matrix InMat,
          detail::possibly_packed_out_matrix OutMat, detail::triangle Triangle>
void hermitian_matrix_rank_k_update(ExecutionPolicy&& exec, Scalar alpha, InMat A, OutMat C,
                                    Triangle t) {
  (void)exec;
  stdlinalg::hermitian_matrix_rank_k_update(alpha, A, C, t);
}

template <detail::execution_policy ExecutionPolicy, detail::scalar Scalar, detail::in_matrix InMat1,
          detail::in_matrix InMat2, detail::possibly_packed_out_matrix OutMat,
          detail::triangle Triangle>
void hermitian_matrix_rank_k_update(ExecutionPolicy&& exec, Scalar alpha, InMat1 A, InMat2 E,
                                    OutMat C, Triangle t) {
  (void)exec;
  stdlinalg::hermitian_matrix_rank_k_update(alpha, A, E, C, t);
}

}  // namespace stdlinalg
