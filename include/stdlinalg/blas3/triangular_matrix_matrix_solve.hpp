#pragma once

#include <stdlinalg/blas2/triangular_matrix_vector_solve.hpp>
#include <stdlinalg/detail/execution.hpp>
#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/macros.hpp>
#include <stdlinalg/detail/mdspan.hpp>
#include <stdlinalg/detail/triangular.hpp>
#include <stdlinalg/transposed.hpp>

#include <functional>
#include <type_traits>
#include <utility>

namespace stdlinalg {

namespace detail {

// Solves A X = B; X may alias B. Column-major X reuses the trsv kernel per column;
// row-major X sweeps the triangle once, updating whole rows of X.
template <bool Right, class InMat1, class Triangle, class DiagonalStorage, class InMat2,
          class OutMat, class BinaryDivideOp>
void trsm(InMat1 A, Triangle t, DiagonalStorage d, InMat2 B, OutMat X, BinaryDivideOp divide) {
  static_assert(packed_triangle_is<typename InMat1::layout_type, Triangle>);
  static_assert(compatible_static_extents<InMat1, InMat1>(0, 1));
  static_assert(possibly_multipliable<InMat1, OutMat, InMat2>());
  STDLINALG_PRECONDITION(multipliable(A, X, B) && std::cmp_equal(A.extent(0), A.extent(1)));
  using I = typename OutMat::index_type;
  I n = X.extent(0), m = X.extent(1);
  if constexpr (std::is_same_v<typename OutMat::layout_type,
                               stdlinalg::detail::mds::layout_right>) {
    constexpr bool lower = std::is_same_v<Triangle, lower_triangle_t>;
    for (I i = 0; i < n; i++) {
      for (I k = 0; k < m; k++) {
        stdlinalg::detail::at(X, i, k) = stdlinalg::detail::at(B, i, k);
      }
    }
    for (I s = 0; s < n; s++) {
      I j = lower ? s : I(n - 1 - s);
      if constexpr (std::is_same_v<DiagonalStorage, explicit_diagonal_t>) {
        for (I k = 0; k < m; k++) {
          stdlinalg::detail::at(X, j, k) =
              divide(stdlinalg::detail::at(X, j, k), stdlinalg::detail::at(A, j, j));
        }
      }
      for (I i = lower ? j + 1 : 0; i < (lower ? n : j); i++) {
        for (I k = 0; k < m; k++) {
          if constexpr (Right) {
            stdlinalg::detail::at(X, i, k) -=
                stdlinalg::detail::at(X, j, k) * stdlinalg::detail::at(A, i, j);
          } else {
            stdlinalg::detail::at(X, i, k) -=
                stdlinalg::detail::at(A, i, j) * stdlinalg::detail::at(X, j, k);
          }
        }
      }
    }
  } else {
    for (I k = 0; k < m; k++) {
      detail::trsv<typename OutMat::value_type, Right>(
          A, t, d, [&](auto i) { return stdlinalg::detail::at(B, i, k); },
          [&](auto i) -> decltype(auto) { return stdlinalg::detail::at(X, i, k); }, divide);
    }
  }
}

// X A = B is A^T X^T = B^T, with the opposite triangle
template <class InMat1, class Triangle, class DiagonalStorage, class InMat2, class OutMat,
          class BinaryDivideOp>
void trsm_right(InMat1 A, Triangle, DiagonalStorage d, InMat2 B, OutMat X, BinaryDivideOp divide) {
  using Opposite = std::conditional_t<std::is_same_v<Triangle, upper_triangle_t>, lower_triangle_t,
                                      upper_triangle_t>;
  detail::trsm<true>(stdlinalg::transposed(A), Opposite{}, d, stdlinalg::transposed(B),
                     stdlinalg::transposed(X), divide);
}

}  // namespace detail

// [linalg.algs.blas3.trsm]
template <detail::in_matrix InMat1, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::in_matrix InMat2,
          detail::out_matrix OutMat, class BinaryDivideOp>
void triangular_matrix_matrix_left_solve(InMat1 A, Triangle t, DiagonalStorage d, InMat2 B,
                                         OutMat X, BinaryDivideOp divide) {
  detail::trsm<false>(A, t, d, B, X, divide);
}

template <detail::in_matrix InMat1, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::in_matrix InMat2,
          detail::out_matrix OutMat>
void triangular_matrix_matrix_left_solve(InMat1 A, Triangle t, DiagonalStorage d, InMat2 B,
                                         OutMat X) {
  stdlinalg::triangular_matrix_matrix_left_solve(A, t, d, B, X, std::divides<void>{});
}

template <detail::in_matrix InMat1, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::in_matrix InMat2,
          detail::out_matrix OutMat, class BinaryDivideOp>
void triangular_matrix_matrix_right_solve(InMat1 A, Triangle t, DiagonalStorage d, InMat2 B,
                                          OutMat X, BinaryDivideOp divide) {
  detail::trsm_right(A, t, d, B, X, divide);
}

template <detail::in_matrix InMat1, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::in_matrix InMat2,
          detail::out_matrix OutMat>
void triangular_matrix_matrix_right_solve(InMat1 A, Triangle t, DiagonalStorage d, InMat2 B,
                                          OutMat X) {
  stdlinalg::triangular_matrix_matrix_right_solve(A, t, d, B, X, std::divides<void>{});
}

// [linalg.algs.blas3.inplacetrsm]
template <detail::in_matrix InMat, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::inout_matrix InOutMat,
          class BinaryDivideOp>
  requires(!detail::is_mdspan<BinaryDivideOp>)
void triangular_matrix_matrix_left_solve(InMat A, Triangle t, DiagonalStorage d, InOutMat B,
                                         BinaryDivideOp divide) {
  detail::trsm<false>(A, t, d, B, B, divide);
}

template <detail::in_matrix InMat, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::inout_matrix InOutMat>
void triangular_matrix_matrix_left_solve(InMat A, Triangle t, DiagonalStorage d, InOutMat B) {
  stdlinalg::triangular_matrix_matrix_left_solve(A, t, d, B, std::divides<void>{});
}

template <detail::in_matrix InMat, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::inout_matrix InOutMat,
          class BinaryDivideOp>
  requires(!detail::is_mdspan<BinaryDivideOp>)
void triangular_matrix_matrix_right_solve(InMat A, Triangle t, DiagonalStorage d, InOutMat B,
                                          BinaryDivideOp divide) {
  detail::trsm_right(A, t, d, B, B, divide);
}

template <detail::in_matrix InMat, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::inout_matrix InOutMat>
void triangular_matrix_matrix_right_solve(InMat A, Triangle t, DiagonalStorage d, InOutMat B) {
  stdlinalg::triangular_matrix_matrix_right_solve(A, t, d, B, std::divides<void>{});
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat1,
          detail::triangle Triangle, detail::diagonal_storage DiagonalStorage,
          detail::in_matrix InMat2, detail::out_matrix OutMat, class BinaryDivideOp>
void triangular_matrix_matrix_left_solve(ExecutionPolicy&& exec, InMat1 A, Triangle t,
                                         DiagonalStorage d, InMat2 B, OutMat X,
                                         BinaryDivideOp divide) {
  (void)exec;
  stdlinalg::triangular_matrix_matrix_left_solve(A, t, d, B, X, divide);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat1,
          detail::triangle Triangle, detail::diagonal_storage DiagonalStorage,
          detail::in_matrix InMat2, detail::out_matrix OutMat>
void triangular_matrix_matrix_left_solve(ExecutionPolicy&& exec, InMat1 A, Triangle t,
                                         DiagonalStorage d, InMat2 B, OutMat X) {
  stdlinalg::triangular_matrix_matrix_left_solve(std::forward<ExecutionPolicy>(exec), A, t, d, B, X,
                                                 std::divides<void>{});
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat1,
          detail::triangle Triangle, detail::diagonal_storage DiagonalStorage,
          detail::in_matrix InMat2, detail::out_matrix OutMat, class BinaryDivideOp>
void triangular_matrix_matrix_right_solve(ExecutionPolicy&& exec, InMat1 A, Triangle t,
                                          DiagonalStorage d, InMat2 B, OutMat X,
                                          BinaryDivideOp divide) {
  (void)exec;
  stdlinalg::triangular_matrix_matrix_right_solve(A, t, d, B, X, divide);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat1,
          detail::triangle Triangle, detail::diagonal_storage DiagonalStorage,
          detail::in_matrix InMat2, detail::out_matrix OutMat>
void triangular_matrix_matrix_right_solve(ExecutionPolicy&& exec, InMat1 A, Triangle t,
                                          DiagonalStorage d, InMat2 B, OutMat X) {
  stdlinalg::triangular_matrix_matrix_right_solve(std::forward<ExecutionPolicy>(exec), A, t, d, B,
                                                  X, std::divides<void>{});
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat,
          detail::triangle Triangle, detail::diagonal_storage DiagonalStorage,
          detail::inout_matrix InOutMat, class BinaryDivideOp>
  requires(!detail::is_mdspan<BinaryDivideOp>)
void triangular_matrix_matrix_left_solve(ExecutionPolicy&& exec, InMat A, Triangle t,
                                         DiagonalStorage d, InOutMat B, BinaryDivideOp divide) {
  (void)exec;
  stdlinalg::triangular_matrix_matrix_left_solve(A, t, d, B, divide);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat,
          detail::triangle Triangle, detail::diagonal_storage DiagonalStorage,
          detail::inout_matrix InOutMat>
void triangular_matrix_matrix_left_solve(ExecutionPolicy&& exec, InMat A, Triangle t,
                                         DiagonalStorage d, InOutMat B) {
  stdlinalg::triangular_matrix_matrix_left_solve(std::forward<ExecutionPolicy>(exec), A, t, d, B,
                                                 std::divides<void>{});
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat,
          detail::triangle Triangle, detail::diagonal_storage DiagonalStorage,
          detail::inout_matrix InOutMat, class BinaryDivideOp>
  requires(!detail::is_mdspan<BinaryDivideOp>)
void triangular_matrix_matrix_right_solve(ExecutionPolicy&& exec, InMat A, Triangle t,
                                          DiagonalStorage d, InOutMat B, BinaryDivideOp divide) {
  (void)exec;
  stdlinalg::triangular_matrix_matrix_right_solve(A, t, d, B, divide);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat,
          detail::triangle Triangle, detail::diagonal_storage DiagonalStorage,
          detail::inout_matrix InOutMat>
void triangular_matrix_matrix_right_solve(ExecutionPolicy&& exec, InMat A, Triangle t,
                                          DiagonalStorage d, InOutMat B) {
  stdlinalg::triangular_matrix_matrix_right_solve(std::forward<ExecutionPolicy>(exec), A, t, d, B,
                                                  std::divides<void>{});
}

}  // namespace stdlinalg
