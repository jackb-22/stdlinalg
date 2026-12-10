#pragma once

#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/macros.hpp>
#include <stdlinalg/detail/triangular.hpp>
#include <stdlinalg/transposed.hpp>

#include <mdspan>
#include <type_traits>
#include <utility>

namespace stdlinalg {

namespace detail {

// C[i, j] = start(i, j) + the (i, j) element of A B, for A triangular. multiply(a, b) multiplies
// an element of A by one of B.
//
// Rows of C are finished in an order (bottom to top if A is lower triangular, top to bottom if
// upper) in which no row of B is needed again once the same row of C has been written. So C may
// be B, and that is how the in-place products work.
template <class InMat1, class Triangle, class DiagonalStorage, class InMat2, class OutMat,
          class Start, class Multiply>
void trmm(InMat1 A, Triangle, DiagonalStorage, InMat2 B, OutMat C, Start start, Multiply multiply) {
  using I = typename OutMat::index_type;
  constexpr bool lower = std::is_same_v<Triangle, lower_triangle_t>;
  const I n = C.extent(0), m = C.extent(1);

  // C[i, j] = start(i, j) + A[i, i] B[i, j], the one term that involves the diagonal
  auto begin_element = [&](I i, I j) {
    const typename InMat2::value_type b = B[i, j];
    typename OutMat::value_type c{};
    c = start(i, j);
    if constexpr (std::is_same_v<DiagonalStorage, implicit_unit_diagonal_t>) {
      c += b;
    } else {
      c += multiply(A[i, i], b);
    }
    C[i, j] = c;
  };

  if constexpr (std::is_same_v<typename OutMat::layout_type, std::layout_left>) {
    // One column of C at a time, adding B[k, j] times column k of A, so that the innermost loop
    // walks down columns.
    for (I j = 0; j < m; j++) {
      for (I s = 0; s < n; s++) {
        const I k = lower ? I(n - 1 - s) : s;
        const typename InMat2::value_type b = B[k, j];
        for (I i = lower ? I(k + 1) : I(0); i < (lower ? n : k); i++) {
          C[i, j] += multiply(A[i, k], b);
        }
        begin_element(k, j);
      }
    }
  } else {
    // One row of C at a time, adding A[i, k] times row k of B, so that the innermost loop walks
    // along rows.
    for (I s = 0; s < n; s++) {
      const I i = lower ? I(n - 1 - s) : s;
      for (I j = 0; j < m; j++) {
        begin_element(i, j);
      }
      for (I k = lower ? I(0) : I(i + 1); k < (lower ? i : n); k++) {
        const typename InMat1::value_type a = A[i, k];
        for (I j = 0; j < m; j++) {
          C[i, j] += multiply(a, B[k, j]);
        }
      }
    }
  }
}

// C = start + A B, for A triangular
template <class InMat1, class Triangle, class DiagonalStorage, class InMat2, class OutMat,
          class Start>
void trmm_left(InMat1 A, Triangle t, DiagonalStorage d, InMat2 B, OutMat C, Start start) {
  static_assert(packed_triangle_is<typename InMat1::layout_type, Triangle>);
  static_assert(compatible_static_extents<InMat1, InMat1>(0, 1));
  static_assert(possibly_multipliable<InMat1, InMat2, OutMat>());
  STDLINALG_PRECONDITION(std::cmp_equal(A.extent(0), A.extent(1)) && multipliable(A, B, C));
  detail::trmm(A, t, d, B, C, start, [](const auto& a, const auto& b) { return a * b; });
}

// C = start + A B, for B triangular. This is C^T = start^T + B^T A^T, where B^T is triangular and
// comes first, but with the elements still multiplied in their original order.
template <class InMat1, class InMat2, class Triangle, class DiagonalStorage, class OutMat,
          class Start>
void trmm_right(InMat1 A, InMat2 B, Triangle, DiagonalStorage d, OutMat C, Start start) {
  static_assert(packed_triangle_is<typename InMat2::layout_type, Triangle>);
  static_assert(compatible_static_extents<InMat2, InMat2>(0, 1));
  static_assert(possibly_multipliable<InMat1, InMat2, OutMat>());
  STDLINALG_PRECONDITION(std::cmp_equal(B.extent(0), B.extent(1)) && multipliable(A, B, C));
  using Opposite = std::conditional_t<std::is_same_v<Triangle, upper_triangle_t>, lower_triangle_t,
                                      upper_triangle_t>;
  detail::trmm(
      stdlinalg::transposed(B), Opposite{}, d, stdlinalg::transposed(A), stdlinalg::transposed(C),
      [&](auto i, auto j) { return start(j, i); },
      [](const auto& b, const auto& a) { return a * b; });
}

// The start of a product that has nothing to add to
template <class T>
struct from_zero {
  T operator()(auto, auto) const { return T{}; }
};

}  // namespace detail

// [linalg.algs.blas3.xxmm]
// Overwriting triangular matrix-matrix product C = A B (BLAS xTRMM). t and d describe the matrix
// right before them: only triangle t of it is read, and not its diagonal if d says it is all ones.
template <detail::in_matrix InMat1, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::in_matrix InMat2,
          detail::out_matrix OutMat>
void triangular_matrix_product(InMat1 A, Triangle t, DiagonalStorage d, InMat2 B, OutMat C) {
  detail::trmm_left(A, t, d, B, C, detail::from_zero<typename OutMat::value_type>{});
}

template <detail::in_matrix InMat1, detail::in_matrix InMat2, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::out_matrix OutMat>
void triangular_matrix_product(InMat1 A, InMat2 B, Triangle t, DiagonalStorage d, OutMat C) {
  detail::trmm_right(A, B, t, d, C, detail::from_zero<typename OutMat::value_type>{});
}

// Updating triangular matrix-matrix product C = E + A B; C may alias E.
template <detail::in_matrix InMat1, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::in_matrix InMat2,
          detail::in_matrix InMat3, detail::out_matrix OutMat>
void triangular_matrix_product(InMat1 A, Triangle t, DiagonalStorage d, InMat2 B, InMat3 E,
                               OutMat C) {
  static_assert(detail::possibly_addable<InMat3, InMat3, OutMat>());
  STDLINALG_PRECONDITION(detail::addable(E, E, C));
  detail::trmm_left(A, t, d, B, C, [&](auto i, auto j) { return E[i, j]; });
}

template <detail::in_matrix InMat1, detail::in_matrix InMat2, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::in_matrix InMat3,
          detail::out_matrix OutMat>
void triangular_matrix_product(InMat1 A, InMat2 B, Triangle t, DiagonalStorage d, InMat3 E,
                               OutMat C) {
  static_assert(detail::possibly_addable<InMat3, InMat3, OutMat>());
  STDLINALG_PRECONDITION(detail::addable(E, E, C));
  detail::trmm_right(A, B, t, d, C, [&](auto i, auto j) { return E[i, j]; });
}

// [linalg.algs.blas3.trmm]
// In-place triangular matrix-matrix products C = A C and C = C A, for A triangular.
template <detail::in_matrix InMat, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::inout_matrix InOutMat>
void triangular_matrix_left_product(InMat A, Triangle t, DiagonalStorage d, InOutMat C) {
  detail::trmm_left(A, t, d, C, C, detail::from_zero<typename InOutMat::value_type>{});
}

template <detail::in_matrix InMat, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::inout_matrix InOutMat>
void triangular_matrix_right_product(InMat A, Triangle t, DiagonalStorage d, InOutMat C) {
  detail::trmm_right(C, A, t, d, C, detail::from_zero<typename InOutMat::value_type>{});
}

}  // namespace stdlinalg
