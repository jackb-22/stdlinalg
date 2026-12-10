#pragma once

#include <stdlinalg/detail/execution.hpp>
#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/macros.hpp>
#include <stdlinalg/detail/mdspan.hpp>
#include <stdlinalg/detail/structured.hpp>
#include <stdlinalg/detail/triangular.hpp>

#include <type_traits>
#include <utility>

namespace stdlinalg {

namespace detail {

template <bool Right, class InMat1, class InMat2, class Triangle, class DiagonalStorage,
          class OutMat, class... E>
void trmm_out(InMat1 A, InMat2 B, Triangle, DiagonalStorage, OutMat C, E... e) {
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

  constexpr bool lower = std::is_same_v<Triangle, lower_triangle_t>;
  constexpr bool unit = std::is_same_v<DiagonalStorage, implicit_unit_diagonal_t>;
  using I = typename OutMat::index_type;
  using K = typename InMat1::index_type;
  I m = C.extent(0);
  I n = C.extent(1);

  auto cell = [&](I i, I j) {
    typename OutMat::value_type acc{};
    ((acc = stdlinalg::detail::at(e, i, j)), ...);
    if constexpr (Right) {
      K kj = static_cast<K>(j);
      K kb = B.extent(0);
      K lo = lower ? kj : K(0);
      K hi = lower ? kb : K(kj + 1);
      for (K k = lo; k < hi; k++) {
        if (k == kj) {
          if constexpr (unit) {
            acc += stdlinalg::detail::at(A, i, k);
          } else {
            acc += stdlinalg::detail::at(A, i, k) * stdlinalg::detail::at(B, k, j);
          }
        } else {
          acc += stdlinalg::detail::at(A, i, k) * stdlinalg::detail::at(B, k, j);
        }
      }
    } else {
      K ki = static_cast<K>(i);
      K ka = A.extent(1);
      K lo = lower ? K(0) : ki;
      K hi = lower ? K(ki + 1) : ka;
      for (K k = lo; k < hi; k++) {
        if (k == ki) {
          if constexpr (unit) {
            acc += stdlinalg::detail::at(B, k, j);
          } else {
            acc += stdlinalg::detail::at(A, i, k) * stdlinalg::detail::at(B, k, j);
          }
        } else {
          acc += stdlinalg::detail::at(A, i, k) * stdlinalg::detail::at(B, k, j);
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
template <detail::in_matrix InMat1, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::in_matrix InMat2,
          detail::out_matrix OutMat>
void triangular_matrix_product(InMat1 A, Triangle t, DiagonalStorage d, InMat2 B, OutMat C) {
  detail::trmm_out<false>(A, B, t, d, C);
}

template <detail::in_matrix InMat1, detail::in_matrix InMat2, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::out_matrix OutMat>
void triangular_matrix_product(InMat1 A, InMat2 B, Triangle t, DiagonalStorage d, OutMat C) {
  detail::trmm_out<true>(A, B, t, d, C);
}

template <detail::in_matrix InMat1, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::in_matrix InMat2,
          detail::in_matrix InMat3, detail::out_matrix OutMat>
void triangular_matrix_product(InMat1 A, Triangle t, DiagonalStorage d, InMat2 B, InMat3 E,
                               OutMat C) {
  detail::trmm_out<false>(A, B, t, d, C, E);
}

template <detail::in_matrix InMat1, detail::in_matrix InMat2, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::in_matrix InMat3,
          detail::out_matrix OutMat>
void triangular_matrix_product(InMat1 A, InMat2 B, Triangle t, DiagonalStorage d, InMat3 E,
                               OutMat C) {
  detail::trmm_out<true>(A, B, t, d, C, E);
}

// [linalg.algs.blas3.trmm]
template <detail::in_matrix InMat, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::inout_matrix InOutMat>
void triangular_matrix_left_product(InMat A, Triangle, DiagonalStorage, InOutMat C) {
  static_assert(detail::packed_triangle_is<typename InMat::layout_type, Triangle>);
  static_assert(detail::possibly_multipliable<InMat, InOutMat, InOutMat>());
  static_assert(detail::compatible_static_extents<InMat, InMat>(0, 1));
  STDLINALG_PRECONDITION(detail::multipliable(A, C, C) && std::cmp_equal(A.extent(0), A.extent(1)));

  constexpr bool lower = std::is_same_v<Triangle, lower_triangle_t>;
  constexpr bool unit = std::is_same_v<DiagonalStorage, implicit_unit_diagonal_t>;
  using IC = typename InOutMat::index_type;
  IC n = C.extent(0);
  IC m = C.extent(1);

  for (IC j = 0; j < m; j++) {
    for (IC step = 0; step < n; step++) {
      IC i = lower ? IC(n - 1 - step) : step;
      typename InOutMat::value_type s = [&] {
        if constexpr (unit) {
          return stdlinalg::detail::at(C, i, j);
        } else {
          return stdlinalg::detail::at(A, i, i) * stdlinalg::detail::at(C, i, j);
        }
      }();
      IC lo = lower ? IC(0) : IC(i + 1);
      IC hi = lower ? i : n;
      for (IC k = lo; k < hi; k++) {
        s += stdlinalg::detail::at(A, i, k) * stdlinalg::detail::at(C, k, j);
      }
      stdlinalg::detail::at(C, i, j) = s;
    }
  }
}

template <detail::in_matrix InMat, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::inout_matrix InOutMat>
void triangular_matrix_right_product(InMat A, Triangle, DiagonalStorage, InOutMat C) {
  static_assert(detail::packed_triangle_is<typename InMat::layout_type, Triangle>);
  static_assert(detail::possibly_multipliable<InOutMat, InMat, InOutMat>());
  static_assert(detail::compatible_static_extents<InMat, InMat>(0, 1));
  STDLINALG_PRECONDITION(detail::multipliable(C, A, C) && std::cmp_equal(A.extent(0), A.extent(1)));

  constexpr bool upper = std::is_same_v<Triangle, upper_triangle_t>;
  constexpr bool unit = std::is_same_v<DiagonalStorage, implicit_unit_diagonal_t>;
  using IC = typename InOutMat::index_type;
  IC m = C.extent(0);
  IC n = C.extent(1);

  for (IC i = 0; i < m; i++) {
    for (IC step = 0; step < n; step++) {
      IC j = upper ? IC(n - 1 - step) : step;
      typename InOutMat::value_type s = [&] {
        if constexpr (unit) {
          return stdlinalg::detail::at(C, i, j);
        } else {
          return stdlinalg::detail::at(C, i, j) * stdlinalg::detail::at(A, j, j);
        }
      }();
      IC lo = upper ? IC(0) : IC(j + 1);
      IC hi = upper ? j : n;
      for (IC k = lo; k < hi; k++) {
        s += stdlinalg::detail::at(C, i, k) * stdlinalg::detail::at(A, k, j);
      }
      stdlinalg::detail::at(C, i, j) = s;
    }
  }
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat1,
          detail::triangle Triangle, detail::diagonal_storage DiagonalStorage,
          detail::in_matrix InMat2, detail::out_matrix OutMat>
void triangular_matrix_product(ExecutionPolicy&& exec, InMat1 A, Triangle t, DiagonalStorage d,
                               InMat2 B, OutMat C) {
  (void)exec;
  stdlinalg::triangular_matrix_product(A, t, d, B, C);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat1,
          detail::in_matrix InMat2, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::out_matrix OutMat>
void triangular_matrix_product(ExecutionPolicy&& exec, InMat1 A, InMat2 B, Triangle t,
                               DiagonalStorage d, OutMat C) {
  (void)exec;
  stdlinalg::triangular_matrix_product(A, B, t, d, C);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat1,
          detail::triangle Triangle, detail::diagonal_storage DiagonalStorage,
          detail::in_matrix InMat2, detail::in_matrix InMat3, detail::out_matrix OutMat>
void triangular_matrix_product(ExecutionPolicy&& exec, InMat1 A, Triangle t, DiagonalStorage d,
                               InMat2 B, InMat3 E, OutMat C) {
  (void)exec;
  stdlinalg::triangular_matrix_product(A, t, d, B, E, C);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat1,
          detail::in_matrix InMat2, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::in_matrix InMat3,
          detail::out_matrix OutMat>
void triangular_matrix_product(ExecutionPolicy&& exec, InMat1 A, InMat2 B, Triangle t,
                               DiagonalStorage d, InMat3 E, OutMat C) {
  (void)exec;
  stdlinalg::triangular_matrix_product(A, B, t, d, E, C);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat,
          detail::triangle Triangle, detail::diagonal_storage DiagonalStorage,
          detail::inout_matrix InOutMat>
void triangular_matrix_left_product(ExecutionPolicy&& exec, InMat A, Triangle t, DiagonalStorage d,
                                    InOutMat C) {
  (void)exec;
  stdlinalg::triangular_matrix_left_product(A, t, d, C);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat,
          detail::triangle Triangle, detail::diagonal_storage DiagonalStorage,
          detail::inout_matrix InOutMat>
void triangular_matrix_right_product(ExecutionPolicy&& exec, InMat A, Triangle t, DiagonalStorage d,
                                     InOutMat C) {
  (void)exec;
  stdlinalg::triangular_matrix_right_product(A, t, d, C);
}

}  // namespace stdlinalg
