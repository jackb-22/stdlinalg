#pragma once

#include <stdlinalg/detail/execution.hpp>
#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/macros.hpp>
#include <stdlinalg/detail/mdspan.hpp>
#include <stdlinalg/detail/triangular.hpp>

#include <type_traits>
#include <utility>

namespace stdlinalg {

namespace detail {

// z = y + A x, or z = A x without y. Lower runs bottom-up and upper top-down, so z may
// alias x; column-major A is walked by columns to keep reads contiguous.
template <class InMat, class Triangle, class DiagonalStorage, class InVec, class OutVec, class... Y>
void trmv(InMat A, Triangle, DiagonalStorage, InVec x, OutVec z, Y... y) {
  static_assert(packed_triangle_is<typename InMat::layout_type, Triangle>);
  static_assert(compatible_static_extents<InMat, InMat>(0, 1));
  static_assert(compatible_static_extents<InMat, InVec>(0, 0));
  static_assert(compatible_static_extents<InMat, OutVec>(0, 0));
  static_assert((compatible_static_extents<InMat, Y>(0, 0) && ...));
  STDLINALG_PRECONDITION(std::cmp_equal(A.extent(0), A.extent(1)) &&
                         std::cmp_equal(A.extent(0), x.extent(0)) &&
                         std::cmp_equal(A.extent(0), z.extent(0)) &&
                         (std::cmp_equal(A.extent(0), y.extent(0)) && ...));

  using I = typename InMat::index_type;
  constexpr bool lower = std::is_same_v<Triangle, lower_triangle_t>;
  constexpr bool by_column =
      std::is_same_v<typename InMat::layout_type, stdlinalg::detail::mds::layout_left>;
  I n = A.extent(0);
  for (I k = 0; k < n; k++) {
    I i = lower ? I(n - 1 - k) : k;
    typename InVec::value_type xi = x[i];
    typename OutVec::value_type s{};
    ((s = y[i]), ...);
    if constexpr (std::is_same_v<DiagonalStorage, implicit_unit_diagonal_t>) {
      s += xi;
    } else {
      s += stdlinalg::detail::at(A, i, i) * xi;
    }
    if constexpr (by_column) {
      for (I j = lower ? i + 1 : 0; j < (lower ? n : i); j++) {
        z[j] += stdlinalg::detail::at(A, j, i) * xi;
      }
    } else {
      for (I j = lower ? 0 : i + 1; j < (lower ? i : n); j++) {
        s += stdlinalg::detail::at(A, i, j) * x[j];
      }
    }
    z[i] = s;
  }
}

}  // namespace detail

// [linalg.algs.blas2.trmv]
template <detail::in_matrix InMat, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::in_vector InVec,
          detail::out_vector OutVec>
void triangular_matrix_vector_product(InMat A, Triangle t, DiagonalStorage d, InVec x, OutVec y) {
  detail::trmv(A, t, d, x, y);
}

template <detail::in_matrix InMat, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::inout_vector InOutVec>
void triangular_matrix_vector_product(InMat A, Triangle t, DiagonalStorage d, InOutVec y) {
  detail::trmv(A, t, d, y, y);
}

template <detail::in_matrix InMat, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::in_vector InVec1,
          detail::in_vector InVec2, detail::out_vector OutVec>
void triangular_matrix_vector_product(InMat A, Triangle t, DiagonalStorage d, InVec1 x, InVec2 y,
                                      OutVec z) {
  detail::trmv(A, t, d, x, z, y);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat,
          detail::triangle Triangle, detail::diagonal_storage DiagonalStorage,
          detail::in_vector InVec, detail::out_vector OutVec>
void triangular_matrix_vector_product(ExecutionPolicy&& exec, InMat A, Triangle t,
                                      DiagonalStorage d, InVec x, OutVec y) {
  (void)exec;
  stdlinalg::triangular_matrix_vector_product(A, t, d, x, y);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat,
          detail::triangle Triangle, detail::diagonal_storage DiagonalStorage,
          detail::inout_vector InOutVec>
void triangular_matrix_vector_product(ExecutionPolicy&& exec, InMat A, Triangle t,
                                      DiagonalStorage d, InOutVec y) {
  (void)exec;
  stdlinalg::triangular_matrix_vector_product(A, t, d, y);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat,
          detail::triangle Triangle, detail::diagonal_storage DiagonalStorage,
          detail::in_vector InVec1, detail::in_vector InVec2, detail::out_vector OutVec>
void triangular_matrix_vector_product(ExecutionPolicy&& exec, InMat A, Triangle t,
                                      DiagonalStorage d, InVec1 x, InVec2 y, OutVec z) {
  (void)exec;
  stdlinalg::triangular_matrix_vector_product(A, t, d, x, y, z);
}

}  // namespace stdlinalg
