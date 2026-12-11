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

// z += A x, reading each element off the diagonal once and using it twice
template <class InMat, class Triangle, class InVec, class OutVec>
void symv(InMat A, Triangle, InVec x, OutVec z) {
  using I = typename InMat::index_type;
  constexpr bool lower = std::is_same_v<Triangle, lower_triangle_t>;
  if constexpr (std::is_same_v<typename InMat::layout_type, std::layout_left>) {
    // The same matrix, stored by rows in the other triangle
    detail::symv(stdlinalg::transposed(A),
                 std::conditional_t<lower, upper_triangle_t, lower_triangle_t>{}, x, z);
  } else {
    const I n = A.extent(0);
    for (I i = 0; i < n; i++) {
      const typename InVec::value_type xi = x[i];
      typename OutVec::value_type sum{};
      sum += A[i, i] * xi;
      for (I j = lower ? I(0) : I(i + 1); j < (lower ? i : n); j++) {
        const typename InMat::value_type a = A[i, j];
        sum += a * x[j];
        z[j] += a * xi;
      }
      z[i] += sum;
    }
  }
}

}  // namespace detail

// [linalg.algs.blas2.symv]
// Overwriting symmetric matrix-vector product y = A x (BLAS xSYMV, xSPMV).
template <detail::in_matrix InMat, detail::triangle Triangle, detail::in_vector InVec,
          detail::out_vector OutVec>
void symmetric_matrix_vector_product(InMat A, Triangle t, InVec x, OutVec y) {
  static_assert(detail::packed_triangle_is<typename InMat::layout_type, Triangle>);
  static_assert(detail::compatible_static_extents<InMat, InMat>(0, 1));
  static_assert(detail::possibly_multipliable<InMat, InVec, OutVec>());
  STDLINALG_PRECONDITION(std::cmp_equal(A.extent(0), A.extent(1)) && detail::multipliable(A, x, y));
  for (typename OutVec::index_type i = 0; i < y.extent(0); i++) {
    y[i] = typename OutVec::value_type{};
  }
  detail::symv(A, t, x, y);
}

// Updating symmetric matrix-vector product z = y + A x; z may alias y.
template <detail::in_matrix InMat, detail::triangle Triangle, detail::in_vector InVec1,
          detail::in_vector InVec2, detail::out_vector OutVec>
void symmetric_matrix_vector_product(InMat A, Triangle t, InVec1 x, InVec2 y, OutVec z) {
  static_assert(detail::packed_triangle_is<typename InMat::layout_type, Triangle>);
  static_assert(detail::compatible_static_extents<InMat, InMat>(0, 1));
  static_assert(detail::possibly_multipliable<InMat, InVec1, InVec2>());
  static_assert(detail::possibly_addable<InVec2, InVec2, OutVec>());
  STDLINALG_PRECONDITION(std::cmp_equal(A.extent(0), A.extent(1)) &&
                         detail::multipliable(A, x, y) && detail::addable(y, y, z));
  for (typename OutVec::index_type i = 0; i < z.extent(0); i++) {
    z[i] = y[i];
  }
  detail::symv(A, t, x, z);
}

}  // namespace stdlinalg
