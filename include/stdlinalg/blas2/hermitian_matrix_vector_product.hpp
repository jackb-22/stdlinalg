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

// z = y + A x, or z = A x without y, for Hermitian A stored in triangle t ([linalg.general]):
// A[i, i] reads as real-if-needed(A[i, i]) and A[i, j] outside t as conj-if-needed(A[j, i]), so
// only t is ever accessed. Row i of z depends only on y[i], so z may alias y.
template <class InMat, class Triangle, class InVec, class OutVec, class... Y>
void hemv(InMat A, Triangle, InVec x, OutVec z, Y... y) {
  static_assert(packed_triangle_is<typename InMat::layout_type, Triangle>);
  static_assert(compatible_static_extents<InMat, InMat>(0, 1));
  using I = typename InMat::index_type;
  constexpr bool lower = std::is_same_v<Triangle, lower_triangle_t>;
  for (I i = 0; i < A.extent(0); i++) {
    typename OutVec::value_type s{};
    ((s = y[i]), ...);
    s += real_if_needed(stdlinalg::detail::at(A, i, i)) * x[i];
    for (I j = 0; j < A.extent(1); j++) {
      if (j != i) {
        if (lower == (j < i)) {
          s += stdlinalg::detail::at(A, i, j) * x[j];
        } else {
          s += conj_if_needed(stdlinalg::detail::at(A, j, i)) * x[j];
        }
      }
    }
    z[i] = s;
  }
}

}  // namespace detail

// [linalg.algs.blas2.hemv]
// Overwriting Hermitian matrix-vector product y = A x (BLAS xHEMV, xHPMV).
template <detail::in_matrix InMat, detail::triangle Triangle, detail::in_vector InVec,
          detail::out_vector OutVec>
void hermitian_matrix_vector_product(InMat A, Triangle t, InVec x, OutVec y) {
  static_assert(detail::possibly_multipliable<InMat, InVec, OutVec>());
  STDLINALG_PRECONDITION(std::cmp_equal(A.extent(0), A.extent(1)) && detail::multipliable(A, x, y));
  detail::hemv(A, t, x, y);
}

// Updating Hermitian matrix-vector product z = y + A x; z may alias y.
template <detail::in_matrix InMat, detail::triangle Triangle, detail::in_vector InVec1,
          detail::in_vector InVec2, detail::out_vector OutVec>
void hermitian_matrix_vector_product(InMat A, Triangle t, InVec1 x, InVec2 y, OutVec z) {
  static_assert(detail::possibly_multipliable<InMat, InVec1, InVec2>());
  static_assert(detail::possibly_addable<InVec2, InVec2, OutVec>());
  STDLINALG_PRECONDITION(std::cmp_equal(A.extent(0), A.extent(1)) &&
                         detail::multipliable(A, x, y) && detail::addable(y, y, z));
  detail::hemv(A, t, x, z, y);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat,
          detail::triangle Triangle, detail::in_vector InVec, detail::out_vector OutVec>
void hermitian_matrix_vector_product(ExecutionPolicy&& exec, InMat A, Triangle t, InVec x,
                                     OutVec y) {
  (void)exec;
  stdlinalg::hermitian_matrix_vector_product(A, t, x, y);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat,
          detail::triangle Triangle, detail::in_vector InVec1, detail::in_vector InVec2,
          detail::out_vector OutVec>
void hermitian_matrix_vector_product(ExecutionPolicy&& exec, InMat A, Triangle t, InVec1 x,
                                     InVec2 y, OutVec z) {
  (void)exec;
  stdlinalg::hermitian_matrix_vector_product(A, t, x, y, z);
}

}  // namespace stdlinalg
