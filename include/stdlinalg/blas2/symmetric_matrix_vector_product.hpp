#pragma once

#include <stdlinalg/detail/execution.hpp>
#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/macros.hpp>
#include <stdlinalg/detail/structured.hpp>
#include <stdlinalg/detail/triangular.hpp>

#include <type_traits>
#include <utility>

namespace stdlinalg {

namespace detail {

// z = y + A x, or z = A x without y, for symmetric A stored in triangle t ([linalg.general]).
// Row i of z depends only on y[i], so z may alias y.
template <class InMat, class Triangle, class InVec, class OutVec, class... Y>
void symv(InMat A, Triangle, InVec x, OutVec z, Y... y) {
  static_assert(packed_triangle_is<typename InMat::layout_type, Triangle>);
  static_assert(compatible_static_extents<InMat, InMat>(0, 1));
  using I = typename InMat::index_type;
  I n = A.extent(0);
  for (I i = 0; i < n; i++) {
    typename OutVec::value_type s{};
    ((s = y[i]), ...);
    s += detail::diag_at<structure::symmetric>(A, i) * x[i];
    for (I j = 0; j < n; j++) {
      if (j != i) {
        s += detail::offdiag_at<structure::symmetric, Triangle>(A, i, j) * x[j];
      }
    }
    z[i] = s;
  }
}

}  // namespace detail

// [linalg.algs.blas2.symv]
template <detail::in_matrix InMat, detail::triangle Triangle, detail::in_vector InVec,
          detail::out_vector OutVec>
void symmetric_matrix_vector_product(InMat A, Triangle t, InVec x, OutVec y) {
  static_assert(detail::possibly_multipliable<InMat, InVec, OutVec>());
  STDLINALG_PRECONDITION(std::cmp_equal(A.extent(0), A.extent(1)) && detail::multipliable(A, x, y));
  detail::symv(A, t, x, y);
}

template <detail::in_matrix InMat, detail::triangle Triangle, detail::in_vector InVec1,
          detail::in_vector InVec2, detail::out_vector OutVec>
void symmetric_matrix_vector_product(InMat A, Triangle t, InVec1 x, InVec2 y, OutVec z) {
  static_assert(detail::possibly_multipliable<InMat, InVec1, InVec2>());
  static_assert(detail::possibly_addable<InVec2, InVec2, OutVec>());
  STDLINALG_PRECONDITION(std::cmp_equal(A.extent(0), A.extent(1)) &&
                         detail::multipliable(A, x, y) && detail::addable(y, y, z));
  detail::symv(A, t, x, z, y);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat,
          detail::triangle Triangle, detail::in_vector InVec, detail::out_vector OutVec>
void symmetric_matrix_vector_product(ExecutionPolicy&& exec, InMat A, Triangle t, InVec x,
                                     OutVec y) {
  (void)exec;
  stdlinalg::symmetric_matrix_vector_product(A, t, x, y);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat,
          detail::triangle Triangle, detail::in_vector InVec1, detail::in_vector InVec2,
          detail::out_vector OutVec>
void symmetric_matrix_vector_product(ExecutionPolicy&& exec, InMat A, Triangle t, InVec1 x,
                                     InVec2 y, OutVec z) {
  (void)exec;
  stdlinalg::symmetric_matrix_vector_product(A, t, x, y, z);
}

}  // namespace stdlinalg
