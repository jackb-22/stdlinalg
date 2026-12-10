#pragma once

#include <stdlinalg/blas1/matrix_one_norm.hpp>
#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/transposed.hpp>

#include <type_traits>
#include <utility>

namespace stdlinalg {

// [linalg.algs.blas1.matinfnorm]
// init + the infinity norm of A, which is the largest of its rows' sums of |A[i, j]|. The rows of
// A are the columns of its transpose, so this is the one norm of transposed(A), which is a view:
// nothing is copied. matrix_one_norm also has the same Mandates.
template <detail::in_matrix InMat, detail::scalar Scalar>
Scalar matrix_inf_norm(InMat A, Scalar init) {
  return stdlinalg::matrix_one_norm(stdlinalg::transposed(A), init);
}

// Infinity norm with result type decltype(abs-if-needed(A[i, j])).
template <detail::in_matrix InMat>
auto matrix_inf_norm(InMat A) {
  using Abs = std::remove_cvref_t<decltype(detail::abs_if_needed(
      std::declval<typename InMat::value_type>()))>;
  return stdlinalg::matrix_inf_norm(A, Abs{});
}

}  // namespace stdlinalg
