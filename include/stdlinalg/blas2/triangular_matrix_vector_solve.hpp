#pragma once

#include <stdlinalg/detail/execution.hpp>
#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/macros.hpp>
#include <stdlinalg/detail/mdspan.hpp>
#include <stdlinalg/detail/triangular.hpp>

#include <functional>
#include <type_traits>
#include <utility>

namespace stdlinalg {

namespace detail {

// Solves A x = b by substitution, reading b(i) and writing x(i); x may alias b.
// Right solves pass transposed views and keep the x * A product order.
// Column-major A is walked by columns to keep reads contiguous.
template <class T, bool Right = false, class InMat, class Triangle, class DiagonalStorage, class B,
          class X, class BinaryDivideOp>
void trsv(InMat A, Triangle, DiagonalStorage, B b, X x, BinaryDivideOp divide) {
  using I = typename InMat::index_type;
  constexpr bool lower = std::is_same_v<Triangle, lower_triangle_t>;
  constexpr bool unit = std::is_same_v<DiagonalStorage, implicit_unit_diagonal_t>;
  auto term = [&](I i, I j) {
    if constexpr (Right) {
      return x(j) * stdlinalg::detail::at(A, i, j);
    } else {
      return stdlinalg::detail::at(A, i, j) * x(j);
    }
  };
  I n = A.extent(0);
  if constexpr (std::is_same_v<typename InMat::layout_type, stdlinalg::detail::mds::layout_left>) {
    for (I i = 0; i < n; i++) {
      x(i) = b(i);
    }
    for (I k = 0; k < n; k++) {
      I j = lower ? k : I(n - 1 - k);
      if constexpr (!unit) {
        x(j) = divide(x(j), stdlinalg::detail::at(A, j, j));
      }
      for (I i = lower ? j + 1 : 0; i < (lower ? n : j); i++) {
        x(i) -= term(i, j);
      }
    }
  } else {
    for (I k = 0; k < n; k++) {
      I i = lower ? k : I(n - 1 - k);
      T s = b(i);
      for (I j = lower ? 0 : i + 1; j < (lower ? i : n); j++) {
        s -= term(i, j);
      }
      if constexpr (unit) {
        x(i) = s;
      } else {
        x(i) = divide(s, stdlinalg::detail::at(A, i, i));
      }
    }
  }
}

template <class InMat, class Triangle, class InVec, class OutVec>
void check_trsv([[maybe_unused]] const InMat& A, [[maybe_unused]] const InVec& b,
                [[maybe_unused]] const OutVec& x) {
  static_assert(packed_triangle_is<typename InMat::layout_type, Triangle>);
  static_assert(compatible_static_extents<InMat, InMat>(0, 1));
  static_assert(compatible_static_extents<InMat, InVec>(0, 0));
  static_assert(compatible_static_extents<InMat, OutVec>(0, 0));
  STDLINALG_PRECONDITION(std::cmp_equal(A.extent(0), A.extent(1)) &&
                         std::cmp_equal(A.extent(0), b.extent(0)) &&
                         std::cmp_equal(A.extent(0), x.extent(0)));
}

}  // namespace detail

// [linalg.algs.blas2.trsv]
template <detail::in_matrix InMat, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::in_vector InVec,
          detail::out_vector OutVec, class BinaryDivideOp>
void triangular_matrix_vector_solve(InMat A, Triangle t, DiagonalStorage d, InVec b, OutVec x,
                                    BinaryDivideOp divide) {
  detail::check_trsv<InMat, Triangle>(A, b, x);
  using I = typename InMat::index_type;
  detail::trsv<typename OutVec::value_type>(
      A, t, d, [&](I i) { return b[i]; }, [&](I i) -> decltype(auto) { return x[i]; }, divide);
}

template <detail::in_matrix InMat, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::in_vector InVec,
          detail::out_vector OutVec>
void triangular_matrix_vector_solve(InMat A, Triangle t, DiagonalStorage d, InVec b, OutVec x) {
  stdlinalg::triangular_matrix_vector_solve(A, t, d, b, x, std::divides<void>{});
}

template <detail::in_matrix InMat, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::inout_vector InOutVec,
          class BinaryDivideOp>
  requires(!detail::is_mdspan<BinaryDivideOp>)
void triangular_matrix_vector_solve(InMat A, Triangle t, DiagonalStorage d, InOutVec b,
                                    BinaryDivideOp divide) {
  detail::check_trsv<InMat, Triangle>(A, b, b);
  using I = typename InMat::index_type;
  detail::trsv<typename InOutVec::value_type>(
      A, t, d, [&](I i) { return b[i]; }, [&](I i) -> decltype(auto) { return b[i]; }, divide);
}

template <detail::in_matrix InMat, detail::triangle Triangle,
          detail::diagonal_storage DiagonalStorage, detail::inout_vector InOutVec>
void triangular_matrix_vector_solve(InMat A, Triangle t, DiagonalStorage d, InOutVec b) {
  stdlinalg::triangular_matrix_vector_solve(A, t, d, b, std::divides<void>{});
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat,
          detail::triangle Triangle, detail::diagonal_storage DiagonalStorage,
          detail::in_vector InVec, detail::out_vector OutVec, class BinaryDivideOp>
void triangular_matrix_vector_solve(ExecutionPolicy&& exec, InMat A, Triangle t, DiagonalStorage d,
                                    InVec b, OutVec x, BinaryDivideOp divide) {
  (void)exec;
  stdlinalg::triangular_matrix_vector_solve(A, t, d, b, x, divide);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat,
          detail::triangle Triangle, detail::diagonal_storage DiagonalStorage,
          detail::in_vector InVec, detail::out_vector OutVec>
void triangular_matrix_vector_solve(ExecutionPolicy&& exec, InMat A, Triangle t, DiagonalStorage d,
                                    InVec b, OutVec x) {
  stdlinalg::triangular_matrix_vector_solve(std::forward<ExecutionPolicy>(exec), A, t, d, b, x,
                                            std::divides<void>{});
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat,
          detail::triangle Triangle, detail::diagonal_storage DiagonalStorage,
          detail::inout_vector InOutVec, class BinaryDivideOp>
  requires(!detail::is_mdspan<BinaryDivideOp>)
void triangular_matrix_vector_solve(ExecutionPolicy&& exec, InMat A, Triangle t, DiagonalStorage d,
                                    InOutVec b, BinaryDivideOp divide) {
  (void)exec;
  stdlinalg::triangular_matrix_vector_solve(A, t, d, b, divide);
}

template <detail::execution_policy ExecutionPolicy, detail::in_matrix InMat,
          detail::triangle Triangle, detail::diagonal_storage DiagonalStorage,
          detail::inout_vector InOutVec>
void triangular_matrix_vector_solve(ExecutionPolicy&& exec, InMat A, Triangle t, DiagonalStorage d,
                                    InOutVec b) {
  stdlinalg::triangular_matrix_vector_solve(std::forward<ExecutionPolicy>(exec), A, t, d, b,
                                            std::divides<void>{});
}

}  // namespace stdlinalg
