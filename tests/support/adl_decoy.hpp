#pragma once

#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <cstddef>
#include <functional>

namespace user {

template <class T>
struct acc {
  using offset_policy = acc;
  using element_type = T;
  using reference = T&;
  using data_handle_type = T*;

  constexpr acc() noexcept = default;

  template <class U>
    requires std::is_convertible_v<U (*)[], T (*)[]>
  constexpr acc(acc<U>) noexcept {}

  constexpr reference access(data_handle_type p, std::size_t i) const noexcept { return p[i]; }
  constexpr data_handle_type offset(data_handle_type p, std::size_t i) const noexcept {
    return p + i;
  }
};

inline int hijacks = 0;

using VR = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 1>,
                                          stdlinalg::detail::mds::layout_right, acc<double>>;
using MR = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 2>,
                                          stdlinalg::detail::mds::layout_right, acc<double>>;
using ML = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 2>,
                                          stdlinalg::detail::mds::layout_left, acc<double>>;

inline void add(MR x, MR y, MR z) {
  ++hijacks;
  stdlinalg::add(x, y, z);
}

inline void swap_elements(MR x, MR y) {
  ++hijacks;
  stdlinalg::swap_elements(x, y);
}

inline void scale(double alpha, MR x) {
  ++hijacks;
  stdlinalg::scale(alpha, x);
}

inline double vector_abs_sum(VR v, double init) {
  ++hijacks;
  return stdlinalg::vector_abs_sum(v, init);
}

inline double matrix_one_norm(MR a, double init) {
  ++hijacks;
  return stdlinalg::matrix_one_norm(a, init);
}

inline double matrix_inf_norm(MR a, double init) {
  ++hijacks;
  return stdlinalg::matrix_inf_norm(a, init);
}

inline void matrix_rank_1_update(VR x, VR y, MR A) {
  ++hijacks;
  stdlinalg::matrix_rank_1_update(x, y, A);
}

inline auto conjugated(VR y) {
  ++hijacks;
  return stdlinalg::conjugated(y);
}

inline double vector_two_norm(VR v, double init) {
  ++hijacks;
  return stdlinalg::vector_two_norm(v, init);
}

inline auto transposed(ML a) {
  ++hijacks;
  return stdlinalg::transposed(a);
}

inline void triangular_matrix_vector_solve(MR A, stdlinalg::lower_triangle_t t,
                                           stdlinalg::explicit_diagonal_t d, VR b, VR x,
                                           std::divides<void> div) {
  ++hijacks;
  stdlinalg::triangular_matrix_vector_solve(A, t, d, b, x, div);
}

inline void triangular_matrix_vector_solve(MR A, stdlinalg::lower_triangle_t t,
                                           stdlinalg::explicit_diagonal_t d, VR b,
                                           std::divides<void> div) {
  ++hijacks;
  stdlinalg::triangular_matrix_vector_solve(A, t, d, b, div);
}

inline void triangular_matrix_matrix_left_solve(MR A, stdlinalg::lower_triangle_t t,
                                                stdlinalg::explicit_diagonal_t d, MR B, MR X,
                                                std::divides<void> div) {
  ++hijacks;
  stdlinalg::triangular_matrix_matrix_left_solve(A, t, d, B, X, div);
}

inline void triangular_matrix_matrix_left_solve(MR A, stdlinalg::lower_triangle_t t,
                                                stdlinalg::explicit_diagonal_t d, MR B,
                                                std::divides<void> div) {
  ++hijacks;
  stdlinalg::triangular_matrix_matrix_left_solve(A, t, d, B, div);
}

inline void triangular_matrix_matrix_right_solve(MR A, stdlinalg::lower_triangle_t t,
                                                 stdlinalg::explicit_diagonal_t d, MR B, MR X,
                                                 std::divides<void> div) {
  ++hijacks;
  stdlinalg::triangular_matrix_matrix_right_solve(A, t, d, B, X, div);
}

inline void triangular_matrix_matrix_right_solve(MR A, stdlinalg::lower_triangle_t t,
                                                 stdlinalg::explicit_diagonal_t d, MR B,
                                                 std::divides<void> div) {
  ++hijacks;
  stdlinalg::triangular_matrix_matrix_right_solve(A, t, d, B, div);
}

}  // namespace user
