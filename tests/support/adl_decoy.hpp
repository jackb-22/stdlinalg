#pragma once

#include <stdlinalg.hpp>

#include <cstddef>
#include <functional>
#include <mdspan>

namespace user {

// Passed by make_view below. acc has no default constructor, so a view can only be built from an
// explicit accessor, and View(p, 2, 2), which MSVC miscompiles (see make_view), does not compile.
struct acc_tag {
  explicit acc_tag() = default;
};

template <class T>
struct acc {
  using offset_policy = acc;
  using element_type = T;
  using reference = T&;
  using data_handle_type = T*;

  constexpr explicit acc(acc_tag) noexcept {}

  template <class U>
    requires std::is_convertible_v<U (*)[], T (*)[]>
  constexpr acc(acc<U>) noexcept {}

  constexpr reference access(data_handle_type p, std::size_t i) const noexcept { return p[i]; }
  constexpr data_handle_type offset(data_handle_type p, std::size_t i) const noexcept {
    return p + i;
  }
};

inline int hijacks = 0;

using VR = std::mdspan<double, std::dextents<int, 1>, std::layout_right, acc<double>>;
using MR = std::mdspan<double, std::dextents<int, 2>, std::layout_right, acc<double>>;
using ML = std::mdspan<double, std::dextents<int, 2>, std::layout_left, acc<double>>;

// Builds a view from an explicit accessor. MSVC 19.52's <mdspan> stores the empty acc with
// [[msvc::no_unique_address]], and in some translation units the constructors that create the
// accessor themselves, such as View(p, 2, 2), write a byte over the start of the mapping: an
// extent of 258 reads back as 256, and one of 2 as 0, so the algorithm silently does nothing.
// The (pointer, mapping, accessor) constructor is not affected. Use this for every user:: view.
template <class View, class... Extents>
View make_view(typename View::data_handle_type p, Extents... e) {
  return View(p, typename View::mapping_type(typename View::extents_type(e...)),
              typename View::accessor_type(acc_tag{}));
}

inline void add(MR x, MR y, MR z) {
  ++hijacks;
  stdlinalg::add(x, y, z);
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

inline void matrix_rank_1_update(VR x, VR y, MR A) {
  ++hijacks;
  stdlinalg::matrix_rank_1_update(x, y, A);
}

inline auto conjugated(VR y) {
  ++hijacks;
  return stdlinalg::conjugated(y);
}

}  // namespace user
