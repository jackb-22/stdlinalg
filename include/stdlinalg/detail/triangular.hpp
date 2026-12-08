#pragma once

#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/tags.hpp>

#include <type_traits>

namespace stdlinalg::detail {

// [linalg.algs.reqs]
template <class T>
concept triangle = std::is_same_v<T, upper_triangle_t> || std::is_same_v<T, lower_triangle_t>;

template <class T>
concept diagonal_storage =
    std::is_same_v<T, implicit_unit_diagonal_t> || std::is_same_v<T, explicit_diagonal_t>;

template <class Layout, class Triangle>
constexpr bool packed_triangle_is = true;

template <class T, class S, class Triangle>
constexpr bool packed_triangle_is<layout_blas_packed<T, S>, Triangle> = std::is_same_v<T, Triangle>;

}  // namespace stdlinalg::detail
