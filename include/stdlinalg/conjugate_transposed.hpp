#pragma once

#include <stdlinalg/conjugated.hpp>
#include <stdlinalg/transposed.hpp>

#include <mdspan>

namespace stdlinalg {

// [linalg.conjtransposed]
// Conjugate transpose view of a matrix, combining transposed and conjugated.
template <class ElementType, class Extents, class Layout, class Accessor>
constexpr auto conjugate_transposed(std::mdspan<ElementType, Extents, Layout, Accessor> a) {
  return stdlinalg::conjugated(stdlinalg::transposed(a));
}

}  // namespace stdlinalg
