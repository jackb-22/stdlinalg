// SPDX-License-Identifier: MIT
//
// stdlinalg: an implementation of C++26 <linalg> ([linalg]) on top of std::mdspan.
//
// Everything lives in namespace `linalg` and mirrors `std::linalg` name-for-name, so
// `linalg::dot(x, y)` here is `std::linalg::dot(x, y)` in the standard.

#pragma once

// Tags, layouts and in-place transformations
#include <linalg/conjugate_transposed.hpp>
#include <linalg/conjugated.hpp>
#include <linalg/layout_blas_packed.hpp>
#include <linalg/scaled.hpp>
#include <linalg/tags.hpp>
#include <linalg/transposed.hpp>

// BLAS 1
#include <linalg/blas1/add.hpp>
#include <linalg/blas1/copy.hpp>
#include <linalg/blas1/dot.hpp>
#include <linalg/blas1/givens.hpp>
#include <linalg/blas1/matrix_frob_norm.hpp>
#include <linalg/blas1/matrix_inf_norm.hpp>
#include <linalg/blas1/matrix_one_norm.hpp>
#include <linalg/blas1/scale.hpp>
#include <linalg/blas1/swap_elements.hpp>
#include <linalg/blas1/vector_abs_sum.hpp>
#include <linalg/blas1/vector_idx_abs_max.hpp>
#include <linalg/blas1/vector_two_norm.hpp>

// BLAS 2
#include <linalg/blas2/hermitian_matrix_vector_product.hpp>
#include <linalg/blas2/matrix_vector_product.hpp>
#include <linalg/blas2/rank_1_update.hpp>
#include <linalg/blas2/symmetric_hermitian_rank_1_update.hpp>
#include <linalg/blas2/symmetric_hermitian_rank_2_update.hpp>
#include <linalg/blas2/symmetric_matrix_vector_product.hpp>
#include <linalg/blas2/triangular_matrix_vector_product.hpp>
#include <linalg/blas2/triangular_matrix_vector_solve.hpp>

// BLAS 3 (stretch)
#include <linalg/blas3/matrix_product.hpp>
#include <linalg/blas3/symmetric_hermitian_matrix_product.hpp>
#include <linalg/blas3/symmetric_hermitian_rank_2k_update.hpp>
#include <linalg/blas3/symmetric_hermitian_rank_k_update.hpp>
#include <linalg/blas3/triangular_matrix_matrix_solve.hpp>
#include <linalg/blas3/triangular_matrix_product.hpp>
