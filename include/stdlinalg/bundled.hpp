#pragma once

// Tags, layouts and in-place transformations
#include <stdlinalg/conjugate_transposed.hpp>
#include <stdlinalg/conjugated.hpp>
#include <stdlinalg/layout_blas_packed.hpp>
#include <stdlinalg/scaled.hpp>
#include <stdlinalg/tags.hpp>
#include <stdlinalg/transposed.hpp>

// BLAS 1
#include <stdlinalg/blas1/add.hpp>
#include <stdlinalg/blas1/copy.hpp>
#include <stdlinalg/blas1/dot.hpp>
#include <stdlinalg/blas1/givens.hpp>
#include <stdlinalg/blas1/matrix_frob_norm.hpp>
#include <stdlinalg/blas1/matrix_inf_norm.hpp>
#include <stdlinalg/blas1/matrix_one_norm.hpp>
#include <stdlinalg/blas1/scale.hpp>
#include <stdlinalg/blas1/swap_elements.hpp>
#include <stdlinalg/blas1/vector_abs_sum.hpp>
#include <stdlinalg/blas1/vector_idx_abs_max.hpp>
#include <stdlinalg/blas1/vector_two_norm.hpp>

// BLAS 2
#include <stdlinalg/blas2/hermitian_matrix_vector_product.hpp>
#include <stdlinalg/blas2/matrix_vector_product.hpp>
#include <stdlinalg/blas2/rank_1_update.hpp>
#include <stdlinalg/blas2/symmetric_hermitian_rank_1_update.hpp>
#include <stdlinalg/blas2/symmetric_hermitian_rank_2_update.hpp>
#include <stdlinalg/blas2/symmetric_matrix_vector_product.hpp>
#include <stdlinalg/blas2/triangular_matrix_vector_product.hpp>
#include <stdlinalg/blas2/triangular_matrix_vector_solve.hpp>

// BLAS 3 (stretch)
#include <stdlinalg/blas3/matrix_product.hpp>
#include <stdlinalg/blas3/symmetric_hermitian_matrix_product.hpp>
#include <stdlinalg/blas3/symmetric_hermitian_rank_2k_update.hpp>
#include <stdlinalg/blas3/symmetric_hermitian_rank_k_update.hpp>
#include <stdlinalg/blas3/triangular_matrix_matrix_solve.hpp>
#include <stdlinalg/blas3/triangular_matrix_product.hpp>
