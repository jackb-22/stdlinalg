template <scalar Scalar, in_vector InVec, possibly_packed_out_matrix OutMat,
          triangle Triangle>
void hermitian_matrix_rank_1_update(Scalar alpha, InVec x, OutMat A, Triangle t);
template <scalar Scalar, in_vector InVec, in_matrix InMat,
          possibly_packed_out_matrix OutMat, triangle Triangle>
void hermitian_matrix_rank_1_update(Scalar alpha, InVec x, InMat E, OutMat A, Triangle t);
