template <scalar Scalar, in_matrix InMat, possibly_packed_out_matrix OutMat,
          triangle Triangle>
void symmetric_matrix_rank_k_update(Scalar alpha, InMat A, OutMat C, Triangle t);
template <scalar Scalar, in_matrix InMat1, in_matrix InMat2,
          possibly_packed_out_matrix OutMat, triangle Triangle>
void symmetric_matrix_rank_k_update(Scalar alpha, InMat1 A, InMat2 E, OutMat C, Triangle t);
