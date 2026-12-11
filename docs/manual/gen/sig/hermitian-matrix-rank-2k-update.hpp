template <in_matrix InMat1, in_matrix InMat2,
          possibly_packed_out_matrix OutMat, triangle Triangle>
void hermitian_matrix_rank_2k_update(InMat1 A, InMat2 B, OutMat C, Triangle t);
template <in_matrix InMat1, in_matrix InMat2, in_matrix InMat3,
          possibly_packed_out_matrix OutMat, triangle Triangle>
void hermitian_matrix_rank_2k_update(InMat1 A, InMat2 B, InMat3 E, OutMat C, Triangle t);
