template <in_matrix InMat1, triangle Triangle,
          diagonal_storage DiagonalStorage, in_matrix InMat2,
          out_matrix OutMat>
void triangular_matrix_product(InMat1 A, Triangle t, DiagonalStorage d, InMat2 B, OutMat C);
template <in_matrix InMat1, in_matrix InMat2, triangle Triangle,
          diagonal_storage DiagonalStorage, out_matrix OutMat>
void triangular_matrix_product(InMat1 A, InMat2 B, Triangle t, DiagonalStorage d, OutMat C);
template <in_matrix InMat1, triangle Triangle,
          diagonal_storage DiagonalStorage, in_matrix InMat2,
          in_matrix InMat3, out_matrix OutMat>
void triangular_matrix_product(InMat1 A, Triangle t, DiagonalStorage d, InMat2 B, InMat3 E,
                               OutMat C);
template <in_matrix InMat1, in_matrix InMat2, triangle Triangle,
          diagonal_storage DiagonalStorage, in_matrix InMat3,
          out_matrix OutMat>
void triangular_matrix_product(InMat1 A, InMat2 B, Triangle t, DiagonalStorage d, InMat3 E,
                               OutMat C);
