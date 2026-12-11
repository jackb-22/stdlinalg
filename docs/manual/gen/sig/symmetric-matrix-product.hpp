template <in_matrix InMat1, triangle Triangle, in_matrix InMat2,
          out_matrix OutMat>
void symmetric_matrix_product(InMat1 A, Triangle t, InMat2 B, OutMat C);
template <in_matrix InMat1, in_matrix InMat2, triangle Triangle,
          out_matrix OutMat>
void symmetric_matrix_product(InMat1 A, InMat2 B, Triangle t, OutMat C);
template <in_matrix InMat1, triangle Triangle, in_matrix InMat2,
          in_matrix InMat3, out_matrix OutMat>
void symmetric_matrix_product(InMat1 A, Triangle t, InMat2 B, InMat3 E, OutMat C);
template <in_matrix InMat1, in_matrix InMat2, triangle Triangle,
          in_matrix InMat3, out_matrix OutMat>
void symmetric_matrix_product(InMat1 A, InMat2 B, Triangle t, InMat3 E, OutMat C);
