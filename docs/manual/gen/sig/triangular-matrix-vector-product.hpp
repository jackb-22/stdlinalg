template <in_matrix InMat, triangle Triangle,
          diagonal_storage DiagonalStorage, in_vector InVec,
          out_vector OutVec>
void triangular_matrix_vector_product(InMat A, Triangle t, DiagonalStorage d, InVec x, OutVec y);
template <in_matrix InMat, triangle Triangle,
          diagonal_storage DiagonalStorage, inout_vector InOutVec>
void triangular_matrix_vector_product(InMat A, Triangle t, DiagonalStorage d, InOutVec y);
template <in_matrix InMat, triangle Triangle,
          diagonal_storage DiagonalStorage, in_vector InVec1,
          in_vector InVec2, out_vector OutVec>
void triangular_matrix_vector_product(InMat A, Triangle t, DiagonalStorage d, InVec1 x, InVec2 y,
                                      OutVec z);
