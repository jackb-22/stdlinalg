template <in_matrix InMat, triangle Triangle,
          diagonal_storage DiagonalStorage, inout_matrix InOutMat>
void triangular_matrix_left_product(InMat A, Triangle t, DiagonalStorage d, InOutMat C);
