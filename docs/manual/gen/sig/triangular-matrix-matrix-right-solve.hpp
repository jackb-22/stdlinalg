template <in_matrix InMat1, triangle Triangle,
          diagonal_storage DiagonalStorage, in_matrix InMat2,
          out_matrix OutMat, class BinaryDivideOp>
void triangular_matrix_matrix_right_solve(InMat1 A, Triangle t, DiagonalStorage d, InMat2 B,
                                          OutMat X, BinaryDivideOp divide);
template <in_matrix InMat1, triangle Triangle,
          diagonal_storage DiagonalStorage, in_matrix InMat2,
          out_matrix OutMat>
void triangular_matrix_matrix_right_solve(InMat1 A, Triangle t, DiagonalStorage d, InMat2 B,
                                          OutMat X);
template <in_matrix InMat, triangle Triangle,
          diagonal_storage DiagonalStorage, inout_matrix InOutMat,
          class BinaryDivideOp>
  requires(!is_mdspan<BinaryDivideOp>)
void triangular_matrix_matrix_right_solve(InMat A, Triangle t, DiagonalStorage d, InOutMat B,
                                          BinaryDivideOp divide);
template <in_matrix InMat, triangle Triangle,
          diagonal_storage DiagonalStorage, inout_matrix InOutMat>
void triangular_matrix_matrix_right_solve(InMat A, Triangle t, DiagonalStorage d, InOutMat B);
