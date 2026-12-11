template <in_matrix InMat, triangle Triangle,
          diagonal_storage DiagonalStorage, in_vector InVec,
          out_vector OutVec, class BinaryDivideOp>
void triangular_matrix_vector_solve(InMat A, Triangle t, DiagonalStorage d, InVec b, OutVec x,
                                    BinaryDivideOp divide);
template <in_matrix InMat, triangle Triangle,
          diagonal_storage DiagonalStorage, in_vector InVec,
          out_vector OutVec>
void triangular_matrix_vector_solve(InMat A, Triangle t, DiagonalStorage d, InVec b, OutVec x);
template <in_matrix InMat, triangle Triangle,
          diagonal_storage DiagonalStorage, inout_vector InOutVec,
          class BinaryDivideOp>
  requires(!is_mdspan<BinaryDivideOp>)
void triangular_matrix_vector_solve(InMat A, Triangle t, DiagonalStorage d, InOutVec b,
                                    BinaryDivideOp divide);
template <in_matrix InMat, triangle Triangle,
          diagonal_storage DiagonalStorage, inout_vector InOutVec>
void triangular_matrix_vector_solve(InMat A, Triangle t, DiagonalStorage d, InOutVec b);
