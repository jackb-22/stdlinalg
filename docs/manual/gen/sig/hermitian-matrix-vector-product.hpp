template <in_matrix InMat, triangle Triangle, in_vector InVec,
          out_vector OutVec>
void hermitian_matrix_vector_product(InMat A, Triangle t, InVec x, OutVec y);
template <in_matrix InMat, triangle Triangle, in_vector InVec1,
          in_vector InVec2, out_vector OutVec>
void hermitian_matrix_vector_product(InMat A, Triangle t, InVec1 x, InVec2 y, OutVec z);
