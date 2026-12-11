template <in_matrix InMat, in_vector InVec, out_vector OutVec>
void matrix_vector_product(InMat A, InVec x, OutVec y);
template <in_matrix InMat, in_vector InVec1, in_vector InVec2,
          out_vector OutVec>
void matrix_vector_product(InMat A, InVec1 x, InVec2 y, OutVec z);
