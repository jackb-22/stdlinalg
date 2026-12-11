template <in_vector InVec1, in_vector InVec2, out_matrix OutMat>
void matrix_rank_1_update_c(InVec1 x, InVec2 y, OutMat A);
template <in_vector InVec1, in_vector InVec2, in_matrix InMat,
          out_matrix OutMat>
void matrix_rank_1_update_c(InVec1 x, InVec2 y, InMat E, OutMat A);
