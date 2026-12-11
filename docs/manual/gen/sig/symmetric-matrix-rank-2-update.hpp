template <in_vector InVec1, in_vector InVec2,
          possibly_packed_out_matrix OutMat, triangle Triangle>
void symmetric_matrix_rank_2_update(InVec1 x, InVec2 y, OutMat A, Triangle t);
template <in_vector InVec1, in_vector InVec2, in_matrix InMat,
          possibly_packed_out_matrix OutMat, triangle Triangle>
void symmetric_matrix_rank_2_update(InVec1 x, InVec2 y, InMat E, OutMat A, Triangle t);
