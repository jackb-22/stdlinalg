// X A = B is A^T X^T = B^T, with the opposite triangle
template <class InMat1, class Triangle, class DiagonalStorage, class InMat2, class OutMat,
          class BinaryDivideOp>
void trsm_right(InMat1 A, Triangle, DiagonalStorage d, InMat2 B, OutMat X, BinaryDivideOp divide) {
  using Opposite = std::conditional_t<std::is_same_v<Triangle, upper_triangle_t>, lower_triangle_t,
                                      upper_triangle_t>;
  detail::trsm<true>(stdlinalg::transposed(A), Opposite{}, d, stdlinalg::transposed(B),
                     stdlinalg::transposed(X), divide);
}
