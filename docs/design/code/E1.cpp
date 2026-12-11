template <detail::in_matrix InMat, detail::in_vector InVec, detail::out_vector OutVec>
void matrix_vector_product(InMat A, InVec x, OutVec y) {
  static_assert(detail::possibly_multipliable<InMat, InVec, OutVec>());
  STDLINALG_PRECONDITION(detail::multipliable(A, x, y));
  detail::gemv(A, x, y);
}
