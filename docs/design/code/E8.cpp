// Column-major A is walked by columns to keep reads contiguous.
template <class InMat, class InVec, class OutVec, class... Y>
void gemv(InMat A, InVec x, OutVec z, Y... y) {
  using I = typename InMat::index_type;
  using T = typename OutVec::value_type;
  if constexpr (std::is_same_v<typename InMat::layout_type, std::layout_left>) {
    for (I i = 0; i < A.extent(0); i++) {
      T s{};
      ((s = y[i]), ...);
      z[i] = s;
    }
    for (I j = 0; j < A.extent(1); j++) {
      typename InVec::value_type xj = x[j];
      for (I i = 0; i < A.extent(0); i++) {
        z[i] += A[i, j] * xj;
      }
    }
  } else {
    for (I i = 0; i < A.extent(0); i++) {
      T s{};
      ((s = y[i]), ...);
      for (I j = 0; j < A.extent(1); j++) {
        s += A[i, j] * x[j];
      }
      z[i] = s;
    }
  }
}
