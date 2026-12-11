template <class InMat, class InVec, class OutVec>
concept gemv_callable =
    requires(InMat A, InVec x, OutVec y) { stdlinalg::matrix_vector_product(A, x, y); };

using Vector = std::mdspan<double, std::dextents<std::size_t, 1>>;
using Matrix = std::mdspan<double, std::dextents<std::size_t, 2>>;
using ConstVector = std::mdspan<const double, std::dextents<std::size_t, 1>>;

static_assert(gemv_callable<Matrix, Vector, Vector>);
static_assert(!gemv_callable<Vector, Vector, Vector>);       // a vector is not a matrix
static_assert(!gemv_callable<Matrix, Vector, ConstVector>);  // y must be writable
