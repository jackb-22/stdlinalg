// A is upper triangular; X_want is the answer the solve must recover.
std::array<double, 9> a{2, 1, 3,      // row 0
                        0, 4, 5,      // row 1
                        0, 0, 8};     // row 2
std::array<double, 6> want{1, 2, 3,   // row 0
                           4, 5, 6};  // row 1
std::array<double, 6> b{}, x{};
std::mdspan A(a.data(), 3, 3);
std::mdspan X_want(want.data(), 2, 3), B(b.data(), 2, 3), X(x.data(), 2, 3);

stdlinalg::matrix_product(X_want, A, B);  // B = X_want A
stdlinalg::triangular_matrix_matrix_right_solve(A, stdlinalg::upper_triangle,
                                                stdlinalg::explicit_diagonal, B, X);
// X == X_want, exactly
