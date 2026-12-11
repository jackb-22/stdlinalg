std::vector<double> a{2, 1, 99, 4}, b{4, 6, 8, 12}, x(4);  // A = [2 1; 0 4]
std::mdspan A(a.data(), 2, 2), B(b.data(), 2, 2), X(x.data(), 2, 2);
// A X = B
triangular_matrix_matrix_left_solve(A, upper_triangle, explicit_diagonal, B, X);
// X A = B, overwriting B with X
triangular_matrix_matrix_right_solve(A, upper_triangle, explicit_diagonal, B);
std::println("{} {}", x, b);
