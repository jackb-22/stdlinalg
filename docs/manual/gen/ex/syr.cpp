std::vector<double> xs{1, 2}, a(4);
// A = 2 x x^T, upper triangle only
symmetric_matrix_rank_1_update(2.0, std::mdspan(xs.data(), 2),
                               std::mdspan(a.data(), 2, 2), upper_triangle);
std::println("{}", a);
