std::vector<double> xs{1, 0}, ys{0, 1}, a(4);
// A = x y^T + y x^T, lower triangle only
symmetric_matrix_rank_2_update(std::mdspan(xs.data(), 2), std::mdspan(ys.data(), 2),
                               std::mdspan(a.data(), 2, 2), lower_triangle);
std::println("{}", a);
