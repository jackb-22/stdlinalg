std::vector<double> xs{1, -7, 7, 2}, none;
std::println("{}", vector_idx_abs_max(std::mdspan(xs.data(), 4)));
std::println("{}", vector_idx_abs_max(std::mdspan(none.data(), 0)) == SIZE_MAX);
