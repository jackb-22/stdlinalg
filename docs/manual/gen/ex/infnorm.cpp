std::vector<double> a{1, -2, 3, 4};  // A = [1 -2; 3 4]
std::println("{}", matrix_inf_norm(std::mdspan(a.data(), 2, 2)));
