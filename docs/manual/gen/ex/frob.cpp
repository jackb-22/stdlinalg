std::vector<double> a{1, 2, 2, 4};
std::println("{}", matrix_frob_norm(std::mdspan(a.data(), 2, 2)));
