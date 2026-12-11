std::vector<double> xs{1, -2, 3};
std::vector<std::complex<double>> zs{{3, -4}};
std::println("{}", vector_abs_sum(std::mdspan(xs.data(), 3)));
std::println("{}", vector_abs_sum(std::mdspan(zs.data(), 1), 0.0));  // |3| + |-4|
