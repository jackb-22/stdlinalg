std::vector<double> a{1, 2, 3, 4};
scale(10.0, std::mdspan(a.data(), 2, 2));
std::println("{}", a);
