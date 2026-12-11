std::vector<std::complex<double>> zs{{1, 2}, {3, -4}};
std::mdspan z(zs.data(), 2);
auto zc = conjugated(z);
std::println("{} {}", zc[0].imag(), zc[1].imag());
std::println("{}", std::is_same_v<decltype(conjugated(zc)), decltype(z)>);
