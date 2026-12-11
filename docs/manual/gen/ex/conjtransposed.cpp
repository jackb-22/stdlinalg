using C = std::complex<double>;
std::vector<C> a{{1, 1}, {2, 0}, {3, 0}, {4, -1}};  // A = [1+i 2; 3 4-i]
auto Ah = conjugate_transposed(std::mdspan(a.data(), 2, 2));
std::println("{} {}", Ah[0, 1].real(), Ah[1, 1].imag());
