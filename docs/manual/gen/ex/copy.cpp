std::vector<double> a{1, 2, 3, 4, 5, 6}, b(6);
std::mdspan A(a.data(), 2, 3), B(b.data(), 3, 2);
copy(transposed(A), B);  // B = A^T
std::println("{}", b);
