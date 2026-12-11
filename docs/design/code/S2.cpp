std::array<double, 6> a{1, 2, 3,   // row 0
                        4, 5, 6};  // row 1
std::array<double, 3> xs{1, 1, 1};
std::array<double, 2> ys{};
std::mdspan A(a.data(), 2, 3);
std::mdspan x(xs.data(), 3), y(ys.data(), 2);

stdlinalg::matrix_vector_product(A, x, y);  // y = A x = (6, 15)
