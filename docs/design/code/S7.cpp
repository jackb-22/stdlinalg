std::array<double, 6> a{1, 2, 3,   // row 0
                        4, 5, 6};  // row 1
std::array<double, 2> xs{1, 1};
std::array<double, 3> ys{};
std::mdspan A(a.data(), 2, 3);
std::mdspan x(xs.data(), 2), y(ys.data(), 3);

// y = 2 A^T x: a layout view inside an accessor view; nothing is copied
stdlinalg::matrix_vector_product(stdlinalg::scaled(2.0, stdlinalg::transposed(A)), x, y);
// y == (10, 14, 18)
