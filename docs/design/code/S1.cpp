std::vector<double> xs{1, 2, 3}, ys{4, 5, 6};
std::mdspan x(xs.data(), 3), y(ys.data(), 3);

double d = stdlinalg::dot(x, y);                  // 32
stdlinalg::add(stdlinalg::scaled(2.0, x), y, y);  // y = 2x + y   (axpy)
