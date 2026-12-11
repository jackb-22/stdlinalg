std::vector<double> xs{1, 2}, ys{3, 4};
swap_elements(std::mdspan(xs.data(), 2), std::mdspan(ys.data(), 2));
std::println("{} {}", xs, ys);
