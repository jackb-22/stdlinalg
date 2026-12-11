std::vector<double> a{1, 2, 3, 4, 5, 6};
std::mdspan A(a.data(), 2, 3);  // [1 2 3; 4 5 6], row-major
auto At = transposed(A);        // 3 x 2, column-major, the same elements
std::println("{}x{} {} {}", At.extent(0), At.extent(1), At[2, 0],
             At.data_handle() == a.data());
std::println("{}", std::is_same_v<decltype(At)::layout_type, std::layout_left>);
