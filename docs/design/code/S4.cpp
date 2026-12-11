std::array<double, 6> a{};
std::mdspan<double, std::dextents<std::size_t, 2>, std::layout_left> A(a.data(), 2, 3);
auto At = stdlinalg::transposed(A);

static_assert(std::is_same_v<decltype(At)::layout_type, std::layout_right>);
static_assert(std::is_same_v<decltype(stdlinalg::transposed(At)), decltype(A)>);
