auto [c, s, r] = setup_givens_rotation(3.0, 4.0);
std::println("{} {} {}", c, s, r);
auto g = setup_givens_rotation(-3.0, 4.0);  // r takes the sign of a
std::println("{} {} {}", g.c, g.s, g.r);
