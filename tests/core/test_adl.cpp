#include <stdlinalg.hpp>

#include <mdspan>
#include <vector>

#include <gtest/gtest.h>

#include "support/adl_decoy.hpp"

namespace {

TEST(Adl, AddLayoutLeft) {
  user::hijacks = 0;
  std::vector<double> a{1, 2, 3, 4}, b{10, 20, 30, 40}, c(4, 0.0);
  auto A = user::make_view<user::ML>(a.data(), 2, 2), B = user::make_view<user::ML>(b.data(), 2, 2),
       C = user::make_view<user::ML>(c.data(), 2, 2);
  stdlinalg::add(A, B, C);
  EXPECT_EQ(user::hijacks, 0);
  EXPECT_EQ(c[0], 11.0);
  EXPECT_EQ(c[3], 44.0);
}

TEST(Adl, TwoNormDefaultInit) {
  user::hijacks = 0;
  std::vector<double> a{3, 4};
  auto v = user::make_view<user::VR>(a.data(), 2);
  double r = stdlinalg::vector_two_norm(v);
  EXPECT_EQ(user::hijacks, 0);
  EXPECT_DOUBLE_EQ(r, 5.0);
}

TEST(Adl, TrsvDefaultDivide) {
  user::hijacks = 0;
  std::vector<double> a{2, 0, 1, 3}, b{4, 8}, x(2, 0.0);
  auto A = user::make_view<user::MR>(a.data(), 2, 2);
  auto B = user::make_view<user::VR>(b.data(), 2), X = user::make_view<user::VR>(x.data(), 2);
  stdlinalg::triangular_matrix_vector_solve(A, stdlinalg::lower_triangle,
                                            stdlinalg::explicit_diagonal, B, X);
  EXPECT_EQ(user::hijacks, 0);
  EXPECT_DOUBLE_EQ(x[0], 2.0);
  EXPECT_DOUBLE_EQ(x[1], 2.0);
}

TEST(Adl, TrsmRight) {
  user::hijacks = 0;
  std::vector<double> a{2, 0, 1, 3}, b{2, 5, 4, 11}, x(4, 0.0);
  auto A = user::make_view<user::ML>(a.data(), 2, 2), B = user::make_view<user::ML>(b.data(), 2, 2),
       X = user::make_view<user::ML>(x.data(), 2, 2);
  stdlinalg::triangular_matrix_matrix_right_solve(A, stdlinalg::lower_triangle,
                                                  stdlinalg::explicit_diagonal, B, X);
  EXPECT_EQ(user::hijacks, 0);
  EXPECT_DOUBLE_EQ((X[0, 0]), 1.0);
}

TEST(Adl, InPlaceSolves) {
  user::hijacks = 0;
  std::vector<double> a{2, 0, 1, 3}, b1{4, 8}, b2{4, 8, 6, 12};
  auto A = user::make_view<user::MR>(a.data(), 2, 2),
       B2 = user::make_view<user::MR>(b2.data(), 2, 2);
  auto B1 = user::make_view<user::VR>(b1.data(), 2);
  stdlinalg::triangular_matrix_vector_solve(A, stdlinalg::lower_triangle,
                                            stdlinalg::explicit_diagonal, B1);
  stdlinalg::triangular_matrix_matrix_left_solve(A, stdlinalg::lower_triangle,
                                                 stdlinalg::explicit_diagonal, B2);
  stdlinalg::triangular_matrix_matrix_right_solve(A, stdlinalg::lower_triangle,
                                                  stdlinalg::explicit_diagonal, B2);
  EXPECT_EQ(user::hijacks, 0);
}

}  // namespace
