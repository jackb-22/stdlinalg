#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <complex>
#include <execution>
#include <vector>
#include <version>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

template <class Pol, class M>
concept can_policy_gemm = requires(Pol p, M m) { stdlinalg::matrix_product(p, m, m, m); };

TEST(PolicyBlas3Negative, NonPolicyRejected) {
  using M = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 2>>;
  static_assert(!can_policy_gemm<int, M>);
}

#if defined(__cpp_lib_execution)
template <class P>
class PolicyBlas3 : public ::testing::Test {};
TYPED_TEST_SUITE(PolicyBlas3, test::PolicyTypes);

TYPED_TEST(PolicyBlas3, AllOverloadsMatchSequential) {
  const auto& p = TypeParam::get();
  auto pr = TypeParam::get();
  using stdlinalg::explicit_diagonal, stdlinalg::upper_triangle;

  auto [a, A] = test::make<std::complex<double>>(stdlinalg::detail::mds::dextents<int, 2>(3, 3), 1);
  for (int i = 0; i < 3; i++) {
    stdlinalg::detail::at(A, i, i) += std::complex<double>(4.0, 0.0);
  }
  auto [b, B] = test::make<std::complex<double>>(stdlinalg::detail::mds::dextents<int, 2>(3, 3), 2);
  auto [e, E] = test::make<std::complex<double>>(stdlinalg::detail::mds::dextents<int, 2>(3, 3), 3);

  auto check_mat = [&](auto fn_pol, auto fn_seq) {
    auto [c1, C1] =
        test::make<std::complex<double>>(stdlinalg::detail::mds::dextents<int, 2>(3, 3), 9);
    auto [c2, C2] =
        test::make<std::complex<double>>(stdlinalg::detail::mds::dextents<int, 2>(3, 3), 9);
    fn_pol(C1);
    fn_seq(C2);
    EXPECT_EQ(c1, c2);
  };

  // gemm (2)
  check_mat([&](auto C) { stdlinalg::matrix_product(p, A, B, C); },
            [&](auto C) { stdlinalg::matrix_product(A, B, C); });
  check_mat([&](auto C) { stdlinalg::matrix_product(std::move(pr), A, B, E, C); },
            [&](auto C) { stdlinalg::matrix_product(A, B, E, C); });

  // symm, hemm (8)
  check_mat([&](auto C) { stdlinalg::symmetric_matrix_product(p, A, upper_triangle, B, C); },
            [&](auto C) { stdlinalg::symmetric_matrix_product(A, upper_triangle, B, C); });
  check_mat([&](auto C) { stdlinalg::symmetric_matrix_product(p, B, A, upper_triangle, C); },
            [&](auto C) { stdlinalg::symmetric_matrix_product(B, A, upper_triangle, C); });
  check_mat([&](auto C) { stdlinalg::symmetric_matrix_product(p, A, upper_triangle, B, E, C); },
            [&](auto C) { stdlinalg::symmetric_matrix_product(A, upper_triangle, B, E, C); });
  check_mat([&](auto C) { stdlinalg::symmetric_matrix_product(p, B, A, upper_triangle, E, C); },
            [&](auto C) { stdlinalg::symmetric_matrix_product(B, A, upper_triangle, E, C); });

  check_mat([&](auto C) { stdlinalg::hermitian_matrix_product(p, A, upper_triangle, B, C); },
            [&](auto C) { stdlinalg::hermitian_matrix_product(A, upper_triangle, B, C); });
  check_mat([&](auto C) { stdlinalg::hermitian_matrix_product(p, B, A, upper_triangle, C); },
            [&](auto C) { stdlinalg::hermitian_matrix_product(B, A, upper_triangle, C); });
  check_mat([&](auto C) { stdlinalg::hermitian_matrix_product(p, A, upper_triangle, B, E, C); },
            [&](auto C) { stdlinalg::hermitian_matrix_product(A, upper_triangle, B, E, C); });
  check_mat([&](auto C) { stdlinalg::hermitian_matrix_product(p, B, A, upper_triangle, E, C); },
            [&](auto C) { stdlinalg::hermitian_matrix_product(B, A, upper_triangle, E, C); });

  // trmm out-of-place (4) and in-place (2)
  check_mat(
      [&](auto C) {
        stdlinalg::triangular_matrix_product(p, A, upper_triangle, explicit_diagonal, B, C);
      },
      [&](auto C) {
        stdlinalg::triangular_matrix_product(A, upper_triangle, explicit_diagonal, B, C);
      });
  check_mat(
      [&](auto C) {
        stdlinalg::triangular_matrix_product(p, B, A, upper_triangle, explicit_diagonal, C);
      },
      [&](auto C) {
        stdlinalg::triangular_matrix_product(B, A, upper_triangle, explicit_diagonal, C);
      });
  check_mat(
      [&](auto C) {
        stdlinalg::triangular_matrix_product(p, A, upper_triangle, explicit_diagonal, B, E, C);
      },
      [&](auto C) {
        stdlinalg::triangular_matrix_product(A, upper_triangle, explicit_diagonal, B, E, C);
      });
  check_mat(
      [&](auto C) {
        stdlinalg::triangular_matrix_product(p, B, A, upper_triangle, explicit_diagonal, E, C);
      },
      [&](auto C) {
        stdlinalg::triangular_matrix_product(B, A, upper_triangle, explicit_diagonal, E, C);
      });
  check_mat(
      [&](auto C) {
        stdlinalg::triangular_matrix_left_product(p, A, upper_triangle, explicit_diagonal, C);
      },
      [&](auto C) {
        stdlinalg::triangular_matrix_left_product(A, upper_triangle, explicit_diagonal, C);
      });
  check_mat(
      [&](auto C) {
        stdlinalg::triangular_matrix_right_product(p, A, upper_triangle, explicit_diagonal, C);
      },
      [&](auto C) {
        stdlinalg::triangular_matrix_right_product(A, upper_triangle, explicit_diagonal, C);
      });

  // syrk, herk, syr2k, her2k (8)
  std::complex<double> alpha{1.5, -0.5};
  check_mat(
      [&](auto C) { stdlinalg::symmetric_matrix_rank_k_update(p, alpha, A, C, upper_triangle); },
      [&](auto C) { stdlinalg::symmetric_matrix_rank_k_update(alpha, A, C, upper_triangle); });
  check_mat(
      [&](auto C) { stdlinalg::symmetric_matrix_rank_k_update(p, alpha, A, E, C, upper_triangle); },
      [&](auto C) { stdlinalg::symmetric_matrix_rank_k_update(alpha, A, E, C, upper_triangle); });
  check_mat(
      [&](auto C) { stdlinalg::hermitian_matrix_rank_k_update(p, alpha, A, C, upper_triangle); },
      [&](auto C) { stdlinalg::hermitian_matrix_rank_k_update(alpha, A, C, upper_triangle); });
  check_mat(
      [&](auto C) { stdlinalg::hermitian_matrix_rank_k_update(p, alpha, A, E, C, upper_triangle); },
      [&](auto C) { stdlinalg::hermitian_matrix_rank_k_update(alpha, A, E, C, upper_triangle); });
  check_mat([&](auto C) { stdlinalg::symmetric_matrix_rank_2k_update(p, A, B, C, upper_triangle); },
            [&](auto C) { stdlinalg::symmetric_matrix_rank_2k_update(A, B, C, upper_triangle); });
  check_mat(
      [&](auto C) { stdlinalg::symmetric_matrix_rank_2k_update(p, A, B, E, C, upper_triangle); },
      [&](auto C) { stdlinalg::symmetric_matrix_rank_2k_update(A, B, E, C, upper_triangle); });
  check_mat([&](auto C) { stdlinalg::hermitian_matrix_rank_2k_update(p, A, B, C, upper_triangle); },
            [&](auto C) { stdlinalg::hermitian_matrix_rank_2k_update(A, B, C, upper_triangle); });
  check_mat(
      [&](auto C) { stdlinalg::hermitian_matrix_rank_2k_update(p, A, B, E, C, upper_triangle); },
      [&](auto C) { stdlinalg::hermitian_matrix_rank_2k_update(A, B, E, C, upper_triangle); });

  // trsm left and right (8) including ambiguity check for (p, A, t, d, B, divide)
  auto div = [](auto u, auto v) { return u / v; };
  check_mat(
      [&](auto C) {
        stdlinalg::triangular_matrix_matrix_left_solve(p, A, upper_triangle, explicit_diagonal, B,
                                                       C);
      },
      [&](auto C) {
        stdlinalg::triangular_matrix_matrix_left_solve(A, upper_triangle, explicit_diagonal, B, C);
      });
  check_mat(
      [&](auto C) {
        stdlinalg::triangular_matrix_matrix_left_solve(p, A, upper_triangle, explicit_diagonal, B,
                                                       C, div);
      },
      [&](auto C) {
        stdlinalg::triangular_matrix_matrix_left_solve(A, upper_triangle, explicit_diagonal, B, C,
                                                       div);
      });
  check_mat(
      [&](auto C) {
        stdlinalg::triangular_matrix_matrix_right_solve(p, A, upper_triangle, explicit_diagonal, B,
                                                        C);
      },
      [&](auto C) {
        stdlinalg::triangular_matrix_matrix_right_solve(A, upper_triangle, explicit_diagonal, B, C);
      });
  check_mat(
      [&](auto C) {
        stdlinalg::triangular_matrix_matrix_right_solve(p, A, upper_triangle, explicit_diagonal, B,
                                                        C, div);
      },
      [&](auto C) {
        stdlinalg::triangular_matrix_matrix_right_solve(A, upper_triangle, explicit_diagonal, B, C,
                                                        div);
      });
  check_mat(
      [&](auto C) {
        stdlinalg::triangular_matrix_matrix_left_solve(p, A, upper_triangle, explicit_diagonal, C);
      },
      [&](auto C) {
        stdlinalg::triangular_matrix_matrix_left_solve(A, upper_triangle, explicit_diagonal, C);
      });
  check_mat(
      [&](auto C) {
        stdlinalg::triangular_matrix_matrix_left_solve(p, A, upper_triangle, explicit_diagonal, C,
                                                       div);
      },
      [&](auto C) {
        stdlinalg::triangular_matrix_matrix_left_solve(A, upper_triangle, explicit_diagonal, C,
                                                       div);
      });
  check_mat(
      [&](auto C) {
        stdlinalg::triangular_matrix_matrix_right_solve(p, A, upper_triangle, explicit_diagonal, C);
      },
      [&](auto C) {
        stdlinalg::triangular_matrix_matrix_right_solve(A, upper_triangle, explicit_diagonal, C);
      });
  check_mat(
      [&](auto C) {
        stdlinalg::triangular_matrix_matrix_right_solve(p, A, upper_triangle, explicit_diagonal, C,
                                                        div);
      },
      [&](auto C) {
        stdlinalg::triangular_matrix_matrix_right_solve(A, upper_triangle, explicit_diagonal, C,
                                                        div);
      });
}
#else
TEST(PolicyBlas3, SkippedWithoutExecutionHeader) {
  GTEST_SKIP() << "__cpp_lib_execution not defined";
}
#endif
