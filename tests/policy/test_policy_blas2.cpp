#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <complex>
#include <execution>
#include <vector>
#include <version>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

template <class Pol, class M, class V>
concept can_policy_gemv =
    requires(Pol p, M m, V v) { stdlinalg::matrix_vector_product(p, m, v, v); };

TEST(PolicyBlas2Negative, NonPolicyRejected) {
  using M = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 2>>;
  using V = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 1>>;
  static_assert(!can_policy_gemv<int, M, V>);
}

#if defined(__cpp_lib_execution)
template <class P>
class PolicyBlas2 : public ::testing::Test {};
TYPED_TEST_SUITE(PolicyBlas2, test::PolicyTypes);

TYPED_TEST(PolicyBlas2, AllOverloadsMatchSequential) {
  const auto& p = TypeParam::get();
  auto pr = TypeParam::get();
  using stdlinalg::explicit_diagonal, stdlinalg::upper_triangle;

  auto [a, A] = test::make<std::complex<double>>(stdlinalg::detail::mds::dextents<int, 2>(4, 4), 1);
  for (int i = 0; i < 4; i++) {
    stdlinalg::detail::at(A, i, i) += std::complex<double>(4.0, 0.0);
  }
  auto [x, X] = test::make<std::complex<double>>(stdlinalg::detail::mds::dextents<int, 1>(4), 2);
  auto [y, Y] = test::make<std::complex<double>>(stdlinalg::detail::mds::dextents<int, 1>(4), 3);

  auto check_vec = [&](auto fn_pol, auto fn_seq) {
    auto [z1, Z1] =
        test::make<std::complex<double>>(stdlinalg::detail::mds::dextents<int, 1>(4), 9);
    auto [z2, Z2] =
        test::make<std::complex<double>>(stdlinalg::detail::mds::dextents<int, 1>(4), 9);
    fn_pol(Z1);
    fn_seq(Z2);
    EXPECT_EQ(z1, z2);
  };

  // gemv
  check_vec([&](auto Z) { stdlinalg::matrix_vector_product(p, A, X, Z); },
            [&](auto Z) { stdlinalg::matrix_vector_product(A, X, Z); });
  check_vec([&](auto Z) { stdlinalg::matrix_vector_product(std::move(pr), A, X, Y, Z); },
            [&](auto Z) { stdlinalg::matrix_vector_product(A, X, Y, Z); });

  // symv, hemv
  check_vec([&](auto Z) { stdlinalg::symmetric_matrix_vector_product(p, A, upper_triangle, X, Z); },
            [&](auto Z) { stdlinalg::symmetric_matrix_vector_product(A, upper_triangle, X, Z); });
  check_vec(
      [&](auto Z) { stdlinalg::symmetric_matrix_vector_product(p, A, upper_triangle, X, Y, Z); },
      [&](auto Z) { stdlinalg::symmetric_matrix_vector_product(A, upper_triangle, X, Y, Z); });
  check_vec([&](auto Z) { stdlinalg::hermitian_matrix_vector_product(p, A, upper_triangle, X, Z); },
            [&](auto Z) { stdlinalg::hermitian_matrix_vector_product(A, upper_triangle, X, Z); });
  check_vec(
      [&](auto Z) { stdlinalg::hermitian_matrix_vector_product(p, A, upper_triangle, X, Y, Z); },
      [&](auto Z) { stdlinalg::hermitian_matrix_vector_product(A, upper_triangle, X, Y, Z); });

  // trmv (3)
  check_vec(
      [&](auto Z) {
        stdlinalg::triangular_matrix_vector_product(p, A, upper_triangle, explicit_diagonal, X, Z);
      },
      [&](auto Z) {
        stdlinalg::triangular_matrix_vector_product(A, upper_triangle, explicit_diagonal, X, Z);
      });
  check_vec(
      [&](auto Z) {
        stdlinalg::triangular_matrix_vector_product(p, A, upper_triangle, explicit_diagonal, Z);
      },
      [&](auto Z) {
        stdlinalg::triangular_matrix_vector_product(A, upper_triangle, explicit_diagonal, Z);
      });
  check_vec(
      [&](auto Z) {
        stdlinalg::triangular_matrix_vector_product(p, A, upper_triangle, explicit_diagonal, X, Y,
                                                    Z);
      },
      [&](auto Z) {
        stdlinalg::triangular_matrix_vector_product(A, upper_triangle, explicit_diagonal, X, Y, Z);
      });

  // trsv (4) including ambiguity check for (p, A, t, d, b, divide)
  auto div = [](auto u, auto v) { return u / v; };
  check_vec(
      [&](auto Z) {
        stdlinalg::triangular_matrix_vector_solve(p, A, upper_triangle, explicit_diagonal, X, Z);
      },
      [&](auto Z) {
        stdlinalg::triangular_matrix_vector_solve(A, upper_triangle, explicit_diagonal, X, Z);
      });
  check_vec(
      [&](auto Z) {
        stdlinalg::triangular_matrix_vector_solve(p, A, upper_triangle, explicit_diagonal, X, Z,
                                                  div);
      },
      [&](auto Z) {
        stdlinalg::triangular_matrix_vector_solve(A, upper_triangle, explicit_diagonal, X, Z, div);
      });
  check_vec(
      [&](auto Z) {
        stdlinalg::triangular_matrix_vector_solve(p, A, upper_triangle, explicit_diagonal, Z);
      },
      [&](auto Z) {
        stdlinalg::triangular_matrix_vector_solve(A, upper_triangle, explicit_diagonal, Z);
      });
  check_vec(
      [&](auto Z) {
        stdlinalg::triangular_matrix_vector_solve(p, A, upper_triangle, explicit_diagonal, Z, div);
      },
      [&](auto Z) {
        stdlinalg::triangular_matrix_vector_solve(A, upper_triangle, explicit_diagonal, Z, div);
      });

  // rank1, syr/her, syr2/her2
  auto check_mat = [&](auto fn_pol, auto fn_seq) {
    auto [m1, M1] =
        test::make<std::complex<double>>(stdlinalg::detail::mds::dextents<int, 2>(4, 4), 8);
    auto [m2, M2] =
        test::make<std::complex<double>>(stdlinalg::detail::mds::dextents<int, 2>(4, 4), 8);
    fn_pol(M1);
    fn_seq(M2);
    EXPECT_EQ(m1, m2);
  };
  check_mat([&](auto M) { stdlinalg::matrix_rank_1_update(p, X, Y, M); },
            [&](auto M) { stdlinalg::matrix_rank_1_update(X, Y, M); });
  check_mat([&](auto M) { stdlinalg::matrix_rank_1_update(p, X, Y, A, M); },
            [&](auto M) { stdlinalg::matrix_rank_1_update(X, Y, A, M); });
  check_mat([&](auto M) { stdlinalg::matrix_rank_1_update_c(p, X, Y, M); },
            [&](auto M) { stdlinalg::matrix_rank_1_update_c(X, Y, M); });
  check_mat([&](auto M) { stdlinalg::matrix_rank_1_update_c(p, X, Y, A, M); },
            [&](auto M) { stdlinalg::matrix_rank_1_update_c(X, Y, A, M); });

  std::complex<double> alpha{2.0, 1.0};
  check_mat(
      [&](auto M) { stdlinalg::symmetric_matrix_rank_1_update(p, alpha, X, M, upper_triangle); },
      [&](auto M) { stdlinalg::symmetric_matrix_rank_1_update(alpha, X, M, upper_triangle); });
  check_mat(
      [&](auto M) { stdlinalg::symmetric_matrix_rank_1_update(p, alpha, X, A, M, upper_triangle); },
      [&](auto M) { stdlinalg::symmetric_matrix_rank_1_update(alpha, X, A, M, upper_triangle); });
  check_mat(
      [&](auto M) { stdlinalg::hermitian_matrix_rank_1_update(p, alpha, X, M, upper_triangle); },
      [&](auto M) { stdlinalg::hermitian_matrix_rank_1_update(alpha, X, M, upper_triangle); });
  check_mat(
      [&](auto M) { stdlinalg::hermitian_matrix_rank_1_update(p, alpha, X, A, M, upper_triangle); },
      [&](auto M) { stdlinalg::hermitian_matrix_rank_1_update(alpha, X, A, M, upper_triangle); });

  check_mat([&](auto M) { stdlinalg::symmetric_matrix_rank_2_update(p, X, Y, M, upper_triangle); },
            [&](auto M) { stdlinalg::symmetric_matrix_rank_2_update(X, Y, M, upper_triangle); });
  check_mat(
      [&](auto M) { stdlinalg::symmetric_matrix_rank_2_update(p, X, Y, A, M, upper_triangle); },
      [&](auto M) { stdlinalg::symmetric_matrix_rank_2_update(X, Y, A, M, upper_triangle); });
  check_mat([&](auto M) { stdlinalg::hermitian_matrix_rank_2_update(p, X, Y, M, upper_triangle); },
            [&](auto M) { stdlinalg::hermitian_matrix_rank_2_update(X, Y, M, upper_triangle); });
  check_mat(
      [&](auto M) { stdlinalg::hermitian_matrix_rank_2_update(p, X, Y, A, M, upper_triangle); },
      [&](auto M) { stdlinalg::hermitian_matrix_rank_2_update(X, Y, A, M, upper_triangle); });
}
#else
TEST(PolicyBlas2, SkippedWithoutExecutionHeader) {
  GTEST_SKIP() << "__cpp_lib_execution not defined";
}
#endif
