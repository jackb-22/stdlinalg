#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <complex>
#include <cstddef>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::dot;
using stdlinalg::dotc;

template <class T>
class Dot : public ::testing::Test {};
TYPED_TEST_SUITE(Dot, test::ValueTypes);

template <class T>
T conj_if_complex(T x) {
  if constexpr (std::is_arithmetic_v<T>) {
    return x;
  } else {
    return std::conj(x);
  }
}

// init + sum of f(v1[i]) * v2[i], in the order the spec lists the terms
template <class S, class V1, class V2, class F>
S reference(V1 v1, V2 v2, S init, F f) {
  S sum = init;
  for (int i = 0; i < int(v1.extent(0)); i++) {
    sum += f(v1[i]) * v2[i];
  }
  return sum;
}

template <class T, class L1, class L2, class Extents>
void check(Extents e) {
  auto [a, A] = test::make<T, L1>(e, 1);
  auto [b, B] = test::make<T, L2>(e, 2);
  auto id = [](T x) { return x; };
  auto cj = [](T x) { return conj_if_complex(x); };
  double n = double(e.extent(0));

  static_assert(std::is_same_v<decltype(dot(A, B)), T>);
  static_assert(std::is_same_v<decltype(dotc(A, B)), T>);
  EXPECT_LINALG_NEAR(dot(A, B), reference(A, B, T{}, id), n);
  EXPECT_LINALG_NEAR(dotc(A, B), reference(A, B, T{}, cj), n);

  T init(3);
  EXPECT_LINALG_NEAR(dot(A, B, init), reference(A, B, init, id), n);
  EXPECT_LINALG_NEAR(dotc(A, B, init), reference(A, B, init, cj), n);
}

template <class T, class Extents>
void check_layouts(Extents e) {
  check<T, stdlinalg::detail::mds::layout_right, stdlinalg::detail::mds::layout_right>(e);
  check<T, stdlinalg::detail::mds::layout_left, stdlinalg::detail::mds::layout_stride>(e);
  check<T, stdlinalg::detail::mds::layout_stride, stdlinalg::detail::mds::layout_right>(e);
}

TYPED_TEST(Dot, MatchesReference) {
  check_layouts<TypeParam>(stdlinalg::detail::mds::dextents<int, 1>(37));
  check_layouts<TypeParam>(stdlinalg::detail::mds::extents<int, 5>{});
  check_layouts<TypeParam>(stdlinalg::detail::mds::dextents<int, 1>(1));
}

TYPED_TEST(Dot, EmptyReturnsInit) {
  auto [a, A] = test::make<TypeParam>(stdlinalg::detail::mds::dextents<int, 1>(0), 1);
  TypeParam init(7);
  EXPECT_EQ(dot(A, A, init), init);
  EXPECT_EQ(dotc(A, A, init), init);
  EXPECT_EQ(dot(A, A), TypeParam{});
}

TEST(Dot, DotcConjugatesTheFirstArgument) {
  using cd = std::complex<double>;
  std::vector<cd> x{{1, 2}}, y{{3, 4}};
  auto X = stdlinalg::detail::mds::mdspan(x.data(), 1);
  auto Y = stdlinalg::detail::mds::mdspan(y.data(), 1);
  EXPECT_EQ(dot(X, Y), cd(1, 2) * cd(3, 4));
  EXPECT_EQ(dotc(X, Y), cd(1, -2) * cd(3, 4));
  EXPECT_EQ(dotc(Y, X), cd(3, -4) * cd(1, 2));
}

// Remarks: a higher-precision Scalar is used for the intermediate sums. Accumulating in float
// would lose both 1s against 2^24.
TEST(Dot, AccumulatesInScalarPrecision) {
  std::vector<float> x{16777216.0f, 1.0f, 1.0f}, ones(3, 1.0f);
  auto X = stdlinalg::detail::mds::mdspan(x.data(), 3);
  auto O = stdlinalg::detail::mds::mdspan(ones.data(), 3);
  EXPECT_EQ(dot(X, O), 16777216.0f);
  auto d = dot(X, O, 0.0);
  static_assert(std::is_same_v<decltype(d), double>);
  EXPECT_EQ(d, 16777218.0);
}

TEST(Dot, ResultTypes) {
  std::vector<float> f(2, 1.0f);
  std::vector<std::complex<float>> c(2, {1, 1});
  std::vector<int> i{2, 3};
  auto F = stdlinalg::detail::mds::mdspan(f.data(), 2);
  auto C = stdlinalg::detail::mds::mdspan(c.data(), 2);
  auto I = stdlinalg::detail::mds::mdspan(i.data(), 2);
  static_assert(std::is_same_v<decltype(dot(F, C)), std::complex<float>>);
  static_assert(std::is_same_v<decltype(dotc(C, F)), std::complex<float>>);
  static_assert(std::is_same_v<decltype(dot(I, I)), int>);
  static_assert(std::is_same_v<decltype(dot(F, F, 0.0)), double>);
  EXPECT_EQ(dot(I, I), 13);
  EXPECT_EQ(dotc(C, C), std::complex<float>(4, 0));
}

TEST(Dot, ConstInputsAndMixedExtents) {
  std::vector<double> x{1, 2, 3}, y{4, 5, 6};
  stdlinalg::detail::mds::mdspan<const double, stdlinalg::detail::mds::extents<int, 3>> X(x.data());
  stdlinalg::detail::mds::mdspan<const double, stdlinalg::detail::mds::dextents<std::size_t, 1>> Y(
      y.data(), 3);
  EXPECT_EQ(dot(X, Y), 32.0);
  EXPECT_EQ(dotc(X, Y, 1.0), 33.0);
}

// Noncommutative elements: each term is v1[i] * v2[i], in that order
TEST(Dot, KeepsProductOrder) {
  using test::mat2;
  std::vector<mat2> a(4), b(4);
  auto A = stdlinalg::detail::mds::mdspan(a.data(), 4);
  auto B = stdlinalg::detail::mds::mdspan(b.data(), 4);
  test::fill_mat2(A, 1);
  test::fill_mat2(B, 2);
  mat2 expect{};
  for (int k = 0; k < 4; k++) {
    expect += A[k] * B[k];
  }
  EXPECT_EQ(dot(A, B), expect);
  EXPECT_EQ(dotc(A, B), expect);  // mat2 has no conj, so dotc is dot
}

TEST(Dot, ScalarPrecisionRemarks) {
  float a = 1.0f + 0x1p-12f;
  stdlinalg::detail::mds::mdspan<float, stdlinalg::detail::mds::dextents<int, 1>> v(&a, 1);
  EXPECT_DOUBLE_EQ(dot(v, v, 0.0), double(a) * double(a));

  std::complex<float> c{1.0f + 0x1p-12f, 1.0f - 0x1p-12f};
  stdlinalg::detail::mds::mdspan<std::complex<float>, stdlinalg::detail::mds::dextents<int, 1>> vc(
      &c, 1);
  auto got = dotc(vc, vc, std::complex<double>{0.0, 0.0});
  auto expected = std::conj(std::complex<double>(c)) * std::complex<double>(c);
  EXPECT_DOUBLE_EQ(got.real(), expected.real());
  EXPECT_DOUBLE_EQ(got.imag(), expected.imag());
}
