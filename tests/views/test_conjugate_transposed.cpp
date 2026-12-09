#include <stdlinalg.hpp>

#include <array>
#include <complex>
#include <cstddef>
#include <mdspan>
#include <type_traits>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::conjugate_transposed;
using stdlinalg::conjugated_accessor;
using stdlinalg::layout_transpose;

using cd = std::complex<double>;

struct custom_layout {
  template <class Extents>
  struct mapping : std::layout_left::mapping<Extents> {
    using layout_type = custom_layout;
    using std::layout_left::mapping<Extents>::mapping;
  };
};

template <class T, class Layout, class Extents = std::extents<int, 3, 4>>
using ct_t = decltype(conjugate_transposed(std::declval<std::mdspan<T, Extents, Layout>>()));

using E43 = std::extents<int, 4, 3>;
template <class T>
using conj_acc = conjugated_accessor<std::default_accessor<T>>;

// Complex elements: transposed layout and a conjugated_accessor
static_assert(std::is_same_v<ct_t<cd, std::layout_right>,
                             std::mdspan<const cd, E43, std::layout_left, conj_acc<cd>>>);
static_assert(std::is_same_v<ct_t<cd, std::layout_left>,
                             std::mdspan<const cd, E43, std::layout_right, conj_acc<cd>>>);
static_assert(std::is_same_v<ct_t<cd, std::layout_stride>,
                             std::mdspan<const cd, E43, std::layout_stride, conj_acc<cd>>>);
static_assert(
    std::is_same_v<ct_t<cd, custom_layout>,
                   std::mdspan<const cd, E43, layout_transpose<custom_layout>, conj_acc<cd>>>);

// Real elements: only the transpose
static_assert(
    std::is_same_v<ct_t<double, std::layout_right>, std::mdspan<double, E43, std::layout_left>>);
static_assert(std::is_same_v<ct_t<const float, std::layout_stride>,
                             std::mdspan<const float, E43, std::layout_stride>>);

// Applying it twice gives back the original type
template <class T, class Layout>
constexpr bool round_trips =
    std::is_same_v<decltype(conjugate_transposed(std::declval<ct_t<T, Layout>>())),
                   std::mdspan<T, std::extents<int, 3, 4>, Layout>>;
static_assert(round_trips<cd, std::layout_right> && round_trips<cd, std::layout_left> &&
              round_trips<cd, std::layout_stride> && round_trips<cd, custom_layout>);
static_assert(round_trips<double, std::layout_right> && round_trips<double, custom_layout>);

// Usable in constant expressions
static_assert([] {
  std::array<cd, 6> d{cd(1, 1), cd(2, 2), cd(3, 3), cd(4, 4), cd(5, 5), cd(6, 6)};
  std::mdspan a(d.data(), 2, 3);
  auto h = conjugate_transposed(a);
  return h.extent(0) == 3 && h.extent(1) == 2 && h[2, 0] == cd(3, -3) && h[0, 1] == cd(4, -4);
}());

template <class T>
T expected_conj(T x) {
  if constexpr (std::is_arithmetic_v<T>) {
    return x;
  } else {
    return std::conj(x);
  }
}

template <class T>
class ConjugateTransposed : public ::testing::Test {};
TYPED_TEST_SUITE(ConjugateTransposed, test::ValueTypes);

template <class T, class Layout, class Extents>
void check(Extents e) {
  auto [a, A] = test::make<T, Layout>(e, 1);
  auto H = conjugate_transposed(A);
  auto HH = conjugate_transposed(H);
  static_assert(std::is_same_v<decltype(HH), decltype(A)>);
  ASSERT_EQ(H.extent(0), A.extent(1));
  ASSERT_EQ(H.extent(1), A.extent(0));
  EXPECT_EQ(H.stride(0), A.stride(1));
  EXPECT_EQ(H.stride(1), A.stride(0));
  EXPECT_EQ(HH.mapping(), A.mapping());
  for (int i = 0; i < A.extent(0); i++) {
    for (int j = 0; j < A.extent(1); j++) {
      EXPECT_EQ((H[j, i]), expected_conj(A[i, j]));
      EXPECT_EQ((HH[i, j]), (A[i, j]));
    }
  }
}

template <class T, class Extents>
void check_layouts(Extents e) {
  check<T, std::layout_left>(e);
  check<T, std::layout_right>(e);
  check<T, std::layout_stride>(e);
}

TYPED_TEST(ConjugateTransposed, ReadsConjugatedTranspose) {
  check_layouts<TypeParam>(std::dextents<int, 2>(3, 5));
  check_layouts<TypeParam>(std::extents<int, 2, 4>{});
  check_layouts<TypeParam>(std::dextents<int, 2>(1, 1));
  check_layouts<TypeParam>(std::dextents<int, 2>(0, 3));
}

// The example in [linalg.conjtransposed]. Its inner loops run to num_rows, so they only check
// the first three columns; this version checks all four.
TEST(ConjugateTransposed, SpecExample) {
  std::array<cd, 12> d;
  for (std::size_t k = 0; k < d.size(); k++) {
    d[k] = cd(double(k), 12.0 - double(k));
  }
  std::mdspan<cd, std::extents<std::size_t, 3, 4>> a(d.data());

  const auto num_rows = a.extent(0);
  const auto num_cols = a.extent(1);

  auto a_ct = conjugate_transposed(a);
  EXPECT_EQ(num_rows, a_ct.extent(1));
  EXPECT_EQ(num_cols, a_ct.extent(0));
  EXPECT_EQ(a.stride(0), a_ct.stride(1));
  EXPECT_EQ(a.stride(1), a_ct.stride(0));

  for (std::size_t row = 0; row < num_rows; ++row) {
    for (std::size_t col = 0; col < num_cols; ++col) {
      EXPECT_EQ((a[row, col]), std::conj(a_ct[col, row]));
    }
  }

  auto a_ct_ct = conjugate_transposed(a_ct);
  EXPECT_EQ(num_rows, a_ct_ct.extent(0));
  EXPECT_EQ(num_cols, a_ct_ct.extent(1));
  EXPECT_EQ(a.stride(0), a_ct_ct.stride(0));
  EXPECT_EQ(a.stride(1), a_ct_ct.stride(1));

  for (std::size_t row = 0; row < num_rows; ++row) {
    for (std::size_t col = 0; col < num_cols; ++col) {
      EXPECT_EQ((a[row, col]), (a_ct_ct[row, col]));
      EXPECT_EQ(std::conj(a_ct[col, row]), (a_ct_ct[row, col]));
    }
  }
}
