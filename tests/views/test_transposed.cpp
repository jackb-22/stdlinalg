#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <type_traits>
#include <utility>
#include <vector>
#include <version>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::layout_transpose;
using stdlinalg::transposed;

struct custom_layout {
  template <class Extents>
  struct mapping : stdlinalg::detail::mds::layout_left::mapping<Extents> {
    using layout_type = custom_layout;
    using stdlinalg::detail::mds::layout_left::mapping<Extents>::mapping;
  };
};

template <class Layout, class Extents = stdlinalg::detail::mds::dextents<int, 2>>
using result_t =
    decltype(transposed(std::declval<stdlinalg::detail::mds::mdspan<float, Extents, Layout>>()));

template <class Layout>
using result_layout = typename result_t<Layout>::layout_type;

static_assert(std::is_same_v<result_layout<stdlinalg::detail::mds::layout_left>,
                             stdlinalg::detail::mds::layout_right>);
static_assert(std::is_same_v<result_layout<stdlinalg::detail::mds::layout_right>,
                             stdlinalg::detail::mds::layout_left>);
static_assert(std::is_same_v<result_layout<stdlinalg::detail::mds::layout_stride>,
                             stdlinalg::detail::mds::layout_stride>);
static_assert(std::is_same_v<result_layout<custom_layout>, layout_transpose<custom_layout>>);
static_assert(std::is_same_v<result_layout<layout_transpose<custom_layout>>, custom_layout>);
static_assert(
    std::is_same_v<
        result_t<stdlinalg::detail::mds::layout_right, stdlinalg::detail::mds::extents<int, 3, 4>>,
        stdlinalg::detail::mds::mdspan<float, stdlinalg::detail::mds::extents<int, 4, 3>,
                                       stdlinalg::detail::mds::layout_left>>);

template <class A, class B>
void expect_transpose(A a, B at) {
  ASSERT_EQ(at.extent(0), a.extent(1));
  ASSERT_EQ(at.extent(1), a.extent(0));
  EXPECT_EQ(at.stride(0), a.stride(1));
  EXPECT_EQ(at.stride(1), a.stride(0));
  for (int i = 0; i < a.extent(0); i++) {
    for (int j = 0; j < a.extent(1); j++) {
      EXPECT_EQ((&stdlinalg::detail::at(at, j, i)), (&stdlinalg::detail::at(a, i, j)));
    }
  }
}

template <class Layout>
class Transposed : public ::testing::Test {};
using Layouts =
    ::testing::Types<stdlinalg::detail::mds::layout_left, stdlinalg::detail::mds::layout_right,
                     stdlinalg::detail::mds::layout_stride>;
TYPED_TEST_SUITE(Transposed, Layouts);

TYPED_TEST(Transposed, ViewsTheSameElements) {
  auto [a, A] = test::make<double, TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(3, 5));
  expect_transpose(A, transposed(A));
  expect_transpose(transposed(A), transposed(transposed(A)));
  static_assert(std::is_same_v<decltype(transposed(transposed(A))), decltype(A)>);

  auto [s, S] = test::make<double, TypeParam>(stdlinalg::detail::mds::extents<int, 2, 4>{});
  expect_transpose(S, transposed(S));
  static_assert(decltype(transposed(S))::static_extent(0) == 4);

  auto [z, Z] = test::make<double, TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(0, 3));
  expect_transpose(Z, transposed(Z));
}

TEST(LayoutTranspose, WrapsAnyLayout) {
  auto [a, A] = test::make<double, custom_layout>(stdlinalg::detail::mds::dextents<int, 2>(3, 5));
  auto m = transposed(A).mapping();
  expect_transpose(A, transposed(A));

  EXPECT_EQ(m.required_span_size(), A.mapping().required_span_size());
  EXPECT_EQ(m.nested_mapping(), A.mapping());
  EXPECT_TRUE(m.is_unique() && m.is_exhaustive() && m.is_strided());
  static_assert(decltype(m)::is_always_unique() && decltype(m)::is_always_strided());
  EXPECT_EQ(m, transposed(A).mapping());

  custom_layout::mapping<stdlinalg::detail::mds::dextents<int, 2>> other(
      stdlinalg::detail::mds::dextents<int, 2>(5, 3));
  EXPECT_FALSE(m == transposed(stdlinalg::detail::mds::mdspan(A.data_handle(), other)).mapping());
}

#if !defined(STDLINALG_USE_EXPERIMENTAL_MDSPAN) && defined(__cpp_lib_submdspan) && \
    __cpp_lib_submdspan >= 202403L
template <class Padded, class Expected>
void check_padded(stdlinalg::detail::mds::dextents<int, 2> e) {
  auto [a, A] = test::make<double, Padded>(e);
  static_assert(std::is_same_v<typename decltype(transposed(A))::layout_type, Expected>);
  static_assert(std::is_same_v<decltype(transposed(transposed(A))), decltype(A)>);
  expect_transpose(A, transposed(A));
  expect_transpose(transposed(A), transposed(transposed(A)));
}
#endif

TEST(Transposed, PaddedLayouts) {
#if !defined(STDLINALG_USE_EXPERIMENTAL_MDSPAN) && defined(__cpp_lib_submdspan) && \
    __cpp_lib_submdspan >= 202403L
  using stdlinalg::detail::mds::dynamic_extent, std::layout_left_padded, std::layout_right_padded;
  using D = stdlinalg::detail::mds::dextents<int, 2>;
  // The padded extent is a multiple of the padding value
  check_padded<layout_left_padded<4>, layout_right_padded<4>>(D(4, 5));
  check_padded<layout_right_padded<4>, layout_left_padded<4>>(D(5, 4));
  // ...or not: stride 8 is not a valid padding value for padding_value 4 (#55)
  check_padded<layout_left_padded<4>, layout_right_padded<4>>(D(3, 5));
  check_padded<layout_left_padded<4>, layout_right_padded<4>>(D(5, 3));
  check_padded<layout_right_padded<4>, layout_left_padded<4>>(D(3, 5));
  // Dynamic padding: an empty padded extent gives stride 0, which is not a valid padding value
  check_padded<layout_left_padded<dynamic_extent>, layout_right_padded<dynamic_extent>>(D(0, 3));
  check_padded<layout_right_padded<dynamic_extent>, layout_left_padded<dynamic_extent>>(D(3, 0));
  check_padded<layout_left_padded<dynamic_extent>, layout_right_padded<dynamic_extent>>(D(5, 3));

  // Dynamic padding with an explicit padding value: 5 rows padded to 8
  std::vector<double> v(8 * 3);
  using M = layout_left_padded<dynamic_extent>::mapping<D>;
  stdlinalg::detail::mds::mdspan A(v.data(), M(D(5, 3), 4));
  ASSERT_EQ(A.stride(1), 8);
  expect_transpose(A, transposed(A));
  static_assert(std::is_same_v<decltype(transposed(transposed(A))), decltype(A)>);
#else
  GTEST_SKIP() << "standard library has no layout_left_padded";
#endif
}
