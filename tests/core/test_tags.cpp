#include <stdlinalg.hpp>

#include <type_traits>

#include <gtest/gtest.h>

template <class T>
concept brace_convertible = requires(void (*f)(T)) { f({}); };

template <class T>
constexpr bool is_tag =
    std::is_empty_v<T> && std::is_trivially_copyable_v<T> && !brace_convertible<T>;

static_assert(is_tag<stdlinalg::column_major_t> && is_tag<stdlinalg::row_major_t>);
static_assert(is_tag<stdlinalg::upper_triangle_t> && is_tag<stdlinalg::lower_triangle_t>);
static_assert(is_tag<stdlinalg::implicit_unit_diagonal_t> &&
              is_tag<stdlinalg::explicit_diagonal_t>);

static_assert(std::is_same_v<decltype(stdlinalg::column_major), const stdlinalg::column_major_t>);
static_assert(std::is_same_v<decltype(stdlinalg::row_major), const stdlinalg::row_major_t>);
static_assert(
    std::is_same_v<decltype(stdlinalg::upper_triangle), const stdlinalg::upper_triangle_t>);
static_assert(
    std::is_same_v<decltype(stdlinalg::lower_triangle), const stdlinalg::lower_triangle_t>);
static_assert(std::is_same_v<decltype(stdlinalg::implicit_unit_diagonal),
                             const stdlinalg::implicit_unit_diagonal_t>);
static_assert(
    std::is_same_v<decltype(stdlinalg::explicit_diagonal), const stdlinalg::explicit_diagonal_t>);

TEST(Tags, AreDistinctOverloadKeys) {
  auto f = [](auto t) { return std::is_same_v<decltype(t), stdlinalg::upper_triangle_t>; };
  EXPECT_TRUE(f(stdlinalg::upper_triangle));
  EXPECT_FALSE(f(stdlinalg::lower_triangle));
}
