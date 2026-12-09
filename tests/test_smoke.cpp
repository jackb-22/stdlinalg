#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <array>

#include <gtest/gtest.h>

TEST(Smoke, UmbrellaHeaderAndMdspanAreUsable) {
  std::array<double, 6> storage{1, 2, 3, 4, 5, 6};
  stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::extents<int, 2, 3>> a(
      storage.data());

  EXPECT_EQ(a.extent(0), 2);
  EXPECT_EQ(a.extent(1), 3);
  EXPECT_DOUBLE_EQ((stdlinalg::detail::at(a, 1, 2)), 6.0);
}
