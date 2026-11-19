#include <linalg/linalg.hpp>

#include <array>
#include <mdspan>

#include <gtest/gtest.h>

TEST(Smoke, UmbrellaHeaderAndMdspanAreUsable) {
  std::array<double, 6> storage{1, 2, 3, 4, 5, 6};
  std::mdspan<double, std::extents<int, 2, 3>> a(storage.data());

  EXPECT_EQ(a.extent(0), 2);
  EXPECT_EQ(a.extent(1), 3);
  EXPECT_DOUBLE_EQ((a[1, 2]), 6.0);
}
