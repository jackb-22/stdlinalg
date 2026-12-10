#include <stdlinalg/detail/sum_of_squares.hpp>

#include <cmath>
#include <limits>

#include <gtest/gtest.h>

namespace d = stdlinalg::detail;

using SF = d::sum_of_squares<float>;
using SD = d::sum_of_squares<double>;

static_assert(SF::tsml == 0x1p-63f);
static_assert(SF::tbig == 0x1p52f);
static_assert(SF::ssml == 0x1p75f);
static_assert(SF::sbig == 0x1p-76f);

static_assert(SD::tsml == 0x1p-511);
static_assert(SD::tbig == 0x1p486);
static_assert(SD::ssml == 0x1p537);
static_assert(SD::sbig == 0x1p-538);

TEST(SumOfSquares, LongDoubleMatchesLdexp) {
  using SL = d::sum_of_squares<long double>;
  using L = std::numeric_limits<long double>;
  EXPECT_EQ(SL::tsml, std::ldexp(1.0L, int(std::ceil((L::min_exponent - 1) / 2.0))));
  EXPECT_EQ(SL::tbig, std::ldexp(1.0L, int(std::floor((L::max_exponent - L::digits + 1) / 2.0))));
  EXPECT_EQ(SL::ssml, std::ldexp(1.0L, -int(std::floor((L::min_exponent - L::digits) / 2.0))));
  EXPECT_EQ(SL::sbig, std::ldexp(1.0L, -int(std::ceil((L::max_exponent + L::digits - 1) / 2.0))));
}
