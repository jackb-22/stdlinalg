#pragma once

#include <stdlinalg.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <mdspan>
#include <ostream>
#include <random>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

namespace test {

using ValueTypes = ::testing::Types<float, double, std::complex<float>, std::complex<double>>;

template <class T>
using real_t = decltype(std::abs(T{}));

template <class T, class Extents, class Layout>
struct owned {
  std::vector<T> data;
  std::mdspan<T, Extents, Layout> view;
};

template <class Layout, class Extents>
auto mapping(Extents e) {
  if constexpr (std::is_same_v<Layout, std::layout_stride>) {
    using I = typename Extents::index_type;
    std::array<I, Extents::rank()> s;
    I stride = 2;
    for (std::size_t r = 0; r < Extents::rank(); r++) {
      s[r] = stride;
      stride *= std::max(e.extent(r), I(1));
    }
    return std::layout_stride::mapping<Extents>(e, s);
  } else {
    return typename Layout::template mapping<Extents>(e);
  }
}

template <class T, class Layout = std::layout_right, class Extents>
auto make(Extents e, unsigned seed = 1) {
  auto m = mapping<Layout>(e);
  std::vector<T> data(std::size_t(m.required_span_size()));
  std::mt19937 g(seed);
  std::uniform_real_distribution<real_t<T>> u(-1, 1);
  for (auto& x : data) {
    if constexpr (std::is_arithmetic_v<T>) {
      x = u(g);
    } else {
      auto re = u(g);
      x = T(re, u(g));
    }
  }
  auto p = data.data();
  return owned<T, Extents, Layout>{std::move(data), {p, m}};
}

template <class T, class... Tags>
concept one_of = (std::is_same_v<T, Tags> || ...);

template <class A, one_of<stdlinalg::upper_triangle_t, stdlinalg::lower_triangle_t> Triangle,
          one_of<stdlinalg::implicit_unit_diagonal_t, stdlinalg::explicit_diagonal_t> Diagonal>
void poison_unused(A a, Triangle t, Diagonal d) {
  using T = typename A::value_type;
  T nan(std::numeric_limits<real_t<T>>::quiet_NaN());
  constexpr bool upper = std::is_same_v<decltype(t), stdlinalg::upper_triangle_t>;
  constexpr bool unit = std::is_same_v<decltype(d), stdlinalg::implicit_unit_diagonal_t>;
  for (typename A::index_type i = 0; i < a.extent(0); i++) {
    for (typename A::index_type j = 0; j < a.extent(1); j++) {
      if ((upper ? i > j : i < j) || (unit && i == j)) {
        a[i, j] = nan;
      }
    }
  }
}

template <class T>
bool close(T a, T b, double n) {
  if (!std::isfinite(double(std::abs(a))) || !std::isfinite(double(std::abs(b)))) {
    return a == b;
  }
  double tol = 16 * std::max(n, 1.0) * std::numeric_limits<real_t<T>>::epsilon();
  return std::abs(a - b) <= tol * std::max({1.0, double(std::abs(a)), double(std::abs(b))});
}

template <class A, class B>
::testing::AssertionResult near(A a, B b, double n = 0) {
  if constexpr (requires { a.extents(); }) {
    using I = typename A::index_type;
    if (a.extents() != b.extents()) {
      return ::testing::AssertionFailure() << "extents differ";
    }
    n = std::max(n, double(a.extent(0)) + (A::rank() == 2 ? double(a.extent(1)) : 0));
    for (I i = 0; i < a.extent(0); i++) {
      if constexpr (A::rank() == 1) {
        if (!close<typename A::value_type>(a[i], b[i], n)) {
          return ::testing::AssertionFailure() << "at " << i << ": " << a[i] << " vs " << b[i];
        }
      } else {
        for (I j = 0; j < a.extent(1); j++) {
          if (!close<typename A::value_type>(a[i, j], b[i, j], n)) {
            return ::testing::AssertionFailure()
                   << "at (" << i << ", " << j << "): " << a[i, j] << " vs " << b[i, j];
          }
        }
      }
    }
    return ::testing::AssertionSuccess();
  } else {
    if (close<A>(a, b, n)) {
      return ::testing::AssertionSuccess();
    }
    return ::testing::AssertionFailure() << a << " vs " << b;
  }
}

// Noncommutative 2x2 matrices with integer entries, so algorithms can be checked exactly for the
// spec's product order. Diagonal blocks with determinant 1 have exact inverses.
struct mat2 {
  double a = 0, b = 0, c = 0, d = 0;

  friend mat2 operator+(mat2 x, mat2 y) { return {x.a + y.a, x.b + y.b, x.c + y.c, x.d + y.d}; }
  friend mat2 operator-(mat2 x, mat2 y) { return {x.a - y.a, x.b - y.b, x.c - y.c, x.d - y.d}; }
  friend mat2 operator*(mat2 x, mat2 y) {
    return {x.a * y.a + x.b * y.c, x.a * y.b + x.b * y.d, x.c * y.a + x.d * y.c,
            x.c * y.b + x.d * y.d};
  }
  mat2& operator+=(mat2 y) { return *this = *this + y; }
  mat2& operator-=(mat2 y) { return *this = *this - y; }
  friend bool operator==(mat2, mat2) = default;
  friend std::ostream& operator<<(std::ostream& os, mat2 x) {
    return os << '[' << x.a << ' ' << x.b << "; " << x.c << ' ' << x.d << ']';
  }
};

inline mat2 inverse(mat2 x) {
  return {x.d, -x.b, -x.c, x.a};
}

inline constexpr auto left_divide = [](mat2 x, mat2 y) { return inverse(y) * x; };
inline constexpr auto right_divide = [](mat2 x, mat2 y) { return x * inverse(y); };

// Fills a with small integer blocks; diagonal blocks have determinant 1
template <class A>
void fill_mat2(A a, int seed) {
  using I = typename A::index_type;
  auto block = [&](I i, I j) {
    double k = double((int(i) * 7 + int(j) * 3 + seed) % 5 - 2);
    return i == j ? mat2{1, k, 0, 1} : mat2{k, 1, -k, 2};
  };
  for (I i = 0; i < a.extent(0); i++) {
    if constexpr (A::rank() == 1) {
      a[i] = block(i, I(i + 1));
    } else {
      for (I j = 0; j < a.extent(1); j++) {
        a[i, j] = block(i, j);
      }
    }
  }
}

}  // namespace test

#define EXPECT_LINALG_NEAR(...) EXPECT_TRUE(::test::near(__VA_ARGS__))
