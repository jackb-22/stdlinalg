#pragma once

#include <stdlinalg.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <mdspan>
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

}  // namespace test

#define EXPECT_LINALG_NEAR(...) EXPECT_TRUE(::test::near(__VA_ARGS__))
