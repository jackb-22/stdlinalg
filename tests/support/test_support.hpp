#pragma once
#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>
#include <stdlinalg/detail/precision.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <execution>
#include <limits>
#include <ostream>
#include <random>
#include <type_traits>
#include <vector>
#include <version>

#include <gtest/gtest.h>

namespace test {

using ValueTypes = ::testing::Types<float, double, std::complex<float>, std::complex<double>>;
using IntegralTypes = ::testing::Types<int, unsigned, short>;

#if defined(__cpp_lib_execution)
template <class P>
struct Pol {
  static const P& get();
};

template <>
inline const std::execution::sequenced_policy& Pol<std::execution::sequenced_policy>::get() {
  return std::execution::seq;
}
template <>
inline const std::execution::parallel_policy& Pol<std::execution::parallel_policy>::get() {
  return std::execution::par;
}
template <>
inline const std::execution::parallel_unsequenced_policy&
Pol<std::execution::parallel_unsequenced_policy>::get() {
  return std::execution::par_unseq;
}
template <>
inline const std::execution::unsequenced_policy& Pol<std::execution::unsequenced_policy>::get() {
  return std::execution::unseq;
}

using PolicyTypes =
    ::testing::Types<Pol<std::execution::sequenced_policy>, Pol<std::execution::parallel_policy>,
                     Pol<std::execution::parallel_unsequenced_policy>,
                     Pol<std::execution::unsequenced_policy>>;
#endif

template <class T>
using real_t = decltype(std::abs(T{}));

struct layout_stride_row {};

template <class T, class Extents, class Layout>
struct owned {
  std::vector<T> data;
  stdlinalg::detail::mds::mdspan<T, Extents, Layout> view;
};

template <class Layout, class Extents>
auto mapping(Extents e) {
  if constexpr (std::is_same_v<Layout, stdlinalg::detail::mds::layout_stride>) {
    using I = typename Extents::index_type;
    std::array<I, Extents::rank()> s;
    I stride = 2;
    for (std::size_t r = 0; r < Extents::rank(); r++) {
      s[r] = stride;
      stride *= std::max(e.extent(r), I(1));
    }
    return stdlinalg::detail::mds::layout_stride::mapping<Extents>(e, s);
  } else if constexpr (std::is_same_v<Layout, layout_stride_row>) {
    using I = typename Extents::index_type;
    std::array<I, Extents::rank()> s;
    I stride = 2;
    for (std::size_t k = Extents::rank(); k > 0; k--) {
      std::size_t r = k - 1;
      s[r] = stride;
      stride *= std::max(e.extent(r), I(1));
    }
    return stdlinalg::detail::mds::layout_stride::mapping<Extents>(e, s);
  } else {
    return typename Layout::template mapping<Extents>(e);
  }
}

template <class T, class Layout = stdlinalg::detail::mds::layout_right, class Extents>
auto make(Extents e, unsigned seed = 1) {
  auto m = mapping<Layout>(e);
  using ActualLayout = typename decltype(m)::layout_type;
  std::vector<T> data(std::size_t(m.required_span_size()));
  std::mt19937 g(seed);
  for (auto& x : data) {
    if constexpr (std::is_integral_v<T>) {
      std::uniform_int_distribution<long long> u(std::is_signed_v<T> ? -9 : 0, 9);
      x = static_cast<T>(u(g));
    } else if constexpr (std::is_arithmetic_v<T>) {
      std::uniform_real_distribution<real_t<T>> u(-1, 1);
      x = u(g);
    } else {
      std::uniform_real_distribution<real_t<T>> u(-1, 1);
      auto re = u(g);
      x = T(re, u(g));
    }
  }
  auto p = data.data();
  return owned<T, Extents, ActualLayout>{std::move(data), {p, m}};
}

template <class T, class Triangle, class StorageOrder>
auto make_packed(int n, unsigned seed = 1) {
  return make<T, stdlinalg::layout_blas_packed<Triangle, StorageOrder>>(
      stdlinalg::detail::mds::dextents<int, 2>(n, n), seed);
}

template <class T, class Triangle, class StorageOrder, int N>
auto make_packed(unsigned seed = 1) {
  return make<T, stdlinalg::layout_blas_packed<Triangle, StorageOrder>>(
      stdlinalg::detail::mds::extents<int, N, N>{}, seed);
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
  if constexpr (stdlinalg::detail::is_layout_blas_packed<typename A::layout_type>) {
    if constexpr (unit) {
      for (typename A::index_type i = 0; i < a.extent(0); i++) {
        stdlinalg::detail::at(a, i, i) = nan;
      }
    }
  } else {
    for (typename A::index_type i = 0; i < a.extent(0); i++) {
      for (typename A::index_type j = 0; j < a.extent(1); j++) {
        if ((upper ? i > j : i < j) || (unit && i == j)) {
          stdlinalg::detail::at(a, i, j) = nan;
        }
      }
    }
  }
}

template <class A, one_of<stdlinalg::upper_triangle_t, stdlinalg::lower_triangle_t> Triangle,
          class T>
void fill_outside(A a, Triangle, T val) {
  if constexpr (!stdlinalg::detail::is_layout_blas_packed<typename A::layout_type>) {
    constexpr bool upper = std::is_same_v<Triangle, stdlinalg::upper_triangle_t>;
    for (typename A::index_type i = 0; i < a.extent(0); i++) {
      for (typename A::index_type j = 0; j < a.extent(1); j++) {
        if (upper ? i > j : i < j) {
          stdlinalg::detail::at(a, i, j) = val;
        }
      }
    }
  }
}

template <class A, one_of<stdlinalg::upper_triangle_t, stdlinalg::lower_triangle_t> Triangle,
          class T>
bool outside_unchanged(A a, Triangle, T val) {
  if constexpr (stdlinalg::detail::is_layout_blas_packed<typename A::layout_type>) {
    return true;
  } else {
    constexpr bool upper = std::is_same_v<Triangle, stdlinalg::upper_triangle_t>;
    for (typename A::index_type i = 0; i < a.extent(0); i++) {
      for (typename A::index_type j = 0; j < a.extent(1); j++) {
        if (upper ? i > j : i < j) {
          using Elem = typename A::value_type;
          if constexpr (std::is_floating_point_v<Elem>) {
            if (std::isnan(val)) {
              if (!std::isnan(stdlinalg::detail::at(a, i, j))) {
                return false;
              }
              continue;
            }
          } else if constexpr (stdlinalg::detail::is_complex<Elem>) {
            if (std::isnan(val.real()) || std::isnan(val.imag())) {
              if (!std::isnan(stdlinalg::detail::at(a, i, j).real()) &&
                  !std::isnan(stdlinalg::detail::at(a, i, j).imag())) {
                return false;
              }
              continue;
            }
          }
          if (!(stdlinalg::detail::at(a, i, j) == val)) {
            return false;
          }
        }
      }
    }
    return true;
  }
}

template <class A>
void force_real_diagonal(A a) {
  for (typename A::index_type i = 0; i < a.extent(0); i++) {
    stdlinalg::detail::at(a, i, i) =
        stdlinalg::detail::real_if_needed(stdlinalg::detail::at(a, i, i));
  }
}

enum class matrix_kind { symmetric, hermitian, triangular };

template <class A, one_of<stdlinalg::upper_triangle_t, stdlinalg::lower_triangle_t> Triangle,
          one_of<stdlinalg::implicit_unit_diagonal_t, stdlinalg::explicit_diagonal_t> Diagonal =
              stdlinalg::explicit_diagonal_t>
auto dense(A a, Triangle, matrix_kind kind, Diagonal = Diagonal()) {
  using T = std::remove_cv_t<typename A::value_type>;
  using I = typename A::index_type;
  I n = a.extent(0);
  auto e = stdlinalg::detail::mds::dextents<I, 2>(n, n);
  std::vector<T> data(std::size_t(n) * std::size_t(n));
  auto p = data.data();
  stdlinalg::detail::mds::mdspan<T, stdlinalg::detail::mds::dextents<I, 2>> out(p, e);
  constexpr bool upper = std::is_same_v<Triangle, stdlinalg::upper_triangle_t>;
  for (I i = 0; i < n; i++) {
    for (I j = 0; j < n; j++) {
      if (i == j) {
        if (kind == matrix_kind::triangular &&
            std::is_same_v<Diagonal, stdlinalg::implicit_unit_diagonal_t>) {
          stdlinalg::detail::at(out, i, j) = T(1);
        } else if (kind == matrix_kind::hermitian) {
          stdlinalg::detail::at(out, i, j) =
              T(stdlinalg::detail::real_if_needed(stdlinalg::detail::at(a, i, i)));
        } else {
          stdlinalg::detail::at(out, i, j) = stdlinalg::detail::at(a, i, i);
        }
      } else if (upper ? i < j : i > j) {
        stdlinalg::detail::at(out, i, j) = stdlinalg::detail::at(a, i, j);
      } else if (kind == matrix_kind::symmetric) {
        stdlinalg::detail::at(out, i, j) = stdlinalg::detail::at(a, j, i);
      } else if (kind == matrix_kind::hermitian) {
        stdlinalg::detail::at(out, i, j) =
            stdlinalg::detail::conj_if_needed(stdlinalg::detail::at(a, j, i));
      } else {
        stdlinalg::detail::at(out, i, j) = T{};
      }
    }
  }
  return owned<T, stdlinalg::detail::mds::dextents<I, 2>, stdlinalg::detail::mds::layout_right>{
      std::move(data), out};
}

template <class A, class X, class Y>
void ref_gemv(A a, X x, Y y) {
  using IY = typename Y::index_type;
  using IX = typename X::index_type;
  using T = typename Y::value_type;
  for (IY i = 0; i < y.extent(0); i++) {
    T s{};
    for (IX j = 0; j < x.extent(0); j++) {
      s += stdlinalg::detail::at(a, i, j) * x[j];
    }
    y[i] = s;
  }
}

template <class A, class B, class C>
void ref_gemm(A a, B b, C c) {
  using IC = typename C::index_type;
  using IA = typename A::index_type;
  using T = typename C::value_type;
  for (IC i = 0; i < c.extent(0); i++) {
    for (IC j = 0; j < c.extent(1); j++) {
      T s{};
      for (IA k = 0; k < a.extent(1); k++) {
        s += stdlinalg::detail::at(a, i, k) * stdlinalg::detail::at(b, k, j);
      }
      stdlinalg::detail::at(c, i, j) = s;
    }
  }
}

template <class T>
bool close(T a, T b, double n) {
  if constexpr (!std::is_arithmetic_v<T> && !stdlinalg::detail::is_complex<T>) {
    (void)n;
    return a == b;
  } else {
    if (!std::isfinite(double(std::abs(a))) || !std::isfinite(double(std::abs(b)))) {
      return a == b;
    }
    double tol = 16 * std::max(n, 1.0) * std::numeric_limits<real_t<T>>::epsilon();
    return std::abs(a - b) <= tol * std::max({1.0, double(std::abs(a)), double(std::abs(b))});
  }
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
          if (!close<typename A::value_type>(stdlinalg::detail::at(a, i, j),
                                             stdlinalg::detail::at(b, i, j), n)) {
            return ::testing::AssertionFailure()
                   << "at (" << i << ", " << j << "): " << stdlinalg::detail::at(a, i, j) << " vs "
                   << stdlinalg::detail::at(b, i, j);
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
        stdlinalg::detail::at(a, i, j) = block(i, j);
      }
    }
  }
}

}  // namespace test

#define EXPECT_LINALG_NEAR(...) EXPECT_TRUE(::test::near(__VA_ARGS__))
#define EXPECT_PRECONDITION_DEATH(...)                               \
  do {                                                               \
    GTEST_FLAG_SET(death_test_style, "threadsafe");                  \
    EXPECT_DEATH({ __VA_ARGS__; }, "stdlinalg precondition failed"); \
  } while (0)
