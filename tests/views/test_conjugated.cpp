#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <array>
#include <complex>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::conjugated;
using stdlinalg::conjugated_accessor;

namespace user {

// A non-arithmetic type with its own conj, found by ADL
struct num {
  double re = 0, im = 0;
  friend bool operator==(num, num) = default;
};
constexpr num conj(const num& x) {
  return {x.re, -x.im};
}

// A non-arithmetic type with no conj
struct plain {
  double v = 0;
  friend bool operator==(plain, plain) = default;
};

}  // namespace user

template <class T, class Extents = stdlinalg::detail::mds::dextents<int, 2>,
          class Layout = stdlinalg::detail::mds::layout_right,
          class Accessor = stdlinalg::detail::mds::default_accessor<T>>
using conj_t = decltype(conjugated(
    std::declval<stdlinalg::detail::mds::mdspan<T, Extents, Layout, Accessor>>()));

template <class T>
using conj_acc = conjugated_accessor<stdlinalg::detail::mds::default_accessor<T>>;

using cd = std::complex<double>;
using E = stdlinalg::detail::mds::dextents<int, 2>;
using S = stdlinalg::detail::mds::extents<int, 3, 2>;

// Returns: conjugated_accessor<Accessor> when conj(E) is valid
static_assert(std::is_same_v<conj_t<cd>,
                             stdlinalg::detail::mds::mdspan<
                                 const cd, E, stdlinalg::detail::mds::layout_right, conj_acc<cd>>>);
static_assert(
    std::is_same_v<conj_t<const cd, S, stdlinalg::detail::mds::layout_left>,
                   stdlinalg::detail::mds::mdspan<const cd, S, stdlinalg::detail::mds::layout_left,
                                                  conj_acc<const cd>>>);
static_assert(
    std::is_same_v<conj_t<user::num>, stdlinalg::detail::mds::mdspan<
                                          const user::num, E, stdlinalg::detail::mds::layout_right,
                                          conj_acc<user::num>>>);

// Returns: a itself for arithmetic types and for types without conj
static_assert(std::is_same_v<conj_t<double>, stdlinalg::detail::mds::mdspan<double, E>>);
static_assert(
    std::is_same_v<conj_t<const float, S>, stdlinalg::detail::mds::mdspan<const float, S>>);
static_assert(std::is_same_v<conj_t<int>, stdlinalg::detail::mds::mdspan<int, E>>);
static_assert(std::is_same_v<conj_t<user::plain>, stdlinalg::detail::mds::mdspan<user::plain, E>>);

// Returns: conjugating a conjugated view unwraps it to the nested accessor
static_assert(
    std::is_same_v<conj_t<const cd, E, stdlinalg::detail::mds::layout_right, conj_acc<cd>>,
                   stdlinalg::detail::mds::mdspan<cd, E, stdlinalg::detail::mds::layout_right,
                                                  stdlinalg::detail::mds::default_accessor<cd>>>);

// conjugated_accessor member types
static_assert(std::is_same_v<conj_acc<cd>::element_type, const cd>);
static_assert(std::is_same_v<conj_acc<cd>::reference, cd>);
static_assert(std::is_same_v<conj_acc<cd>::data_handle_type, cd*>);
static_assert(std::is_same_v<conj_acc<cd>::offset_policy, conj_acc<cd>>);
static_assert(std::is_same_v<conj_acc<const float>::element_type, const float>);

// Converting constructor: implicit exactly when the nested accessors convert implicitly, and
// absent when they do not convert at all
static_assert(std::is_convertible_v<conj_acc<cd>, conj_acc<const cd>>);
static_assert(!std::is_constructible_v<conj_acc<cd>, conj_acc<const cd>>);
static_assert(std::is_nothrow_default_constructible_v<conj_acc<cd>>);

// conjugated is usable in constant expressions
static_assert([] {
  std::array<cd, 2> d{cd(1, 2), cd(3, -4)};
  auto c = conjugated(stdlinalg::detail::mds::mdspan(d.data(), 2));
  return c[0] == cd(1, -2) && c[1] == cd(3, 4) && conjugated(c)[1] == cd(3, -4);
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
class Conjugated : public ::testing::Test {};
TYPED_TEST_SUITE(Conjugated, test::ValueTypes);

template <class T, class Layout, class Extents>
void check(Extents e) {
  auto [a, A] = test::make<T, Layout>(e, 1);
  auto C = conjugated(A);
  auto CC = conjugated(C);
  static_assert(std::is_same_v<decltype(CC), decltype(A)>);
  ASSERT_EQ(C.extents(), A.extents());
  EXPECT_EQ(C.mapping(), A.mapping());
  EXPECT_EQ(C.data_handle(), A.data_handle());
  if constexpr (Extents::rank() == 1) {
    for (int i = 0; i < A.extent(0); i++) {
      EXPECT_EQ(C[i], expected_conj(A[i]));
      EXPECT_EQ(CC[i], A[i]);
    }
  } else {
    for (int i = 0; i < A.extent(0); i++) {
      for (int j = 0; j < A.extent(1); j++) {
        EXPECT_EQ((stdlinalg::detail::at(C, i, j)), expected_conj(stdlinalg::detail::at(A, i, j)));
        EXPECT_EQ((stdlinalg::detail::at(CC, i, j)), (stdlinalg::detail::at(A, i, j)));
      }
    }
  }
}

template <class T, class Extents>
void check_layouts(Extents e) {
  check<T, stdlinalg::detail::mds::layout_left>(e);
  check<T, stdlinalg::detail::mds::layout_right>(e);
  check<T, stdlinalg::detail::mds::layout_stride>(e);
}

TYPED_TEST(Conjugated, ReadsConjugates) {
  check_layouts<TypeParam>(stdlinalg::detail::mds::dextents<int, 1>(7));
  check_layouts<TypeParam>(stdlinalg::detail::mds::extents<int, 4>{});
  check_layouts<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(3, 5));
  check_layouts<TypeParam>(stdlinalg::detail::mds::extents<int, 2, 3>{});
  check_layouts<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(0, 4));
}

TEST(Conjugated, IsALiveViewOfItsInput) {
  std::vector<cd> v{{1, 2}, {3, 4}};
  auto C = conjugated(stdlinalg::detail::mds::mdspan(v.data(), 2));
  v[1] = {5, 6};
  EXPECT_EQ(C[1], cd(5, -6));
}

TEST(Conjugated, UserTypes) {
  std::vector<user::num> n{{1, 2}, {3, -4}};
  auto C = conjugated(stdlinalg::detail::mds::mdspan(n.data(), 2));
  EXPECT_EQ(C[0], (user::num{1, -2}));
  EXPECT_EQ(C[1], (user::num{3, 4}));

  std::vector<user::plain> p{{1}, {2}};
  auto P = stdlinalg::detail::mds::mdspan(p.data(), 2);
  EXPECT_EQ(conjugated(P).data_handle(), P.data_handle());
}

TEST(Conjugated, AccessorMembers) {
  std::array<cd, 3> d{cd(1, 1), cd(2, 2), cd(3, 3)};
  conj_acc<cd> acc(stdlinalg::detail::mds::default_accessor<cd>{});
  EXPECT_EQ(acc.access(d.data(), 2), cd(3, -3));
  EXPECT_EQ(acc.offset(d.data(), 1), d.data() + 1);
  static_assert(std::is_same_v<decltype(acc.nested_accessor()),
                               const stdlinalg::detail::mds::default_accessor<cd>&>);

  conj_acc<const cd> to_const = acc;
  EXPECT_EQ(to_const.access(d.data(), 0), cd(1, -1));
}

// The example in [linalg.conj.conjugated]
TEST(Conjugated, SpecExample) {
  std::array<cd, 10> c;
  std::array<double, 10> r;
  for (int i = 0; i < 10; i++) {
    c[std::size_t(i)] = cd(i, 10 - i);
    r[std::size_t(i)] = i - 4.5;
  }

  stdlinalg::detail::mds::mdspan<cd, stdlinalg::detail::mds::extents<int, 10>> a(c.data());
  auto a_conj = conjugated(a);
  auto a_conj_conj = conjugated(a_conj);
  for (int i = 0; i < a.extent(0); ++i) {
    EXPECT_EQ(a_conj[i], std::conj(a[i]));
    EXPECT_EQ(a_conj_conj[i], a[i]);
  }

  stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::extents<int, 10>> b(r.data());
  auto b_conj = conjugated(b);
  auto b_conj_conj = conjugated(b_conj);
  for (int i = 0; i < b.extent(0); ++i) {
    EXPECT_EQ(b_conj[i], b[i]);
    EXPECT_EQ(b_conj_conj[i], b[i]);
  }
}
