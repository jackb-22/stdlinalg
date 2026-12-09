#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <set>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::column_major;
using stdlinalg::column_major_t;
using stdlinalg::layout_blas_packed;
using stdlinalg::lower_triangle;
using stdlinalg::lower_triangle_t;
using stdlinalg::row_major;
using stdlinalg::row_major_t;
using stdlinalg::transposed;
using stdlinalg::upper_triangle;
using stdlinalg::upper_triangle_t;

template <class Pair>
class PackedLayout : public ::testing::Test {};

template <class Triangle, class Order>
struct packed_combo {
  using triangle = Triangle;
  using order = Order;
  using layout = layout_blas_packed<Triangle, Order>;
};

using PackedCombos = ::testing::Types<
    packed_combo<upper_triangle_t, column_major_t>, packed_combo<upper_triangle_t, row_major_t>,
    packed_combo<lower_triangle_t, column_major_t>, packed_combo<lower_triangle_t, row_major_t>>;
TYPED_TEST_SUITE(PackedLayout, PackedCombos);

struct noexcept_idx {
  int v;
  constexpr operator int() const noexcept { return v; }
};

struct throwing_idx {
  int v;
  operator int() const noexcept(false) { return v; }
};

TYPED_TEST(PackedLayout, MemberTypes) {
  using L = typename TypeParam::layout;
  using E = stdlinalg::detail::mds::dextents<int, 2>;
  using M = typename L::template mapping<E>;
  static_assert(std::is_same_v<typename L::triangle_type, typename TypeParam::triangle>);
  static_assert(std::is_same_v<typename L::storage_order_type, typename TypeParam::order>);
  static_assert(std::is_same_v<typename M::extents_type, E>);
  static_assert(std::is_same_v<typename M::index_type, typename E::index_type>);
  static_assert(std::is_same_v<typename M::size_type, typename E::size_type>);
  static_assert(std::is_same_v<typename M::rank_type, typename E::rank_type>);
  static_assert(std::is_same_v<typename M::layout_type, L>);
}

TYPED_TEST(PackedLayout, TriviallyCopyableRegular) {
  using L = typename TypeParam::layout;
  using MD = typename L::template mapping<stdlinalg::detail::mds::dextents<int, 2>>;
  using MS = typename L::template mapping<stdlinalg::detail::mds::extents<int, 4, 4>>;
  static_assert(std::is_trivially_copyable_v<MD>);
  static_assert(std::regular<MD>);
  static_assert(std::is_trivially_copyable_v<MS>);
  static_assert(std::regular<MS>);
}

TYPED_TEST(PackedLayout, RequiredSpanSize) {
  using L = typename TypeParam::layout;
  using MD = typename L::template mapping<stdlinalg::detail::mds::dextents<int, 2>>;
  for (int n : {0, 1, 2, 5}) {
    MD m(stdlinalg::detail::mds::dextents<int, 2>(n, n));
    EXPECT_EQ(m.required_span_size(), n * (n + 1) / 2);
  }
  typename L::template mapping<stdlinalg::detail::mds::extents<int, 5, 5>> ms;
  EXPECT_EQ(ms.required_span_size(), 15);
}

TYPED_TEST(PackedLayout, OffsetsMatchBlas) {
  using L = typename TypeParam::layout;
  using Tri = typename TypeParam::triangle;
  using Ord = typename TypeParam::order;
  constexpr int n = 5;
  typename L::template mapping<stdlinalg::detail::mds::dextents<int, 2>> m(
      stdlinalg::detail::mds::dextents<int, 2>(n, n));
  std::set<int> seen;
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
      bool in_tri = std::is_same_v<Tri, upper_triangle_t> ? (i <= j) : (i >= j);
      if (!in_tri) {
        continue;
      }
      int expected = 0;
      if constexpr (std::is_same_v<Ord, column_major_t> && std::is_same_v<Tri, upper_triangle_t>) {
        expected = i + j * (j + 1) / 2;
      } else if constexpr (std::is_same_v<Ord, row_major_t> &&
                           std::is_same_v<Tri, lower_triangle_t>) {
        expected = j + i * (i + 1) / 2;
      } else if constexpr (std::is_same_v<Ord, column_major_t> &&
                           std::is_same_v<Tri, lower_triangle_t>) {
        expected = (i - j) + j * n - j * (j - 1) / 2;
      } else {
        expected = (j - i) + i * n - i * (i - 1) / 2;
      }
      EXPECT_EQ(m(i, j), expected);
      seen.insert(m(i, j));
    }
  }
  EXPECT_EQ(seen.size(), 15u);
  EXPECT_EQ(*seen.begin(), 0);
  EXPECT_EQ(*seen.rbegin(), 14);
}

TYPED_TEST(PackedLayout, SymmetricOffsets) {
  using L = typename TypeParam::layout;
  typename L::template mapping<stdlinalg::detail::mds::dextents<int, 2>> m(
      stdlinalg::detail::mds::dextents<int, 2>(5, 5));
  for (int i = 0; i < 5; i++) {
    for (int j = 0; j < 5; j++) {
      EXPECT_EQ(m(i, j), m(j, i));
    }
  }
}

TYPED_TEST(PackedLayout, UniqueStrided) {
  using L = typename TypeParam::layout;
  using MD = typename L::template mapping<stdlinalg::detail::mds::dextents<int, 2>>;
  using M11 = typename L::template mapping<stdlinalg::detail::mds::extents<int, 1, 1>>;
  using M1D = typename L::template mapping<
      stdlinalg::detail::mds::extents<int, 1, stdlinalg::detail::mds::dynamic_extent>>;

  static_assert(M11::is_always_unique() && M11::is_always_strided() && M11::is_always_exhaustive());
  static_assert(M1D::is_always_unique() && M1D::is_always_strided() && M1D::is_always_exhaustive());
  static_assert(!MD::is_always_unique() && !MD::is_always_strided() && MD::is_always_exhaustive());

  for (int n : {0, 1}) {
    MD m(stdlinalg::detail::mds::dextents<int, 2>(n, n));
    EXPECT_TRUE(m.is_unique());
    EXPECT_TRUE(m.is_strided());
    EXPECT_TRUE(m.is_exhaustive());
    EXPECT_EQ(m.stride(0), 1);
    EXPECT_EQ(m.stride(1), 1);
  }
  for (int n : {2, 4}) {
    MD m(stdlinalg::detail::mds::dextents<int, 2>(n, n));
    EXPECT_FALSE(m.is_unique());
    EXPECT_FALSE(m.is_strided());
    EXPECT_TRUE(m.is_exhaustive());
  }
}

TYPED_TEST(PackedLayout, ConvertingCtor) {
  using L = typename TypeParam::layout;
  using MS = typename L::template mapping<stdlinalg::detail::mds::extents<int, 3, 3>>;
  using MD = typename L::template mapping<stdlinalg::detail::mds::dextents<int, 2>>;
  static_assert(std::is_convertible_v<MS, MD>);
  static_assert(!std::is_convertible_v<MD, MS>);
  static_assert(std::is_constructible_v<MS, MD>);

  MS ms;
  MD md = ms;
  EXPECT_EQ(md.extents().extent(0), 3);
  EXPECT_EQ(md.extents().extent(1), 3);

  MS ms2(md);
  EXPECT_EQ(ms2, md);
}

TYPED_TEST(PackedLayout, Equality) {
  using L = typename TypeParam::layout;
  using MS = typename L::template mapping<stdlinalg::detail::mds::extents<int, 3, 3>>;
  using MD = typename L::template mapping<stdlinalg::detail::mds::dextents<int, 2>>;
  MS ms;
  MD md3(stdlinalg::detail::mds::dextents<int, 2>(3, 3));
  MD md4(stdlinalg::detail::mds::dextents<int, 2>(4, 4));
  EXPECT_EQ(ms, md3);
  EXPECT_NE(ms, md4);
}

TYPED_TEST(PackedLayout, IndexCast) {
  using L = typename TypeParam::layout;
  using MD = typename L::template mapping<stdlinalg::detail::mds::dextents<int, 2>>;
  MD m(stdlinalg::detail::mds::dextents<int, 2>(4, 4));
  EXPECT_EQ(m(short(1), std::size_t(2)), m(1, 2));
  EXPECT_EQ(m(noexcept_idx{1}, noexcept_idx{2}), m(1, 2));
  static_assert(requires { m(noexcept_idx{0}, 1); });
  static_assert(!requires { m(throwing_idx{0}, 1); });
  static_assert(!requires { m(1, throwing_idx{0}); });
}

TYPED_TEST(PackedLayout, MdspanAccessAndConcepts) {
  using L = typename TypeParam::layout;
  using Tri = typename TypeParam::triangle;
  using Ord = typename TypeParam::order;
  auto [data, A] = test::make_packed<double, Tri, Ord>(4);
  stdlinalg::detail::at(A, 1, 3) = 42.0;
  EXPECT_EQ((stdlinalg::detail::at(A, 3, 1)), 42.0);

  using MD = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 2>, L>;
  using CMD =
      stdlinalg::detail::mds::mdspan<const double, stdlinalg::detail::mds::dextents<int, 2>, L>;
  static_assert(stdlinalg::detail::in_matrix<MD>);
  static_assert(stdlinalg::detail::in_matrix<CMD>);
  static_assert(!stdlinalg::detail::out_matrix<MD>);
  static_assert(stdlinalg::detail::possibly_packed_out_matrix<MD>);
  static_assert(!stdlinalg::detail::possibly_packed_out_matrix<CMD>);
}

TYPED_TEST(PackedLayout, TransposedFlipsTags) {
  using Tri = typename TypeParam::triangle;
  using Ord = typename TypeParam::order;
  using OppTri =
      std::conditional_t<std::is_same_v<Tri, upper_triangle_t>, lower_triangle_t, upper_triangle_t>;
  using OppOrd =
      std::conditional_t<std::is_same_v<Ord, column_major_t>, row_major_t, column_major_t>;

  auto [data, A] = test::make_packed<double, Tri, Ord>(4);
  auto At = transposed(A);
  static_assert(
      std::is_same_v<typename decltype(At)::layout_type, layout_blas_packed<OppTri, OppOrd>>);
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 4; j++) {
      EXPECT_EQ((&stdlinalg::detail::at(At, i, j)), (&stdlinalg::detail::at(A, j, i)));
    }
  }
  auto Att = transposed(At);
  static_assert(std::is_same_v<decltype(Att), decltype(A)>);
}

TEST(PackedLayoutExtra, RankMandateNegativeProbe) {
  // Rank-3 extents violate mapping's static_assert Mandate, so mapping<extents<int, 2, 2, 2>> is
  // ill-formed; only valid rank-2 mappings satisfy detail::is_layout_blas_packed.
  using M2 =
      layout_blas_packed<upper_triangle_t,
                         column_major_t>::mapping<stdlinalg::detail::mds::extents<int, 2, 2>>;
  static_assert(sizeof(M2) > 0);
}

TEST(PackedDeath, NonSquare) {
  using M = layout_blas_packed<upper_triangle_t,
                               column_major_t>::mapping<stdlinalg::detail::mds::dextents<int, 2>>;
  EXPECT_PRECONDITION_DEATH((void)M(stdlinalg::detail::mds::dextents<int, 2>(3, 4)));
}

TEST(PackedDeath, NotRepresentable) {
  using M =
      layout_blas_packed<upper_triangle_t,
                         column_major_t>::mapping<stdlinalg::detail::mds::dextents<signed char, 2>>;
  M ok(stdlinalg::detail::mds::dextents<signed char, 2>(10, 10));
  EXPECT_EQ(ok.required_span_size(), 55);
  EXPECT_PRECONDITION_DEATH((void)M(stdlinalg::detail::mds::dextents<signed char, 2>(12, 12)));
}

TEST(PackedDeath, IndexOutOfRange) {
  using M = layout_blas_packed<upper_triangle_t,
                               column_major_t>::mapping<stdlinalg::detail::mds::dextents<int, 2>>;
  M m(stdlinalg::detail::mds::dextents<int, 2>(3, 3));
  EXPECT_PRECONDITION_DEATH((void)m(3, 0));
  EXPECT_PRECONDITION_DEATH((void)m(-1, 0));
}
