#include <stdlinalg.hpp>

#include <concepts>
#include <cstddef>
#include <mdspan>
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
  using E = std::dextents<int, 2>;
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
  using MD = typename L::template mapping<std::dextents<int, 2>>;
  using MS = typename L::template mapping<std::extents<int, 4, 4>>;
  static_assert(std::is_trivially_copyable_v<MD>);
  static_assert(std::regular<MD>);
  static_assert(std::is_trivially_copyable_v<MS>);
  static_assert(std::regular<MS>);
}

TYPED_TEST(PackedLayout, RequiredSpanSize) {
  using L = typename TypeParam::layout;
  using MD = typename L::template mapping<std::dextents<int, 2>>;
  for (int n : {0, 1, 2, 5}) {
    MD m(std::dextents<int, 2>(n, n));
    EXPECT_EQ(m.required_span_size(), n * (n + 1) / 2);
  }
  typename L::template mapping<std::extents<int, 5, 5>> ms;
  EXPECT_EQ(ms.required_span_size(), 15);
}

// Offsets worked out by hand. Elements (i, j) and (j, i) share one, so storing the upper triangle
// by columns gives the same offsets as storing the lower triangle by rows.
TYPED_TEST(PackedLayout, KnownOffsets) {
  constexpr bool upper = std::is_same_v<typename TypeParam::triangle, upper_triangle_t>;
  constexpr bool by_column = std::is_same_v<typename TypeParam::order, column_major_t>;
  constexpr int growing[3][3] = {{0, 1, 3},  //
                                 {1, 2, 4},
                                 {3, 4, 5}};
  constexpr int shrinking[3][3] = {{0, 1, 2},  //
                                   {1, 3, 4},
                                   {2, 4, 5}};
  typename TypeParam::layout::template mapping<std::extents<int, 3, 3>> m;
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      EXPECT_EQ(m(i, j), (upper == by_column ? growing : shrinking)[i][j]) << i << ", " << j;
    }
  }
}

// Going through the triangle in storage order gives the offsets 0, 1, 2, ... without gaps
template <class Layout, class Extents>
void check_storage_order(Extents e) {
  using I = typename Extents::index_type;
  constexpr bool upper = std::is_same_v<typename Layout::triangle_type, upper_triangle_t>;
  constexpr bool by_column = std::is_same_v<typename Layout::storage_order_type, column_major_t>;
  const typename Layout::template mapping<Extents> m(e);
  I offset = 0;
  for (I line = 0; line < e.extent(0); line++) {
    for (I k = 0; k < e.extent(0); k++) {
      const I i = by_column ? k : line, j = by_column ? line : k;
      if (upper ? i <= j : i >= j) {
        EXPECT_EQ(m(i, j), offset);
        EXPECT_EQ(m(j, i), offset);
        offset++;
      }
    }
  }
  EXPECT_EQ(m.required_span_size(), offset);
}

TYPED_TEST(PackedLayout, StorageOrder) {
  using L = typename TypeParam::layout;
  for (int n : {0, 1, 2, 7}) {
    check_storage_order<L>(std::dextents<int, 2>(n, n));
  }
  check_storage_order<L>(std::extents<int, 5, 5>{});
  check_storage_order<L>(std::extents<int, 5, std::dynamic_extent>(5));
  check_storage_order<L>(std::dextents<std::size_t, 2>(6, 6));
  // The largest sizes that these index types allow
  check_storage_order<L>(std::dextents<signed char, 2>(10, 10));
  check_storage_order<L>(std::dextents<unsigned char, 2>(15, 15));
}

TYPED_TEST(PackedLayout, ConstexprAndNoexcept) {
  using M = typename TypeParam::layout::template mapping<std::extents<int, 3, 3>>;
  constexpr M m;
  static_assert(m(0, 0) == 0 && m(0, 1) == 1 && m(1, 0) == 1 && m(2, 2) == 5);
  static_assert(m.required_span_size() == 6);
  static_assert(noexcept(m(0, 0)) && noexcept(m.required_span_size()) && noexcept(m.extents()) &&
                noexcept(m.stride(0)) && noexcept(m == m) && noexcept(M(m.extents())));
}

TYPED_TEST(PackedLayout, TriangleMustMatch) {
  using stdlinalg::detail::packed_triangle_is;
  using L = typename TypeParam::layout;
  constexpr bool upper = std::is_same_v<typename TypeParam::triangle, upper_triangle_t>;
  static_assert(packed_triangle_is<L, upper_triangle_t> == upper);
  static_assert(packed_triangle_is<L, lower_triangle_t> == !upper);
}

TYPED_TEST(PackedLayout, UniqueStrided) {
  using L = typename TypeParam::layout;
  using MD = typename L::template mapping<std::dextents<int, 2>>;
  using M11 = typename L::template mapping<std::extents<int, 1, 1>>;
  using M1D = typename L::template mapping<std::extents<int, 1, std::dynamic_extent>>;

  static_assert(M11::is_always_unique() && M11::is_always_strided() && M11::is_always_exhaustive());
  static_assert(M1D::is_always_unique() && M1D::is_always_strided() && M1D::is_always_exhaustive());
  static_assert(!MD::is_always_unique() && !MD::is_always_strided() && MD::is_always_exhaustive());

  for (int n : {0, 1}) {
    MD m(std::dextents<int, 2>(n, n));
    EXPECT_TRUE(m.is_unique());
    EXPECT_TRUE(m.is_strided());
    EXPECT_TRUE(m.is_exhaustive());
    EXPECT_EQ(m.stride(0), 1);
    EXPECT_EQ(m.stride(1), 1);
  }
  for (int n : {2, 4}) {
    MD m(std::dextents<int, 2>(n, n));
    EXPECT_FALSE(m.is_unique());
    EXPECT_FALSE(m.is_strided());
    EXPECT_TRUE(m.is_exhaustive());
  }
}

TYPED_TEST(PackedLayout, ConvertingCtor) {
  using L = typename TypeParam::layout;
  using MS = typename L::template mapping<std::extents<int, 3, 3>>;
  using MD = typename L::template mapping<std::dextents<int, 2>>;
  static_assert(std::is_convertible_v<MS, MD>);
  static_assert(!std::is_convertible_v<MD, MS>);
  static_assert(std::is_constructible_v<MS, MD>);
  using M4 = typename L::template mapping<std::extents<int, 4, 4>>;
  static_assert(!std::is_constructible_v<MS, M4>);  // sizes that cannot be equal
  static_assert(std::is_convertible_v<std::extents<int, 3, 3>, MS>);

  MS ms;
  MD md = ms;
  EXPECT_EQ(md.extents().extent(0), 3);
  EXPECT_EQ(md.extents().extent(1), 3);

  MS ms2(md);
  EXPECT_EQ(ms2, md);
}

TYPED_TEST(PackedLayout, Equality) {
  using L = typename TypeParam::layout;
  using MS = typename L::template mapping<std::extents<int, 3, 3>>;
  using MD = typename L::template mapping<std::dextents<int, 2>>;
  MS ms;
  MD md3(std::dextents<int, 2>(3, 3));
  MD md4(std::dextents<int, 2>(4, 4));
  EXPECT_EQ(ms, md3);
  EXPECT_NE(ms, md4);
}

TYPED_TEST(PackedLayout, IndexCast) {
  using L = typename TypeParam::layout;
  using MD = typename L::template mapping<std::dextents<int, 2>>;
  MD m(std::dextents<int, 2>(4, 4));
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
  A[1, 3] = 42.0;
  EXPECT_EQ((A[3, 1]), 42.0);

  using MD = std::mdspan<double, std::dextents<int, 2>, L>;
  using CMD = std::mdspan<const double, std::dextents<int, 2>, L>;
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
      EXPECT_EQ((&At[i, j]), (&A[j, i]));
    }
  }
  auto Att = transposed(At);
  static_assert(std::is_same_v<decltype(Att), decltype(A)>);
}

TEST(PackedDeath, NonSquare) {
  using M = layout_blas_packed<upper_triangle_t, column_major_t>::mapping<std::dextents<int, 2>>;
  EXPECT_PRECONDITION_DEATH((void)M(std::dextents<int, 2>(3, 4)));
}

TEST(PackedDeath, NotRepresentable) {
  using M =
      layout_blas_packed<upper_triangle_t, column_major_t>::mapping<std::dextents<signed char, 2>>;
  M ok(std::dextents<signed char, 2>(10, 10));
  EXPECT_EQ(ok.required_span_size(), 55);
  EXPECT_PRECONDITION_DEATH((void)M(std::dextents<signed char, 2>(11, 11)));  // 11 * 12 > 127
}

TEST(PackedDeath, IndexOutOfRange) {
  using M = layout_blas_packed<upper_triangle_t, column_major_t>::mapping<std::dextents<int, 2>>;
  M m(std::dextents<int, 2>(3, 3));
  EXPECT_PRECONDITION_DEATH((void)m(3, 0));
  EXPECT_PRECONDITION_DEATH((void)m(-1, 0));
  EXPECT_PRECONDITION_DEATH((void)m(0, 3));
  EXPECT_PRECONDITION_DEATH((void)m(0, -1));
  // 2^32 becomes 0 when it is converted to a 32-bit int
  EXPECT_PRECONDITION_DEATH((void)m(1LL << 32, 0));
  EXPECT_PRECONDITION_DEATH((void)m(0, 1LL << 32));
}

TEST(PackedDeath, ConvertingCtor) {
  using L = layout_blas_packed<upper_triangle_t, column_major_t>;
  using From = L::mapping<std::dextents<int, 2>>;
  using To = L::mapping<std::dextents<signed char, 2>>;
  EXPECT_EQ(To(From(std::dextents<int, 2>(10, 10))).required_span_size(), 55);
  EXPECT_PRECONDITION_DEATH((void)To(From(std::dextents<int, 2>(11, 11))));
  // 257 becomes 1 when it is converted to signed char. The standard library may notice first, so
  // any message will do.
  EXPECT_DEATH((void)To(From(std::dextents<int, 2>(257, 257))), "");
  // The only mapping that is not square: 3 x 0
  using NotSquare = L::mapping<std::extents<int, 3, std::dynamic_extent>>;
  EXPECT_PRECONDITION_DEATH((void)From(NotSquare()));
}

TEST(PackedDeath, Stride) {
  using M = layout_blas_packed<upper_triangle_t, column_major_t>::mapping<std::dextents<int, 2>>;
  EXPECT_PRECONDITION_DEATH((void)M(std::dextents<int, 2>(3, 3)).stride(0));  // not strided
  EXPECT_PRECONDITION_DEATH((void)M(std::dextents<int, 2>(1, 1)).stride(2));  // no such dimension
}
