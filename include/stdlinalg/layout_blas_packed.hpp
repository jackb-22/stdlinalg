#pragma once

#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/macros.hpp>
#include <stdlinalg/tags.hpp>

#include <cstddef>
#include <limits>
#include <mdspan>
#include <type_traits>
#include <utility>

namespace stdlinalg {

namespace detail {

// Whether n * (n + 1) fits in IndexType; divides because the multiplication could overflow
template <class IndexType>
constexpr bool packed_size_representable(IndexType n) noexcept {
  using U = std::make_unsigned_t<IndexType>;
  constexpr U max = U(std::numeric_limits<IndexType>::max());
  if (n < IndexType(0)) {
    return false;
  }
  U un = U(n);
  return un == 0 || (un < max && un + 1 <= max / un);
}

// extents::index-cast [mdspan.extents.expo]: integers keep their type, so that they can be checked
// before they are converted to IndexType
template <class IndexType, class T>
constexpr auto index_cast(T&& i) noexcept {
  if constexpr (std::is_integral_v<std::remove_cvref_t<T>> &&
                !std::is_same_v<std::remove_cvref_t<T>, bool>) {
    return i;
  } else {
    return static_cast<IndexType>(std::forward<T>(i));
  }
}

// 0 <= i < n. The + turns character types, which std::cmp_less does not accept, into integers.
template <class Index, class IndexType>
constexpr bool index_in_range(Index i, IndexType n) noexcept {
  return std::cmp_greater_equal(+i, 0) && std::cmp_less(+i, n);
}

}  // namespace detail

// [linalg.layout.packed]
// Layout of a square matrix that stores only one triangle, without gaps (BLAS SP, HP and TP).
// StorageOrder says whether the triangle is stored row by row or column by column. Elements (i, j)
// and (j, i) are the same element in memory.
template <class Triangle, class StorageOrder>
class layout_blas_packed {
 public:
  using triangle_type = Triangle;
  using storage_order_type = StorageOrder;

  template <class Extents>
  struct mapping {
    static_assert(std::is_same_v<Triangle, upper_triangle_t> ||
                  std::is_same_v<Triangle, lower_triangle_t>);
    static_assert(std::is_same_v<StorageOrder, column_major_t> ||
                  std::is_same_v<StorageOrder, row_major_t>);
    static_assert(detail::is_extents<Extents>);
    static_assert(Extents::rank() == 2);
    static_assert(Extents::static_extent(0) == std::dynamic_extent ||
                  Extents::static_extent(1) == std::dynamic_extent ||
                  Extents::static_extent(0) == Extents::static_extent(1));
    static_assert(Extents::rank_dynamic() != 0 ||
                  detail::packed_size_representable<typename Extents::index_type>(
                      static_cast<typename Extents::index_type>(Extents::static_extent(0))));

   public:
    using extents_type = Extents;
    using index_type = typename extents_type::index_type;
    using size_type = typename extents_type::size_type;
    using rank_type = typename extents_type::rank_type;
    using layout_type = layout_blas_packed;

    constexpr mapping() noexcept = default;
    constexpr mapping(const mapping&) noexcept = default;

    constexpr mapping(const extents_type& e) noexcept : extents_(e) {
      STDLINALG_PRECONDITION(detail::packed_size_representable<index_type>(e.extent(0)) &&
                             e.extent(0) == e.extent(1));
    }

    template <class OtherExtents>
      requires std::is_constructible_v<extents_type, OtherExtents>
    constexpr explicit(!std::is_convertible_v<OtherExtents, extents_type>)
        mapping(const mapping<OtherExtents>& other) noexcept
        : extents_(other.extents()) {
      STDLINALG_PRECONDITION(std::in_range<index_type>(other.extents().extent(0)) &&
                             detail::packed_size_representable<index_type>(
                                 static_cast<index_type>(other.extents().extent(0))) &&
                             std::cmp_equal(other.extents().extent(0), other.extents().extent(1)));
    }

    constexpr mapping& operator=(const mapping&) noexcept = default;

    constexpr const extents_type& extents() const noexcept { return extents_; }

    constexpr index_type required_span_size() const noexcept {
      index_type n = extents_.extent(0);
      return static_cast<index_type>(n * (n + 1) / 2);
    }

    template <class Index0, class Index1>
      requires(std::is_convertible_v<Index0, index_type> &&
               std::is_convertible_v<Index1, index_type> &&
               std::is_nothrow_constructible_v<index_type, Index0> &&
               std::is_nothrow_constructible_v<index_type, Index1>)
    constexpr index_type operator()(Index0 ind0, Index1 ind1) const noexcept {
      const auto row = detail::index_cast<index_type>(std::move(ind0));
      const auto col = detail::index_cast<index_type>(std::move(ind1));
      const index_type n = extents_.extent(0);
      // Comes before the conversion to index_type, which could wrap a bad index into range
      STDLINALG_PRECONDITION(detail::index_in_range(row, n) && detail::index_in_range(col, n));
      index_type i = static_cast<index_type>(row);
      index_type j = static_cast<index_type>(col);
      // (j, i) is the same element, so only i <= j is left to handle
      if (i > j) {
        std::swap(i, j);
      }
      if constexpr ((std::is_same_v<StorageOrder, column_major_t> &&
                     std::is_same_v<Triangle, upper_triangle_t>) ||
                    (std::is_same_v<StorageOrder, row_major_t> &&
                     std::is_same_v<Triangle, lower_triangle_t>)) {
        // Lines (rows or columns) get longer: 1 + 2 + ... + j elements come before line j
        return static_cast<index_type>(i + j * (j + 1) / 2);
      } else {
        // Lines get shorter: n + (n - 1) + ... + (n - i + 1) elements come before line i, and
        // j - i more before this one
        return static_cast<index_type>(j + n * i - i * (i + 1) / 2);
      }
    }

    static constexpr bool is_always_unique() noexcept {
      return (extents_type::static_extent(0) != std::dynamic_extent &&
              extents_type::static_extent(0) < 2) ||
             (extents_type::static_extent(1) != std::dynamic_extent &&
              extents_type::static_extent(1) < 2);
    }

    static constexpr bool is_always_exhaustive() noexcept { return true; }
    static constexpr bool is_always_strided() noexcept { return is_always_unique(); }

    constexpr bool is_unique() const noexcept { return extents_.extent(0) < 2; }
    constexpr bool is_exhaustive() const noexcept { return true; }
    constexpr bool is_strided() const noexcept { return extents_.extent(0) < 2; }

    constexpr index_type stride([[maybe_unused]] rank_type r) const noexcept {
      STDLINALG_PRECONDITION(is_strided() && r < extents_type::rank());
      return 1;
    }

    template <class OtherExtents>
    friend constexpr bool operator==(const mapping& x, const mapping<OtherExtents>& y) noexcept {
      return x.extents() == y.extents();
    }

   private:
    extents_type extents_{};
  };
};

}  // namespace stdlinalg
