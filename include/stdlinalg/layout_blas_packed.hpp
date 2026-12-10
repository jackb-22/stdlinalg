#pragma once

#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/macros.hpp>
#include <stdlinalg/detail/mdspan.hpp>
#include <stdlinalg/tags.hpp>

#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

namespace stdlinalg {

namespace detail {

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

template <class IndexType, class T>
constexpr IndexType index_cast(T&& i) noexcept {
  if constexpr (std::is_integral_v<std::remove_cvref_t<T>> &&
                !std::is_same_v<std::remove_cvref_t<T>, bool>) {
    return static_cast<IndexType>(i);
  } else {
    return static_cast<IndexType>(std::forward<T>(i));
  }
}

}  // namespace detail

// [linalg.layout.packed]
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
    static_assert(Extents::static_extent(0) == stdlinalg::detail::mds::dynamic_extent ||
                  Extents::static_extent(1) == stdlinalg::detail::mds::dynamic_extent ||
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
      index_type i = detail::index_cast<index_type>(std::move(ind0));
      index_type j = detail::index_cast<index_type>(std::move(ind1));
      index_type n = extents_.extent(0);
      STDLINALG_PRECONDITION(std::cmp_greater_equal(i, 0) && std::cmp_less(i, n) &&
                             std::cmp_greater_equal(j, 0) && std::cmp_less(j, n));
      if (i > j) {
        std::swap(i, j);
      }
      if constexpr ((std::is_same_v<StorageOrder, column_major_t> &&
                     std::is_same_v<Triangle, upper_triangle_t>) ||
                    (std::is_same_v<StorageOrder, row_major_t> &&
                     std::is_same_v<Triangle, lower_triangle_t>)) {
        return static_cast<index_type>(i + j * (j + 1) / 2);
      } else {
        return static_cast<index_type>(j + n * i - i * (i + 1) / 2);
      }
    }

    static constexpr bool is_always_unique() noexcept {
      return (extents_type::static_extent(0) != stdlinalg::detail::mds::dynamic_extent &&
              extents_type::static_extent(0) < 2) ||
             (extents_type::static_extent(1) != stdlinalg::detail::mds::dynamic_extent &&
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
