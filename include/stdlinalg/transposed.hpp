#pragma once

#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/macros.hpp>
#include <stdlinalg/detail/mdspan.hpp>
#include <stdlinalg/tags.hpp>

#include <array>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <version>

namespace stdlinalg {

template <class Layout>
class layout_transpose;

namespace detail {

// [linalg.transp.helpers]
template <class IndexType, std::size_t InputExtent0, std::size_t InputExtent1>
constexpr stdlinalg::detail::mds::extents<IndexType, InputExtent1, InputExtent0> transpose_extents(
    const stdlinalg::detail::mds::extents<IndexType, InputExtent0, InputExtent1>& in) {
  return stdlinalg::detail::mds::extents<IndexType, InputExtent1, InputExtent0>(in.extent(1),
                                                                                in.extent(0));
}

template <class InputExtents>
using transpose_extents_t = decltype(transpose_extents(std::declval<InputExtents>()));

template <class Layout>
struct transpose_layout {
  using type = layout_transpose<Layout>;
};

template <>
struct transpose_layout<stdlinalg::detail::mds::layout_left> {
  using type = stdlinalg::detail::mds::layout_right;
};

template <>
struct transpose_layout<stdlinalg::detail::mds::layout_right> {
  using type = stdlinalg::detail::mds::layout_left;
};

template <>
struct transpose_layout<stdlinalg::detail::mds::layout_stride> {
  using type = stdlinalg::detail::mds::layout_stride;
};

template <class Triangle, class StorageOrder>
struct transpose_layout<layout_blas_packed<Triangle, StorageOrder>> {
  using type = layout_blas_packed<std::conditional_t<std::is_same_v<Triangle, upper_triangle_t>,
                                                     lower_triangle_t, upper_triangle_t>,
                                  std::conditional_t<std::is_same_v<StorageOrder, column_major_t>,
                                                     row_major_t, column_major_t>>;
};

template <class Layout>
struct transpose_layout<layout_transpose<Layout>> {
  using type = Layout;
};

#if !defined(STDLINALG_USE_EXPERIMENTAL_MDSPAN) && defined(__cpp_lib_submdspan) && \
    __cpp_lib_submdspan >= 202403L
template <std::size_t PaddingValue>
struct transpose_layout<std::layout_left_padded<PaddingValue>> {
  using type = std::layout_right_padded<PaddingValue>;
};

template <std::size_t PaddingValue>
struct transpose_layout<std::layout_right_padded<PaddingValue>> {
  using type = std::layout_left_padded<PaddingValue>;
};

template <class Layout>
constexpr int padded_stride = -1;

template <std::size_t PaddingValue>
constexpr int padded_stride<std::layout_left_padded<PaddingValue>> = 1;

template <std::size_t PaddingValue>
constexpr int padded_stride<std::layout_right_padded<PaddingValue>> = 0;
#endif

template <class Layout>
constexpr bool is_layout_transpose = false;

template <class Layout>
constexpr bool is_layout_transpose<layout_transpose<Layout>> = true;

}  // namespace detail

// [linalg.transp.layout.transpose]
template <class Layout>
class layout_transpose {
 public:
  using nested_layout_type = Layout;

  template <class Extents>
  struct mapping {
    static_assert(detail::is_extents<Extents>);
    static_assert(Extents::rank() == 2);

   private:
    using nested_mapping_type =
        typename Layout::template mapping<detail::transpose_extents_t<Extents>>;

   public:
    using extents_type = Extents;
    using index_type = typename extents_type::index_type;
    using size_type = typename extents_type::size_type;
    using rank_type = typename extents_type::rank_type;
    using layout_type = layout_transpose;

    constexpr explicit mapping(const nested_mapping_type& map)
        : nested_mapping_(map), extents_(detail::transpose_extents(map.extents())) {}

    constexpr const extents_type& extents() const noexcept { return extents_; }

    constexpr index_type required_span_size() const { return nested_mapping_.required_span_size(); }

    template <class Index0, class Index1>
    constexpr index_type operator()(Index0 ind0, Index1 ind1) const {
      return nested_mapping_(ind1, ind0);
    }

    constexpr const nested_mapping_type& nested_mapping() const noexcept { return nested_mapping_; }

    static constexpr bool is_always_unique() noexcept {
      return nested_mapping_type::is_always_unique();
    }
    static constexpr bool is_always_exhaustive() noexcept {
      return nested_mapping_type::is_always_exhaustive();
    }
    static constexpr bool is_always_strided() noexcept {
      return nested_mapping_type::is_always_strided();
    }

    constexpr bool is_unique() const { return nested_mapping_.is_unique(); }
    constexpr bool is_exhaustive() const { return nested_mapping_.is_exhaustive(); }
    constexpr bool is_strided() const { return nested_mapping_.is_strided(); }

    constexpr index_type stride(std::size_t r) const {
      STDLINALG_PRECONDITION(is_strided() && r < 2);
      return nested_mapping_.stride(r == 0 ? 1 : 0);
    }

    template <class OtherExtents>
    friend constexpr bool operator==(const mapping& x, const mapping<OtherExtents>& y)
      requires requires {
        { x.nested_mapping() == y.nested_mapping() } -> std::convertible_to<bool>;
      }
    {
      return x.nested_mapping() == y.nested_mapping();
    }

   private:
    nested_mapping_type nested_mapping_;
    extents_type extents_;
  };
};

// [linalg.transp.transposed]
template <class ElementType, class Extents, class Layout, class Accessor>
constexpr auto transposed(
    stdlinalg::detail::mds::mdspan<ElementType, Extents, Layout, Accessor> a) {
  static_assert(Extents::rank() == 2);
  using M = typename detail::transpose_layout<Layout>::type::template mapping<
      detail::transpose_extents_t<Extents>>;
  auto e = detail::transpose_extents(a.mapping().extents());
  auto view = [&](const auto& m) {
    return stdlinalg::detail::mds::mdspan(a.data_handle(), m, a.accessor());
  };

  if constexpr (std::is_same_v<Layout, stdlinalg::detail::mds::layout_left> ||
                std::is_same_v<Layout, stdlinalg::detail::mds::layout_right> ||
                detail::is_layout_blas_packed<Layout>) {
    return view(M(e));
  } else if constexpr (std::is_same_v<Layout, stdlinalg::detail::mds::layout_stride>) {
    return view(M(e, std::array{a.stride(1), a.stride(0)}));
  } else if constexpr (detail::is_layout_transpose<Layout>) {
    return view(a.mapping().nested_mapping());
#if !defined(STDLINALG_USE_EXPERIMENTAL_MDSPAN) && defined(__cpp_lib_submdspan) && \
    __cpp_lib_submdspan >= 202403L
  } else if constexpr (detail::padded_stride<Layout> >= 0) {
    // Deviates from N5054's M(e, a.stride(1)) / M(e, a.stride(0)): the stride is not a valid
    // padding value when padding_value is static and does not divide the extent, or when the
    // padded extent is 0 (the constructor requires pad == padding_value and pad > 0). Both
    // branches give the same stride as a. See #55; reported upstream in #56.
    if constexpr (M::padding_value != stdlinalg::detail::mds::dynamic_extent) {
      return view(M(e));
    } else {
      auto s = a.stride(detail::padded_stride<Layout>);
      return view(M(e, s == 0 ? 1 : s));  // LEAST-MULTIPLE-AT-LEAST(1, 0) == 0
    }
#endif
  } else {
    return view(M(a.mapping()));
  }
}

}  // namespace stdlinalg
