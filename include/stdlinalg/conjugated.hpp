#pragma once

#include <stdlinalg/detail/accessor_policy.hpp>
#include <stdlinalg/detail/helpers.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <cstddef>
#include <type_traits>
#include <utility>

namespace stdlinalg {

// [linalg.conj.conjugatedaccessor]
// mdspan accessor that reads the complex conjugate of each element of the nested accessor.
template <class NestedAccessor>
class conjugated_accessor {
 public:
  using element_type =
      const decltype(detail::conj_if_needed(std::declval<typename NestedAccessor::element_type>()));
  using reference = std::remove_const_t<element_type>;
  using data_handle_type = typename NestedAccessor::data_handle_type;
  using offset_policy = conjugated_accessor<typename NestedAccessor::offset_policy>;

  static_assert(std::is_copy_constructible_v<reference>);
  static_assert(!std::is_reference_v<element_type>);
  static_assert(detail::accessor_policy<NestedAccessor>);

  constexpr conjugated_accessor() = default;
  constexpr conjugated_accessor(const NestedAccessor& acc) : nested_accessor_(acc) {}
  template <class OtherNestedAccessor>
    requires std::is_constructible_v<NestedAccessor, const OtherNestedAccessor&>
  explicit(!std::is_convertible_v<OtherNestedAccessor, NestedAccessor>) constexpr conjugated_accessor(
      const conjugated_accessor<OtherNestedAccessor>& other)
      : nested_accessor_(other.nested_accessor()) {}

  constexpr reference access(data_handle_type p, std::size_t i) const {
    return detail::conj_if_needed(
        typename NestedAccessor::element_type(nested_accessor_.access(p, i)));
  }

  constexpr typename offset_policy::data_handle_type offset(data_handle_type p,
                                                            std::size_t i) const {
    return nested_accessor_.offset(p, i);
  }

  constexpr const NestedAccessor& nested_accessor() const noexcept { return nested_accessor_; }

 private:
  NestedAccessor nested_accessor_{};
};

namespace detail {

template <class Accessor>
constexpr bool is_conjugated_accessor = false;

template <class NestedAccessor>
constexpr bool is_conjugated_accessor<conjugated_accessor<NestedAccessor>> = true;

namespace has_conj_impl {

template <class U>
U conj(const U&) = delete;

// conj(E) is valid for E of type T, with overload resolution performed in a context that
// includes the declaration template<class U> U conj(const U&) = delete;
template <class T>
constexpr bool has_conj = requires { conj(std::declval<T>()); };

}  // namespace has_conj_impl

}  // namespace detail

// [linalg.conj.conjugated]
// Read-only view of a whose elements are the complex conjugates of a's. Conjugating a conjugated
// view unwraps it, and a view whose elements have no conj is returned unchanged.
template <class ElementType, class Extents, class Layout, class Accessor>
constexpr auto conjugated(
    stdlinalg::detail::mds::mdspan<ElementType, Extents, Layout, Accessor> a) {
  using T = std::remove_cvref_t<ElementType>;
  if constexpr (detail::is_conjugated_accessor<Accessor>) {
    using A = std::remove_cvref_t<decltype(a.accessor().nested_accessor())>;
    using MD = stdlinalg::detail::mds::mdspan<typename A::element_type, Extents, Layout, A>;
    return MD(a.data_handle(), a.mapping(), a.accessor().nested_accessor());
  } else if constexpr (std::is_arithmetic_v<T> || !detail::has_conj_impl::has_conj<T>) {
    return a;
  } else {
    using A = conjugated_accessor<Accessor>;
    using MD = stdlinalg::detail::mds::mdspan<typename A::element_type, Extents, Layout, A>;
    return MD(a.data_handle(), a.mapping(), conjugated_accessor(a.accessor()));
  }
}

}  // namespace stdlinalg
