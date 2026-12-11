#pragma once

#include <stdlinalg/detail/accessor_policy.hpp>
#include <stdlinalg/detail/macros.hpp>

#include <concepts>
#include <cstddef>
#include <mdspan>
#include <type_traits>
#include <utility>

namespace stdlinalg {

// [linalg.scaled.scaledaccessor]
// mdspan accessor that multiplies each element of the nested accessor by a scaling factor.
template <class ScalingFactor, class NestedAccessor>
class scaled_accessor {
 public:
  using element_type = const decltype(std::declval<ScalingFactor>() *
                                      std::declval<typename NestedAccessor::element_type>());
  using reference = std::remove_const_t<element_type>;
  using data_handle_type = typename NestedAccessor::data_handle_type;
  using offset_policy = scaled_accessor<ScalingFactor, typename NestedAccessor::offset_policy>;

  static_assert(std::is_copy_constructible_v<reference>,
                "scaled_accessor: the scaled element type must be copy constructible");
  static_assert(!std::is_reference_v<element_type>,
                "scaled_accessor: ScalingFactor * element must not return a reference");
  static_assert(std::semiregular<ScalingFactor>,
                "scaled_accessor: ScalingFactor must model semiregular");
  static_assert(detail::accessor_policy<NestedAccessor>,
                "scaled_accessor: NestedAccessor must meet the accessor policy requirements");

  constexpr scaled_accessor() = default;

  template <class OtherNestedAccessor>
    requires std::is_constructible_v<NestedAccessor, const OtherNestedAccessor&>
  explicit(!std::is_convertible_v<OtherNestedAccessor, NestedAccessor>) constexpr scaled_accessor(
      const scaled_accessor<ScalingFactor, OtherNestedAccessor>& other)
      : scaling_factor_(other.scaling_factor()), nested_accessor_(other.nested_accessor()) {}

  constexpr scaled_accessor(const ScalingFactor& s, const NestedAccessor& a)
      : scaling_factor_(s), nested_accessor_(a) {}

  // The scaling factor is on the left, as multiplication may not commute.
  constexpr reference access(data_handle_type p, std::size_t i) const {
    return scaling_factor() * typename NestedAccessor::element_type(nested_accessor_.access(p, i));
  }

  constexpr typename offset_policy::data_handle_type offset(data_handle_type p,
                                                            std::size_t i) const {
    return nested_accessor_.offset(p, i);
  }

  constexpr const ScalingFactor& scaling_factor() const noexcept { return scaling_factor_; }
  constexpr const NestedAccessor& nested_accessor() const noexcept { return nested_accessor_; }

 private:
  ScalingFactor scaling_factor_{};
  // Usually empty; without the attribute, padding would double the size of the accessor.
  STDLINALG_NO_UNIQUE_ADDRESS NestedAccessor nested_accessor_{};
};

// [linalg.scaled.scaled]
// Read-only view of x whose elements are alpha times x's.
template <class ScalingFactor, class ElementType, class Extents, class Layout, class Accessor>
constexpr auto scaled(ScalingFactor alpha, std::mdspan<ElementType, Extents, Layout, Accessor> x) {
  // Deviation from N5054: the spec calls this type SA. A local alias named SA hides any global SA
  // in the caller's code, which MSVC reports as warning C4459 (an error under /WX), so it gets a
  // descriptive name instead. The type and the returned expression are unchanged.
  using scaled_accessor_type = scaled_accessor<ScalingFactor, Accessor>;
  return std::mdspan<typename scaled_accessor_type::element_type, Extents, Layout,
                     scaled_accessor_type>(x.data_handle(), x.mapping(),
                                           scaled_accessor_type(alpha, x.accessor()));
}

}  // namespace stdlinalg
