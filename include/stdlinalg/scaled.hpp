#pragma once

#include <stdlinalg/detail/accessor_policy.hpp>
#include <stdlinalg/detail/macros.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

// [linalg.scaled], scaled in-place transformation
//
// scaled(alpha, x) gives a view of x in which every element reads as alpha * x[i...]. It replaces
// the separate alpha arguments of classic BLAS: instead of daxpy(n, alpha, x, incx, y, incy) you
// write add(scaled(alpha, x), y, y), and any algorithm that takes an input mdspan accepts a
// scaled one without knowing about scaling.
//
// How it works: an mdspan is made of three parts,
//   - extents  (the shape),
//   - a layout mapping (turns indices [i, j] into an offset k into memory),
//   - an accessor (turns the data pointer and offset k into the element you read).
// scaled keeps the shape, the mapping and the data pointer of x, and swaps only the accessor for a
// scaled_accessor that multiplies by alpha on every read. No element is copied or computed ahead
// of time, and changes to x's data show through the view.

namespace stdlinalg {

// [linalg.scaled.scaledaccessor]
// An mdspan accessor policy that wraps another accessor (the "nested" one, usually
// stdlinalg::detail::mds::default_accessor) and multiplies whatever it returns by a scaling factor.
//
// Because it wraps rather than replaces the original accessor, views stack:
// scaled(a, scaled(b, x)) has a scaled_accessor nested inside another and reads as a * (b * x).
template <class ScalingFactor, class NestedAccessor>
class scaled_accessor {
 public:
  // The element type is whatever alpha * element produces, so scaling an int view by 0.5 gives
  // double elements, and scaling a double view by a complex gives complex elements. It is const
  // because the view is read-only.
  using element_type = const decltype(std::declval<ScalingFactor>() *
                                      std::declval<typename NestedAccessor::element_type>());

  // What x[i] returns: a plain value, not a reference into memory. The product is computed on
  // the spot and has nowhere to live, which is also what makes the view read-only: sx[i] = v does
  // not compile, so a scaled view can never be passed as an output argument by mistake.
  using reference = std::remove_const_t<element_type>;

  // The view reads the same memory as the original, through the same kind of handle (for
  // stdlinalg::detail::mds::default_accessor<T>, a T*).
  using data_handle_type = typename NestedAccessor::data_handle_type;

  // The accessor to use for a sub-view that starts part-way into the data (see offset below).
  // A sub-view of a scaled view must still be scaled, so this is again a scaled_accessor.
  using offset_policy = scaled_accessor<ScalingFactor, typename NestedAccessor::offset_policy>;

  // Mandates from the spec, checked when the class is instantiated.
  static_assert(std::is_copy_constructible_v<reference>,
                "scaled_accessor: the scaled element type must be copy constructible");
  static_assert(!std::is_reference_v<element_type>,
                "scaled_accessor: ScalingFactor * element must not return a reference");
  static_assert(std::semiregular<ScalingFactor>,
                "scaled_accessor: ScalingFactor must model semiregular");
  static_assert(detail::accessor_policy<NestedAccessor>,
                "scaled_accessor: NestedAccessor must meet the accessor policy requirements");

  constexpr scaled_accessor() = default;

  // Converts between scaled accessors whose nested accessors convert, with the same rules as the
  // nested accessors themselves. For example, a scaled view over double data converts implicitly
  // to one over const double data, just as stdlinalg::detail::mds::default_accessor<double>
  // converts to stdlinalg::detail::mds::default_accessor<const double>. The conversion is explicit
  // exactly when the nested one is, and does not exist when the nested one does not.
  template <class OtherNestedAccessor>
    requires std::is_constructible_v<NestedAccessor, const OtherNestedAccessor&>
  explicit(!std::is_convertible_v<OtherNestedAccessor, NestedAccessor>) constexpr scaled_accessor(
      const scaled_accessor<ScalingFactor, OtherNestedAccessor>& other)
      : scaling_factor_(other.scaling_factor()), nested_accessor_(other.nested_accessor()) {}

  // Stores the scaling factor and the accessor of the view being scaled. scaled() calls this.
  constexpr scaled_accessor(const ScalingFactor& s, const NestedAccessor& a)
      : scaling_factor_(s), nested_accessor_(a) {}

  // Called by mdspan on every element read: p is the data pointer, i the offset the layout
  // mapping computed from the indices. Reads the element through the nested accessor, converts
  // it to a value first (the nested accessor may return a reference or proxy), then multiplies.
  // The scaling factor goes on the left: the spec says alpha * x, and the order matters for types
  // whose multiplication is not commutative.
  constexpr reference access(data_handle_type p, std::size_t i) const {
    return scaling_factor() * typename NestedAccessor::element_type(nested_accessor_.access(p, i));
  }

  // Returns the handle for the element at offset i, used to build a sub-view that starts there.
  // Scaling does not move any data, so this just asks the nested accessor.
  constexpr typename offset_policy::data_handle_type offset(data_handle_type p,
                                                            std::size_t i) const {
    return nested_accessor_.offset(p, i);
  }

  // Lets algorithms see through the view. For example, an algorithm can pull alpha out of a
  // scaled argument and apply it once, rather than once per element read.
  constexpr const ScalingFactor& scaling_factor() const noexcept { return scaling_factor_; }
  constexpr const NestedAccessor& nested_accessor() const noexcept { return nested_accessor_; }

 private:
  ScalingFactor scaling_factor_{};
  // Most nested accessors (stdlinalg::detail::mds::default_accessor included) are empty classes.
  // Without this attribute the member would still take a byte, padded up to the alignment of the
  // scaling factor, doubling the size of the accessor and of every scaled mdspan.
  STDLINALG_NO_UNIQUE_ADDRESS NestedAccessor nested_accessor_{};
};

// [linalg.scaled.scaled]
// Returns a read-only view of x whose elements are alpha * x[i...]. The result has the same
// extents, layout and data pointer as x; only the accessor changes. Nothing is copied, so this is
// cheap to call on any size of x. For example, add(scaled(alpha, x), y, y) is BLAS axpy.
template <class ScalingFactor, class ElementType, class Extents, class Layout, class Accessor>
constexpr auto scaled(ScalingFactor alpha,
                      stdlinalg::detail::mds::mdspan<ElementType, Extents, Layout, Accessor> x) {
  // Deviation from N5054: the spec calls this type SA. A local alias named SA hides any global SA
  // in the caller's code, which MSVC reports as warning C4459 (an error under /WX), so it gets a
  // descriptive name instead. The type and the returned expression are unchanged.
  using scaled_accessor_type = scaled_accessor<ScalingFactor, Accessor>;
  return stdlinalg::detail::mds::mdspan<typename scaled_accessor_type::element_type, Extents,
                                        Layout, scaled_accessor_type>(
      x.data_handle(), x.mapping(), scaled_accessor_type(alpha, x.accessor()));
}

}  // namespace stdlinalg
