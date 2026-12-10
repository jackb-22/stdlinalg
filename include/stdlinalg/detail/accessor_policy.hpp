#pragma once

#include <stdlinalg/detail/mdspan.hpp>

#include <concepts>
#include <cstddef>
#include <type_traits>

namespace stdlinalg::detail {

// [mdspan.accessor.reqmts], the accessor policy requirements.
//
// The spec mandates that the accessor wrapped by scaled_accessor (and, in #4, by
// conjugated_accessor) is a valid mdspan accessor. The standard library has no trait for that, so
// this concept checks the parts of the requirements that can be checked at compile time. The rest
// (for example, that offset(p, i) really points at element i) are promises about behaviour that
// no compiler can verify.

// The type can be copied, and moving or swapping it never throws. The requirements ask this of
// both the accessor and its data handle.
template <class T>
concept nothrow_movable = std::copyable<T> && std::is_nothrow_move_constructible_v<T> &&
                          std::is_nothrow_move_assignable_v<T> && std::is_nothrow_swappable_v<T>;

template <class A>
concept accessor_policy =
    // The accessor itself can be copied, and moved without throwing.
    nothrow_movable<A> &&
    // It names the four member types every accessor has.
    requires {
      typename A::element_type;      // the type of the elements, e.g. double
      typename A::data_handle_type;  // how it refers to the data, e.g. double*
      typename A::reference;         // what reading an element returns, e.g. double&
      typename A::offset_policy;     // the accessor for a sub-view (see scaled_accessor::offset)
      typename A::offset_policy::data_handle_type;
    } &&
    // Elements are complete object types (not references, functions, abstract classes or
    // arrays), and the data handle, like the accessor, copies and moves without throwing.
    std::is_object_v<typename A::element_type> && !std::is_abstract_v<typename A::element_type> &&
    !std::is_array_v<typename A::element_type> && nothrow_movable<typename A::data_handle_type> &&
    // A sub-view's accessor can be made from this one and reads the same element type. This only
    // looks one level down: requiring offset_policy to satisfy accessor_policy in turn would
    // recurse forever, because for most accessors (stdlinalg::detail::mds::default_accessor
    // included) the offset_policy is the accessor itself.
    std::is_constructible_v<typename A::offset_policy, const A&> &&
    std::is_same_v<typename A::offset_policy::element_type, typename A::element_type> &&
    // Reading element i and stepping to element i work on a const accessor and return exactly
    // the declared types.
    requires(const A a, const typename A::data_handle_type p, std::size_t i) {
      { a.access(p, i) } -> std::same_as<typename A::reference>;
      { a.offset(p, i) } -> std::same_as<typename A::offset_policy::data_handle_type>;
    };

}  // namespace stdlinalg::detail
