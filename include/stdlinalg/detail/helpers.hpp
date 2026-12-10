#pragma once

#include <stdlinalg/detail/mdspan.hpp>

#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdlib>
#include <execution>
#include <span>
#include <type_traits>
#include <utility>

namespace stdlinalg {

// [linalg.layout.packed], declared here because is_layout_blas_packed is specialized on it
template <class Triangle, class StorageOrder>
class layout_blas_packed;

}  // namespace stdlinalg

// [linalg.helpers], exposition-only helpers
namespace stdlinalg::detail {

// [linalg.helpers.abs], abs-if-needed
namespace abs_if_needed_impl {

template <class U>
U abs(U) = delete;

struct fn {
  // E if T is an unsigned integer;
  template <class T>
    requires std::unsigned_integral<std::remove_cvref_t<T>>
  constexpr std::remove_cvref_t<T> operator()(T&& e) const noexcept {
    return e;
  }

  // otherwise, std::abs(E) if T is an arithmetic type,
  template <class T>
    requires(!std::unsigned_integral<std::remove_cvref_t<T>> &&
             std::is_arithmetic_v<std::remove_cvref_t<T>> &&
             requires { std::abs(std::declval<T>()); })
  constexpr decltype(auto) operator()(T&& e) const
      noexcept(noexcept(std::abs(std::forward<T>(e)))) {
    return std::abs(std::forward<T>(e));
  }

  // otherwise, abs(E), if that expression is valid, with overload resolution performed in a
  // context that includes the declaration template<class U> U abs(U) = delete;
  template <class T>
    requires(!std::is_arithmetic_v<std::remove_cvref_t<T>> && requires { abs(std::declval<T>()); })
  constexpr decltype(auto) operator()(T&& e) const noexcept(noexcept(abs(std::forward<T>(e)))) {
    return abs(std::forward<T>(e));
  }
};

}  // namespace abs_if_needed_impl

inline constexpr abs_if_needed_impl::fn abs_if_needed{};

// [linalg.helpers.conj], conj-if-needed
namespace conj_if_needed_impl {

template <class U>
U conj(const U&) = delete;

struct fn {
  // conj(E), if T is not an arithmetic type and the expression conj(E) is valid, with overload
  // resolution performed in a context that includes the declaration
  // template<class U> U conj(const U&) = delete;
  template <class T>
    requires(!std::is_arithmetic_v<std::remove_cvref_t<T>> && requires { conj(std::declval<T>()); })
  constexpr decltype(auto) operator()(T&& e) const noexcept(noexcept(conj(std::forward<T>(e)))) {
    return conj(std::forward<T>(e));
  }

  // otherwise, E.
  template <class T>
  constexpr std::remove_cvref_t<T> operator()(T&& e) const
      noexcept(std::is_nothrow_constructible_v<std::remove_cvref_t<T>, T>) {
    return std::forward<T>(e);
  }
};

}  // namespace conj_if_needed_impl

inline constexpr conj_if_needed_impl::fn conj_if_needed{};

// [linalg.helpers.real], real-if-needed
namespace real_if_needed_impl {

template <class U>
U real(const U&) = delete;

struct fn {
  // real(E), if T is not an arithmetic type and the expression real(E) is valid, with overload
  // resolution performed in a context that includes the declaration
  // template<class U> U real(const U&) = delete;
  template <class T>
    requires(!std::is_arithmetic_v<std::remove_cvref_t<T>> && requires { real(std::declval<T>()); })
  constexpr decltype(auto) operator()(T&& e) const noexcept(noexcept(real(std::forward<T>(e)))) {
    return real(std::forward<T>(e));
  }

  // otherwise, E.
  template <class T>
  constexpr std::remove_cvref_t<T> operator()(T&& e) const
      noexcept(std::is_nothrow_constructible_v<std::remove_cvref_t<T>, T>) {
    return std::forward<T>(e);
  }
};

}  // namespace real_if_needed_impl

inline constexpr real_if_needed_impl::fn real_if_needed{};

// [linalg.helpers.imag], imag-if-needed
namespace imag_if_needed_impl {

template <class U>
U imag(const U&) = delete;

struct fn {
  // imag(E), if T is not an arithmetic type and the expression imag(E) is valid, with overload
  // resolution performed in a context that includes the declaration
  // template<class U> U imag(const U&) = delete;
  template <class T>
    requires(!std::is_arithmetic_v<std::remove_cvref_t<T>> && requires { imag(std::declval<T>()); })
  constexpr decltype(auto) operator()(T&& e) const noexcept(noexcept(imag(std::forward<T>(e)))) {
    return imag(std::forward<T>(e));
  }

  // otherwise, ((void)E, T{}).
  template <class T>
  constexpr std::remove_cvref_t<T> operator()(T&& e) const
      noexcept(std::is_nothrow_default_constructible_v<std::remove_cvref_t<T>>) {
    return ((void)e, std::remove_cvref_t<T>{});
  }
};

}  // namespace imag_if_needed_impl

inline constexpr imag_if_needed_impl::fn imag_if_needed{};

// [linalg.helpers.concepts], linear algebra argument concepts
template <class T>
constexpr bool is_mdspan = false;

template <class ElementType, class Extents, class Layout, class Accessor>
constexpr bool is_mdspan<stdlinalg::detail::mds::mdspan<ElementType, Extents, Layout, Accessor>> =
    true;

template <class T>
concept in_vector = is_mdspan<T> && T::rank() == 1;

template <class T>
concept out_vector =
    is_mdspan<T> && T::rank() == 1 &&
    std::is_assignable_v<typename T::reference, typename T::element_type> && T::is_always_unique();

template <class T>
concept inout_vector =
    is_mdspan<T> && T::rank() == 1 &&
    std::is_assignable_v<typename T::reference, typename T::element_type> && T::is_always_unique();

template <class T>
concept in_matrix = is_mdspan<T> && T::rank() == 2;

template <class T>
concept out_matrix =
    is_mdspan<T> && T::rank() == 2 &&
    std::is_assignable_v<typename T::reference, typename T::element_type> && T::is_always_unique();

template <class T>
concept inout_matrix =
    is_mdspan<T> && T::rank() == 2 &&
    std::is_assignable_v<typename T::reference, typename T::element_type> && T::is_always_unique();

template <class T>
constexpr bool is_layout_blas_packed = false;

template <class Triangle, class StorageOrder>
constexpr bool is_layout_blas_packed<layout_blas_packed<Triangle, StorageOrder>> = true;

template <class T>
concept possibly_packed_out_matrix =
    is_mdspan<T> && T::rank() == 2 &&
    std::is_assignable_v<typename T::reference, typename T::element_type> &&
    (T::is_always_unique() || is_layout_blas_packed<typename T::layout_type>);

template <class T>
concept in_object = is_mdspan<T> && (T::rank() == 1 || T::rank() == 2);

template <class T>
concept out_object =
    is_mdspan<T> && (T::rank() == 1 || T::rank() == 2) &&
    std::is_assignable_v<typename T::reference, typename T::element_type> && T::is_always_unique();

template <class T>
concept inout_object =
    is_mdspan<T> && (T::rank() == 1 || T::rank() == 2) &&
    std::is_assignable_v<typename T::reference, typename T::element_type> && T::is_always_unique();

template <class T>
concept scalar = std::semiregular<T> && (!is_mdspan<T>) && (!std::is_execution_policy_v<T>);

// [linalg.helpers.mandates], mandates
template <class T>
constexpr bool is_extents = false;

template <class I, std::size_t... E>
constexpr bool is_extents<stdlinalg::detail::mds::extents<I, E...>> = true;

template <class MDS1, class MDS2>
  requires(is_mdspan<MDS1> && is_mdspan<MDS2>)
constexpr bool compatible_static_extents(std::size_t r1, std::size_t r2) {
  return MDS1::static_extent(r1) == stdlinalg::detail::mds::dynamic_extent ||
         MDS2::static_extent(r2) == stdlinalg::detail::mds::dynamic_extent ||
         MDS1::static_extent(r1) == MDS2::static_extent(r2);
}

template <in_vector In1, in_vector In2, in_vector Out>
constexpr bool possibly_addable() {
  return compatible_static_extents<Out, In1>(0, 0) && compatible_static_extents<Out, In2>(0, 0) &&
         compatible_static_extents<In1, In2>(0, 0);
}

template <in_matrix In1, in_matrix In2, in_matrix Out>
constexpr bool possibly_addable() {
  return compatible_static_extents<Out, In1>(0, 0) && compatible_static_extents<Out, In1>(1, 1) &&
         compatible_static_extents<Out, In2>(0, 0) && compatible_static_extents<Out, In2>(1, 1) &&
         compatible_static_extents<In1, In2>(0, 0) && compatible_static_extents<In1, In2>(1, 1);
}

template <in_matrix InMat, in_vector InVec, in_vector OutVec>
constexpr bool possibly_multipliable() {
  return compatible_static_extents<OutVec, InMat>(0, 0) &&
         compatible_static_extents<InMat, InVec>(1, 0);
}

template <in_vector InVec, in_matrix InMat, in_vector OutVec>
constexpr bool possibly_multipliable() {
  return compatible_static_extents<OutVec, InMat>(0, 1) &&
         compatible_static_extents<InMat, InVec>(0, 0);
}

template <in_matrix InMat1, in_matrix InMat2, in_matrix OutMat>
constexpr bool possibly_multipliable() {
  return compatible_static_extents<OutMat, InMat1>(0, 0) &&
         compatible_static_extents<OutMat, InMat2>(1, 1) &&
         compatible_static_extents<InMat1, InMat2>(1, 0);
}

// [linalg.helpers.precond], preconditions
constexpr bool addable(const in_vector auto& in1, const in_vector auto& in2,
                       const in_vector auto& out) {
  return std::cmp_equal(out.extent(0), in1.extent(0)) &&
         std::cmp_equal(out.extent(0), in2.extent(0));
}

constexpr bool addable(const in_matrix auto& in1, const in_matrix auto& in2,
                       const in_matrix auto& out) {
  return std::cmp_equal(out.extent(0), in1.extent(0)) &&
         std::cmp_equal(out.extent(1), in1.extent(1)) &&
         std::cmp_equal(out.extent(0), in2.extent(0)) &&
         std::cmp_equal(out.extent(1), in2.extent(1));
}

constexpr bool multipliable(const in_matrix auto& in_mat, const in_vector auto& in_vec,
                            const in_vector auto& out_vec) {
  return std::cmp_equal(out_vec.extent(0), in_mat.extent(0)) &&
         std::cmp_equal(in_mat.extent(1), in_vec.extent(0));
}

constexpr bool multipliable(const in_vector auto& in_vec, const in_matrix auto& in_mat,
                            const in_vector auto& out_vec) {
  return std::cmp_equal(out_vec.extent(0), in_mat.extent(1)) &&
         std::cmp_equal(in_mat.extent(0), in_vec.extent(0));
}

constexpr bool multipliable(const in_matrix auto& in_mat1, const in_matrix auto& in_mat2,
                            const in_matrix auto& out_mat) {
  return std::cmp_equal(out_mat.extent(0), in_mat1.extent(0)) &&
         std::cmp_equal(out_mat.extent(1), in_mat2.extent(1)) &&
         std::cmp_equal(in_mat1.extent(1), in_mat2.extent(0));
}

}  // namespace stdlinalg::detail
