// Tests for [linalg.scaled]: scaled_accessor and scaled (issue #3).
//
// The file has two halves. The static_asserts at the top check types at compile time: the member
// types the spec requires, the exact mdspan type scaled returns, and which conversions exist. The
// TEST/TYPED_TEST cases below check the values read through a scaled view.

#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>
// Internal headers, included directly so these tests also build with STDLINALG_TEST_STD (where
// stdlinalg.hpp forwards to the standard <linalg> and does not include our own headers).
#include <stdlinalg/detail/accessor_policy.hpp>  // detail::accessor_policy
#include <stdlinalg/detail/helpers.hpp>          // detail::in_vector, detail::out_vector

#include <array>
#include <complex>
#include <cstddef>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

using stdlinalg::scaled;
using stdlinalg::scaled_accessor;

namespace {

// A type whose "multiplication" is string concatenation, so a * b != b * a. With numbers both
// orders give the same answer, so only a type like this can check that scaled computes alpha * x
// (as the spec says) rather than x * alpha: word{"a"} * word{"x"} is "ax", the other way is "xa".
struct word {
  std::string s;
  friend word operator*(const word& a, const word& b) { return {a.s + b.s}; }
  friend bool operator==(const word&, const word&) = default;
};

// An accessor that can be constructed from default_accessor<T>, but only explicitly. Used to
// check that scaled_accessor's converting constructor is explicit exactly when the nested
// accessor's conversion is.
template <class T>
struct explicit_accessor : stdlinalg::detail::mds::default_accessor<T> {
  using offset_policy = explicit_accessor;
  explicit_accessor() = default;
  constexpr explicit explicit_accessor(stdlinalg::detail::mds::default_accessor<T>) {}
};

// Builds a layout mapping of the given shape. For layout_left and layout_right that is just the
// shape. For layout_stride it picks strides that leave unused gaps between elements, so a bug
// that ignores the mapping and reads memory contiguously would read the wrong values.
template <class T, class Layout, class Extents>
typename Layout::template mapping<Extents> make_mapping(Extents e) {
  if constexpr (std::is_same_v<Layout, stdlinalg::detail::mds::layout_stride>) {
    // Innermost dimension has stride 2 (every other slot); each outer stride skips one extra row.
    std::array<typename Extents::index_type, Extents::rank()> strides{};
    typename Extents::index_type s = 2;
    for (std::size_t r = Extents::rank(); r-- > 0;) {
      strides[r] = s;
      s *= e.extent(r) + 1;
    }
    return {e, strides};
  } else {
    return typename Layout::template mapping<Extents>(e);
  }
}

// The k-th test value: distinct and nonzero, so a wrong index or a missing multiply shows up.
// Complex values have a nonzero imaginary part, so dropping it would be caught too.
template <class T>
T value_at(std::size_t k) {
  if constexpr (std::is_same_v<T, std::complex<double>>) {
    return {static_cast<double>(k) + 1, -static_cast<double>(k) / 2};
  } else {
    return static_cast<T>(k) + T(1);
  }
}

}  // namespace

// Member types follow [linalg.scaled.scaledaccessor] exactly.
using SA = scaled_accessor<double, stdlinalg::detail::mds::default_accessor<double>>;
static_assert(std::is_same_v<SA::element_type, const double>);
static_assert(std::is_same_v<SA::reference, double>);
static_assert(std::is_same_v<SA::data_handle_type, double*>);
static_assert(std::is_same_v<SA::offset_policy, SA>);

// The element type is whatever ScalingFactor * element gives, made const.
static_assert(std::is_same_v<
              scaled_accessor<float, stdlinalg::detail::mds::default_accessor<int>>::element_type,
              const float>);
static_assert(
    std::is_same_v<
        scaled_accessor<int, stdlinalg::detail::mds::default_accessor<double>>::reference, double>);
static_assert(std::is_same_v<scaled_accessor<double, stdlinalg::detail::mds::default_accessor<
                                                         std::complex<double>>>::reference,
                             std::complex<double>>);
static_assert(
    std::is_same_v<scaled_accessor<std::complex<double>,
                                   stdlinalg::detail::mds::default_accessor<double>>::reference,
                   std::complex<double>>);
static_assert(std::is_same_v<scaled_accessor<double, stdlinalg::detail::mds::default_accessor<
                                                         const double>>::data_handle_type,
                             const double*>);

// A scaled_accessor is itself a valid accessor, so it can be the NestedAccessor of another one:
// that is what makes scaled(a, scaled(b, x)) compile.
static_assert(stdlinalg::detail::accessor_policy<SA>);
static_assert(std::is_nothrow_move_constructible_v<SA> && std::is_nothrow_swappable_v<SA>);

// The empty nested accessor takes no space: a scaled_accessor is just its scaling factor, so a
// scaled mdspan is no bigger than a plain one plus alpha.
static_assert(sizeof(SA) == sizeof(double));
static_assert(sizeof(scaled_accessor<double, SA>) == 2 * sizeof(double));

// accessor_policy rejects types that are not accessors, so scaled_accessor's Mandate catches them.
namespace {

// Has everything except offset().
struct missing_offset {
  using element_type = double;
  using reference = double&;
  using data_handle_type = double*;
  using offset_policy = missing_offset;
  double& access(double* p, std::size_t i) const { return p[i]; }
};

// access() returns a value although reference says double&.
struct wrong_access_type : stdlinalg::detail::mds::default_accessor<double> {
  using offset_policy = wrong_access_type;
  double access(double* p, std::size_t i) const { return p[i]; }
};

// The offset_policy reads a different element type.
struct mismatched_offset_policy : stdlinalg::detail::mds::default_accessor<double> {
  using offset_policy = stdlinalg::detail::mds::default_accessor<const double>;
};

}  // namespace

static_assert(stdlinalg::detail::accessor_policy<stdlinalg::detail::mds::default_accessor<double>>);
static_assert(
    stdlinalg::detail::accessor_policy<stdlinalg::detail::mds::default_accessor<const double>>);
static_assert(!stdlinalg::detail::accessor_policy<int>);
static_assert(!stdlinalg::detail::accessor_policy<double*>);
static_assert(!stdlinalg::detail::accessor_policy<missing_offset>);
static_assert(!stdlinalg::detail::accessor_policy<wrong_access_type>);
static_assert(!stdlinalg::detail::accessor_policy<mismatched_offset_policy>);

// Converting constructor: constrained on is_constructible, explicit unless convertible.
using SA_const = scaled_accessor<double, stdlinalg::detail::mds::default_accessor<const double>>;
static_assert(std::is_convertible_v<SA, SA_const>);
static_assert(!std::is_constructible_v<SA, const SA_const&>);
using SA_explicit = scaled_accessor<double, explicit_accessor<double>>;
static_assert(std::is_constructible_v<SA_explicit, const SA&>);
static_assert(!std::is_convertible_v<SA, SA_explicit>);
// The scaling factor type must match exactly.
static_assert(!std::is_constructible_v<
              scaled_accessor<float, stdlinalg::detail::mds::default_accessor<double>>, const SA&>);

// The observers are noexcept and return references to the stored members.
static_assert(noexcept(std::declval<const SA&>().scaling_factor()));
static_assert(noexcept(std::declval<const SA&>().nested_accessor()));
static_assert(std::is_same_v<decltype(std::declval<const SA&>().scaling_factor()), const double&>);

// scaled returns exactly the mdspan type in [linalg.scaled.scaled], keeping extents and layout.
template <class Alpha, class T, class Extents, class Layout>
using scaled_t = decltype(scaled(
    std::declval<Alpha>(), std::declval<stdlinalg::detail::mds::mdspan<T, Extents, Layout>>()));

static_assert(
    std::is_same_v<scaled_t<double, double, stdlinalg::detail::mds::extents<int, 3>,
                            stdlinalg::detail::mds::layout_right>,
                   stdlinalg::detail::mds::mdspan<
                       const double, stdlinalg::detail::mds::extents<int, 3>,
                       stdlinalg::detail::mds::layout_right,
                       scaled_accessor<double, stdlinalg::detail::mds::default_accessor<double>>>>);
static_assert(
    std::is_same_v<scaled_t<float, int, stdlinalg::detail::mds::dextents<std::size_t, 2>,
                            stdlinalg::detail::mds::layout_left>,
                   stdlinalg::detail::mds::mdspan<
                       const float, stdlinalg::detail::mds::dextents<std::size_t, 2>,
                       stdlinalg::detail::mds::layout_left,
                       scaled_accessor<float, stdlinalg::detail::mds::default_accessor<int>>>>);
static_assert(std::is_same_v<scaled_t<double, double, stdlinalg::detail::mds::extents<int, 2, 4>,
                                      stdlinalg::detail::mds::layout_stride>::extents_type,
                             stdlinalg::detail::mds::extents<int, 2, 4>>);

// The result is read-only: reading gives a plain double, and you cannot assign to that. The
// algorithms' argument concepts therefore accept a scaled view as an input (in_vector) but
// reject it as an output (out_vector): passing scaled(2.0, z) as the result of an algorithm
// will not compile.
static_assert(
    !std::is_assignable_v<scaled_t<double, double, stdlinalg::detail::mds::dextents<int, 1>,
                                   stdlinalg::detail::mds::layout_right>::reference,
                          double>);
static_assert(
    stdlinalg::detail::in_vector<scaled_t<double, double, stdlinalg::detail::mds::dextents<int, 1>,
                                          stdlinalg::detail::mds::layout_right>>);
static_assert(!stdlinalg::detail::out_vector<
              scaled_t<double, double, stdlinalg::detail::mds::dextents<int, 1>,
                       stdlinalg::detail::mds::layout_right>>);

// Everything is constexpr, so a scaled view works at compile time too.
static_assert([] {
  std::array<double, 3> d{1, 2, 3};
  auto x = scaled(2.0, stdlinalg::detail::mds::mdspan(d.data(), 3));
  return x[0] + x[1] + x[2];
}() == 12.0);

// The value tests run once for each element type: float, double and complex<double>.
template <class T>
class Scaled : public ::testing::Test {};
using ElementTypes = ::testing::Types<float, double, std::complex<double>>;
TYPED_TEST_SUITE(Scaled, ElementTypes);

// Fills a vector of the given shape and layout, scales it, and checks that the view has the same
// shape, mapping and data pointer, and that every element reads as alpha * x[i]. Exact equality
// is fine here: the expected value is computed with the same operation in the same order, so the
// floating-point result is identical.
template <class T, class Layout, class Extents>
void expect_scaled_vector(Extents e) {
  auto map = make_mapping<T, Layout>(e);
  std::vector<T> storage(static_cast<std::size_t>(map.required_span_size()));
  stdlinalg::detail::mds::mdspan<T, Extents, Layout> x(storage.data(), map);
  for (typename Extents::index_type i = 0; i < x.extent(0); ++i) {
    x[i] = value_at<T>(static_cast<std::size_t>(i));
  }

  const T alpha = value_at<T>(4);
  auto sx = scaled(alpha, x);
  ASSERT_EQ(sx.extent(0), x.extent(0));
  EXPECT_EQ(sx.mapping(), x.mapping());
  EXPECT_EQ(sx.data_handle(), x.data_handle());
  EXPECT_EQ(sx.accessor().scaling_factor(), alpha);
  for (typename Extents::index_type i = 0; i < x.extent(0); ++i) {
    EXPECT_EQ(sx[i], alpha * x[i]) << "i = " << i;
  }
}

// The same check for a matrix: every element of scaled(alpha, a) reads as alpha * a[i, j].
template <class T, class Layout, class Extents>
void expect_scaled_matrix(Extents e) {
  auto map = make_mapping<T, Layout>(e);
  std::vector<T> storage(static_cast<std::size_t>(map.required_span_size()));
  stdlinalg::detail::mds::mdspan<T, Extents, Layout> a(storage.data(), map);
  std::size_t k = 0;
  for (typename Extents::index_type i = 0; i < a.extent(0); ++i) {
    for (typename Extents::index_type j = 0; j < a.extent(1); ++j) {
      stdlinalg::detail::at(a, i, j) = value_at<T>(k++);
    }
  }

  const T alpha = value_at<T>(7);
  auto sa = scaled(alpha, a);
  ASSERT_EQ(sa.extent(0), a.extent(0));
  ASSERT_EQ(sa.extent(1), a.extent(1));
  for (typename Extents::index_type i = 0; i < a.extent(0); ++i) {
    for (typename Extents::index_type j = 0; j < a.extent(1); ++j) {
      EXPECT_EQ((stdlinalg::detail::at(sa, i, j)), (alpha * stdlinalg::detail::at(a, i, j)))
          << "i = " << i << ", j = " << j;
    }
  }
}

TYPED_TEST(Scaled, VectorElementsAreAlphaTimesX) {
  using T = TypeParam;
  expect_scaled_vector<T, stdlinalg::detail::mds::layout_right>(
      stdlinalg::detail::mds::dextents<int, 1>(5));
  expect_scaled_vector<T, stdlinalg::detail::mds::layout_left>(
      stdlinalg::detail::mds::extents<int, 4>{});
  expect_scaled_vector<T, stdlinalg::detail::mds::layout_stride>(
      stdlinalg::detail::mds::dextents<std::size_t, 1>(6));
}

TYPED_TEST(Scaled, MatrixElementsAreAlphaTimesA) {
  using T = TypeParam;
  expect_scaled_matrix<T, stdlinalg::detail::mds::layout_right>(
      stdlinalg::detail::mds::dextents<int, 2>(3, 4));
  expect_scaled_matrix<T, stdlinalg::detail::mds::layout_left>(
      stdlinalg::detail::mds::extents<int, 2, 5>{});
  expect_scaled_matrix<T, stdlinalg::detail::mds::layout_stride>(
      stdlinalg::detail::mds::dextents<std::size_t, 2>(4, 3));
  // One fixed and one runtime extent in the same shape.
  expect_scaled_matrix<T, stdlinalg::detail::mds::layout_right>(
      stdlinalg::detail::mds::extents<int, 3, stdlinalg::detail::mds::dynamic_extent>(2));
}

// Scaling a view with no elements must work and read nothing (the sanitizers would catch a read).
TYPED_TEST(Scaled, EmptyExtentsAreFine) {
  using T = TypeParam;
  expect_scaled_vector<T, stdlinalg::detail::mds::layout_right>(
      stdlinalg::detail::mds::dextents<int, 1>(0));
  expect_scaled_vector<T, stdlinalg::detail::mds::layout_stride>(
      stdlinalg::detail::mds::extents<int, 0>{});
  expect_scaled_matrix<T, stdlinalg::detail::mds::layout_left>(
      stdlinalg::detail::mds::dextents<int, 2>(0, 3));
  expect_scaled_matrix<T, stdlinalg::detail::mds::layout_right>(
      stdlinalg::detail::mds::dextents<int, 2>(3, 0));
}

// scaled(a, scaled(b, x)) wraps one scaled_accessor in another and reads as a * (b * x).
TYPED_TEST(Scaled, NestedScalingMultipliesBothFactors) {
  using T = TypeParam;
  std::array<T, 4> d{value_at<T>(0), value_at<T>(1), value_at<T>(2), value_at<T>(3)};
  stdlinalg::detail::mds::mdspan x(d.data(), 4);
  const T a = value_at<T>(5);
  const T b = value_at<T>(6);

  auto abx = scaled(a, scaled(b, x));
  static_assert(
      std::is_same_v<
          typename decltype(abx)::accessor_type,
          scaled_accessor<T, scaled_accessor<T, stdlinalg::detail::mds::default_accessor<T>>>>);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(abx[i], a * (b * x[i])) << "i = " << i;
  }
}

TEST(Scaled, MixedScalarTypesPromote) {
  std::array<int, 3> d{1, 2, 3};
  stdlinalg::detail::mds::mdspan x(d.data(), 3);

  // double * int is double, so the scaled view has double elements even though x holds ints.
  auto half = scaled(0.5, x);
  static_assert(std::is_same_v<decltype(half)::value_type, double>);
  EXPECT_EQ(half[1], 1.0);

  // complex * double is complex: multiplying by i turns 3 into 3i.
  std::array<double, 3> r{1, 2, 3};
  auto rotated = scaled(std::complex<double>(0, 1), stdlinalg::detail::mds::mdspan(r.data(), 3));
  static_assert(std::is_same_v<decltype(rotated)::value_type, std::complex<double>>);
  EXPECT_EQ(rotated[2], std::complex<double>(0, 3));
}

TEST(Scaled, ScalingFactorMultipliesFromTheLeft) {
  std::array<word, 2> d{word{"x"}, word{"y"}};
  stdlinalg::detail::mds::mdspan x(d.data(), 2);

  auto ax = scaled(word{"a"}, x);
  EXPECT_EQ(ax[0], word{"ax"});
  EXPECT_EQ(ax[1], word{"ay"});

  // scaled(a, scaled(b, x)) is a * (b * x).
  auto abx = scaled(word{"a"}, scaled(word{"b"}, x));
  EXPECT_EQ(abx[0], word{"abx"});
}

// A view of const data can be scaled too; the result still points at the same const memory.
TEST(Scaled, WorksOverConstData) {
  const std::array<double, 3> d{1, 2, 3};
  stdlinalg::detail::mds::mdspan x(d.data(), 3);
  auto sx = scaled(-1.0, x);
  static_assert(std::is_same_v<decltype(sx)::data_handle_type, const double*>);
  EXPECT_EQ(sx[2], -3.0);
}

// Calls the accessor directly, the way mdspan does internally: access(p, i) reads element i and
// scales it, offset(p, i) returns a pointer to element i without scaling anything.
TEST(ScaledAccessor, AccessAndOffsetForwardToTheNestedAccessor) {
  std::array<double, 4> d{1, 2, 3, 4};
  const SA sa(10.0, stdlinalg::detail::mds::default_accessor<double>{});
  EXPECT_EQ(sa.scaling_factor(), 10.0);
  EXPECT_EQ(sa.access(d.data(), 2), 30.0);
  EXPECT_EQ(sa.offset(d.data(), 3), d.data() + 3);

  // The access is computed every time, so later changes to the data show through.
  d[2] = 5;
  EXPECT_EQ(sa.access(d.data(), 2), 50.0);
}

// The converting constructor keeps the scaling factor (implicit and explicit cases), and a
// default-constructed accessor has a value-initialized (zero) scaling factor.
TEST(ScaledAccessor, ConvertingConstructorCopiesBothMembers) {
  const SA sa(3.0, stdlinalg::detail::mds::default_accessor<double>{});
  const SA_const converted = sa;
  EXPECT_EQ(converted.scaling_factor(), 3.0);

  const SA_explicit explicit_converted(sa);
  EXPECT_EQ(explicit_converted.scaling_factor(), 3.0);

  const SA defaulted;
  EXPECT_EQ(defaulted.scaling_factor(), 0.0);
}

// scaled composes with the other in-place transformations, in either order.
TEST(ScaledComposition, WithConjugated) {
  using C = std::complex<double>;
  std::array<C, 3> d{C(1, 2), C(-3, 0.5), C(0, -4)};
  stdlinalg::detail::mds::mdspan z(d.data(), 3);
  const C a(2, -1);

  // a * conj(z): the scaled accessor wraps the conjugated one.
  auto a_conj_z = scaled(a, stdlinalg::conjugated(z));
  static_assert(
      std::is_same_v<decltype(a_conj_z)::accessor_type,
                     scaled_accessor<C, stdlinalg::conjugated_accessor<
                                            stdlinalg::detail::mds::default_accessor<C>>>>);
  // conj(a * z): the conjugated accessor wraps the scaled one.
  auto conj_a_z = stdlinalg::conjugated(scaled(a, z));
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(a_conj_z[i], a * std::conj(z[i])) << "i = " << i;
    EXPECT_EQ(conj_a_z[i], std::conj(a * z[i])) << "i = " << i;
  }

  // Conjugating real elements is a no-op, so scaled(a, conjugated(x)) is just scaled(a, x).
  std::array<double, 2> r{1, 2};
  stdlinalg::detail::mds::mdspan x(r.data(), 2);
  static_assert(
      std::is_same_v<decltype(scaled(2.0, stdlinalg::conjugated(x))), decltype(scaled(2.0, x))>);
}

TEST(ScaledComposition, WithTransposed) {
  std::array<double, 6> d{1, 2, 3, 4, 5, 6};
  stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::extents<int, 2, 3>> m(d.data());
  const double a = 3.0;

  auto a_mt = scaled(a, stdlinalg::transposed(m));
  auto t_am = stdlinalg::transposed(scaled(a, m));
  static_assert(a_mt.static_extent(0) == 3 && a_mt.static_extent(1) == 2);
  // transposed keeps the accessor, so both orders give the same type.
  static_assert(std::is_same_v<decltype(a_mt), decltype(t_am)>);
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_EQ((stdlinalg::detail::at(a_mt, j, i)), (a * stdlinalg::detail::at(m, i, j)))
          << "i = " << i << ", j = " << j;
      EXPECT_EQ((stdlinalg::detail::at(t_am, j, i)), (a * stdlinalg::detail::at(m, i, j)))
          << "i = " << i << ", j = " << j;
    }
  }
}
