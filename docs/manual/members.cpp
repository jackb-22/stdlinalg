// Checks that every class member the manual's abridged declarations list exists (generate.py --check).
#include <stdlinalg.hpp>
#include <complex>
#include <concepts>
#include <mdspan>
#include <type_traits>
#include <vector>
using namespace stdlinalg;

template <class T>
concept implicitly_default_constructible = requires { [](T) {}({}); };

int main() {
  // Tags: empty types with explicit default constructors
  static_assert(std::is_empty_v<upper_triangle_t> && std::is_empty_v<explicit_diagonal_t>);
  static_assert(!implicitly_default_constructible<column_major_t>);
  static_assert(std::is_same_v<decltype(row_major), const row_major_t>);
  static_assert(std::is_same_v<decltype(lower_triangle), const lower_triangle_t>);
  static_assert(std::is_same_v<decltype(implicit_unit_diagonal), const implicit_unit_diagonal_t>);

  std::vector<double> v(4);
  std::mdspan x(v.data(), 4);
  using DA = std::default_accessor<double>;

  // scaled_accessor
  using SA = scaled_accessor<double, DA>;
  static_assert(std::is_same_v<SA::element_type, const double> && std::is_same_v<SA::reference, double>);
  static_assert(std::is_same_v<SA::data_handle_type, double*> && std::is_same_v<SA::offset_policy, SA>);
  SA sa(2.0, DA{});
  SA sb(sa);
  [[maybe_unused]] SA sc;
  [[maybe_unused]] double r = sa.access(v.data(), 0);
  [[maybe_unused]] double* p = sa.offset(v.data(), 1);
  [[maybe_unused]] const double& f = sb.scaling_factor();
  [[maybe_unused]] const DA& n = sb.nested_accessor();

  // conjugated_accessor
  using CA = conjugated_accessor<std::default_accessor<std::complex<double>>>;
  static_assert(std::is_same_v<CA::element_type, const std::complex<double>>);
  static_assert(std::is_same_v<CA::reference, std::complex<double>>);
  static_assert(std::is_same_v<CA::offset_policy, CA>);
  std::vector<std::complex<double>> z(2);
  CA ca(std::default_accessor<std::complex<double>>{});
  [[maybe_unused]] std::complex<double> zr = ca.access(z.data(), 0);
  [[maybe_unused]] auto* zp = ca.offset(z.data(), 1);
  [[maybe_unused]] auto& cn = ca.nested_accessor();

  // layout_transpose
  using LT = layout_transpose<std::layout_stride>;
  static_assert(std::is_same_v<LT::nested_layout_type, std::layout_stride>);
  using LTM = LT::mapping<std::dextents<int, 2>>;
  std::layout_stride::mapping<std::dextents<int, 2>> sm(std::dextents<int, 2>(2, 3), std::array<int, 2>{3, 1});
  LTM tm(sm);
  static_assert(std::is_same_v<std::remove_cvref_t<decltype(tm.nested_mapping())>, decltype(sm)>);
  [[maybe_unused]] auto e = tm.extents();
  [[maybe_unused]] int rs = tm.required_span_size() + tm(0, 1) + tm.stride(0);
  [[maybe_unused]] bool u = LTM::is_always_unique() && tm.is_unique() && tm.is_exhaustive() && tm.is_strided();

  // layout_blas_packed
  using LP = layout_blas_packed<upper_triangle_t, column_major_t>;
  static_assert(std::is_same_v<LP::triangle_type, upper_triangle_t>);
  static_assert(std::is_same_v<LP::storage_order_type, column_major_t>);
  LP::mapping<std::dextents<int, 2>> pm(std::dextents<int, 2>(3, 3));
  [[maybe_unused]] int ps = pm.required_span_size() + pm(2, 0) + pm.extents().extent(0);
  [[maybe_unused]] bool pu = pm.is_unique() || pm.is_strided() || pm.is_exhaustive();

  // setup_givens_rotation_result
  setup_givens_rotation_result<double> g{1, 0, 1};
  [[maybe_unused]] double gs = g.c + g.s + g.r;
  setup_givens_rotation_result<std::complex<double>> h{1, {0, 0}, {1, 0}};
  static_assert(std::is_same_v<decltype(h.c), double> && std::is_same_v<decltype(h.s), std::complex<double>>);
  static_assert(std::is_same_v<decltype(h.r), std::complex<double>>);
}
