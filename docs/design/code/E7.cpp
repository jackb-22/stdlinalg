// Deviates from N5054's M(e, a.stride(1)) / M(e, a.stride(0)): the stride is not a valid
// padding value when padding_value is static and does not divide the extent, or when the
// padded extent is 0 (the constructor requires pad == padding_value and pad > 0). Both
// branches give the same stride as a. See #55; reported upstream in #56.
if constexpr (M::padding_value != std::dynamic_extent) {
  return view(M(e));
} else {
  auto s = a.stride(detail::padded_stride<Layout>);
  return view(M(e, s == 0 ? 1 : s));  // LEAST-MULTIPLE-AT-LEAST(1, 0) == 0
}
