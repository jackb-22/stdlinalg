template <class ScalingFactor, class ElementType, class Extents, class Layout, class Accessor>
constexpr auto scaled(ScalingFactor alpha, std::mdspan<ElementType, Extents, Layout, Accessor> x);
