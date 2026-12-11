template <inout_object InOutObj1, inout_object InOutObj2>
  requires(InOutObj1::rank() == InOutObj2::rank())
void swap_elements(InOutObj1 x, InOutObj2 y);
