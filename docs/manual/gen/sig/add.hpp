template <in_object InObj1, in_object InObj2, out_object OutObj>
  requires(InObj1::rank() == OutObj::rank() && InObj2::rank() == OutObj::rank())
void add(InObj1 x, InObj2 y, OutObj z);
