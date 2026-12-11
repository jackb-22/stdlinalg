template <in_object InObj, out_object OutObj>
  requires(InObj::rank() == OutObj::rank())
void copy(InObj x, OutObj y);
