template <inout_vector InOutVec1, inout_vector InOutVec2, std::floating_point Real>
void apply_givens_rotation(InOutVec1 x, InOutVec2 y, Real c, Real s);
template <inout_vector InOutVec1, inout_vector InOutVec2, std::floating_point Real>
void apply_givens_rotation(InOutVec1 x, InOutVec2 y, Real c, std::complex<Real> s);
