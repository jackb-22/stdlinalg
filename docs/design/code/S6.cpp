std::vector<double> vs{1e200, 1e200};
std::mdspan v(vs.data(), 2);

double naive = 0;
for (double e : vs) {
  naive += e * e;  // overflows: sqrt(naive) is inf
}
double safe = stdlinalg::vector_two_norm(v);  // 1.41421e+200
