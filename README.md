# stdlinalg

[![CI](https://github.com/jackb-22/stdlinalg/actions/workflows/ci.yml/badge.svg)](https://github.com/jackb-22/stdlinalg/actions/workflows/ci.yml)

A from-scratch implementation of C++26
[`std::linalg`](https://github.com/cplusplus/draft/blob/n5054/source/numerics.tex#L10737-L16293),
as specified in working draft N5054: BLAS-style linear algebra on `std::mdspan`. Header-only, C++23.

```cpp
#include <stdlinalg.hpp>

std::vector<double> xs{1, 2, 3}, ys{4, 5, 6};
std::mdspan x(xs.data(), 3), y(ys.data(), 3);

double d = stdlinalg::dot(x, y);                    // 32
stdlinalg::add(stdlinalg::scaled(2.0, x), y, y);    // y = 2x + y   (axpy)
```

`stdlinalg::` mirrors `std::linalg::` name for name. When your standard library ships `<linalg>`,
`stdlinalg::` switches to it automatically (opt out with `-DSTDLINALG_FORCE_BUNDLED=ON`).

## Status

| Scope | Goal | Tracking |
| --- | --- | --- |
| Foundation: tags, concepts, `scaled` / `conjugated` / `transposed`, packed layout | Required | [#36](https://github.com/jackb-22/stdlinalg/issues/36) |
| BLAS 1: vector operations, norms, Givens rotations | Required | [#37](https://github.com/jackb-22/stdlinalg/issues/37) |
| BLAS 2: matrix-vector products, triangular solves, rank-1/2 updates | Required | [#38](https://github.com/jackb-22/stdlinalg/issues/38) |
| BLAS 3: matrix-matrix products and solves | Stretch | [#39](https://github.com/jackb-22/stdlinalg/issues/39) |

## Build and test

Requires CMake ≥ 3.25, Ninja, and a compiler whose standard library has `<mdspan>`:
GCC 16+, Clang 18+ (with libc++ 18+ or libstdc++ 16+), MSVC 19.39+ (VS 2022 17.9), or Apple
Clang 17+ (Xcode 26).

```sh
cmake --workflow --preset dev      # configure + build + test (Debug, ASan/UBSan)
```

Other presets: `debug`, `release`. Run `cmake --list-presets` to see them all.

## Execution policies

The bundled library accepts standard execution policies on the BLAS algorithms. These overloads
currently use the sequential implementation, including when passed `std::execution::par`. They
do not require a parallel backend or a TBB dependency.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). In short: pick an issue, branch, open a PR, get one review,
squash-merge.

## License

[MIT](LICENSE)
