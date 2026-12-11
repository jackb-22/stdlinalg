# stdlinalg

[![CI](https://github.com/jackb-22/stdlinalg/actions/workflows/ci.yml/badge.svg)](https://github.com/jackb-22/stdlinalg/actions/workflows/ci.yml)

stdlinalg is an implementation of `std::linalg`, the linear algebra library that C++26 adds to the
standard: the algorithms of the BLAS, applied to `std::mdspan` views that carry their own extents,
layout and element access. It is written from the working draft
[N5054](https://github.com/cplusplus/draft/blob/n5054/source/numerics.tex#L10737-L16293), is
header-only and needs C++23. It provides every algorithm, view, layout and tag of clause
`[linalg]` except the overloads that take an execution policy.

It is the final project of COMS W4995 *Design Using C++* at Columbia University (Fall 2026,
Bjarne Stroustrup), by Jack Bhalla, Dan Niedfeldt, Braden Ou and Mahir Labib.

```cpp
#include <stdlinalg.hpp>

#include <mdspan>
#include <vector>

int main() {
  std::vector<double> xs{1, 2, 3}, ys{4, 5, 6};
  std::mdspan x(xs.data(), 3), y(ys.data(), 3);

  double d = stdlinalg::dot(x, y);                  // 32
  stdlinalg::add(stdlinalg::scaled(2.0, x), y, y);  // y = 2x + y: (6, 9, 12)
}
```

Nothing in the program names a length, a stride or a leading dimension, because the vectors carry
their own. `scaled` copies nothing: it is a view whose elements are doubled as they are read.

`stdlinalg::` mirrors `std::linalg::` name for name. When the standard library provides
`<linalg>`, `<stdlinalg.hpp>` declares the standard's names instead of ours, so code written
against stdlinalg compiles unchanged against the standard.

## Documents

| Document | What it is for |
| --- | --- |
| [Tutorial](docs/tutorial/tutorial.pdf) | Learning the library, from a first program to a least-squares fit |
| [Design document](docs/design/design.pdf) | Why the library looks the way it does: aims, decisions, measurements, and five defects in the standard's wording |
| [Reference manual](docs/manual/manual.pdf) | Every name, with its declarations, requirements, complexity and a checked example |
| [Use of AI](docs/AI-USE.md) | How AI tools were used in writing the library, and how their output was reviewed |

Every code example in the three documents was compiled and run, and its output is printed with it.
The design document and the manual check theirs with a script beside their source.

## What it provides

| Part | Names |
| --- | --- |
| Views and layouts | `scaled`, `conjugated`, `transposed`, `conjugate_transposed`; `layout_transpose`, `layout_blas_packed` |
| Tags and concepts | storage order, triangle and diagonal tags; the standard's requirements on arguments, as named concepts |
| Level 1 | `add`, `copy`, `scale`, `swap_elements`, `dot`, `dotc`, the vector and matrix norms, `vector_idx_abs_max`, Givens rotations |
| Level 2 | general, symmetric, Hermitian and triangular matrix–vector products; triangular solve; rank-1 and rank-2 updates |
| Level 3 | general, symmetric, Hermitian and triangular matrix products; rank-k and rank-2k updates; triangular solves |

Appendix A of the design document lists every name with the BLAS routine it corresponds to and
its author.

## Using it

stdlinalg needs a standard library that provides `<mdspan>`: GCC 16 or later, Clang 18 or later
(with libc++ 18 or libstdc++ 16), MSVC 19.39 (Visual Studio 2022 17.9) or later, or Apple Clang 17
(Xcode 26) or later.

It is a single CMake target, `stdlinalg::stdlinalg`. Add the repository to a CMake project:

```cmake
include(FetchContent)
FetchContent_Declare(stdlinalg GIT_REPOSITORY https://github.com/jackb-22/stdlinalg GIT_TAG main)
FetchContent_MakeAvailable(stdlinalg)

target_link_libraries(app PRIVATE stdlinalg::stdlinalg)
```

`add_subdirectory` on a copy works the same way. Without CMake, put `include/` on the include path
and compile with `-std=c++23`.

Two macros change its behaviour:

- `STDLINALG_FORCE_BUNDLED` uses this implementation even when the standard library has
  `<linalg>`. In CMake, set the option of the same name.
- `STDLINALG_PRECONDITION(...)` checks the standard's preconditions. It is `assert` by default;
  define it before including `<stdlinalg.hpp>` to report violations some other way.

## Building and testing

Building the tests also needs CMake 3.25 or later and Ninja. GoogleTest is fetched automatically.

```sh
cmake --workflow --preset dev       # configure, build and test: Debug, AddressSanitizer and UBSan
cmake --workflow --preset release   # the same in Release
```

The tests compare each algorithm with a plain loop written from the standard's definition, for
real and complex element types, several layouts, and static, dynamic and empty extents. There are
213 test cases, which CTest runs as 484 tests. Every pull request is built with GCC 16 and Clang 22
under the sanitizers and in Release with warnings as errors; every merge also builds with Apple
Clang and MSVC.

## Performance

The algorithms are the plain loops of the reference BLAS, ordered to follow the layout in memory;
there is no blocking and no hand vectorization. On one core, they match or beat the Netlib
reference BLAS at Levels 2 and 3, by up to 2.7 times, and OpenBLAS is six to thirty times faster
at Level 3. [`bench/`](bench/README.md) has the benchmarks and the method; section 7 of the design
document discusses the results.

## Limitations

- The overloads that take an execution policy are not implemented.
- C++20 is not supported. A port through the reference `mdspan` implementation is written but not
  merged.
- `symmetric_matrix_product` and `hermitian_matrix_product` do not compile when their matrices use
  different index types ([#107](https://github.com/jackb-22/stdlinalg/issues/107)).
- The symmetric rank-k update and the symmetric matrix product loop against the layout, and run at
  a third to a half of the reference's speed.
- Two behaviours deviate on purpose from N5054, where its wording cannot be followed: the padded
  layouts in `transposed`, and the sign of `r` in Givens rotations. The five defects we found in
  the wording are in [#56](https://github.com/jackb-22/stdlinalg/issues/56) and section 9 of the
  design document.

## Repository layout

```
include/stdlinalg.hpp   the public header: forwards to <linalg> or to the implementation
include/stdlinalg/      views, layouts and tags; blas1/, blas2/, blas3/; detail/ for helpers
tests/                  the GoogleTest suite
bench/                  Google Benchmark timings against Netlib BLAS and OpenBLAS
docs/                   the tutorial, the design document, the reference manual, the use of AI
```

[CONTRIBUTING.md](CONTRIBUTING.md) describes how changes were made: one issue per branch, a
reviewed pull request for each, and a squash merge.

## References

- M. Hoemmen et al.: [A free function linear algebra interface based on the
  BLAS](https://wg21.link/p1673r13). P1673R13, 2023. The proposal adopted for C++26.
- T. Köppe (ed.): [Working Draft, Programming Languages — C++](https://github.com/cplusplus/draft/tree/n5054).
  N5054, July 2026. Clause `[linalg]`.
- [stdBLAS](https://github.com/kokkos/stdBLAS), the proposal's reference implementation.
- C. L. Lawson, R. J. Hanson, D. R. Kincaid and F. T. Krogh: Basic Linear Algebra Subprograms for
  Fortran Usage. *ACM TOMS* 5(3), 1979.
- E. Anderson: Algorithm 978: Safe Scaling in the Level 1 BLAS. *ACM TOMS* 44(1), 2017.
- B. Stroustrup: [Thriving in a Crowded and Changing World: C++
  2006–2020](https://doi.org/10.1145/3386320). *Proc. ACM Program. Lang.* 4 (HOPL), 2020.

## License

[MIT](LICENSE). `include/stdlinalg/detail/sum_of_squares.hpp` translates the scaled sum of squares
of LAPACK's `dnrm2`, which is distributed under LAPACK's modified BSD license; that notice is kept
in the file.
