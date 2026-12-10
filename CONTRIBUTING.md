# Contributing

## One-time setup

```sh
git clone https://github.com/dan-niedfeldt/stdlinalg && cd stdlinalg
pipx install pre-commit && pre-commit install   # formats your code on every commit
cmake --workflow --preset dev                    # should build and pass
```

Point your editor's clangd at `build/dev/compile_commands.json`, or symlink it to the repo root
(the symlink is git-ignored).

## Workflow

1. **Pick an issue.** Start with [Foundation](https://github.com/dan-niedfeldt/stdlinalg/milestone/1).
   Issues labelled `blocking` come first. Assign yourself, so two people never work on the same issue.
2. **Branch** from an up-to-date `main`: `git switch -c <type>/<issue>-<short-name>`, for example
   `feat/13-dot`.
3. **Commit** as often as you like. Your branch's history is squashed on merge.
4. **Open a draft PR early** with `Closes #13` in the body. Mark it *Ready for review* when it
   is done.
5. **Review.** One approval is required. A new push dismisses earlier approvals. All threads must be
   resolved, and CI must pass on a branch that is up to date with `main`.
6. **Squash-merge.** The PR title becomes the commit on `main`, so it must be a
   [Conventional Commit](https://www.conventionalcommits.org) (CI checks this):

   ```
   feat(blas1): implement dot and dotc
   fix(views): unwrap nested conjugated_accessor
   test(blas2): cover layout_stride in gemv tests
   ```

   Types: `feat` `fix` `test` `docs` `refactor` `perf` `build` `ci` `chore`.
   Scopes: `core` `views` `blas1` `blas2` `blas3` `tests` `build` `ci` `docs`.

Nobody pushes to `main` directly. The branch ruleset enforces this.

## Where code goes

Every issue names its files. Most PRs touch only those files, so merge conflicts stay rare.

| What | Where |
| --- | --- |
| Implementation, one header per spec section | `include/stdlinalg/{,blas1/,blas2/,blas3/}*.hpp` |
| Exposition-only concepts and helpers | `include/stdlinalg/detail/` (`namespace stdlinalg::detail`) |
| The only public header (switches to `std::linalg` when available) | `include/stdlinalg.hpp` |
| Tests, mirroring the header layout | `tests/<area>/test_<name>.cpp` (picked up automatically) |
| Shared test helpers | `tests/support/` |

## Conventions

- **Follow the spec.** Names, template parameters and overload sets match the spec exactly, in
  `namespace stdlinalg`. Add nothing public that the standard lacks, or user code breaks when
  `stdlinalg::` switches to `std::linalg`. Exposition-only names become `snake_case` in
  `stdlinalg::detail` (`in-vector` → `detail::in_vector`).
- **The spec is working draft N5054.** That is the `[linalg]` clause in
  [`source/numerics.tex` at tag `n5054`](https://github.com/cplusplus/draft/blob/n5054/source/numerics.tex#L10737-L16293)
  of the C++ draft sources. Every issue links its sections there. [eel.is](https://eel.is/c++draft/linalg)
  is easier to read but tracks the latest draft, so where the two differ, N5054 wins. Moving to a
  newer draft is a PR that changes this paragraph and lists what changed in `[linalg]`.
- **Known typos in N5054.** Later drafts fix these. None changes what we implement:
  a missing `)` in the example in `[linalg.conj.conjugated]`, a missing `)` in the definition of
  `T` in `[linalg.algs.blas1.matonenorm]` and `[linalg.algs.blas1.matinfnorm]`, and the
  indentation of `setup_givens_rotation_result` in `[linalg.syn]`.
- **Known defect in N5054, still in the current draft.** Three of the four *Complexity* clauses in
  `[linalg.algs.blas3.trsm]` and `[linalg.algs.blas3.inplacetrsm]` cannot be met: the not-in-place
  left solve says O(n·m²), and both in-place solves say O(n³), where A is n×n and B has m columns.
  We implement the true bound, O(n²·m), which the right not-in-place clause states correctly.
- **Enforce the spec's clauses.** *Constraints* are `requires` clauses. *Mandates* are
  `static_assert`s. *Preconditions* are `STDLINALG_PRECONDITION(...)` checks.
- **Test thoroughly.** Use `float`, `double` and `std::complex<double>`, static and dynamic extents,
  `layout_left`/`layout_right`/`layout_stride`, and empty inputs. Compare against a plain loop.
- **Use `tests/support/test_support.hpp`.** `test::make<T, Layout>(extents, seed)` returns seeded
  storage and its `mdspan`. `EXPECT_LINALG_NEAR(a, b)` compares scalars, vectors and matrices with
  a tolerance of a few ulps per element of problem size; pass the inner dimension as a third argument
  for reductions and products. `test::poison_unused(A, t, d)` fills what a
  triangular algorithm must not read with NaN.

  ```cpp
  TYPED_TEST(Trsv, MatchesReference) {
    auto [a, A] = test::make<TypeParam, std::layout_left>(std::dextents<int, 2>(8, 8));
    test::poison_unused(A, stdlinalg::lower_triangle, stdlinalg::explicit_diagonal);
    ...
    EXPECT_LINALG_NEAR(x, reference);
  }
  ```
- **Format with `pre-commit`.** It runs a pinned clang-format, so CI and every laptop agree.
  Run `pre-commit run --all-files` before pushing.

## Reviewing

Review within a day of being asked. Check the code against the spec section, not just the tests.
Mark nits with `nit:` so the author knows they're optional. Approve once you'd be happy
to defend the code in the final presentation.
