**Use of AI.** Team members used Claude (Opus 5.5) while writing this library. Its role differed by
stage of the project, so we describe each stage in turn.

Before implementation began, the project's scaffolding was set up with Claude's help: the CMake
build, the CI workflows, the formatting configuration, the contributor documentation, and the header
skeleton with one empty stub per section of the standard. The commits that did this name Claude as
co-author in the repository history. None of them contains an algorithm.

The foundation (tags, concepts, views and layouts) and the Level 1 algorithms were implemented by
hand, directly from clause [linalg] of N5054. In later work, and most of all in the Level 3
algorithms, we used Claude and Claude Code for code completion, filling in code whose shape was
already set by an overload or loop we had written. Level 3 repeats one pattern across many
overloads, so in each case the author had already written the signature, constraints and structure,
and the completion supplied the repetitive remainder.

Our main use of AI was in testing and review. Claude drafted test cases and was asked to check
implementations against the standard's wording. Its comments were input to the author and never
counted as a review: approval always came from a team member.

No AI output was merged unreviewed. Since the initial setup, every change has entered through a pull
request that needs approval from at least one team member other than its author. A new push
dismisses earlier approvals, and every review comment must be resolved before merging. Reviewers are
asked to check the code against the relevant section of the standard, not only against the tests.
Each pull request is built and tested in CI by GCC 16 and Clang 22, with warnings treated as errors
and with AddressSanitizer and UndefinedBehaviorSanitizer, which catch memory errors and undefined
behaviour at run time.

AI-drafted tests follow the same rules as the rest. Each compares the library against a plain loop
written from the standard's definition, across real and complex element types, static and dynamic
extents, several memory layouts and empty inputs, and each was read by a reviewer before merging.
The author named for each algorithm in the Reference Manual is the person responsible for its
correctness, whatever tools were used in writing it.
