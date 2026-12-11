# stdlinalg Reference Manual

- `manual.tex` is the source; `manual.pdf` is the rendered manual.
- `gen/` holds what comes from the code: the declarations copied from `include/`, each example's body and output, the index and the version. `generate.py` writes it; do not edit it by hand.
- `examples/` holds one complete program per entry.
- `members.cpp` checks the class members that the manual lists.

After changing the library, the examples or `manual.tex`:

```sh
python3 docs/manual/generate.py   # rebuild gen/
docs/manual/check.sh              # verify: examples with GCC and Clang at -O0 and -O2, signatures, every name documented
```

To render the PDF, compile `manual.tex` with pdfLaTeX, together with `gen/` (for example in Overleaf).
