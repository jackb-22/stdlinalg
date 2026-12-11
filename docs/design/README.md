# Design document

[`design.pdf`](design.pdf) explains why stdlinalg looks the way it does: its aims, the decisions
the standard leaves to an implementation, what those decisions cost when measured, and the five
defects we found in the wording of N5054.

| File | What it is |
| --- | --- |
| `main.tex`, `references.bib` | The LaTeX source and its bibliography |
| `figures/` | The benchmark plots, drawn from the data described in `bench/README.md` |
| `snippets.cpp`, `expected.txt` | Every example program in the document, and its expected output |
| `check.sh` | Builds and runs `snippets.cpp` with GCC and Clang, at `-O0` and `-O2 -DNDEBUG` |
| `extract.py` | Copies the snippets and the quoted library excerpts into `code/` |

From the repository root:

```sh
docs/design/check.sh            # every example compiles, runs and prints what the document says
python3 docs/design/extract.py  # after the library changes, refresh the quoted excerpts
```

To build the PDF, compile `main.tex` with `latexmk -pdf` (biblatex with biber), or upload this
directory to Overleaf.
