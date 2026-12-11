#!/usr/bin/env python3
"""Generates the parts of the stdlinalg Reference Manual that come from the code, into gen/:

  gen/sig/<name>.hpp   every public overload of <name> (underscores as hyphens), copied from include/ (detail:: dropped)
  gen/ex/<id>.cpp      the body of examples/<id>.cpp, as the manual shows it
  gen/ex/<id>.txt      what that example prints
  gen/index.tex        the alphabetical index of every name in <stdlinalg.hpp>
  gen/version.tex      the commit the manual describes

With --check it changes nothing. It fails if gen/ is out of date, if any example does not compile
without warnings or prints something else with GCC or Clang at -O0 or -O2 -DNDEBUG, or if a name
in <stdlinalg.hpp> is missing from the manual. Run from anywhere: python3 docs/manual/generate.py
"""
import concurrent.futures
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parent.parent
include = root / "include"

# Each name in <stdlinalg.hpp>, with the label of the manual entry that documents it.
ENTRY = {
    "column_major": "tags", "column_major_t": "tags", "row_major": "tags", "row_major_t": "tags",
    "upper_triangle": "tags", "upper_triangle_t": "tags", "lower_triangle": "tags",
    "lower_triangle_t": "tags", "implicit_unit_diagonal": "tags", "implicit_unit_diagonal_t": "tags",
    "explicit_diagonal": "tags", "explicit_diagonal_t": "tags",
    "scaled": "scaled", "scaled_accessor": "scaled",
    "conjugated": "conjugated", "conjugated_accessor": "conjugated",
    "transposed": "transposed", "layout_transpose": "transposed",
    "conjugate_transposed": "conjtransposed", "layout_blas_packed": "packed",
    "setup_givens_rotation": "lartg", "setup_givens_rotation_result": "lartg",
    "apply_givens_rotation": "rot", "swap_elements": "swap", "scale": "scal", "copy": "copy",
    "add": "add", "dot": "dot", "dotc": "dot", "vector_two_norm": "nrm2", "vector_abs_sum": "asum",
    "vector_idx_abs_max": "iamax", "matrix_frob_norm": "frob", "matrix_one_norm": "onenorm",
    "matrix_inf_norm": "infnorm",
    "matrix_vector_product": "gemv", "symmetric_matrix_vector_product": "symv",
    "hermitian_matrix_vector_product": "hemv", "triangular_matrix_vector_product": "trmv",
    "triangular_matrix_vector_solve": "trsv", "matrix_rank_1_update": "ger",
    "matrix_rank_1_update_c": "ger", "symmetric_matrix_rank_1_update": "syr",
    "hermitian_matrix_rank_1_update": "syr", "symmetric_matrix_rank_2_update": "syr2",
    "hermitian_matrix_rank_2_update": "syr2",
    "matrix_product": "gemm", "symmetric_matrix_product": "symm", "hermitian_matrix_product": "symm",
    "triangular_matrix_product": "trmm", "triangular_matrix_left_product": "trmminplace",
    "triangular_matrix_right_product": "trmminplace", "symmetric_matrix_rank_k_update": "syrk",
    "hermitian_matrix_rank_k_update": "syrk", "symmetric_matrix_rank_2k_update": "syr2k",
    "hermitian_matrix_rank_2k_update": "syr2k", "triangular_matrix_matrix_left_solve": "trsm",
    "triangular_matrix_matrix_right_solve": "trsm",
}
CXX = ["g++", "clang++"]
FLAGS = ["-std=c++23", "-Wall", "-Wextra", "-Wpedantic", "-Werror", f"-I{include}"]
BUILDS = [["-O0"], ["-O2", "-DNDEBUG"]]


def public_names():
    text = (include / "stdlinalg.hpp").read_text()
    return re.findall(r"^using std::linalg::(\w+);$", text, re.M)


def header_of(name):
    """The header that declares name, as a user would include it."""
    # A declaration starts in column 0 (a call inside a body is indented or follows "return").
    pat = re.compile(rf"^(?:inline constexpr \w+ {name}\{{\}};|(?:struct|class) {name}\b"
                     rf"|(?!return\b)(?:[\w:<>,]+ )+{name}\()", re.M)
    for h in sorted((include / "stdlinalg").rglob("*.hpp")):
        if "detail" not in h.parts and pat.search(public_text(h)):
            return str(h.relative_to(include))
    sys.exit(f"no header declares {name}")


def public_text(path):
    """A header without its namespace detail blocks."""
    return re.sub(r"^namespace detail \{\n.*?^\}  // namespace detail\n", "", path.read_text(),
                  flags=re.S | re.M)


def signatures():
    """Every public function template's declaration, by name, in header order."""
    sigs = {}
    for h in sorted((include / "stdlinalg").rglob("*.hpp")):
        if "detail" in h.parts:
            continue
        lines = public_text(h).split("\n")
        i = 0
        while i < len(lines):
            if not lines[i].startswith("template <"):
                i += 1
                continue
            j = i
            while not lines[j].rstrip().endswith(("{", ";")):
                j += 1
            block = "\n".join(lines[i:j + 1]).rstrip()
            last = lines[j]
            m = re.search(r"^(?!template|\s+requires)[^\n]*?\b(\w+)\(", block, re.M)
            if m and block.endswith("{") and not re.match(r"\s*(class|struct) ", last):
                decl = block[:-1].rstrip() + ";"
                sigs.setdefault(m.group(1), []).append(decl.replace("detail::", ""))
            i = j + 1
    return sigs


def example_body(path):
    lines = path.read_text().split("\n")
    a = lines.index("int main() {")
    b = len(lines) - 1 - lines[::-1].index("}")
    return "".join(l[2:] + "\n" for l in lines[a + 1:b])


def build_and_run(src, cxx, build, workdir):
    exe = Path(workdir) / f"{src.stem}-{cxx}-{build[0]}"
    r = subprocess.run([cxx, *FLAGS, *build, str(src), "-o", str(exe)], capture_output=True, text=True)
    if r.returncode != 0:
        return f"does not compile with {cxx} {' '.join(build)}:\n{r.stderr[:2000]}", None
    out = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        return f"exits with {out.returncode} ({cxx} {' '.join(build)})", None
    return None, out.stdout


def tex_escape(s):
    return s.replace("_", r"\_")


def generate(out, runs):
    """Writes gen/ into out. runs maps an example id to its output."""
    (out / "sig").mkdir(parents=True, exist_ok=True)
    (out / "ex").mkdir(parents=True, exist_ok=True)
    for name, decls in signatures().items():
        (out / "sig" / f"{name.replace('_', '-')}.hpp").write_text("\n".join(decls) + "\n")
    for src in sorted((here / "examples").glob("*.cpp")):
        (out / "ex" / f"{src.stem}.cpp").write_text(example_body(src))
        (out / "ex" / f"{src.stem}.txt").write_text(runs[src.stem])
    rows = [rf"\code{{{tex_escape(n)}}} & \S\ref{{e:{ENTRY[n]}}} & \code{{{tex_escape(header_of(n))}}}\\"
            for n in sorted(public_names())]
    (out / "index.tex").write_text(
        "% Generated by generate.py. Do not edit.\n"
        "\\begin{small}\n\\begin{longtable}{@{}l l l@{}}\n\\toprule\n"
        "Name & Entry & Header \\\\\n\\midrule\n\\endhead\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{longtable}\n\\end{small}\n")
    commit = subprocess.run(["git", "-C", str(root), "log", "-1", "--format=%h", "--", "include"],
                            capture_output=True, text=True, check=True).stdout.strip()
    (out / "version.tex").write_text("% Generated by generate.py. Do not edit.\n"
                                     rf"\newcommand{{\librarycommit}}{{{commit}}}" + "\n")


def main():
    check = "--check" in sys.argv
    problems = []
    names = public_names()
    manual = (here / "manual.tex").read_text()
    for n in names:
        if n not in ENTRY:
            problems.append(f"{n} has no entry in ENTRY")
        elif rf"\entry{{{ENTRY[n]}}}" not in manual:
            problems.append(f"the manual has no entry e:{ENTRY[n]} for {n}")
        elif not re.search(rf"\\entry\{{{ENTRY[n]}\}}\{{[^\n]*\}}\n\s*\{{{re.escape(header_of(n))}\}}", manual):
            problems.append(f"the entry e:{ENTRY[n]} does not name {header_of(n)}, which declares {n}")
        elif not re.search(rf"(?<![\w\\]){re.escape(tex_escape(n))}(?!\w)|(?<!\w){re.escape(n)}(?!\w)", manual):
            problems.append(f"{n} is not mentioned in manual.tex")
    for n in ENTRY:
        if n not in names:
            problems.append(f"ENTRY lists {n}, which <stdlinalg.hpp> does not declare")
    for name in signatures():
        if rf"\sig{{{name.replace('_', '-')}}}" not in manual:
            problems.append(rf"manual.tex never shows \sig{{{name}}}")
    for label in sorted(set(ENTRY.values())):
        if (here / "examples" / f"{label}.cpp").exists() and rf"\example{{{label}}}" not in manual:
            problems.append(rf"manual.tex never shows \example{{{label}}}")

    sources = sorted((here / "examples").glob("*.cpp"))
    jobs = [(s, c, b) for s in sources for c in (CXX if check else CXX[:1]) for b in (BUILDS if check else BUILDS[:1])]
    runs = {}
    with tempfile.TemporaryDirectory() as tmp, concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        for (src, cxx, build), (err, out) in zip(jobs, pool.map(lambda j: build_and_run(*j, tmp), jobs)):
            if err:
                problems.append(f"examples/{src.name} {err}")
            elif runs.setdefault(src.stem, out) != out:
                problems.append(f"examples/{src.name} prints different output with {cxx} {' '.join(build)}")
    if check:  # the class members that the manual's abridged declarations list
        with tempfile.TemporaryDirectory() as tmp:
            for cxx in CXX:
                err, _ = build_and_run(here / "members.cpp", cxx, BUILDS[0], tmp)
                if err:
                    problems.append(f"members.cpp {err}")
    if problems:
        sys.exit("FAIL\n" + "\n".join(problems))

    if not check:
        generate(here / "gen", runs)
        print(f"wrote gen/: {len(signatures())} signatures, {len(sources)} examples, {len(names)} names")
        return
    with tempfile.TemporaryDirectory() as tmp:
        generate(Path(tmp), runs)
        diff = subprocess.run(["diff", "-r", "-u", str(here / "gen"), tmp], capture_output=True, text=True)
        if diff.returncode != 0:
            sys.exit("FAIL: gen/ is out of date; run python3 docs/manual/generate.py\n" + diff.stdout[:3000])
    print(f"OK: {len(sources)} examples x {len(CXX)} compilers x {len(BUILDS)} builds; "
          f"{len(signatures())} functions' signatures current; all {len(names)} names documented")


if __name__ == "__main__":
    main()
