"""
Module: paper.verify_overleaf
Automated Overleaf pre-flight static audit for paper/main.tex and paper/tables/*.tex.
Checks:
  1. IEEEtran preamble + balanced begin/end environments
  2. Every \\includegraphics{...} file exists under paper/
  3. Every \\input{...} file exists under paper/
  4. Every \\cite{...} key exists in paper/references.bib
  5. Every \\ref{...} / \\eqref{...} matches a \\label{...}
  6. No unescaped '_' or '%' inside text mode in main.tex or active tables/*.tex
"""
import re
from pathlib import Path


def _strip_comments(tex: str) -> str:
    out_lines = []
    for line in tex.splitlines():
        # Remove unescaped % comments while preserving \%
        m = re.search(r"(?<!\\)%", line)
        if m:
            out_lines.append(line[: m.start()])
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


def _strip_math_and_verbatim(tex: str) -> str:
    """Removes inline/display math and label/ref/cite/includegraphics/input/texttt args for text-mode _ checks."""
    s = re.sub(r"\\(label|ref|eqref|cite|includegraphics|input|bibliography|bibliographystyle|texttt)\b(?:\[[^\]]*\])?\{[^}]*\}", "", tex)
    s = re.sub(r"\\begin\{(?:equation|align|gather|multline)\*?\}[\s\S]*?\\end\{(?:equation|align|gather|multline)\*?\}", "", s)
    s = re.sub(r"\$\$[\s\S]*?\$\$", "", s)
    s = re.sub(r"\$[^$\n]*\$", "", s)
    return s


def run_overleaf_audit(paper_dir: str | Path = "paper") -> bool:
    pdir = Path(paper_dir)
    main_path = pdir / "main.tex"
    bib_path = pdir / "references.bib"
    assert main_path.exists(), f"Missing {main_path}"
    assert bib_path.exists(), f"Missing {bib_path}"

    main_raw = main_path.read_text(encoding="utf-8")
    main_clean = _strip_comments(main_raw)

    errors: list[str] = []
    warnings: list[str] = []

    # 1. Preamble & balanced environments
    if r"\documentclass[journal]{IEEEtran}" not in main_clean:
        errors.append("Missing \\documentclass[journal]{IEEEtran} in main.tex")
    if r"\begin{document}" not in main_clean or r"\end{document}" not in main_clean:
        errors.append("Missing \\begin{document} or \\end{document}")

    env_stack: list[str] = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", main_clean):
        kind, name = m.group(1), m.group(2)
        if kind == "begin":
            env_stack.append(name)
        else:
            if not env_stack or env_stack[-1] != name:
                errors.append(f"Unbalanced environment end: expected {env_stack[-1] if env_stack else 'NONE'}, got {name}")
            else:
                env_stack.pop()
    if env_stack:
        errors.append(f"Unclosed environments in main.tex: {env_stack}")

    # 2. Gather included files and full active LaTeX corpus
    input_matches = re.findall(r"\\input\{([^}]+)\}", main_clean)
    active_files: list[Path] = [main_path]
    for inp in input_matches:
        rel = inp if inp.endswith(".tex") else f"{inp}.tex"
        fpath = pdir / rel
        if not fpath.exists():
            errors.append(f"Missing \\input file: {fpath}")
        else:
            active_files.append(fpath)

    # 3. Check all \includegraphics paths
    fig_matches = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", main_clean)
    for fig in fig_matches:
        fpath = pdir / fig
        if not fpath.exists():
            errors.append(f"Missing \\includegraphics file: {fpath}")
        if fig.startswith("/") or ":" in fig or "\\" in fig:
            warnings.append(f"Non-portable \\includegraphics path: {fig}")

    # 4. Check all \cite keys against references.bib
    bib_raw = bib_path.read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+)\s*,", bib_raw))
    corpus = "\n".join(_strip_comments(f.read_text(encoding="utf-8")) for f in active_files)
    cite_groups = re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", corpus)
    cited_keys = set()
    for grp in cite_groups:
        for k in grp.split(","):
            key = k.strip()
            cited_keys.add(key)
            if key not in bib_keys:
                errors.append(f"Missing BibTeX entry for \\cite{{{key}}}")

    # 5. Check \ref / \eqref against \label
    labels = set(re.findall(r"\\label\{([^}]+)\}", corpus))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", corpus))
    for r in sorted(refs):
        if r not in labels:
            errors.append(f"Unresolved reference \\ref{{{r}}}")

    # Check all tables/*.tex too (including any standalone tables)
    all_tables = sorted((pdir / "tables").glob("*.tex"))
    files_to_scan = list(dict.fromkeys([*active_files, *all_tables]))

    # 6. Check balanced environments in active tables & text-mode unescaped _ or %
    for f in files_to_scan:
        raw_txt = f.read_text(encoding="utf-8")
        no_cmt = _strip_comments(raw_txt)
        # Check table environment balance
        t_stack: list[str] = []
        for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", no_cmt):
            k_env, n_env = m.group(1), m.group(2)
            if k_env == "begin":
                t_stack.append(n_env)
            elif not t_stack or t_stack[-1] != n_env:
                errors.append(f"Unbalanced env in {f.name}: {n_env}")
            else:
                t_stack.pop()
        if t_stack:
            errors.append(f"Unclosed env in {f.name}: {t_stack}")

        # Check unescaped '%' followed by content on the same line (ignoring pure comments and trailing '%' line continuations)
        for idx, line in enumerate(raw_txt.splitlines(), start=1):
            if re.match(r"^\s*%", line):
                continue
            if re.search(r"(?<!\\)%(?!\s*$)", line):
                errors.append(f"Unescaped '%' before text on {f.name}:{idx}: {line.strip()}")

        text_only = _strip_math_and_verbatim(no_cmt)
        for idx, line in enumerate(text_only.splitlines(), start=1):
            if re.search(r"(?<!\\)_", line):
                errors.append(f"Unescaped '_' in text mode at {f.name}:{idx}: {line.strip()}")

    print("=" * 78)
    print("OVERLEAF PRE-FLIGHT STATIC AUDIT SUMMARY")
    print("=" * 78)
    print(f"Active TeX files checked : {len(active_files)} ({', '.join(f.name for f in active_files)})")
    print(f"Figures verified         : {len(fig_matches)}")
    print(f"Tables \\input verified   : {len(input_matches)}")
    print(f"BibTeX keys verified     : {len(cited_keys)}/{len(bib_keys)} defined")
    print(f"Labels / Refs matched    : {len(refs)}/{len(labels)} defined")
    print(f"Warnings                 : {len(warnings)}")
    for w in warnings:
        print(f"  [WARN] {w}")
    print(f"Errors                   : {len(errors)}")
    for e in errors:
        print(f"  [ERR]  {e}")
    print("=" * 78)
    return len(errors) == 0


if __name__ == "__main__":
    ok = run_overleaf_audit("paper")
    raise SystemExit(0 if ok else 1)
