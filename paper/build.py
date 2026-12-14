"""Build the paper draft with the unchanged AAAI-27 PDFLaTeX style."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex-bin", type=Path, help="directory containing pdflatex and bibtex")
    parser.add_argument("--final", action="store_true",
                        help="label the build final; refuses pending results or draft markers")
    args = parser.parse_args()
    source = re.sub(r"(?<!\\)%.*", "", (PAPER / "main.tex").read_text())
    if args.final and (r"\pending{" in source or "[Draft" in source):
        parser.error("final build requires resolved pending results and confirmed author statements")
    env = os.environ.copy()
    if args.tex_bin:
        env["PATH"] = str(args.tex_bin.resolve()) + os.pathsep + env.get("PATH", "")
    commands = {name: shutil.which(name, path=env.get("PATH")) for name in ("pdflatex", "bibtex")}
    if not all(commands.values()):
        parser.error("PDFLaTeX and BibTeX are required; see paper/README.md. Tectonic is not supported.")
    for name in ("aaai2027.sty", "aaai2027.bst"):
        expected = json.loads((PAPER / "vendor/provenance.json").read_text())["files"][name]
        if hashlib.sha256((PAPER / "vendor" / name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Official vendor file differs from recorded hash: {name}")
    build = PAPER / "build"
    build.mkdir(exist_ok=True)
    # Empty trailing path element preserves TeX's system search paths.
    for key, directory in (("TEXINPUTS", PAPER / "vendor"), ("BSTINPUTS", PAPER / "vendor"),
                           ("BIBINPUTS", PAPER)):
        env[key] = str(directory) + os.pathsep + env.get(key, "")
    env["SOURCE_DATE_EPOCH"] = "1795564800"  # 2026-11-25 00:00 UTC; stable PDF timestamps.
    env["FORCE_SOURCE_DATE"] = "1"
    latex = [commands["pdflatex"], "-interaction=nonstopmode", "-halt-on-error",
             "-file-line-error", "-no-shell-escape", "-recorder", "-output-directory=build",
             "main.tex"]
    with (build / "build.log").open("w") as log:
        def run(command: list[str]) -> None:
            print("Running", Path(command[0]).name, flush=True)
            result = subprocess.run(command, cwd=PAPER, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, check=False)
            if result.returncode:
                raise SystemExit(f"Build failed; see {build / 'build.log'}")

        for command in (latex, [commands["bibtex"], "build/main"], latex, latex):
            run(command)
        # From an empty build directory, float placement can still move labels
        # after the third pass; rerun until the cross-references settle.
        for _ in range(3):
            if "Rerun to get" not in (build / "main.log").read_text(errors="replace"):
                break
            run(latex)
    log_text = (build / "main.log").read_text(errors="replace")
    problems = [line for line in log_text.splitlines() if any(term in line for term in (
        "Overfull", "undefined", "multiply defined", "Missing character", "Rerun to get"))]
    problems += [line for line in (build / "main.blg").read_text().splitlines()
                 if "Warning--" in line]
    if problems:
        raise SystemExit("Resolve LaTeX diagnostics before delivery:\n" + "\n".join(problems))
    inputs = {PAPER / "main.tex", PAPER / "references.bib", PAPER / "build.py",
              PAPER / "figures.py", PAPER / "vendor/aaai2027.sty", PAPER / "vendor/aaai2027.bst"}
    # The recorder lists every file pdflatex read, including the included result
    # figures. Keep repository files; skip build outputs and the local TeX install.
    for line in (build / "main.fls").read_text(errors="replace").splitlines():
        if line.startswith("INPUT "):
            path = (PAPER / line[6:]).resolve()
            if (path.is_file() and path.is_relative_to(ROOT) and not path.is_relative_to(build)
                    and not path.is_relative_to(ROOT / "tmp")):
                inputs.add(path)
    inputs = sorted(inputs)
    metadata = {
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                                  text=True).strip(),
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"],
                                                           cwd=ROOT, text=True)),
        "pdflatex_version": subprocess.check_output([commands["pdflatex"], "--version"],
                                                     env=env, text=True).splitlines()[0],
        "inputs_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in inputs},
        "pdf_sha256": hashlib.sha256((build / "main.pdf").read_bytes()).hexdigest(),
        "status": "final_submission" if args.final else "full_draft_not_final_submission",
    }
    (build / "build_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(build / "main.pdf")


if __name__ == "__main__":
    main()
