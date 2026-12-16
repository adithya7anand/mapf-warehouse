#!/usr/bin/env bash
# Fresh-clone reproduction check for the submission, including the E5b extension.
#
# Clones a committed revision into a new temporary directory and runs, in order:
#   uv sync --frozen; pytest; ruff; every experiment's --smoke run (outputs
#   outside the clone); report-only regeneration of every frozen study and the
#   paper figures, which must leave the clone byte-identical (report PDFs may
#   differ only in their creation timestamp); the paper number check; and,
#   with --tex-bin, the paper build.
#
# Usage:
#   scripts/fresh_clone_check.sh [--source PATH_OR_URL] [--ref REF]
#                                [--tex-bin DIR] [--final-paper] [--keep]
# Defaults: --source is this repository, --ref is its current HEAD commit.
# Nothing here writes to the source repository.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE="$ROOT"
REF=""
TEX_BIN=""
KEEP=0
PAPER_MODE=()
while [ $# -gt 0 ]; do
  case "$1" in
    --source) SOURCE="$2"; shift 2 ;;
    --ref) REF="$2"; shift 2 ;;
    --tex-bin) TEX_BIN="$(cd "$2" && pwd)"; shift 2 ;;
    --final-paper) PAPER_MODE=(--final); shift ;;
    --keep) KEEP=1; shift ;;
    -h|--help) sed -n 2,16p "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
if [ "${#PAPER_MODE[@]}" -gt 0 ] && [ -z "$TEX_BIN" ]; then
  echo "--final-paper requires --tex-bin" >&2
  exit 2
fi
if [ -z "$REF" ] && [ "$SOURCE" = "$ROOT" ]; then
  REF="$(git -C "$ROOT" rev-parse HEAD)"
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/mapf-fresh-clone.XXXXXX")"
LOG="$WORK/check.log"
REPO="$WORK/repo"
SUMMARY=()
FAILED=0
cleanup() { if [ "$KEEP" = 0 ]; then rm -rf "$WORK"; else echo "kept: $WORK"; fi; }
trap cleanup EXIT

step() {  # step NAME COMMAND...: run inside the clone, log output, record status
  local name="$1"; shift
  local started=$SECONDS
  echo "== $name: $*" >>"$LOG"
  if (cd "$REPO" && "$@") >>"$LOG" 2>&1; then
    SUMMARY+=("ok    $(printf '%4ss' $((SECONDS - started)))  $name")
  else
    SUMMARY+=("FAIL  $(printf '%4ss' $((SECONDS - started)))  $name")
    FAILED=1
  fi
}

clean_tree() {  # report PDFs may differ only in their /CreationDate entry
  uv run --frozen python - <<'EOF'
import re
import subprocess
import sys

changed = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"],
                         capture_output=True, text=True, check=True).stdout.splitlines()
stamp = re.compile(rb"/CreationDate \(D:[^)]*\)")
problems = []
for line in changed:
    path = line[3:]
    if line.startswith(" M") and path.startswith("results/paper/") and path.endswith(".pdf"):
        old = subprocess.run(["git", "show", f"HEAD:{path}"], capture_output=True,
                             check=True).stdout
        with open(path, "rb") as handle:
            new = handle.read()
        if stamp.sub(b"", old) == stamp.sub(b"", new):
            print(f"timestamp-only PDF difference: {path}")
            continue
    problems.append(line)
if problems:
    print("unexpected changes after regeneration:", *problems, sep="\n  ")
    sys.exit(1)
print("clone is byte-identical apart from report PDF timestamps")
EOF
}

echo "work directory: $WORK"
if ! git clone --quiet "$SOURCE" "$REPO" >>"$LOG" 2>&1; then
  echo "clone failed; see $LOG"; KEEP=1; exit 1
fi
if [ -n "$REF" ]; then git -C "$REPO" checkout --quiet "$REF" >>"$LOG" 2>&1 || { echo "bad ref $REF"; exit 1; }; fi
COMMIT="$(git -C "$REPO" rev-parse HEAD)"
echo "checking commit $COMMIT"

step "uv sync --frozen" uv sync --frozen
step "pytest" uv run --frozen pytest -q -p no:cacheprovider
step "ruff" uv run --frozen ruff check .
for name in system assignment routing sensing m1 m2 m3 e9; do
  step "smoke: $name" uv run --frozen python -m mapf_warehouse.experiments "$name" --smoke \
    --output "$WORK/smoke/$name"
done
step "report: M1 held-out" uv run --frozen python -c \
  'from pathlib import Path; from mapf_warehouse.experiments.m1_report import summarize_m1; summarize_m1(Path("results/paper/m1/drop04-heldout"), plots=True)'
step "report: M2 training and E5" uv run --frozen python -m mapf_warehouse.experiments m2 \
  --stage report --training-output results/paper/m2/train-v1 \
  --evaluation-output results/paper/m2/e5-v1
if [ -f "$REPO/results/paper/m2/e5b-v1/report/gate.json" ]; then
  step "audit: E5b raw evidence" uv run --frozen python scripts/audit_e5b.py
  step "report: E5b archive" uv run --frozen python scripts/check_e5b_reproduction.py
fi
step "report: M3 held-out" uv run --frozen python -m mapf_warehouse.experiments m3 \
  --stage report --output results/paper/m3/heldout-v1
step "report: E9 primary" uv run --frozen python -m mapf_warehouse.experiments e9 \
  --stage report --output results/paper/e9/primary-v1
step "report: E9 secondary" uv run --frozen python -m mapf_warehouse.experiments e9 \
  --stage report --kind secondary --output results/paper/e9/secondary-v1
step "paper figures" uv run --frozen python paper/figures.py
step "regenerated files identical" clean_tree
if [ -f "$REPO/paper/check_numbers.py" ]; then
  step "paper number check" uv run --frozen python paper/check_numbers.py
fi
if [ -n "$TEX_BIN" ]; then
  # ${A[@]+"${A[@]}"}: an empty array under set -u fails in macOS bash 3.2.
  step "paper build" python3 paper/build.py ${PAPER_MODE[@]+"${PAPER_MODE[@]}"} --tex-bin "$TEX_BIN"
  if [ -f "$REPO/paper/build/main.pdf" ]; then
    echo "paper PDF sha256: $(shasum -a 256 "$REPO/paper/build/main.pdf" | cut -c1-64)"
  fi
fi

echo
echo "commit $COMMIT"
printf '%s\n' "${SUMMARY[@]}"
if [ "$FAILED" = 1 ]; then
  KEEP=1
  echo "FAILED: see $LOG"
  exit 1
fi
echo "all checks passed"
