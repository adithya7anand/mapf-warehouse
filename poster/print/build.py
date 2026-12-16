"""Print the poster pack to PDF with headless Google Chrome.

One HTML source, ``print_pack.html``, holds the assembly guide, the 12 poster
panels and the talking points. This script checks that no panel runs past its
page, then prints three files next to this script:

    print_pack_A4.pdf       14 A4 landscape pages: guide, panels 1-12, notes
    poster_panels_A3.pdf    the 12 panels only, scaled to A3 (same layout)
    print_pack_Letter.pdf   the 14 pages fitted to US Letter

Run from the repository root (needs Google Chrome and a network connection
for the web fonts):

    python3 poster/print/build.py
"""

import argparse
import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "print_pack.html"
CHROME_CANDIDATES = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
)
VARIANTS = {
    "print_pack_A4.pdf": ("size=a4", 14),
    "poster_panels_A3.pdf": ("size=a3&only=panels", 12),
    "print_pack_Letter.pdf": ("size=letter", 14),
}


def find_chrome() -> str:
    for candidate in CHROME_CANDIDATES:
        found = shutil.which(candidate) or (candidate if Path(candidate).exists() else None)
        if found:
            return found
    sys.exit("Google Chrome or Chromium was not found.")


def run_chrome(chrome: str, profile: str, *args: str) -> str:
    command = [chrome, "--headless=new", "--disable-gpu", "--no-first-run",
               "--no-default-browser-check", f"--user-data-dir={profile}",
               "--virtual-time-budget=20000", *args]
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=240)
    return result.stdout


def check_layout(chrome: str, profile: str) -> list[str]:
    """Return problems: content past a page body, or a web font that did not load."""
    dom = run_chrome(chrome, profile, "--dump-dom", SOURCE.as_uri() + "?check=1")
    match = re.search(r'<pre id="report">(.*?)</pre>', dom, re.DOTALL)
    if not match or not match.group(1).strip():
        return ["layout check produced no report"]
    report = html.unescape(match.group(1)).strip().splitlines()
    print("\n".join(report))
    problems = [line for line in report if "MISSING" in line]
    for line in report:
        over = re.search(r"overflow (-?[\d.]+) mm", line)
        if over and float(over.group(1)) > 0.2:
            problems.append(line)
    return problems


def page_count(pdf: Path) -> int:
    return len(re.findall(rb"/Type\s*/Page[^s]", pdf.read_bytes()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=HERE, help="output folder")
    parser.add_argument("--force", action="store_true", help="print even if the check fails")
    args = parser.parse_args()
    chrome = find_chrome()
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as profile:
        problems = check_layout(chrome, profile)
        if problems and not args.force:
            sys.exit("Layout check failed:\n" + "\n".join(problems))
        for name, (query, expected) in VARIANTS.items():
            target = args.out / name
            run_chrome(chrome, profile, f"--print-to-pdf={target}", "--no-pdf-header-footer",
                       SOURCE.as_uri() + "?" + query)
            pages = page_count(target)
            status = "ok" if pages == expected else f"EXPECTED {expected}"
            print(f"{target.name}: {pages} pages ({status}), {target.stat().st_size // 1024} KiB")


if __name__ == "__main__":
    main()
