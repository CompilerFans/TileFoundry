#!/usr/bin/env python3
"""Export MXMACA C++ guide PDF to Markdown files.

Usage:
  python scripts/export_mxmaca_markdown.py
  python scripts/export_mxmaca_markdown.py --force
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

try:
    from pypdf import PdfReader
except Exception as exc:  # pragma: no cover
    print("ERROR: pypdf is required. Install with: python -m pip install pypdf", file=sys.stderr)
    raise SystemExit(2) from exc


def normalize_line(line: str) -> str:
    line = line.replace("\x00", "")
    line = re.sub(r"\s+", " ", line).strip()
    return line


def is_noise_line(line: str) -> bool:
    if not line:
        return True

    compact = re.sub(r"\s+", "", line).casefold()

    if "metaxconfidential" in compact:
        return True
    if compact in {"mxmaca®c++编程指南", "mxmaca®c++编程指南", "mxmacac++编程指南"}:
        return True
    if re.fullmatch(r"\d+", compact):
        return True
    return False


def clean_page_text(raw: str) -> str:
    raw = raw.replace("\x00", "")
    lines = [normalize_line(x) for x in raw.splitlines()]

    cleaned: list[str] = []
    for line in lines:
        if is_noise_line(line):
            continue
        if cleaned and line == cleaned[-1]:
            continue
        cleaned.append(line)
    return "\n".join(cleaned).strip()


def doc_page(pdf_page_1_based: int) -> str:
    # V05: document content page `1` appears on PDF page `9` (offset 8)
    num = pdf_page_1_based - 8
    return str(num) if num >= 1 else "n/a"


def write_markdown(
    pages: list[str],
    out_path: Path,
    title: str,
    page_start: int,
    page_end: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n")
        f.write(
            f"- Source: `references/mxmaca-cpp-guide-cn-v05.pdf`\n"
            f"- PDF pages: `{page_start}`-`{page_end}`\n\n"
        )

        for p in range(page_start, page_end + 1):
            text = pages[p - 1]
            f.write(f"## PDF Page {p} (Doc Page {doc_page(p)})\n\n")
            if text:
                f.write(text + "\n\n")
            else:
                f.write("_[No extractable text]_\n\n")


def write_readme(out_dir: Path) -> None:
    readme = out_dir / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# MXMACA Guide Markdown Export",
                "",
                "This folder contains Markdown extracted from the official PDF.",
                "",
                "## Files",
                "- `mxmaca-guide-full.md`: full document text by PDF page",
                "- `chapter-1-cpp-extensions.md`: Chapter 1 (C++ language extensions)",
                "- `chapter-2-cooperative-groups.md`: Chapter 2 (Cooperative Groups)",
                "- `chapter-3-cpp-language-support.md`: Chapter 3 (C++ language support)",
                "",
                "## Search",
                "Use ripgrep for fast lookup:",
                "",
                "```bash",
                "rg -n \"atomicAdd|__threadfence|warp|cooperative\" references/markdown/*.md",
                "```",
                "",
                "## Notes",
                "- Page-level headings preserve PDF page coordinates for citation.",
                "- Some line breaks and spacing are normalized during extraction.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    base = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Export MXMACA guide PDF to markdown files")
    parser.add_argument(
        "--pdf",
        type=Path,
        default=base / "references" / "mxmaca-cpp-guide-cn-v05.pdf",
        help="Path to source PDF",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=base / "references" / "markdown",
        help="Output directory for markdown files",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing markdown files")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    pdf_path: Path = args.pdf
    out_dir: Path = args.out_dir

    if not pdf_path.exists():
        print(f"ERROR: PDF not found: {pdf_path}", file=sys.stderr)
        return 2

    targets = [
        out_dir / "mxmaca-guide-full.md",
        out_dir / "chapter-1-cpp-extensions.md",
        out_dir / "chapter-2-cooperative-groups.md",
        out_dir / "chapter-3-cpp-language-support.md",
        out_dir / "README.md",
    ]
    if not args.force and any(p.exists() for p in targets):
        print("ERROR: markdown outputs already exist. Re-run with --force to overwrite.", file=sys.stderr)
        return 2

    reader = PdfReader(str(pdf_path))
    total = len(reader.pages)
    pages = [clean_page_text(page.extract_text() or "") for page in reader.pages]

    out_dir.mkdir(parents=True, exist_ok=True)
    write_markdown(
        pages=pages,
        out_path=out_dir / "mxmaca-guide-full.md",
        title="MXMACA C++ Programming Guide (Full Markdown Export)",
        page_start=1,
        page_end=total,
    )
    # Based on the V05 TOC: chapter boundaries in PDF pages.
    write_markdown(
        pages=pages,
        out_path=out_dir / "chapter-1-cpp-extensions.md",
        title="Chapter 1: C++ 语言扩展",
        page_start=9,
        page_end=297,
    )
    write_markdown(
        pages=pages,
        out_path=out_dir / "chapter-2-cooperative-groups.md",
        title="Chapter 2: Cooperative Groups",
        page_start=298,
        page_end=311,
    )
    write_markdown(
        pages=pages,
        out_path=out_dir / "chapter-3-cpp-language-support.md",
        title="Chapter 3: C++ 语言支持",
        page_start=312,
        page_end=312,
    )
    write_readme(out_dir)

    print(f"Export complete: {out_dir}")
    print(f"PDF pages exported: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
