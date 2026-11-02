#!/usr/bin/env python3
"""Search and inspect the MXMACA C++ Programming Guide PDF.

Examples:
  python scripts/search_mxmaca_guide.py --query "__threadfence"
  python scripts/search_mxmaca_guide.py --query "atomicAdd"
  python scripts/search_mxmaca_guide.py --section 1.24
  python scripts/search_mxmaca_guide.py --page 223 --full-page
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import List, Tuple

try:
    from pypdf import PdfReader
except Exception as exc:  # pragma: no cover
    print("ERROR: pypdf is required. Install with: python -m pip install pypdf", file=sys.stderr)
    raise SystemExit(2) from exc


def normalize_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def compact_text(text: str) -> str:
    return re.sub(r"\s+", "", text).casefold()


def load_pages(pdf_path: Path) -> List[str]:
    reader = PdfReader(str(pdf_path))
    pages: List[str] = []
    for page in reader.pages:
        pages.append(normalize_text(page.extract_text() or ""))
    return pages


def section_regex(section: str) -> re.Pattern[str]:
    # Matches headings like "1.24 Warp matrix 函数" or "2 Cooperative Groups".
    escaped = re.escape(section)
    return re.compile(rf"(?:^|\s){escaped}(?:\.\d+)*\s+[A-Za-z\u4e00-\u9fff_#]", re.IGNORECASE)


def snippet_around(text: str, query: str, width: int = 220) -> str:
    lowered = text.casefold()
    pos = lowered.find(query.casefold())
    if pos < 0:
        return text[: width * 2]
    start = max(0, pos - width)
    end = min(len(text), pos + len(query) + width)
    return text[start:end]


def to_doc_page(pdf_page_1_based: int) -> str:
    # In this guide, document page 1 starts around PDF page 8.
    doc_page = pdf_page_1_based - 7
    if doc_page >= 1:
        return str(doc_page)
    return "n/a"


def find_hits(
    pages: List[str],
    query: str | None,
    section: str | None,
    page: int | None,
    max_hits: int,
) -> List[Tuple[int, str, str]]:
    hits: List[Tuple[int, str, str]] = []

    if page is not None:
        if page < 1 or page > len(pages):
            raise ValueError(f"Page out of range: 1..{len(pages)}")
        text = pages[page - 1]
        hits.append((page, "page", text))
        return hits

    sec_re = section_regex(section) if section else None
    query_compact = compact_text(query) if query else None

    for idx, text in enumerate(pages, start=1):
        if not text:
            continue

        matched = False
        reason = ""

        if sec_re and sec_re.search(text):
            matched = True
            reason = f"section:{section}"

        if query:
            q_raw = query.casefold() in text.casefold()
            q_comp = query_compact in compact_text(text) if query_compact else False
            if q_raw or q_comp:
                matched = True
                reason = reason or f"query:{query}"

        if matched:
            preview = snippet_around(text, query or section or "")
            hits.append((idx, reason, preview))
            if len(hits) >= max_hits:
                break

    return hits


def parse_args() -> argparse.Namespace:
    default_pdf = Path(__file__).resolve().parent.parent / "references" / "mxmaca-cpp-guide-cn-v05.pdf"

    parser = argparse.ArgumentParser(description="Search MXMACA C++ guide by keyword, section, or page")
    parser.add_argument("--pdf", type=Path, default=default_pdf, help="Path to guide PDF")
    parser.add_argument("--query", help="Keyword/function name to search")
    parser.add_argument("--section", help="Section number, e.g. 1.24 or 2.5")
    parser.add_argument("--page", type=int, help="PDF page number (1-based)")
    parser.add_argument("--max-hits", type=int, default=8, help="Maximum number of hits to print")
    parser.add_argument("--full-page", action="store_true", help="Print full text for matched page(s)")
    args = parser.parse_args()

    if not args.query and not args.section and args.page is None:
        parser.error("Provide at least one of --query, --section, or --page")

    return args


def main() -> int:
    args = parse_args()
    pdf_path: Path = args.pdf

    if not pdf_path.exists():
        print(f"ERROR: PDF not found: {pdf_path}", file=sys.stderr)
        return 2

    pages = load_pages(pdf_path)

    try:
        hits = find_hits(
            pages=pages,
            query=args.query,
            section=args.section,
            page=args.page,
            max_hits=args.max_hits,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if not hits:
        print("No hits found.")
        return 1

    print(f"PDF: {pdf_path}")
    print(f"Total pages: {len(pages)}")
    print(f"Hits: {len(hits)}")

    for idx, reason, text in hits:
        print("\n" + "=" * 80)
        print(f"PDF page: {idx} | Document page (approx): {to_doc_page(idx)} | Match: {reason}")
        print("-" * 80)
        if args.full_page:
            print(text)
        else:
            print(text[:1200])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
