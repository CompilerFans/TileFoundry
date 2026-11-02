#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract PDF text to a searchable .txt with page markers."
    )
    parser.add_argument("--pdf", required=True, help="Path to source PDF file")
    parser.add_argument("--out", required=True, help="Path to output .txt file")
    parser.add_argument(
        "--force", action="store_true", help="Overwrite output if it exists"
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    pdf_path = Path(args.pdf).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()

    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}")

    if out_path.exists() and not args.force:
        print(f"Skip (exists): {out_path}")
        return

    try:
        from pypdf import PdfReader  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise SystemExit(
            "Missing dependency: pypdf\n"
            "Install with: python -m pip install pypdf\n"
            f"Original error: {exc}"
        )

    reader = PdfReader(str(pdf_path))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for i, page in enumerate(reader.pages, start=1):
            f.write(f"===== Page {i} =====\n")
            text = page.extract_text() or ""
            text = text.replace("\r\n", "\n").replace("\r", "\n")
            f.write(text.rstrip())
            f.write("\n\n")

    print(f"Wrote: {out_path} (pages: {len(reader.pages)})")


if __name__ == "__main__":
    main()

