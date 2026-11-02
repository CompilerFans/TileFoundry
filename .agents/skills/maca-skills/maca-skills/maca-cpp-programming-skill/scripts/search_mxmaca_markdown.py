#!/usr/bin/env python3
"""Search MXMACA markdown exports with context.

Examples:
  python scripts/search_mxmaca_markdown.py --query "atomicAdd"
  python scripts/search_mxmaca_markdown.py --query "__threadfence" --context 1 --max-hits 5
  python scripts/search_mxmaca_markdown.py --query "1.24 Warp matrix"
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable


def iter_markdown_files(markdown_dir: Path) -> Iterable[Path]:
    for path in sorted(markdown_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        yield path


def load_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def find_matches(lines: list[str], query_re: re.Pattern[str]) -> list[int]:
    hits: list[int] = []
    for i, line in enumerate(lines):
        if query_re.search(line):
            hits.append(i)
    return hits


def format_hit(path: Path, lines: list[str], idx: int, context: int) -> str:
    start = max(0, idx - context)
    end = min(len(lines), idx + context + 1)
    out = [f"{path}:{idx + 1}"]
    for i in range(start, end):
        prefix = ">" if i == idx else " "
        out.append(f"{prefix} {i + 1:>5} | {lines[i]}")
    return "\n".join(out)


def parse_args() -> argparse.Namespace:
    base = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Search MXMACA markdown files with context")
    parser.add_argument(
        "--markdown-dir",
        type=Path,
        default=base / "references" / "markdown",
        help="Directory containing markdown exports",
    )
    parser.add_argument("--query", required=True, help="Regex query (case-insensitive)")
    parser.add_argument("--context", type=int, default=2, help="Context lines before/after a hit")
    parser.add_argument("--max-hits", type=int, default=20, help="Maximum printed hits")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    markdown_dir: Path = args.markdown_dir

    if not markdown_dir.exists():
        print(f"ERROR: markdown directory not found: {markdown_dir}")
        return 2

    query_re = re.compile(args.query, re.IGNORECASE)
    total = 0

    for md in iter_markdown_files(markdown_dir):
        lines = load_lines(md)
        hits = find_matches(lines, query_re)
        for idx in hits:
            print(format_hit(md, lines, idx, args.context))
            print("-" * 90)
            total += 1
            if total >= args.max_hits:
                print(f"Total hits shown: {total} (truncated)")
                return 0

    if total == 0:
        print("No hits found.")
        return 1

    print(f"Total hits shown: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
