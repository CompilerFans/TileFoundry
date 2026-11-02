# MXMACA Guide Markdown Export

This folder contains Markdown extracted from the official PDF.

## Files
- `mxmaca-guide-full.md`: full document text by PDF page
- `chapter-1-cpp-extensions.md`: Chapter 1 (C++ language extensions)
- `chapter-2-cooperative-groups.md`: Chapter 2 (Cooperative Groups)
- `chapter-3-cpp-language-support.md`: Chapter 3 (C++ language support)

## Search
Use ripgrep for fast lookup:

```bash
rg -n "atomicAdd|__threadfence|warp|cooperative" references/markdown/*.md
```

## Notes
- Page-level headings preserve PDF page coordinates for citation.
- Some line breaks and spacing are normalized during extraction.
