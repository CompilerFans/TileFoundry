# CLAUDE.md

This is a wiki for MXMACA C500 GPU kernel performance optimization. Read `wiki/SUMMARY.md` first — it covers 80% of common queries. Expand to specific pages as needed.

## Quick Start

1. **wiki/SUMMARY.md** — agent priority reference card (hardware params, high-frequency optimization patterns, unified troubleshooting map)
2. **index.md** — complete reading paths (novice → core → advanced → case studies)
3. **wiki/cuda_ops/operator-optimization.md** — operator topic navigation; use this when choosing a detailed operator page
4. **references/kernel-catalog.md** — authoritative kernel counts, file paths, and classification rules

## Page Organization

```
metax_kernelopt_wiki/
├── index.md, wiki/SUMMARY.md   ← Entry points (read SUMMARY.md first)
├── references/                  ← maca-builtins, kernel-catalog, profiling-tools, glossary, MACA_Builtin_API_Inventory
├── wiki/
│   ├── guide/                   ← getting-started, kernel-reduction
│   ├── hardware/                ← c500-arch-overview, c500-hw-limitations, mxmaca-*, c500-vs-nvidia-mma
│   ├── gemm/                    ← kernel-sgemm, gemm-optimization, BF16 guide, mma-*layout, builtin quickref
│   ├── cuda_ops/                ← kernel-optimization, roofline-methodology, 15 operator-*.md (PPL), operator skill files
│   ├── experience/              ← memcpy-async, bottleneck/error/benchmark lessons
│   ├── torch/                   ← 4 torch-*.md (Torch-adapted operators)
│   └── code/                   ← 82 complete source examples
└── queries/                     ← routing, verification, case_retrieval templates
```

## Rules

- Each page has a `<!-- tl;dr: ... -->` comment as its first line after the title — read that before loading the full page.
- Code examples live in `wiki/code/<category>/` — they are referenced by the wiki pages.
- The wiki is C500-specific. CUDA migration and host optimization content has been removed.
