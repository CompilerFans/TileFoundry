---
name: maca-kernel-doctor
description: Use when maintaining or extending the MACA Kernel Doctor repository, especially CLI behavior, static-analysis rules, examples, tests, or project documentation.
filePatterns: "**.py,**.maca,**.md,tests/**/*.py,examples/**/*.maca"
---

# MACA Kernel Doctor

## Project Snapshot

MACA Kernel Doctor (`maca-kt`) is currently a static-analysis CLI for MetaX/XCORE1000 MACA kernels. It analyzes `.maca`/`.cu` source files by compiling them, parses `.o`/ELF metadata from `.mc_fatbin` or `--resource-usage`, computes occupancy, runs diagnostic rules, and renders a terminal report.

Primary flow:

```
maca_kernel_doctor.py
  -> lib/elf_parser.py
  -> lib/occupancy.py
  -> lib/static_analyzer.py
  -> lib/report.py
```

`lib/device_info.py` supports `--device`. Runtime tracing is not part of the current CLI surface.

## Commands

```bash
python3 maca_kernel_doctor.py examples/01_register_spill.o
python3 maca_kernel_doctor.py examples/01_register_spill.maca
python3 maca_kernel_doctor.py examples/04_suboptimal_blocksize.o --blocksize 33
python3 maca_kernel_doctor.py examples/01_register_spill.maca --compiler-diagnostics
python3 maca_kernel_doctor.py --device

cd examples && make all
python -m pytest -q
```

## Rules And Examples

Implemented rules are R001-R009, R012-R014. R010/R011 are intentionally absent from the active rule list. R013 only fires when `memory_access_widths` is populated, usually through compiler diagnostics.

Important current sample facts:

- `04_suboptimal_blocksize` only triggers R005/R006 with `--blocksize 33`.
- Missing `07`, `08`, `11`, and `12` sample tests were removed rather than kept as permanent skips.
- `07_registers_private.maca` is the current private/stack pressure sample; `08_registers_private_bad.maca` is extra source material, not built by default.
- `docs/RULE_AUDIT_REPORT.md` and `examples/README.md` may contain older rule semantics. Verify against `lib/static_analyzer.py` before repeating them.

## Maintenance Priorities

1. Keep public CLI docs in sync with `python3 maca_kernel_doctor.py --help`.
2. When changing a rule, update focused tests, README rule tables, and example documentation together.
3. Avoid adding runtime-analysis claims unless a tested runtime path is added.
4. Treat R008/R014 carefully: ambiguous fatbin `private_memory_size` evidence is reported as R008 only; R014 needs independent private-memory evidence.
5. Keep R013 honest: it needs `memory_access_widths`, so normal `.mc_fatbin` parsing may not trigger it.
6. Prefer deleting stale tests over leaving permanent skips unless the missing example is planned work.
7. Consider splitting `maca_kernel_doctor.py` before adding new behavior; it already mixes parsing, commands, analysis orchestration, device lookup, and output handling.
8. Document `--static` as a compatibility/explicit static-analysis flag unless its behavior diverges from direct `.o/.out` analysis.
9. Keep generated archives, temporary objects, and local diagnostics out of commits unless they are intentional fixtures.

## Testing Notes

Use `python -m pytest -q` as the baseline. Skips are expected only for missing optional samples or unavailable MACA/cu-bridge tooling. Tests should assert CLI return codes: critical findings normally return `1`, clean reports return `0`.

Before editing tests, check for overlap:

- `tests/test_examples.py` is broad example coverage.
- Focused `tests/test_01_*` through `tests/test_10_*` cover current example rules.
- `tests/test_final_cmd.py` and `tests/test_all_input_types.py` cover CLI behavior and can overlap.
