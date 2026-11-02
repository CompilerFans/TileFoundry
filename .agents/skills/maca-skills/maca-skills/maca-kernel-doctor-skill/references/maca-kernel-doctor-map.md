# MACA Kernel Doctor Map

## Tool Location

This repository only packages usage guidance for MACA Kernel Doctor. The tool checkout is environment-specific. In the current development environment it may exist outside this repository, but portable answers must first ask for or detect the actual local path.

Do not assume file names, internal modules, examples, tests, rule IDs, thresholds, flags, or exit-code semantics. Detect the installed command and read its `--help` output before giving commands.

## CLI Quick Reference

Run commands only after detecting the installed tool:

```bash
which maca-kt || true
which maca_kernel_doctor.py || true
<detected-kernel-doctor-command> --help
```

Only use flags listed by the detected tool. If the tool is absent, answer that Kernel Doctor is unavailable in the current environment and route to compiler resource output, `maca-kernel-profiling`, or `maca-kernel-optimization`.

## Input Handling

| Input | Notes |
|:------|:------|
| Source file | Requires local compiler setup and tool support. |
| Object file | Use when the tool can parse resource metadata from object files. |
| Executable | Use only if the tool supports binary metadata parsing. |
| Compile command | Preserve the exact build command when the tool supports wrapper compilation. |

## Report Categories

Interpret actual report fields by category instead of assuming fixed rule IDs:

- Register/private-memory pressure
- Shared-memory footprint and occupancy limits
- Block/thread configuration
- Launch bounds or compiler-resource hints
- Small-kernel or launch-overhead risk

## Workflow With Other Skills

- Start with `maca-kernel-profiling` when the hotspot kernel is unknown.
- Use this skill for static resource findings after the target kernel or object is known.
- Use `maca-kernel-optimization` to turn findings into general kernel changes.
- Use `maca-gemm-optimization` when the target is GEMM, batched GEMM, or a GEMM-like tiled kernel.
- Use `maca-mxcc-compiler-guide` for compiler options and source/object generation problems.

## Verification

This repository cannot verify Kernel Doctor behavior without the external tool checkout. For tool-maintenance work, use that tool repository's own tests and documentation, then cite the exact checkout path and commit/version used.
