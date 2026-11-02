# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MACA Kernel Doctor — a Python CLI tool that diagnoses MACA GPU kernels (MetaX/XCORE1000) for static performance anti-patterns: register pressure, low occupancy, excessive shared memory, suboptimal block sizes, missing `__launch_bounds__`, stack/private spill evidence, and memory access width issues when assembly data is available.

Also known as `maca-kt` — a symlink is provided for convenience.

## Build & Run Commands

```bash
# Analyze a compiled kernel binary
python3 maca_kernel_doctor.py <kernel.o>
# or use the symlink
maca-kt <kernel.o>

# Analyze a source file (auto-compile with mxcc)
python3 maca_kernel_doctor.py <kernel.maca>

# Analyze with a specific block size
python3 maca_kernel_doctor.py <kernel.o> --blocksize 33

# Filter kernels by name pattern (supports * and ? wildcards)
python3 maca_kernel_doctor.py <kernel.o> --kernel "*Vector*"

# Show compiler intermediate files
python3 maca_kernel_doctor.py <kernel.maca> --compiler-diagnostics

# Generate assembly listing
python3 maca_kernel_doctor.py <kernel.maca> --asm

# Output assembly to stdout
python3 maca_kernel_doctor.py <kernel.maca> --asm --stdout

# Generate device-only assembly
python3 maca_kernel_doctor.py <kernel.maca> --asm --device-only

# Save all intermediate files
python3 maca_kernel_doctor.py <kernel.maca> --save-temps

# Show GPU device info
python3 maca_kernel_doctor.py --device
```

### Compiling Supporting Code

```bash
# Install Python dependencies
pip install -r requirements.txt

# Compile example kernels (examples/Makefile)
cd examples && make all        # produces .o files from .maca sources

# Compile runtime query tool (runtime/Makefile)
cd runtime && make all         # builds kernel_probe (not gpu_query)
```

Note: `runtime/gpu_query` is a precompiled binary used by `maca_kernel_doctor.py --device`. The `runtime/Makefile` only builds `kernel_probe`; `gpu_query` must be compiled manually via the command shown in `gpu_query.maca` comments if it needs rebuilding.

### Testing

```bash
# Run full test suite
python -m pytest tests/ -v

# Run a single test file
python -m pytest tests/test_01_register_spill.py -v

# Run a specific test case
python -m pytest tests/test_all_features.py::test_full_analysis -v

# Run with coverage report
python -m pytest tests/ -v --cov=lib --cov-report=term-missing
```

## Architecture

### Analysis Pipeline

```
Static Analysis (.o / .maca)
  → lib/elf_parser.py     (extract kernel metadata from .mc_fatbin or --resource-usage)
  → lib/device_info.py    (query hardware via macainfo / mx-smi)
  → lib/occupancy.py      (calculate occupancy for XCORE1000)
  → lib/static_analyzer.py (run 12 anti-pattern rules)
  → lib/report.py         (format colored text report)
```

### Key Design Points

- **Simplified CLI**: Automatic file type detection, no required subcommands. Uses flags (`--device`, `--blocksize`, etc.) for all options. Pure static analysis tool - no runtime tracing.
- **Dual parsing strategy**: `elf_parser.py` first tries to read the `.mc_fatbin` ELF section (msgpack-encoded kernel metadata). If that fails, it falls back to parsing `mxcc --resource-usage` output.
- **Occupancy model**: `lib/occupancy.py` reimplements the XCORE1000 occupancy logic in pure Python. It models register-file limits per PEU (32768 regs), shared-memory limits per AP (64KB), and wavefront alignment constraints (wavefront_size = 64). `suggest_block_size()` still provides inline recommendations in the final report.
- **Hardware constants**: `XCORE1000` dict in `occupancy.py` contains the canonical hardware spec (104 APs, 4 PEUs/AP, 64KB smem/AP, 131072 regs/AP). `device_info.py` can override some values from `macainfo` at runtime, but the Python calculator defaults to these constants.
- **Static analysis rules**: 12 rules (R001–R014, excluding removed R010/R011) in `static_analyzer.py` with INFO/WARN/CRITICAL severities. Register spill, stack frame, and explicit private memory detections are CRITICAL because spilling to global memory causes severe performance loss. Ambiguous fatbin `private_memory_size` evidence is reported as R008 only; R014 needs independent private-memory evidence. Thresholds are hardcoded for XCORE1000 (e.g., `_MTREG_WARN = 64`, `_SMEM_CRITICAL = 32768`, `_OCC_WARN = 50%`).
- **Test suite**: Complete pytest coverage for all analysis rules and input types.

### File Responsibilities

- `maca_kernel_doctor.py` — CLI entry point. Orchestrates the pipeline.
- `lib/elf_parser.py` — `KernelMeta` dataclass and parsers for ELF `.mc_fatbin` sections and `mxcc --resource-usage` text.
- `lib/occupancy.py` — `calc_occupancy()`, `suggest_block_size()`, and the `XCORE1000` hardware spec.
- `lib/static_analyzer.py` — `analyze_kernel()` runs all rules; `Finding` and `Severity` enums; all rule implementations.
- `lib/report.py` — Color-coded report formatting; supports `--no-color`.
- `lib/device_info.py` — Shells out to `macainfo` and `mx-smi`; parses their text output.
- `runtime/gpu_query.maca` — C++ source using `mcr/maca.h` runtime API to query device properties directly from the GPU. Precompiled binary `runtime/gpu_query` is invoked by the `device` command.

## Dependencies

- Python 3.6+ with `msgpack-python >= 1.0`
- `pytest >= 8.0` for testing
- MXCC compiler at `/opt/maca/mxgpu_llvm/bin/mxcc`
- MACA tools: `macainfo`, `mx-smi`
- `readelf` (for ELF parsing)
- GNU Make
