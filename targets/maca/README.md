# TileFoundry MACA targets

Analysis-only targets for MetaX MACA devices (C500 / C550 / C588 / C600 /
C600-PL / C600U / C600UL).
They reuse TileFoundry's CUDA **fact** schema and projections (topology,
memory hierarchy, compute/service rates) and install MACA hardware documents,
so `tilefoundry analyze` can price a MACA-C or mcTileLang kernel against MACA
numbers. **There is no CUDA code generation and no MACA C code generation in
this package**; kernels are implemented with mcTileLang or hand-written MACA C.
The provider registers only `MacaTarget`: `CudaTarget` is imported as its
implementation base but is not offered by `tilefoundry target list`.

The agent-facing page is a spec, not a wiki:

```sh
pip install "tilefoundry[maca]"          # or: pip install -e targets/maca --no-deps
tilefoundry spec maca/target             # sections: products, model, workflow, caveats
tilefoundry target list                  # MacaTarget("maca.c500|c550|c588|c600|c600pl|c600u|c600ul")
tilefoundry target show maca.c600u       # every fact and its evidence
```

## Hardware calibration

`targets/maca/scripts/calibrate.py` measures the device it runs on and
compares the numbers with a target: DPM/`clock64()` clock, BF16/TF32/INT8
GEMM ceilings, HBM copy/read, and a pointer-chase latency.

```sh
python targets/maca/scripts/calibrate.py --target maca.c600u
python targets/maca/scripts/calibrate.py --quick --json /tmp/c600a.json
```

Run it on the MACA host inside the MACA torch environment. `--no-probes` skips
the compiled clock/FFMA/latency extension, and the GEMM readings are
tool-achieved rather than bare-MMA ceilings.

## Products

| id | arch | APs | L2 | HBM design | HBM measured (rw / read) | BF16/FP16 design | TF32 design (derived) | FP8 design | INT8 (doc; = FP8 rate) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `maca.c500` | `maca.xcore1000` | 104 | 8 MiB | 1843.2 GB/s | 1490.5 / 1624 GB/s | 240 TFLOPS | 120 TFLOPS | unavailable (emulated) | 480 TOPS |
| `maca.c550` | `maca.xcore1000` | 104 | 8 MiB | 1843.2 GB/s | — | 280 TFLOPS | 140 TFLOPS | unavailable (emulated) | 560 TOPS |
| `maca.c588` | `maca.xcore1000` | 104 | 8 MiB | 1843.2 GB/s | — | 300 TFLOPS | 150 TFLOPS | unavailable (emulated) | 600 TOPS |
| `maca.c600` (C600-A) | `maca.xcore1500` | 32 | 2 MiB | 1638 GB/s | 1000.6 / 979.9 GB/s | 193.35 TFLOPS | 96.675 TFLOPS | unavailable (emulated) | 386.7 TOPS |
| `maca.c600pl` | `maca.xcore1500` | 32 | 2 MiB | 1638 GB/s | — | 206.45 TFLOPS | 103.2 TFLOPS | unavailable (emulated) | 412.85 TOPS |
| `maca.c600u` | `maca.xcore1600` | 28 | 2 MiB | 2048 GB/s | 1482.0 / 1628.5 GB/s | 219.05 TFLOPS | 109.525 TFLOPS | 438.1 TFLOPS | 438.1 TOPS |
| `maca.c600ul` | `maca.xcore1600` | 32 | 2 MiB | 2048 GB/s | 1482.0 est / — | 275.25 TFLOPS | 137.625 TFLOPS | 550.5 TFLOPS | 550.5 TOPS |

`maca.c600` is the C600-A product; the `maca-perf-model` skill names that row
C600, and the product table rounds its BF16/TF32 peaks to 192.8/96.4 TFLOPS
(within 0.3% of the recorded values). C550, C588 and C600-PL state the values
of the MetaX product table (2026-11-04); none of the three has a measurement of
its own, so their clocks are derived from the peak ratios and their measured
columns are empty.

Every fact carries `origin` (`vendor`, `measured`, `reference`, `derived`,
`estimated`) and `conditions`. Following the NVIDIA target's convention, the
**design** columns are the vendor nominal values and are what the roofline
uses. Measured values are evidence, recorded in each fact's `conditions` (and
the measured column above), never substituted into a design fact:

- HBM: read+write / read-only envelopes from
  `opt-lib/mcDeepGemm/deep_gemm/tests/perf_data/bandwidth/20260818_MetaX_*`
  (L2-flushed fits); the mega_mhc copy probe (1183 GB/s) is one more measured
  point, from a session with a ~24% speed-mode flip.
- MMA: C600U design BF16 219.05 / FP8 438.1 TFLOPS; measured bare-MMA ceilings
  215.5 / 415.7. C500 design INT8 480 TOPS; measured 477.9. No C600 bare-MMA
  probe is recorded; mxvs non-blas ops reaches 192.97 bf16 (99.8% of nominal)
  on C600 but is a benchmark loop, not a bare-MMA probe.
- TF32: no product has a bare-MMA TF32 probe, so `throughput.tf32` is derived
  as BF16/2 — the TF32 MMA is 16x16x8 against BF16's 16x16x16, half the MACs
  per issue at the same slot (`docs/c500_tf32_mma_slot_utilization_audit_20260830.md`
  in mcDeepGemm traces the C500 instruction class). The rule is confirmed on
  C600, where mxvs non-blas TF32 measured 96.46 TFLOPS against 96.675. A model
  that multiplies in TF32 must say so (`DType.tf32`, `tf.cast` to `"tf32"`);
  an f32 multiply is still priced at the FFMA `throughput.f32`, which is what
  that instruction actually issues.
- Machine state: C600U 1900 MHz (in-kernel `clock64()` 1.857 GHz) and 400 ns
  HBM latency (pointer chase, 321-412 ns) are measured; C600-A 1475 MHz (DPM
  level 9; `clock64()` 1.4729 GHz) and 400 ns (336-394 ns) are measured;
  C600UL's clock is derived from its BF16 peak (2.089 GHz) and its latency
  inherits the C600U estimate; C500's 1.125 GHz is measured (DPM level 9;
  `clock64()` 1.1232 GHz) with a 400 ns pointer-chase latency; C550/C588
  clocks (1.3125/1.40625 GHz) follow the BF16 ratio to C500 and C600-PL's
  (1.575 GHz) the BF16 ratio to C600-A, all estimates.

INT8 peaks are documented for reference only: the CUDA fact schema has no
`int8` throughput key and the IR has no `i8` dtype, so the analysis prices
integer work through the scalar `service.integer` fact, not a tensor-core
peak. The MMA issue rates come in pairs, and a pair shares its design peak
and its bare-MMA measurement:

- **INT8 = FP8** (16x16x32 MMA): 438.1 on C600U, 550.5 on C600UL. mxvs has no
  fp8 model; its int8 arm is a GEMM (371 TOPS achieved), not a different rate
  from the FP8 bare-MMA probe (415.7). C600's documented INT8 rate is 386.7
  TOPS (2 x BF16); mxvs reads 365.73 GEMM-achieved.
- **BF16 = FP16** (16x16x16 MMA): 219.05 on C600U, 275.25 on C600UL. mxvs
  reads them as 196.48 (bf16) and 196.53 (fp16) GEMM-achieved, and the
  bare-MMA probe is 215.5 for both. On C600 the pair reads 185.80 / 185.79.

C500/C600 have no native FP8 (emulated by BF16), so the INT8=FP8 pair applies
only to xcore1600.

Measured evidence, by tool and mode (never mixed into the design facts):

| metric | C500 | C600 | C600U | C600UL |
|---|---:|---:|---:|---:|
| HBM read-only, perf_data fit (GB/s) | 1624 | 979.9 | 1628.5 | — |
| HBM read+write, perf_data fit (GB/s) | 1490.5 | 1000.6 | 1482.0 | — |
| HBM read 10 GB, mxvs 0.0.1 (GB/s) | — | 1062-1063 | 1510-1534 | — |
| HBM kernel-copy 10 GB, mxvs (GB/s) | — | 856.4-856.5 | 1003-1006 | — |
| GEMM bf16, mxvs `--blas` (TFLOPS) | — | 185.8 | 196.48 | — |
| GEMM fp16, mxvs `--blas` (TFLOPS) | — | 185.79 | 196.53 | — |
| GEMM int8, mxvs `--blas` (TOPS) | — | 365.73 | 371 | — |
| GEMM tf32, mxvs `--blas` (TFLOPS) | — | 80.22 | 86.2 | — |
| bare-MMA bf16, probe (TFLOPS) | — | — | 215.5 | — |
| bare-MMA fp8, probe (TFLOPS) | — | — | 415.7 | — |

mxvs 0.0.1 has no fp8 model. Its non-blas ops path is host/build dependent: it
reported -0.00 on the C600U host but works on the C600 host, reading 192.97
bf16 / 192.95 fp16 / 385.86 int8 / 96.46 tf32 (~99.8% of nominal). The dtype
pairs share their issue rate (INT8=FP8 on xcore1600, BF16=FP16 everywhere), so
compare a measurement only with the same tool and mode; the extraction
workaround, the 64 MB-10 GB sweeps and the per-die caveats are in
`tilefoundry spec maca/mxvs`; raw JSON is under `docs/mxvs/20261027_c600u/`
and `docs/mxvs/20261027_c600/`.

## MACA-C programming model

| MACA-C concept | HIR |
|---|---|
| CTA | `cta` topology, one instance per AP (`28` on C600U) |
| wave (64 lanes) | `thread` topology; the hardware document states `max_threads_per_warp = 64` |
| PEs inside an AP | not a topology axis; express occupancy with the documented `max_warps_per_cta` / `max_resident_ctas_per_sm` facts |
| registers (`MTregs`) | `rmem`, owned by `thread`, capacity `registers_per_sm_32bit = 131072` per AP |
| shared memory | `smem`; 128 KiB/AP on C600U, 64 KiB on C500 |
| MMA peak / FP32 service | `ThroughputFacts` and `PerformanceServiceFacts` per dtype |

Workflow:

1. Write the HIR with the kernel's real tiles: the CTA tile over tokens, the
   wave layout over KV/heads, and the storage level of each operand. A tensor
   with **no CTA axis is replicated per CTA** — that is how a weight re-read is
   priced (see the example below).
2. `tilefoundry analyze model.py:Entry out.txt --compute-cost --memory --roofline`.
3. Read the per-op traffic lines, not only the summary: `@logical` is the
   unique bytes, `@total` multiplies by the executed repeats (per-CTA
   replication, waves, splits), and `bound-by` names the binding side.
4. Validate the absolute number against the machine: `mxcc --resource-usage`
   for registers/stack, `mx-smi --show-clock` for clocks, and a measured
   streaming ceiling for bandwidth. The roofline's absolute value also depends
   on the layout's access granularity (a 28-element-per-thread layout prices
   differently from the kernel's 16-byte packets); use the model for
   **relative** comparisons and the target facts for absolutes.

### Worked example: mega_mhc S1

`tilefoundry_maca/maca/models/mega_mhc_s1.py` is the residual-mix + prenorm-GEMM pass of
mcDeepGemm's `bf16_mega_mhc_maca_c.cuh`, at the traffic level:

```sh
tilefoundry analyze targets/maca/tilefoundry_maca/maca/models/mega_mhc_s1.py:S1MixGemm \
    /tmp/s1.txt --compute-cost --memory --roofline
```

With `BM=128` the model reports `gmem:r2.84GiB/w2.19GiB@total`, of which
**672 MiB is the per-CTA `fn` re-read** (256 CTAs x 2.62 MiB). Setting `BM=64`
(512 CTAs) moves the total from 5.03 GiB to 5.70 GiB (**+13.3%**), which is the
measured penalty of mcDeepGemm's ct64 arm; it is why the K=64 design had to
keep 128 tokens per CTA. The same workflow on the S3 tail
(`opt-lib/mcDeepGemm/docs/experiments/20261026_c600u_mega_mhc_tilelang_s3/`) gives the
calibrated 2.11 ms memory floor and the instruction-bound 3.6 ms reference.

## Boundaries

- Analysis only: `MacaTarget` inherits only the analysis surface; do not pass
  it to `compile` / `scaffold` expecting CUDA or MACA C output.
- Place-by-placement advisories (`rmem placement peak ...`) are coarse when the
  HIR thread mesh is coarser than the kernel's per-thread tile; they are
  warnings, and occupancy must still be read from `mxcc --resource-usage`.
- FP8 on C500/C600 has no peak by construction (the hardware document lists it
  as emulated); a workload that needs it has no denominator there.

## Python 3.10

The core tree and target distributions declare `requires-python >= 3.10` so the
target can live in the MACA environment (MACA torch and mcTileLang are
cp310-only). The compatibility shims (`_compat.py`, `Generic`/`TypeVar`,
`ClassVar[...]`, `tuple_annotation`) are listed in `tilefoundry spec maca/target`
section 6. Install in the py310 environment:

```bash
python -m pip install isl-python==0.1.9 ortools==9.9.3963 graphviz \
    pandas pytz tzdata absl-py immutabledict protobuf
python -m pip install "setuptools-scm==8.1.0"
python -m pip install -e /path/to/TileFoundry --no-deps --no-build-isolation
python -m pip install -e /path/to/TileFoundry/targets/nvidia --no-deps --no-build-isolation
python -m pip install -e /path/to/TileFoundry/targets/maca --no-deps --no-build-isolation
tilefoundry spec maca/target
```
