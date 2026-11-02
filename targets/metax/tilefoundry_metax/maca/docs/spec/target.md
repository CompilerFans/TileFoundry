# TileFoundry MACA Target

`MacaTarget` is an analyzer-facing C500 profile. Its architecture and device
values are built from the evidence documents in `hardware/` by the typed
schemas in `architecture.py` and `spec.py`. Each value records a source,
unit, origin, and applicability condition. It does not register a code
generator or claim that CUDA-generated device code is valid for MACA.

The current profile is based on the repository's C500 architecture reference:

- TileFoundry topology is `gpu -> cta -> thread`: the C500 AP is a CTA, so the
  104 APs are the physical CTA count; each AP has four PEUs with 16 lanes each,
  giving 64 threads per CTA. A 64-thread Wave spans the four PEUs. `cta` is the
  parallel level used by analysis.
- Addressable storage is the device-reported 65,120 MiB global memory, 64 KiB
  shared memory per AP, and 512 KiB register storage per AP. The cache hierarchy
  includes 32 KiB VL1 per AP and 8 MiB L2.
- The profile records 1.8 TB/s HBM bandwidth and the 1.45 GHz upper clock. This
  supports a roofline memory ceiling and a theoretical scalar F32 ceiling derived
  from one FMA per lane per cycle. The latter is not a matrix-unit peak or a
  measured calibration; latency remains unavailable.
- Performance-family timing is partial when HIR contains work with no C500
  service rate. The omitted kinds are reported in
  `PerformanceSummaryMetadata.unpriced_services`. BF16 MMA support and TPE
  existence do not specify issue rates, and register capacity does not specify
  register bandwidth; these remain unavailable until measured on C500.
- Optional calibration facts are accepted as `compute.bf16` (`flop/cycle/ap`),
  `compute.special` (`op/cycle/ap`), and `memory.register.bandwidth`
  (`byte/cycle/ap`). Populate them only from documented vendor rates or
  controlled C500 microbenchmarks. For register bandwidth, use register-resident
  data and verify there are no local-memory spills. Special rates should be
  measured separately for operation classes if their issue rates differ; the
  current aggregate `special` service can only represent one conservative rate.

The profile intentionally represents one C500 device. Multi-device targets,
device discovery, per-product hardware documents, and MACA code generation are
outside this initial implementation.
