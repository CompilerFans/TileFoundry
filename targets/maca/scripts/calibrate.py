#!/usr/bin/env python3
"""Measure one MACA device and compare it with a MACA target's facts.

Run on a MACA host inside the MACA torch environment:

    python targets/maca/scripts/calibrate.py --target maca.c600u
    python targets/maca/scripts/calibrate.py --quick --json /tmp/c600a.json

The probes are mcBLAS GEMMs, a 1 GiB copy/read and a CUDA extension that
reads clock64(), runs a 16-accumulator FFMA loop and a pointer chase;
--no-probes skips the extension. The comparison needs tilefoundry importable.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time

_PROBE_SOURCE = r"""
#include <cuda_runtime.h>
__global__ void clkprobe(unsigned long long* out, unsigned long long spin) {
    unsigned long long t0 = clock64();
    unsigned long long t = t0;
    while (t - t0 < spin) { t = clock64(); }
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = t - t0;
}
__global__ void ffma(float* out, int iters) {
    float b = 1.000001f;
    float c[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) c[j] = threadIdx.x + j;
    #pragma unroll 4
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) c[j] = fmaf(c[j], b, 0.5f);
    }
    float s = 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) s += c[j];
    out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}
__global__ void chase(const int* next, int* out, int steps) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = 0; i < steps; ++i) { p = __ldg(next + p); }
    out[blockIdx.x * blockDim.x + threadIdx.x] = p;
}
void run_clkprobe(torch::Tensor out, int64_t spin) {
    clkprobe<<<1, 1>>>((unsigned long long*)out.data_ptr<int64_t>(), (unsigned long long)spin);
}
void run_ffma(torch::Tensor out, int64_t iters, int64_t blocks, int64_t threads) {
    ffma<<<(int)blocks, (int)threads>>>((float*)out.data_ptr<float>(), (int)iters);
}
void run_chase(torch::Tensor next, torch::Tensor out, int64_t steps, int64_t blocks, int64_t threads) {
    chase<<<(int)blocks, (int)threads>>>((const int*)next.data_ptr<int>(), (int*)out.data_ptr<int>(), (int)steps);
}
"""

_PROBE_DECLS = (
    "void run_clkprobe(torch::Tensor out, int64_t spin);\n"
    "void run_ffma(torch::Tensor out, int64_t iters, int64_t blocks, int64_t threads);\n"
    "void run_chase(torch::Tensor next, torch::Tensor out, int64_t steps, int64_t blocks, int64_t threads);\n"
)


def _mx_smi(*arguments: str) -> str | None:
    """Run one mx-smi query and return its stdout, or None when unavailable."""
    binary = shutil.which("mx-smi") or "/usr/bin/mx-smi"
    if not os.path.exists(binary):
        return None
    try:
        result = subprocess.run(
            [binary, *arguments], capture_output=True, text=True, timeout=30, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout


def _xcore_mhz() -> int | None:
    """The current XCORE clock in MHz, from ``mx-smi --show-clock``."""
    text = _mx_smi("--show-clock")
    if text is None:
        return None
    for line in text.splitlines():
        if "XCORE" in line:
            token = line.split(":", 1)[1].split()
            if token and token[0].isdigit():
                return int(token[0])
    return None


def _dpm_xcore() -> tuple[int | None, int | None]:
    """The current DPM level and the highest XCORE DPM level in MHz."""
    text = _mx_smi("--show-dpm", "all")
    if text is None:
        return None, None
    levels: list[int] = []
    for line in text.splitlines():
        if line.strip().startswith("clock(MHz) xcore"):
            levels = [int(token) for token in line.split() if token.isdigit()]
    current = None
    text = _mx_smi("--show-dpm", "cur")
    if text is not None:
        for line in text.splitlines():
            if line.strip().startswith("xcore"):
                value = line.split(":", 1)[1].strip()
                current = int(value) if value.isdigit() else None
    return current, (max(levels) if levels else None)


def _bench(fn, count: int, warmup: int = 3) -> float:
    """Seconds per call of fn, synchronizing around the timed loop."""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(count):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / count


def _measure_torch(device: int, gemm: int, quick: bool) -> dict:
    """The mcBLAS GEMM ceilings and the HBM copy/read rates."""
    import torch

    torch.manual_seed(0)
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    out: dict = {
        "name": props.name,
        "ap": props.multi_processor_count,
        "capacity_bytes": int(props.total_memory),
        "l2_bytes": int(props.L2_cache_size),
        "smem_per_ap_bytes": int(props.shared_memory_per_multiprocessor),
        "regs_per_ap": int(props.regs_per_multiprocessor),
        "warp_size": int(props.warp_size),
        "static_clock_mhz": int(getattr(props, "clock_rate", 0)) // 1000,
    }
    bf16_n = gemm
    a = torch.randn(bf16_n, bf16_n, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(bf16_n, bf16_n, dtype=torch.bfloat16, device="cuda")
    samples: list[tuple[int | None, int | None]] = []
    stop = threading.Event()

    def poll() -> None:
        while not stop.is_set():
            samples.append((_xcore_mhz(), _dpm_xcore()[0]))
            time.sleep(0.1)

    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    dt = _bench(lambda: a @ b, 10 if quick else 20)
    stop.set()
    thread.join()
    out["bf16_gemm_tflops"] = 2 * bf16_n**3 / dt / 1e12
    clocks = [clock for clock, _ in samples if clock is not None]
    levels = [level for _, level in samples if level is not None]
    out["loaded_xcore_mhz"] = max(clocks) if clocks else None
    out["loaded_dpm_level"] = max(levels) if levels else None
    del a, b
    torch.cuda.empty_cache()

    f32_n = min(gemm, 8192)
    a = torch.randn(f32_n, f32_n, dtype=torch.float32, device="cuda")
    b = torch.randn(f32_n, f32_n, dtype=torch.float32, device="cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    dt = _bench(lambda: a @ b, 10 if quick else 20)
    out["f32_gemm_tflops"] = 2 * f32_n**3 / dt / 1e12
    torch.backends.cuda.matmul.allow_tf32 = True
    dt = _bench(lambda: a @ b, 10 if quick else 20)
    out["tf32_gemm_tflops"] = 2 * f32_n**3 / dt / 1e12
    del a, b
    torch.cuda.empty_cache()

    try:
        a = torch.randint(0, 127, (bf16_n, bf16_n), dtype=torch.int8, device="cuda")
        b = torch.randint(0, 127, (bf16_n, bf16_n), dtype=torch.int8, device="cuda")
        dt = _bench(lambda: torch._int_mm(a, b), 6 if quick else 10)
        out["int8_gemm_tops"] = 2 * bf16_n**3 / dt / 1e12
        del a, b
        torch.cuda.empty_cache()
    except (RuntimeError, AttributeError, TypeError) as error:
        out["int8_error"] = str(error)

    nbytes = (1 << 28) if quick else (1 << 30)
    src = torch.empty(nbytes // 4, dtype=torch.float32, device="cuda")
    dst = torch.empty_like(src)
    dt = _bench(lambda: dst.copy_(src), 10 if quick else 20)
    out["copy_gbytes_per_s"] = 2 * nbytes / dt / 1e9
    dt = _bench(lambda: src.sum(), 10 if quick else 20)
    out["read_gbytes_per_s"] = nbytes / dt / 1e9
    return out


def _load_probes():
    """Compile the clock/FFMA/latency extension, or return None with a reason."""
    import importlib.util

    try:
        import ninja

        bin_dir = getattr(ninja, "BIN_DIR", None)
        if bin_dir and str(bin_dir) not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
    except ImportError:
        pass
    if shutil.which("ninja") is None:
        return None, "ninja is not installed; pip install ninja or use --no-probes"
    if importlib.util.find_spec("torch") is None:
        return None, "torch is not importable"
    try:
        from torch.utils.cpp_extension import load_inline

        return (
            load_inline(
                name="maca_calibrate_probes",
                cpp_sources=_PROBE_DECLS,
                cuda_sources=_PROBE_SOURCE,
                functions=["run_clkprobe", "run_ffma", "run_chase"],
                extra_cuda_cflags=["-O3"],
                verbose=False,
            ),
            None,
        )
    except Exception as error:  # noqa: BLE001 - the extension is optional
        return None, f"probe build failed: {error}"


def _measure_probes(module, props, quick: bool) -> dict:
    """The clock64 frequency, scalar FFMA rate and pointer-chase latency."""
    import torch

    ap = props.multi_processor_count
    spin = 5_000_000 if quick else 20_000_000
    cycles = torch.zeros(1, dtype=torch.int64, device="cuda")
    dt = _bench(lambda: module.run_clkprobe(cycles, spin), 3, warmup=1)
    out = {"clock64_ghz": cycles.item() / dt / 1e9}

    iters = 5_000 if quick else 20_000
    blocks, threads = 2 * ap, 1024
    scratch = torch.zeros(blocks * threads, dtype=torch.float32, device="cuda")
    dt = _bench(lambda: module.run_ffma(scratch, iters, blocks, threads), 3, warmup=1)
    out["scalar_ffma_tflops"] = blocks * threads * iters * 16 * 2 / dt / 1e12

    steps = 5_000 if quick else 20_000
    perm = torch.randperm(1 << 24, device="cuda").to(torch.int32)
    latency = {}
    for chains in (1, 2, 4):
        hits = torch.zeros(ap * chains, dtype=torch.int32, device="cuda")
        dt = _bench(lambda: module.run_chase(perm, hits, steps, ap, chains), 3, warmup=1)
        latency[str(chains)] = dt / steps * 1e9
    out["latency_ns_per_chain"] = latency
    return out


def _compare(name: str, measured: dict, probes: dict | None) -> list[tuple[str, float, float]]:
    """The measured/target pairs for one target, or an empty list if unavailable."""
    import tilefoundry  # noqa: F401 - load the target providers first
    from tilefoundry_maca import MacaTarget

    device = MacaTarget(name).device
    rates = {dtype.name: value for dtype, value in device.dense_flops_per_second.items()}
    rows: list[tuple[str, float, float]] = [
        ("AP", measured["ap"], device.sm_count),
        ("capacity GiB", measured["capacity_bytes"] / 2**30, device.hbm_capacity_bytes / 2**30),
    ]
    if probes is not None:
        rows.append(("clock64 GHz", probes["clock64_ghz"], device.sm_clock_hz / 1e9))
        latencies = probes["latency_ns_per_chain"]
        rows.append(("latency 1 chain ns", latencies["1"], device.gmem_latency_ns))
        rows.append(("scalar FFMA TFLOPS", probes["scalar_ffma_tflops"], rates["f32"] / 1e12))
    rows.extend(
        [
            ("bf16 GEMM TFLOPS", measured["bf16_gemm_tflops"], rates["bf16"] / 1e12),
            (
                "tf32 GEMM TFLOPS",
                measured["tf32_gemm_tflops"],
                rates.get("tf32", rates["bf16"] / 2) / 1e12,
            ),
            (
                "int8 GEMM TOPS",
                measured.get("int8_gemm_tops", float("nan")),
                rates.get("fp8e4m3", rates["bf16"] * 2) / 1e12,
            ),
            ("f32 GEMM TFLOPS", measured["f32_gemm_tflops"], rates["f32"] / 1e12),
            (
                "HBM read GB/s",
                measured["read_gbytes_per_s"],
                device.hbm_bandwidth_bytes_per_second / 1e9,
            ),
            (
                "HBM copy GB/s",
                measured["copy_gbytes_per_s"],
                device.hbm_bandwidth_bytes_per_second / 1e9,
            ),
        ]
    )
    return rows


def _print_rows(rows: list[tuple[str, float, float]]) -> None:
    """Print measured, target and measured/target for each row."""
    print(f"{'metric':28s} {'measured':>14s} {'target':>14s} {'ratio':>8s}")
    for label, measured, target in rows:
        ratio = measured / target if target else float("nan")
        print(f"{label:28s} {measured:14.4f} {target:14.4f} {ratio:8.3f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", help="MACA target id, for example maca.c600u")
    parser.add_argument("--device", type=int, default=0, help="CUDA/MACA device index")
    parser.add_argument("--gemm-size", type=int, default=16384, help="square GEMM size")
    parser.add_argument("--quick", action="store_true", help="shorter sizes and iterations")
    parser.add_argument("--no-probes", action="store_true", help="skip the compiled probes")
    parser.add_argument("--json", help="write the measurements and comparison to this path")
    args = parser.parse_args(argv)

    try:
        import torch
    except ImportError as error:
        print(f"calibrate: torch is not importable: {error}", file=sys.stderr)
        return 2

    if not torch.cuda.is_available():
        print("calibrate: no MACA device is visible", file=sys.stderr)
        return 2

    current_level, max_level = _dpm_xcore()
    measured = _measure_torch(args.device, args.gemm_size, args.quick)
    measured["xcore_mhz"] = _xcore_mhz()
    measured["dpm_level"] = current_level
    measured["dpm_max_xcore_mhz"] = max_level
    measured["clock64_ghz"] = None
    measured["scalar_ffma_tflops"] = None
    probes = None
    probe_error = None
    if not args.no_probes:
        module, probe_error = _load_probes()
        if module is not None:
            probes = _measure_probes(module, torch.cuda.get_device_properties(args.device), args.quick)
            measured.update(probes)
    else:
        probe_error = "--no-probes"

    print(f"device: {measured['name']} (index {args.device})")
    print(f"AP {measured['ap']}  capacity {measured['capacity_bytes'] / 2**30:.2f} GiB  "
          f"L2 {measured['l2_bytes'] / 2**20:.0f} MiB  smem/AP {measured['smem_per_ap_bytes'] / 1024:.0f} KiB")
    print(f"XCORE idle {measured['xcore_mhz']} MHz, under load {measured['loaded_xcore_mhz']} MHz, "
          f"DPM max {max_level} MHz (idle level {current_level}), "
          f"static clock_rate {measured['static_clock_mhz']} MHz")
    if probes is not None:
        latencies = probes["latency_ns_per_chain"]
        print(f"clock64 {probes['clock64_ghz']:.4f} GHz  FFMA {probes['scalar_ffma_tflops']:.2f} TFLOPS  "
              f"latency {latencies['1']:.0f}/{latencies['2']:.0f}/{latencies['4']:.0f} ns at 1/2/4 chains")
    elif probe_error:
        print(f"probes skipped: {probe_error}")

    rows = []
    if args.target:
        try:
            rows = _compare(args.target, measured, probes)
            _print_rows(rows)
        except Exception as error:  # noqa: BLE001 - the target is optional
            print(f"calibrate: cannot compare with {args.target}: {error}", file=sys.stderr)
    else:
        for key in (
            "bf16_gemm_tflops",
            "tf32_gemm_tflops",
            "int8_gemm_tops",
            "f32_gemm_tflops",
            "copy_gbytes_per_s",
            "read_gbytes_per_s",
        ):
            value = measured.get(key)
            if value is not None:
                print(f"{key:24s} {value:.3f}")

    if args.json:
        payload = {"target": args.target, "measured": measured,
                   "comparison": [{"metric": m, "measured": v, "target": t, "ratio": (v / t if t else None)}
                                  for m, v, t in rows]}
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
