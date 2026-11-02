---
name: maca-kernel-profiling
description: "Use when MXMACA work needs kernel benchmark design, GPU-event/torch-profiler timing, latency/TFLOPS/bandwidth calculation, kernel-vs-copy/sync separation, hotspot classification, or bottleneck evidence such as roofline, occupancy, stalls, or memory workload."
---

# MACA Kernel Profiling Guide

版本：v1.3（2026-06-25）

本技能是 `maca-kernel-dev-and-opt` 工作流下的测量与归因卫星，只处理 **怎么测、怎么看、怎么归因**。mcProfiler/mcTracer 的采集命令、报告文件、字段和 UI/trace 读取转到 `maca-profiling-tools`。端到端 kernel 开发、下一步改动排序和跨 skill 分流由 `maca-kernel-dev-and-opt` 负责；本技能产出证据后交回该主流程，再由主流程决定是否调用结构选型或优化落地技能。

## 1. 方法论边界

- 平台语义以本仓库本地 MXMACA 文档为准。
- profiling 方法只借鉴公开 GPU 资料中的通用分析框架，例如 roofline、memory workload、occupancy 与 stall 分类；不要输出 MACA 上没有的工具名或命令。
- MACA 侧优先使用 `mx-smi`、GPU event、`torch.profiler`、`mcProfiler` / `mcTracer` 等本仓库已有工具入口。mcProfiler/mcTracer 的详细使用方法见 `maca-profiling-tools`。
- 如果测量结果和平台文档冲突，优先复核实验条件，而不是直接套结论。

## 2. 基线先行

先固定：

- 用 `mx-smi` 检查目标 GPU 是否被其他进程占用，以及 `persistence mode` 是否开启；最小命令可用 `mx-smi --show-process --show-usage --show-persistence-mode -i <GPU-ID>`，需要改配置时用 `mx-smi --set-persistence-mode {0|1} -i <GPU-ID>`。
- 明确记录 `persistence mode` 状态。`mx-smi` 文档里该模式默认 `Disable`，且重启后恢复默认值；若处于 `Disable`，板卡在无活动进程时可能回落到低功耗状态，短时 benchmark、首个 kernel、CPU/event 打点更容易混入唤醒与状态切换成本。
- **kernel 优化验证优先使用 GPU event 测量 kernel 时间**，不要默认用 host 侧 wall-clock / CPU 打点代表 kernel 本体。
- **如果测量的是 PyTorch 场景，优先使用 `torch.profiler` 看 GPU kernel 时间**；它更适合区分 device kernel 与 host 侧调度、Python 开销和 launch 开销。
- 输入规模、数据分布、warmup 次数
- 是否包含 H2D / D2H
- 是否包含 host 端准备逻辑
- 是否有默认流、全局同步、额外日志

没有稳定基线时，不要解释 5% 以内的波动。

### 2.1 Kernel 性能计时方法

**tilelang profiler**（仅当当前版本提供这些 API 时使用）：
```python
from tilelang import jit
import tilelang as tl

kernel = my_kernel.compile(a, b)
profiler = kernel.get_profiler(tensor_supply_type=tl.TensorSupplyType.Auto)

# 基本计时
latency_ms = profiler.do_bench(warmup=25, rep=100, backend="event")

# 对比 reference
ref_latency_ms = profiler.do_bench(ref_program, backend="event")
profiler.assert_allclose(ref_program, atol=1e-2, rtol=1e-2)
```

**Triton / mcTriton do_bench**（仅当当前 mcTriton 环境支持该 API）：
```python
from triton.testing import do_bench

latency_ms = do_bench(fn, warmup=25, rep=100)
```

**PyTorch CUDA-facing Event**（mcPyTorch 暴露的是 PyTorch `torch.cuda` API；仅用于支持该接口的场景）：
```python
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)
torch.cuda.synchronize()
start.record()
kernel_fn()
end.record()
torch.cuda.synchronize()
latency_ms = start.elapsed_time(end)
```

**torch.profiler（推荐用于 PyTorch 场景）**：

获取单个 kernel 时间：
```python
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CUDA],
    record_shapes=True,
) as prof:
    for _ in range(warmup):
        kernel_fn()
    with torch.profiler.record_function("benchmark"):
        for _ in range(rep):
            kernel_fn()

# 查看 kernel 级别统计
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
```

过滤特定 kernel：
```python
# 按 kernel 名称过滤
for event in prof.key_averages():
    if "gemm" in event.key or "matmul" in event.key:
        print(f"{event.key}: {event.cuda_time_total / event.count / 1e3:.3f} ms, count={event.count}")
```

提取 kernel 平均时间：
```python
kernel_events = [e for e in prof.key_averages() if e.cuda_time_total > 0]
for e in kernel_events:
    avg_ms = e.cuda_time_total / e.count / 1e3  # cuda_time_total 单位 us
    print(f"{e.key}: {avg_ms:.3f} ms x {e.count}")
```

自定义 region 标记：
```python
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
    with torch.profiler.record_function("my_gemm"):
        output = my_gemm(input_a, input_b)
    with torch.profiler.record_function("my_attention"):
        output = my_attention(q, k, v)

# 按 region 查看
for e in prof.key_averages():
    if "my_" in e.key:
        print(f"{e.key}: {e.cuda_time_total / 1e3:.3f} ms")
```

导出 trace：
```python
prof.export_chrome_trace("trace.json")
```

**do_bench 后端选项**：
- `"event"`：CUDA event 计时，最常用
- 其他 backend 名称和可用性以当前 PyTorch/mcPyTorch/tilelang 版本为准；不要把 CUDA 专用 backend 当成 MACA 事实。

### 2.2 性能指标计算

**GEMM TFLOPS**：
```python
tflops = 2 * M * N * K / latency_ms / 1e9
# 2 = 乘加各一次
```

**Attention TFLOPS**：
```python
# QK^T: 2 * batch * heads * seq_q * seq_kv * dim
# P@V:  2 * batch * heads * seq_q * dim * seq_kv
# softmax: ~3 * batch * heads * seq_q * seq_kv (exp + sum + div)
flops_qk = 2 * batch * heads * seq_q * seq_kv * dim
flops_pv = 2 * batch * heads * seq_q * dim * seq_kv
flops_softmax = 3 * batch * heads * seq_q * seq_kv
flops = flops_qk + flops_pv + flops_softmax
tflops = flops / latency_ms / 1e9
```

**Memory-bound kernel 带宽**：
```python
# 计算读写总字节数
bytes = (input_elements + output_elements) * dtype_bytes
bandwidth_gb_s = bytes / latency_ms / 1e6  # latency 单位 ms
```

**对比 bench 示例**（tilelang vs reference）：
```python
tilelang_latency = profiler.do_bench(backend="event")
ref_latency = profiler.do_bench(lambda A, B: A @ B.T, backend="event")

print(f"TileLang: {tilelang_latency:.3f} ms, {2*M*N*K/tilelang_latency*1e-9:.1f} TFLOPS")
print(f"Ref:      {ref_latency:.3f} ms, {2*M*N*K/ref_latency*1e-9:.1f} TFLOPS")
print(f"Speedup:  {ref_latency/tilelang_latency:.2f}x")
```

**多 shape 批量 bench 模板**（本仓库不打包 `examples/maca/`，请按项目实际 kernel 改写）：
```python
import csv

shape_configs = [
    {"M": m, "N": n, "K": k}
    for m in [1024, 4096, 8192]
    for n in [1024, 4096]
    for k in [1024, 4096]
]

with open("perf.csv", "w") as f:
    writer = csv.writer(f)
    writer.writerow(["M", "N", "K", "latency_ms", "tflops"])
    for shape in shape_configs:
        M, N, K = shape["M"], shape["N"], shape["K"]
        kernel = matmul(M, N, K, **config)
        profiler = kernel.get_profiler()
        latency = profiler.do_bench(backend="event")
        tflops = 2 * M * N * K / latency / 1e9
        writer.writerow([M, N, K, f"{latency:.3f}", f"{tflops:.1f}"])
        print(f"M={M}, N={N}, K={K}: {latency:.3f} ms, {tflops:.1f} TFLOPS")
```

### 2.3 查看生成代码

```python
# tilelang
src = kernel.get_kernel_source()
print(src)  # 生成的 CUDA/MACA C++ 代码

# triton
src = triton.compiler.ASTSource(fn, signature={...})
print(src)
```

## 3. 时间线先拆解

优先回答这几个问题：

1. 热点到底是不是 kernel，而不是 copy / sync / launch gap。
2. 时间是在单个热点 kernel 上，还是分散在很多小 kernel 上。
3. 是否存在明显串行化或空洞。
4. 首次迭代或空闲后首发是否明显更慢；如果是，先检查 warm-up 是否充分，以及 `persistence mode` 是否关闭。
5. 当前时间是不是 GPU kernel 时间；若来自 CPU 打点，先确认是否已被 launch、同步或 Python/host 调度主导。

如果这一步还没做，不要直接讨论 coalescing 或 occupancy。

## 4. 先做瓶颈归因

先分四类：

- **memory-bound**：带宽、访存请求、cache/shared 访问异常主导
- **compute-bound**：算术吞吐、tensor/ALU 利用率主导
- **latency-bound**：kernel 内部并发不足、尾波、依赖或访存等待导致 latency hide 不住
- **sync-bound**：显式同步、依赖链、全局同步或 host/runtime orchestration 主导；若主要是 host 侧串行化，转 `maca-runtime-optimization`

### 4.1 Roofline 视角

- 先看算术强度与可达到带宽/算力上界的大致关系。
- roofline 不是最终答案，但非常适合决定“下一步优先改数据流还是算术路径”。
- 若算术强度很低，先怀疑数据复用和访存，不要先扫 block size。

## 5. Memory Workload Analysis

看到这些信号时优先往 memory 路径想：

- 访存请求数或事务质量异常
- 当前 profiler 报告中的 memory transaction / request 类字段异常
- 带宽利用低但访存请求多
- cache 或 shared memory 相关字段异常
- shared memory 重放或 bank conflict

下一步动作通常是：

- 检查 coalescing 与对齐
- 检查 stride 和 layout
- 检查 shared staging 是否有效
- 检查是否可以 fusion 或提高数据复用

### 5.1 Shared Memory Bank Conflict Diagnosis

优先怀疑 bank conflict 的场景：

- tile / transpose / shared staging kernel 明显低于预期
- shared load/store 很多，但整体带宽收益上不去
- profiling 或源码定位指向 shared 读写行，而不是 global memory 主路径

检查时重点区分三类情况：

- 真正的 bank conflict：线程地址映射到同一 bank，硬件拆成多次请求
- shared footprint 太大：并发 block 数下降，但 shared 访问本身并不冲突
- global memory 才是主瓶颈：shared 只是中间层，冲突不是主要退化来源

典型可疑代码形态：

- 按列写 shared tile
- transpose / swizzle staging
- stride 刚好打在 bank 宽度或其整数倍上
- 双缓冲中 producer / consumer 在相同布局下反复冲撞同一组 bank

最小证据入口：

- shared conflict 或 memory replay 类指标（如果工具提供）
- request / wavefront 类指标（如果工具提供）
- 工具能给出源码定位时，热点指向 shared 读写行

如果定位到 bank conflict，下一步把证据交回 `maca-kernel-dev-and-opt`，由主流程调用 `maca-kernel-optimization` 中的 bank 冲突解法，而不是先扫 block size。

### 5.2 Register Spill / 私有内存诊断

先记住：私有内存（PrivateMemory）只是“线程私有作用域”，不是“片上私有高速存储”。

优先怀疑 spill 的信号：

- 编译器 `lmem` 突然升高
- 设备代码或编译输出中出现私有内存访问证据
- 大数组、struct、动态索引、过度 unroll 同时出现
- hotspot 行不是复杂计算，而是局部临时值搬运

最小证据入口：

- 编译器 `lmem`
- 私有内存（PrivateMemory）访问痕迹
- spill 指标或源码定位

要区分两种根因：

- **寄存器真的不够**：线程工作集过大，编译器只能 spill
- **单线程粒度设计过重**：item-per-thread、per-thread tile、临时缓存太大，导致即使继续压寄存器也只是把问题转成更多 `.local`

如果编译选项里已经强行限制寄存器上限，要优先怀疑是“人为压寄存器导致 spill”，而不是继续往下压。

### 5.3 Occupancy / Waves / Parallelism Diagnosis

当你说“wave 不够多、并行度不够高”时，先分清这三种情况：

- 这里的 `AP` 可类比 CUDA 的 `SM`，下文统一写作 `AP（对应 CUDA 的 SM）`。
- **block 覆盖率不足**：block 总数本来就太少，AP / SM 没被铺满
- **资源限制导致 occupancy 低**：registers、共享内存、block size 限制了同时驻留 block / wave
- **occupancy 不低但 latency 没藏住**：工具若提供 ready / issue 类指标则重点查看；否则从依赖链、memory latency 和流水组织推断

诊断顺序建议：

1. 看 block 数和问题切分，确认是不是覆盖率不足
2. 看 theoretical vs achieved occupancy 和 limiting factor
3. 看 ready / issue 类指标（若工具提供）和 stalls，确认是不是 latency hiding 失败

最小证据入口：

- active wavefronts per AP
- theoretical vs achieved occupancy
- limiting factor
- ready / issue 类指标（若工具提供）
- issue efficiency / issue slot utilization（若工具提供此类指标）

如果结论是“只是 block 数少”，就回到 `maca-kernel-optimization` 调切分粒度；如果结论是“资源限制”，再分析 registers、shared 和 item-per-thread 的平衡。这里先看 AP（对应 CUDA 的 SM）覆盖率，再看单个 AP 上的 resident waves，顺序不要反。

## 6. Occupancy、stalls 与 latency hiding

- occupancy 只代表潜在隐藏延迟能力，不等于性能最好。
- 如果 stall 主因是 memory dependency，先看数据流和访存模式。
- 如果 ready / issue 类指标很低（若工具提供），再看 block size、寄存器压力、共享内存 footprint、launch bounds。
- 不要因为 occupancy 低就自动压寄存器。

## 7. 源码定位

把热点行映射回代码结构时，优先判断它属于哪一类：

- address calculation
- global load/store
- shared exchange
- reduction/scan primitive
- synchronization
- math hot loop

然后把证据和问题类型交回 `maca-kernel-dev-and-opt`，由主流程决定是否调用：

- `maca-kernel-optimization`
- `maca-parallel-patterns`
- `maca-runtime-optimization`

## 8. 输出模板

回答 profiling 问题时，按这个顺序输出：

1. 基线定义（含 `mx-smi` 干扰检查、`persistence mode` 状态、warm-up、计时边界，以及是否使用 GPU event / `torch.profiler` 测 kernel 时间）
2. 热点对象与时间占比
3. 瓶颈分类
4. 证据点
5. 下一步改动方向
6. 交回 `maca-kernel-dev-and-opt` 后建议调用哪个卫星 skill
