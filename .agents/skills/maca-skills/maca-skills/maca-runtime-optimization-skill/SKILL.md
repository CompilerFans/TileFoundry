---
name: maca-runtime-optimization
description: "Use when diagnosing or improving host/device execution orchestration, especially serialized streams, implicit synchronization, launch gaps, async memcpy overlap, pageable versus pinned memory, stream priority, default-stream mode, or graph capture performance/limitations."
---

# MACA Runtime Optimization Guide (MXMACA)

版本：v1.0（2026-03-13）

本技能是 `maca-kernel-dev-and-opt` 工作流下的 **runtime 协调卫星**。它只处理 **kernel 之外的执行与提交路径**：stream、event、同步、拷贝、capture、默认流语义。若问题主要在 kernel 数据流、访存、warp/block 映射，交回主流程再转到 `maca-kernel-optimization`。

API 签名、参数、错误码和文档语义查询转 `maca-runtime-api`；kernel 本体计时和瓶颈归因转 `maca-kernel-profiling`。

## 1. 先澄清的事实

- 默认流存在 `legacy` 与 `per-thread` 两类关键语义，可由 `mxcc --default-stream {legacy|null|per-thread}` 或编译期宏 `MACA_API_PER_THREAD_DEFAULT_STREAM` 控制。（Runtime API V03: page 14-15）
- legacy 默认流会和阻塞流发生隐式同步，很多“并行不起来”的问题都出在这里。（Runtime API V03: page 14-15）
- `mcMemcpyAsync` 是否真的能与其他工作重叠，取决于 stream、方向以及 host memory 类型；pageable host memory 常引入额外同步。（Runtime API V03: page 15, 87+）
- `mcDeviceSynchronize()` 会把全局并行机会直接抹掉，除非你明确需要设备级屏障。

## 2. 运行时优化流程

1. 先用 event 建立时间线。
2. 再定位串行化来源：默认流、全局同步、拷贝、依赖链、capture 限制。
3. 先修执行编排，再回头看 kernel 本身。
4. 只在需要时使用设备级同步；默认优先 stream/event 级依赖。

## 3. default stream 与隐式串行化

- 如果应用中混用 legacy 默认流和自建阻塞流，很多操作会被隐式串行化。
- `per-thread default stream` 不是 `nonblocking stream`；它只是改变默认流绑定语义，不自动获得 nonblocking stream 的隔离效果。
- 需要隔离时，优先使用 `mcStreamCreateWithFlags(&s, mcStreamNonBlocking)`。

```cpp
// 创建 nonblocking stream（推荐）
mcStream_t s;
mcStreamCreateWithFlags(&s, mcStreamNonBlocking);

// 编译期设置 per-thread default stream
// mxcc --default-stream per-thread ...
// 或在包含 runtime 头文件前定义编译期宏：#define MACA_API_PER_THREAD_DEFAULT_STREAM
```

## 4. events：计时与轻量同步

```cpp
// GPU event 计时（推荐）
mcEvent_t start, stop;
mcEventCreate(&start);
mcEventCreate(&stop);

mcEventRecord(start, stream);
my_kernel<<<grid, block, 0, stream>>>(...);
mcEventRecord(stop, stream);
mcEventSynchronize(stop);

float ms;
mcEventElapsedTime(&ms, start, stop);
printf("Kernel time: %.3f ms\n", ms);

mcEventDestroy(start);
mcEventDestroy(stop);
```

- 只做同步时用 `mcEventDisableTiming` 减少开销
- 不要把 `mcDeviceSynchronize()` 当计时边界

## 5. streams：nonblocking、priority、依赖编排

```cpp
// 创建 nonblocking stream
mcStream_t s;
mcStreamCreateWithFlags(&s, mcStreamNonBlocking);

// 跨 stream 依赖（替代全局同步）
mcEvent_t event;
mcEventCreate(&event);
kernel_A<<<grid, block, 0, stream_A>>>();
mcEventRecord(event, stream_A);
mcStreamWaitEvent(stream_B, event, 0);  // stream_B 等待 stream_A
kernel_B<<<grid, block, 0, stream_B>>>();
```

```cpp
// 优先级流
int leastPriority, greatestPriority;
mcDeviceGetStreamPriorityRange(&leastPriority, &greatestPriority);
mcStream_t highPriStream;
mcStreamCreateWithPriority(&highPriStream, mcStreamNonBlocking, greatestPriority);
```

## 6. Async memcpy 与 overlap

```cpp
// Pinned memory（必须用于 H2D/D2H overlap）
float *h_data;
mcMallocHost(&h_data, size);  // pinned host memory
mcMemcpyAsync(d_data, h_data, size, mcMemcpyHostToDevice, stream);
kernel<<<grid, block, 0, stream>>>();
// 同一 stream 内 copy 和 kernel 按顺序执行；要 overlap，通常需要不同 non-default stream 和可并发资源

// Pageable memory（不能保证 overlap）
float *h_data = (float*)malloc(size);  // pageable
mcMemcpyAsync(d_data, h_data, size, mcMemcpyHostToDevice, stream);
// 可能在 copy 完成前就同步了
```

**判断是否真正重叠**：
```cpp
// 用不同 stream 构造可重叠路径，并用 timeline 或 event 观察
mcStream_t copy_stream, compute_stream;
mcStreamCreate(&copy_stream);
mcStreamCreate(&compute_stream);
mcMemcpyAsync(d_data, h_data, size, mcMemcpyHostToDevice, copy_stream);
kernel<<<grid, block, 0, compute_stream>>>();
// overlap 结论以 mcTracer timeline 或等价工具中的时间线证据为准
```

## 7. capture / graph / 分配风险

- 流捕获期间不是所有 API 都安全；某些分配和默认流交互可能使捕获无效或受限。
- 若在捕获路径上看到不可解释的失败或退化，先检查 stream 类型和捕获状态，再怀疑 kernel。

## 8. 常见反模式

- 在热路径里频繁 `mcDeviceSynchronize()`
- 使用默认流却不知道是 legacy 还是 per-thread
- 认为 `mcMemcpyAsync` 自动等于 overlap
- 已经有 event 依赖却仍额外加全局同步
- 把 kernel 问题误诊成 runtime 编排问题，或反过来

## 9. 回答输出要求

回答 runtime 优化问题时，按这个顺序输出：

1. 当前时间线或同步点判断
2. 隐式串行化来源
3. 1-3 个执行层修复建议
4. 需要的 API/编译选项
5. 风险与回归验证项

优先引用：

- `references/runtime-optimization-map.md`
- `maca-runtime-api`
- `maca-mxcc-compiler-guide`
- `maca-kernel-optimization`（当问题其实在 kernel 设计时）
