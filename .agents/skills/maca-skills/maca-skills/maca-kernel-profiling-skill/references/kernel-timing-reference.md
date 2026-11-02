# Kernel 计时参考函数

## 1. CUDA Event 计时

使用 CUDA Event 测量 kernel 耗时，配合 L2 flush buffer 确保测量准确性：

```python
import torch
from typing import Callable, Optional

def bench(fn: Callable[[], None], warmups: int = 5, iters: int = 10,
          flush_l2: bool = True) -> float:
    """
    使用 CUDA Event 计时 kernel 耗时。

    Args:
        fn: 无参数的 kernel 调用函数
        warmups: warmup 次数
        iters: 测量次数
        flush_l2: 是否清空 L2 缓存

    Returns:
        平均 kernel 时间（秒）
    """
    torch.cuda.synchronize()
    if flush_l2:
        cache = torch.empty(int(256e6 // 4), dtype=torch.int, device='cuda')
        cache.zero_()
    for _ in range(warmups):
        fn()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters / 1e3  # ms → s
```

## 2. torch.profiler 计时（推荐用于 PyTorch 场景）

使用 torch.profiler 获取精确的 kernel 时间：

```python
import torch
from typing import Callable

def bench_profiler(fn: Callable[[], None], kernel_name: str,
                   num_tests: int = 30, flush_l2: bool = True) -> float:
    """
    使用 torch.profiler 计时单个 kernel 耗时。

    通过解析 profiler 输出表提取特定 kernel 的平均执行时间。

    Args:
        fn: 无参数的 kernel 调用函数
        kernel_name: kernel 名称（用于从 profiler 输出中过滤）
        num_tests: 测量次数
        flush_l2: 是否清空 L2 缓存

    Returns:
        平均 kernel 时间（秒）
    """
    # 预热
    fn()

    # Profile
    schedule = torch.profiler.schedule(wait=0, warmup=1, active=1, repeat=1)
    profiler = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA],
        schedule=schedule, acc_events=True
    )
    with profiler:
        for _ in range(2):
            for _ in range(num_tests):
                if flush_l2:
                    torch.empty(int(8e9 // 4), dtype=torch.int, device='cuda').zero_()
                fn()
            torch.cuda.synchronize()
            profiler.step()

    # 解析 profiler 输出表
    prof_lines = profiler.key_averages().table(
        sort_by='cuda_time_total', max_name_column_width=100
    ).split('\n')

    # 提取 kernel 时间
    units = {'ms': 1e3, 'us': 1e6}
    total_time = 0
    total_num = 0
    for line in prof_lines:
        if kernel_name in line:
            time_str = line.split()[-2]
            num_str = line.split()[-1]
            for unit, scale in units.items():
                if unit in time_str:
                    total_time += float(time_str.replace(unit, '')) / scale * int(num_str)
                    total_num += int(num_str)
                    break

    return total_time / total_num if total_num > 0 else 0

# 使用示例
latency_s = bench_profiler(lambda: kernel(a, b, c), "int8_gemm_relu", num_tests=30)
tflops = 2 * M * N * K / latency_s / 1e12
print(f"{latency_s * 1e6:.1f} us | {tflops:.1f} TOPS")
```

**关键特性**：
- 使用 `torch.profiler` 精确测量 GPU kernel 时间
- L2 flush buffer 确保测量条件一致
- 通过解析 profiler 输出表提取特定 kernel 的时间
- 支持多个 kernel 名称（tuple）

## 3. tilelang profiler 计时

```python
import tilelang as tl

kernel = my_kernel.compile(a, b)
profiler = kernel.get_profiler(tensor_supply_type=tl.TensorSupplyType.Auto)

# 基本计时
latency_ms = profiler.do_bench(warmup=25, rep=100, backend="event")

# 对比 reference
profiler.assert_allclose(ref_program, atol=1e-2, rtol=1e-2)
```

## 4. triton do_bench 计时

```python
from triton.testing import do_bench

latency_ms = do_bench(fn, warmup=25, rep=100)
```

## 5. 选择建议

| 场景 | 推荐方法 | 原因 |
|:-----|:---------|:-----|
| 纯 kernel 性能测量 | CUDA Event + L2 flush | 最准确，无 profiler 开销 |
| PyTorch 场景 | torch.profiler | 区分 kernel 时间 vs host 调度时间 |
| tilelang kernel | tilelang profiler | 内置集成，最方便 |
| triton kernel | triton do_bench | 内置集成 |
| 多 kernel 混合场景 | torch.profiler | 可区分每个 kernel 的时间 |

## 6. 注意事项

- **warmup 必须足够**：首次 kernel 包含编译、缓存建立、升频等开销
- **L2 flush**：使用 `flush_buffer.zero_()` 清空 L2 缓存，确保每次测量条件一致
- **persistence mode**：使用 `mx-smi --set-persistence-mode 1 -i <GPU-ID>` 开启，避免 GPU 降频
- **persistence mode**：`mx-smi` 文档里该模式默认 `Disable`，且重启后恢复默认值；若处于 `Disable`，板卡在无活动进程时可能回落到低功耗状态，短时 benchmark、首个 kernel、CPU/event 打点更容易混入唤醒与状态切换成本
- **kernel 优化验证优先使用 GPU event 测量 kernel 时间**，不要默认用 host 侧 wall-clock / CPU 打点代表 kernel 本体
- **如果测量的是 PyTorch 场景，优先使用 `torch.profiler` 看 GPU kernel 时间**；它更适合区分 device kernel 与 host 侧调度、Python 开销和 launch 开销
- **不要混用计时口径**：event / CPU / torch.profiler / profiler kernel 时间口径不能混用
