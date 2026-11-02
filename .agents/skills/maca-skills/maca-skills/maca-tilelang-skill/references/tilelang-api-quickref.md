# TileLang API 速查表

## 导入

```python
import tilelang
import tilelang as tl
import tilelang.language as T
from tilelang import jit, autotune
```

## Kernel 定义

```python
@tilelang.jit(out_idx=[-1])           # JIT 编译，out_idx 指定输出 tensor 索引
def kernel(M, N, block_M=64, ...):    # 外层：tunable 参数
    @T.prim_func                       # 内层：实际 kernel
    def compute(A: T.Tensor((M, N), dtype), ...):
        with T.Kernel(grid_x, grid_y, threads=128) as (bx, by):
            ...
    return compute
```

## Kernel 启动

| API | 说明 |
|:----|:-----|
| `T.Kernel(grid_x, grid_y, threads=N)` | 启动 kernel，`bx`/`by` 为 block index |
| `T.ceildiv(a, b)` | 向上整除，用于计算 grid 维度 |
| `T.const('M, N, K')` | 声明编译期常量（仅 eager JIT 模式） |

## 内存分配

| API | 说明 |
|:----|:-----|
| `T.alloc_shared(shape, dtype)` | shared memory（block 内共享） |
| `T.alloc_fragment(shape, dtype)` | register/fragment（per-thread） |
| `T.alloc_local(size, dtype)` | register-local 分配（MMA fragment） |
| `T.alloc_var(dtype, init=None)` | 标量变量 |
| `T.alloc_global(shape, dtype)` | global memory 分配（跨 kernel 阶段） |
| `T.alloc_reducer(shape, dtype, op="sum")` | block 级归约器 |
| `T.empty(shape, dtype)` | 声明输出 tensor（仅 eager JIT 模式，非 `@T.prim_func`） |
| `T.alloc_barrier(arrive_count)` | 显式 barrier（warp specialization） |
| `T.alloc_maca_barrier()` | **MACA 专用** barrier |

## 数据搬运

| API | 说明 |
|:----|:-----|
| `T.copy(src, dst)` | 同步拷贝（具体 lowering 由当前 backend 决定，需检查生成源码） |
| `T.async_copy(src, dst)` | 通用/ CUDA 风格异步拷贝入口；MACA 后端不要默认套用 PTX wait 语义 |
| `T.maca_async_copy(src, dst, barrier=bar)` | MACA 异步拷贝候选路径；以当前 backend、上游示例和生成源码验证为准 |
| `T.tma_copy(src, dst, barrier=bar)` | TMA 拷贝（H100+）；MACA 路径不要默认使用，除非当前 backend 明确支持 |
| `T.c2d_im2col(data, col, ...)` | im2col 卷积变换（Hopper+）；MACA 路径不要默认使用，除非当前 backend 明确支持 |
| `T.transpose(src, dst)` | 2D shared memory 转置 |

## 计算

| API | 说明 |
|:----|:-----|
| `T.gemm(A, B, C)` | tensor core 矩阵乘（A: shared, B: shared → C: fragment） |
| `T.gemm(A, B, C, transpose_A=True)` | A 矩阵转置 |
| `T.gemm(A, B, C, transpose_B=True)` | B 矩阵转置 |
| `T.gemm(A, B, C, policy=T.GemmWarpPolicy.FullRow)` | warp 策略：`Square` / `FullRow` / `FullCol` |
| `T.gemm(A, B, C, clear_accum=True)` | GEMM 前清零累加器 |
| `T.gemm(A, B, C, k_pack=2)` | K 维打包（向量化优化） |
| `T.gemm(A, B, C, mbar=bar)` | **MACA 专用**：barrier 配合 async copy |
| `T.wgmma_gemm(A, B, C, transpose_B=True)` | warp-group MMA（Hopper+）；MACA 路径不要默认使用，除非当前 backend 明确支持 |
| `T.dp4a(A, B, C)` | INT8 点积（4 元素打包） |
| `T.gemm_sp(A, A_sparse, E, B, C)` | 稀疏 GEMM（experimental，需 sparse metadata） |

## 循环控制

| API | 说明 |
|:----|:-----|
| `T.serial(start, stop)` | 普通 for 循环 |
| `T.unroll(start, stop)` | 展开循环 |
| `T.Parallel(ext0, ext1, ...)` | 并行循环（自动线程映射） |
| `T.Pipelined(iters, num_stages=N)` | 软件流水线循环 |
| `T.Persistent(domain, wave_size, index, group_size=8)` | 持久化 kernel 循环（不退出 kernel，循环处理多个 tile） |
| `T.vectorized(ext)` | 向量化循环（提示编译器生成向量指令） |

## 归约与扫描

| API | 说明 |
|:----|:-----|
| `T.reduce_sum(src, dst, dim=-1, clear=True)` | 按维归约求和 |
| `T.reduce_max(src, dst, dim=-1, clear=True)` | 按维归约取最大 |
| `T.reduce_min(src, dst, dim=-1, clear=True)` | 按维归约取最小 |
| `T.reduce_abssum(src, dst, dim=-1)` | 按维归约绝对值之和 |
| `T.reduce_absmax(src, dst, dim=-1)` | 按维归约绝对值最大 |
| `T.cumsum(src, dst)` | 前缀和 |
| `T.warp_reduce_sum(val)` | warp 内归约求和 |
| `T.warp_reduce_max(val)` | warp 内归约取最大 |
| `T.warp_reduce_min(val)` | warp 内归约取最小 |
| `T.clear(buf)` | 清零 buffer |
| `T.fill(buf, val)` | 填充常量 |

## 数学运算

| API | 说明 |
|:----|:-----|
| `T.exp(x)` / `T.exp2(x)` | 指数（自然 / 以2为底） |
| `T.log(x)` / `T.log2(x)` | 对数（自然 / 以2为底） |
| `T.max(a, b)` / `T.min(a, b)` | 逐元素最大/最小 |
| `T.rsqrt(x)` | 平方根倒数 |
| `T.sigmoid(x)` | sigmoid |
| `T.if_then_else(cond, a, b)` | 条件选择 |

## 原子操作

| API | 说明 |
|:----|:-----|
| `T.atomic_add(addr, val)` | 原子加 |
| `T.atomic_addx2(addr, val)` | 原子加（2 元素向量） |
| `T.atomic_addx4(addr, val)` | 原子加（4 元素向量） |
| `T.atomic_max(addr, val)` | 原子取最大 |
| `T.atomic_min(addr, val)` | 原子取最小 |

## 同步

| API | 说明 |
|:----|:-----|
| `T.sync_threads()` | block 内同步（`__syncthreads`） |
| `T.sync_warp()` | warp 内同步（`__syncwarp`） |
| `T.sync_grid()` | cooperative grid 同步 |
| `T.maca_barrier_arrive_and_wait(bar)` | **MACA 专用** barrier 同步 |
| `T.barrier_wait(bar, phase)` | phase-based barrier wait |
| `T.barrier_arrive(bar)` | barrier arrive 信号 |

## Warp 内置函数

| API | 说明 |
|:----|:-----|
| `T.shfl_xor(val, delta, width)` | warp shuffle xor |
| `T.shfl_down(val, delta, width)` | warp shuffle down |
| `T.shfl_up(val, delta, width)` | warp shuffle up |
| `T.shfl_sync(val, srcLane, width)` | warp shuffle sync |
| `T.get_lane_idx()` | lane 索引 |
| `T.get_warp_idx_sync()` | warp 索引（sync） |
| `T.get_warp_idx()` | warp 索引 |
| `T.ballot_sync(pred, mask)` | warp 投票（返回 uint64） |
| `T.any_sync(pred)` | warp 内任意线程满足条件 |
| `T.all_sync(pred)` | warp 内所有线程满足条件 |
| `T.shuffle_elect(thread_extent)` | 选举单线程 |

## Warp Specialization

| API | 说明 |
|:----|:-----|
| `T.ws(N)` / `T.WarpSpecialize(N)` | warp specialization 上下文管理器 |
| `T.set_max_nreg(count, is_inc)` | 寄存器数量控制 |
| `T.annotate_producer_reg_dealloc(n)` | 生产者寄存器释放 |
| `T.annotate_consumer_reg_alloc(n)` | 消费者寄存器分配 |
| `T.finalize_reducer(reducer)` | 完成 block 归约 |

## 注解与布局

| API | 说明 |
|:----|:-----|
| `T.use_swizzle(panel_size, order="row", enable=True)` | L2 cache 栅格化（order: "row"/"column"） |
| `T.annotate_layout({...})` | 显式布局注解 |
| `T.annotate_safe_value(var, ...)` | 安全值提示 |
| `T.annotate_l2_hit_ratio(ratio)` | L2 命中率提示 |
| `T.annotate_restrict_buffers(bufs)` | restrict 指针提示 |

## 调试

| API | 说明 |
|:----|:-----|
| `T.print(buf, msg='')` | 设备端打印 |
| `T.device_assert(cond, msg='')` | 设备端断言 |
| `T.import_source(source)` | 注入外部 C 源码（`pragma_import_c`） |

## Autotune

### AutoTuner 类（推荐）

```python
from tilelang.autotuner import AutoTuner

autotuner = (
    AutoTuner.from_kernel(kernel=kernel_func, configs=configs_list)
    .set_compile_args(out_idx=[-1], target="auto")
    .set_profile_args(
        supply_type=tl.TensorSupplyType.Integer,
        ref_prog=ref_program,
        skip_check=False,
        backend="event",
    )
)
result = autotuner.run(warmup=3, rep=20)
result.config    # 最优配置 dict
result.kernel    # 编译好的最优 kernel
```

### 装饰器模式

```python
import tilelang
from tilelang import autotune

@autotune(configs=[{...}, {...}], warmup=10, rep=10)
@tilelang.jit(out_idx=[-1])
def kernel(block_M=64, ...):
    ...

best = kernel(M, N, K)
best.config
best.latency
```

装饰器模式当前返回 `JITKernel`，可读 `.config` / `.latency`；`.kernel` 是 AutoTuner result 的字段。

### GEMM 搜索空间模板

```python
import itertools

def get_configs():
    block_M = [64, 128, 256]
    block_N = [64, 128, 256]
    block_K = [32, 64]
    num_stages = [0, 1, 2, 3]
    thread_num = [128, 256]
    enable_rasteration = [True, False]
    return [
        {"block_M": c[0], "block_N": c[1], "block_K": c[2],
         "num_stages": c[3], "thread_num": c[4], "enable_rasteration": c[5]}
        for c in itertools.product(block_M, block_N, block_K, num_stages, thread_num, enable_rasteration)
    ]
```

## Carver 搜索空间

Carver 是可选增强，依赖当前 TileLang/TVM 构建正确暴露 MACA device type；如果 `MACA("maca")` 初始化失败，先回退到手动配置空间。

```python
from tilelang.carver.arch import MACA
from tilelang.carver.template import MatmulTemplate

arch = MACA("maca")
template = MatmulTemplate(
    M=M, N=N, K=K,
    in_dtype="float16", out_dtype="float16", accum_dtype="float",
).with_arch(arch)
hints = template.recommend_hints(topk=10)  # topk=10~20
```

## Profiling

```python
profiler = kernel.get_profiler(tensor_supply_type=tl.TensorSupplyType.Auto)
latency = profiler.do_bench(backend="event")  # 其他 backend 名称以当前版本为准
profiler.assert_allclose(ref_program, atol=1e-2, rtol=1e-2)
src = kernel.get_kernel_source()              # 查看生成代码
```

性能计时与统计方法（TFLOPS、带宽计算、对比 bench）见 `maca-kernel-profiling`。

## Pass 配置

```python
@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def kernel(...):
    ...
```
