# MACA C500 硬件指导

## 使用时机

所有 MACA 算子优化任务都加载本文件。C500 是本项目唯一硬件目标，本文中的硬件常量是默认优化上下文；性能收益仍必须通过固定性能用例实测确认。

详细资料：

| 触发条件 | 读取资料 | 用途 |
|---|---|---|
| 需要解释 C500 并行层次、存储层次或硬件假设 | `../../../../metax_kernelopt_wiki/wiki/arch/c500-architecture.md` | 补充 C500 并行层次、存储子系统、数据局部性和 microbenchmark 参考值 |
| 遇到编译限制、异常性能退化或边界行为 | `../../../../metax_kernelopt_wiki/wiki/arch/hw-limitations.md` | 补充 private memory、partial write、page size 等软硬件限制 |
| 涉及平台语法、编译报错或 CUDA 迁移差异 | `../../../../metax_kernelopt_wiki/wiki/arch/mxmaca-language-compiler.md` | 补充 MXMACA 语言特性、编译器行为、PTX rejuvenator 和 wave=64 差异 |
| 引入平台相关 intrinsic 或编译提示前 | `../../../../metax_kernelopt_wiki/wiki/arch/mxmaca-programming-guide.md` | 补充 launch bounds、unroll、warp shuffle、MMA、cooperative groups、memcpy_async 和内联汇编用法 |

## 已知硬件特性

- HBM 带宽约 1.55 TB/s；连续、合并、对齐访问通常是第一优先级。
- 内存事务以 64 字节为较小粒度，128 字节对齐访问通常更理想。
- warp size 为 64；C500 路径中不要写死 32-lane warp。
- C500 约 104 个 SM；大规模 elementwise 或吞吐型 kernel 可考虑让 block 数覆盖并接近 104 的倍数。
- 每个 SM 约 64 KB shared memory、64K 32-bit registers，最多 2048 threads。
- shared memory 为 32 个 bank，每个 bank 4 字节；矩阵 tile、转置或跨步访问要主动检查 bank conflict。

## 优化方向

### 连续访存与向量化

- 对 memory-bound elementwise 优先检查相邻线程是否访问相邻元素。
- 当输入/输出地址和长度满足对齐要求时，再考虑 `float4`、`float2`、`half2` 或 BF16 二元向量化。
- 向量化路径必须保留 tail fallback，且不能越界读写。
- 对只读输入可评估 `__ldg()`，但只用于不会被当前 kernel 写入的数据。

### 启动配置

- elementwise 的起点可尝试 `blockDim.x = 512`，再用固定性能用例验证。
- 对吞吐型大输入，可将 grid size 向 104 的倍数取整以覆盖全部 SM；小输入不要为了对齐而放大 launch overhead。
- 使用 `__launch_bounds__` 前，先确认寄存器压力确实限制 occupancy；不要为了 occupancy 牺牲正确性或明显增加访存。

### 归约与同步

- C500 warp size 为 64，warp-level reduction 的 mask、步长和 lane 逻辑必须按 64-lane 设计并实测。
- 优先使用 warp shuffle 和 block-level partial reduction，避免在 hot path 中使用 global atomic。
- 只有数据在 block 内复用至少两次时，shared memory 缓存才更可能有收益。

### Shared memory

- 对 tile 或转置访问，检查 32-bank conflict；必要时使用 padding 或调整布局。
- 使用 shared memory 后必须重新验证边界、同步和 occupancy，避免因 shared memory 占用降低并行度。
- 异步拷贝或 pipeline 优化只在编译环境明确支持相关 intrinsic、且 16 字节对齐条件满足时使用。

## 验证要求

- 每个优化方向单独评估：先确认正确性，再比较同一个 `opt_test/{op_name}_run` 目录下的原始版本和优化版本。
- `test_maca` 必须输出 `<time_before_opt>`、`<time_after_opt>`、`<runtime_ratio>`、`<precision>`。
- 报告中写明使用了哪些 C500 假设，例如 warp=64、block=512、SM=104 或 vector width。
- 如果优化只改善单个挑选用例，不要提升为通用规则。
- 如果编译环境缺少对应 intrinsic，退回简单正确实现，不要引入不可编译代码。

## 推荐映射

- elementwise：合并访问、`__restrict__`、只读加载、对齐向量化、512 threads/block。
- reduction / softmax / layernorm：64-lane warp reduction、shared memory partials、避免 global atomic、fp32 accumulation。
- matmul / attention-like：shared-memory tiling、bank conflict padding、BF16/FP16 路径和 tile size 实测。
