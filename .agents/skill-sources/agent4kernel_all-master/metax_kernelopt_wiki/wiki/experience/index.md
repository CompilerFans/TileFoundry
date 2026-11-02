# Experience 索引

<!-- tl;dr: 实战经验与踩坑记录 — 内存/并行度/Reduction瓶颈、编译/运行时/精度错误、基准测试问题、异步搬运经验，持续累积 -->

从实际优化任务中积累的经验记录。每个文件对应一类具体问题场景，agent 在遇到匹配症状时优先加载。

## 性能瓶颈类

| 文件 | 使用时机 |
|------|----------|
| [memory_bottleneck.md](memory_bottleneck.md) | 正确性通过，kernel 明显偏慢，瓶颈来自全局内存访问 |
| [parallelism_bottleneck.md](parallelism_bottleneck.md) | 正确性通过，性能差，有效工作的 thread/block 太少 |
| [reduction_bottleneck.md](reduction_bottleneck.md) | Reduction-heavy 算子（sum/max/softmax/layernorm）很慢 |
| [memcpy-async-experience.md](memcpy-async-experience.md) | Global→Shared 异步搬运：BSM/shared staging、layout、barrier 验证 |

## 正确性与错误类

| 文件 | 使用时机 |
|------|----------|
| [precision_error.md](precision_error.md) | 数值误差过大，fp16/bf16/reduction/norm/exp/softmax 场景 |
| [boundary_error.md](boundary_error.md) | 只在边缘 shape、非2的幂、tail elements 或小维度上失败 |
| [compile_error.md](compile_error.md) | MACA extension、C++ binding 或 kernel source 编译失败 |
| [runtime_memory_error.md](runtime_memory_error.md) | 编译通过但运行时崩溃、非法访问或内存相关错误 |

## 测试与基准类

| 文件 | 使用时机 |
|------|----------|
| [benchmark_bug.md](benchmark_bug.md) | 基准测试证据不可靠、不一致或无效 |

## 新增经验文件规范

文件名：`YYYY-MM-<topic>-lesson.md` 或复用已有分类文件。

建议包含：
- 症状描述
- 根因分析
- 解决方案（含代码片段）
- 验证方式
