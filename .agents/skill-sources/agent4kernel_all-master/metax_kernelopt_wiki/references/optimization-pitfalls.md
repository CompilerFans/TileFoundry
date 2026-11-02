# 优化踩坑库

<!-- tl;dr: Pitfall catalog for C500 kernel optimization: symptoms, risks, checks, and fixes for common performance and correctness regressions. -->

本文记录优化中的反例和风险模式。条目只作为排查入口，具体是否命中仍需结合源码、汇编、性能指标和 A/B 测试。

## 记录格式

| 字段 | 含义 |
|------|------|
| 现象 | 观察到的性能或正确性变化 |
| 风险 | 可能导致的回退或错误 |
| 识别方式 | 如何验证是否命中 |
| 修复方向 | 优先尝试的处理方式 |
| 适用范围 | 哪类 kernel 或优化更常见 |

---

## 常见性能反例

| 现象 | 风险 | 识别方式 | 修复方向 | 适用范围 |
|------|------|----------|----------|----------|
| 添加 `__restrict__` 后性能回退 | 编译器调度或别名假设变化导致退化 | A/B benchmark + 汇编对比 | 回退该修改，保留稳定版本 | 指针多、访存复杂 kernel |
| ILP unroll 无收益 | memory/controller 已饱和，展开只增加寄存器压力 | bandwidth、stall、寄存器变化 | 优先减少访存或提高复用 | memory-bound kernel |
| shared memory 向量宽度过大 | WSM/BSM pressure 上升或 occupancy 下降 | shared 指令、stall、occupancy | 降低向量宽度或调整 tile | tiling / staging |
| tile 过大 | shared memory footprint 过大，常驻 wave 下降 | static shared bytes、occupancy | 缩小 tile 或减少 stage | GEMM、transpose、reduce |
| 过度 barrier | pipeline bubble 增加，异步搬运无法覆盖计算 | timeline、stall、总耗时 | 移动或合并 barrier | shared memory 优化 |
| 重复 global load | bandwidth 被重复读写消耗 | global bytes、load 指令数 | cache/WSM staging 或融合 pass | 多 pass 算子 |
| atomic contention | 序列化导致吞吐下降 | atomic 指令、热点地址 | 分层归约、私有化后合并 | reduce、scatter |
| warmup 污染 benchmark | 首次 launch 慢导致误判 | 多轮耗时分布 | 丢弃 warmup，固定统计窗口 | 所有 benchmark |

---

## 常见正确性反例

| 现象 | 风险 | 识别方式 | 修复方向 | 适用范围 |
|------|------|----------|----------|----------|
| padding 与异步搬运 layout 冲突 | 搬运地址正确但计算读取错位 | 非对齐 shape、shared layout 检查 | 分离搬运布局和计算布局 | shared tiling |
| 32-bit shuffle mask | C500 wave=64 下部分线程未参与 | 边界 shape、半 wave 对比 | 使用覆盖 64 线程的 mask | reduce、softmax |
| 向量化 load 元素数误判 | 只读到部分元素或读错类型 | scalar/vector A/B | 按字节数重新核对打包 | bf16/int8/fp8 |
| 尾块 predicator 不完整 | 越界读写或漏写输出 | 非整数倍 shape | 补齐边界判断和默认值 | GEMM、transpose、copy |
| shared memory 未初始化 | 输出随机或 NaN | 初始化 shared、固定输入 | 明确填充恒等元 | reduce、pooling |
| 低精度转换顺序改变 | 误差突然放大 | dtype-specific tolerance | 固定转换路径和舍入语义 | fp16/bf16/fp8 |

---

## 使用方式

1. 先根据现象定位可能条目。
2. 用“识别方式”做最小验证。
3. 只尝试一个修复方向。
4. 修改后同时跑性能和 [精度防护](../wiki/guide/precision-guard.md)。
5. 若条目不匹配，记录新的反例，避免下次重复排查。

