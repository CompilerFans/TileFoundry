# MXMACA GEMM 约束

## 1. Wave64 不是细节，而是前提

在沐曦/MetaX 上做 GEMM 设计时，wave 级协作默认按 64 线程理解。

工程含义：

- 不要把 warp 写死成 32
- 优先使用 `warpSize`
- cooperative groups 场景优先按 `tiled_partition<64>` 推导

本地依据：

- MXMACA C++ 指南的 cooperative groups 示例使用了 `tiled_partition<64>`
- 本仓库其他 kernel 技能也统一按 wave64 写法描述

## 2. `memcpy_async` 只有在特定条件下才是真异步

文档约束包括：

- source 必须是 global memory
- destination 必须是 shared memory
- source 和 destination 都要满足 16/8/4-byte 对齐
- 数据必须在 `wait` 之后才能读取

工程含义：

- 在 layout 和对齐还没稳定前，不要急着引入 async copy
- 收益来自 `N / N+1` 流水，而不是更换 API 名字

## 3. Shared-memory bank 配置是固定的

当前设备只支持 `mcSharedMemBankSizeFourByte`。

工程含义：

- bank conflict 要靠 layout、padding、swizzle、thread mapping 去解
- 不要指望通过切 bank width 修坏布局

## 4. H100/CUDA 文献是"抽象来源"，不是"直接配方"

对下面这类内容，先抽原理，再做移植：

- warp-group / warp-specialization 假设
- 硬件专属 async engine
- 硬件专属 tensor 或 matrix 指令路径
- 强依赖某一 GPU 家族行为的 scheduler 设计

更安全的迁移方式：

1. 抽取性能原理
2. 用 CTA/shared/register/pipeline 的通用语言重述
3. 确认 MXMACA 上有对应 primitive
4. 再落进 kernel 代码

## 5. 和库比较时，先对齐 math path

当目标是"接近 mcBLAS/cuBLAS"时，先核对：

- 库是否用了 tensor/MMA 指令
- 你的 kernel 是否使用了同样 datatype 和 accumulator path
- epilogue bandwidth 或 reduction 方案是否有明显差异

如果 math path 不同，剩余性能差距通常不是 tile 调整能填平的。
