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

## 4. 只使用 MXMACA 已暴露或已验证的能力

不要把其他 GPU 平台的硬件专属能力写成 MACA GEMM 的优化步骤。对任何新路径，先确认 MXMACA 文档、编译器、头文件或本地 benchmark 已支持。

需要先核对的内容包括：

- 异步拷贝 primitive 与适用范围
- 专用矩阵计算路径
- 跨 CTA 或更大协作域的调度语义
- 设备端 work queue、persistent scheduling 或角色分工机制

如果没有明确支持，正文只保留通用原则：CTA/shared/register 分层复用、layout 设计、copy/compute overlap、tile scheduling 与 math path 对齐。

## 5. 和库比较时，先对齐 math path

当目标是“对标 mcBLAS”时，先核对；是否接近库性能必须由同口径 benchmark 证明：

- 库是否用了当前 SDK 暴露的 mctlass/CuTe MMA 路径
- 你的 kernel 是否使用了同样 datatype 和 accumulator path
- epilogue bandwidth 或 reduction 方案是否有明显差异

如果 math path 不同，剩余性能差距通常不是 tile 调整能填平的。
