---
name: maca-mcpytorch
description: "Use when the question is about mcPyTorch framework behavior or integration on MetaX/MXMACA, including installation, environment setup, torch.cuda device behavior, layout conversion, dropout randomness, torch.library, torch._dynamo, or torch.utils.cpp_extension support."
---

# mcPyTorch 使用指南

版本：v1.1（2026-06-29）

本技能面向 mcPyTorch 使用入口，是 `maca-kernel-dev-and-opt` 工作流的框架集成卫星。底层 CUDA 迁移 → `maca-cu-bridge-porting`；编译器问题 → `maca-mxcc-compiler-guide`；自定义 kernel 开发、性能归因和优化闭环交回 `maca-kernel-dev-and-opt` 编排，再按需要调用 `maca-tilelang` / `maca-triton` / `maca-cute`。

## Primary reference

- `references/maca_mcpytorch_user_guide_cn_v14.txt`（`rg` + `===== Page N =====`）

## 本技能覆盖范围

- mcPyTorch 安装与验证
- PyTorch on MACA 关键差异
- mcPyTorch 文档中明确支持的 `torch.library`、`torch._dynamo`、`torch.utils.cpp_extension` 入口
- 自定义 kernel 集成问题的分流
- 常见问题分流

## 本技能不覆盖

- CUDA → MXMACA 迁移 → `maca-cu-bridge-porting`
- mxcc 编译器 → `maca-mxcc-compiler-guide`
- C++ kernel 编程 → `maca-cpp-programming`
- 自定义 tilelang/triton kernel → `maca-kernel-dev-and-opt` 编排 `maca-tilelang` / `maca-triton`

---

## 1. 安装与验证

### 环境准备

```bash
# 确认 MACA SDK
export MACA_PATH=/opt/maca
export LD_LIBRARY_PATH=$MACA_PATH/lib:$LD_LIBRARY_PATH
mx-smi  # 确认 GPU 可见

# 安装 mcPyTorch（从 maca-pytorch wheel 包）
pip install torch-*.whl
```

### 验证安装

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())      # True
print(torch.cuda.device_count())      # GPU 数量
print(torch.cuda.get_device_name(0))  # MetaX 设备名

# 简单测试
x = torch.randn(100, 100, device="cuda")
y = x @ x.T
print(y.shape)  # torch.Size([100, 100])
```

---

## 2. PyTorch on MACA 关键差异

### 2.1 device="cuda"

mcPyTorch 使用 `device="cuda"`（不是 `"maca"`）。它对用户暴露 PyTorch 的 CUDA-facing API，并在 mcPyTorch/MACA 后端上执行；不要把这里描述成必须经由 cu-bridge 的实现机制：

```python
# 正确
x = torch.randn(100, device="cuda")
x = torch.randn(100, device="cuda:0")

# 错误
x = torch.randn(100, device="maca")  # 不支持
```

### 2.2 Layout 转换

PyTorch 在 MACA 上可能默认更改 tensor layout。某些 viewop 可能因此报错。参考 PDF 中有详细说明。

### 2.3 Dropout 随机行为

Dropout 的随机行为与硬件参数相关，MXMACA 设备和 CUDA 设备上的随机序列不同。对比测试时需注意。

### 2.4 torch.cuda API

`torch.cuda` 下的 API 在 mcPyTorch 上基本兼容，但部分特性可能受限。参考 `references/maca_mcpytorch_user_guide_cn_v14.txt` 中的 torch.cuda 章节。

---

## 3. 自定义算子与编译入口

本仓库的 mcPyTorch 参考证明了 `torch.library`、`torch._dynamo` 和 `torch.utils.cpp_extension` 相关支持入口，但没有打包“tilelang/triton kernel 包装成 PyTorch op 后自动进入编译图处理”的 MACA 端完整流程。涉及自定义 kernel 时，先交回 `maca-kernel-dev-and-opt` 编排 `maca-tilelang` / `maca-triton` 等实现路径，再回到 mcPyTorch 做接口集成验证。

### 3.1 `torch.library`

按 `references/maca_mcpytorch_user_guide_cn_v14.txt` 检索 `torch.library`，确认当前版本支持范围。具体自定义 op 注册、dispatch key 和 fake/meta kernel 要求以当前 PyTorch/mcPyTorch 文档为准。

---

## 4. `torch._dynamo`

按参考文档检索 `torch._dynamo`。不要假设所有 custom op 都能自动进入编译图；需要用当前模型、输入 shape 和日志验证 graph break。编译图相关行为只在当前版本明确验证过时再写进项目流程。

## 4.1 `torch.utils.cpp_extension`

参考文档说明该入口受支持且需要匹配的编译环境。涉及 `.cu` / `.maca` 源码、`cucc`、`mxcc` 或编译 wrapper 时，转到 `maca-cu-bridge-porting` 与 `maca-mxcc-compiler-guide`。

---

## 5. 常见问题分流

| 问题 | 转到 |
|:-----|:-----|
| mcPyTorch 安装失败 | 检查 MACA SDK 版本、Python 版本、wheel 包匹配 |
| CUDA kernel 在 MACA 上不工作 | `maca-cu-bridge-porting` |
| mxcc 编译报错 | `maca-mxcc-compiler-guide` |
| 需要写自定义 kernel | `maca-kernel-dev-and-opt` |
| torch.cuda API 行为不一致 | 查 PDF 的 torch.cuda 章节 |
| 分布式训练问题 | 查 PDF 的 torch.distributed 章节 |

---

## 6. mcPyTorch 参考检索

`rg -n "关键词" references/maca_mcpytorch_user_guide_cn_v14.txt`（页码 `===== Page N =====`）

---

## 相关技能分流

| 场景 | 转到 |
|:-----|:-----|
| 自定义 kernel 开发 | `maca-kernel-dev-and-opt` 编排 `maca-tilelang` / `maca-triton` |
| CuTe C++ 原语 | `maca-cute` |
| CUDA → MXMACA 迁移 | `maca-cu-bridge-porting` |
| mcBLAS 库调用 | `maca-mcblas-api` |
| 跨 skill 优化工作流 | `maca-kernel-dev-and-opt` |
