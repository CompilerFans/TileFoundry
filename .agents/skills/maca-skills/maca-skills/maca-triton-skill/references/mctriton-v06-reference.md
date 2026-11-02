# mcTriton V06 速查（基于 OG-25009-020-F5_V06）

来源文档：`《曦云系列_通用GPU_mcTriton用户指南_CN_V06》`
版本日期：`2025-11-27`

## 1. 支持矩阵

- 基础：mcTriton 在 Triton 基础上增加 MXMACA 后端
- Triton：`3.0.0`
- Python：`3.8`、`3.10`、`3.12`
- 架构：`x86_64`、`Arm`
- 系统：`Ubuntu 20/22/24`、`CentOS 8/9`

## 2. 安装与卸载

压缩包命名示例：

- `maca-pytorch${pytorch_version}-py${python_version}-${release_version}-${arch_info}.tar.xz`
- 包含 `torch-*.whl` 与 `triton-*.whl`

安装：

```bash
python -m pip install torch-*.whl
python -m pip install triton-*.whl
```

卸载：

```bash
python -m pip uninstall triton
python -m pip uninstall torch
```

## 3. 运行环境与验证

```bash
export MACA_PATH=/opt/maca/
export LD_LIBRARY_PATH=${MACA_PATH}/lib:${MACA_PATH}/mxgpu_llvm/lib:${MACA_PATH}/ompi/lib:${LD_LIBRARY_PATH}
export MACA_CLANG_PATH=${MACA_PATH}/mxgpu_llvm/bin
python -c "import triton"
```

## 4. `@triton.autotune` 基本用法

```python
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 256}, num_stages=4, num_warps=4),
    ],
    key=["M", "N"],
    warmup=25,
    rep=100,
)
@triton.jit
def kernel(A, B, C, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    ...
```

标准调参选项：

- `num_stages`：流水线级数（1-5），影响寄存器/shared memory
- `num_warps`：warp 数（2/4/8），影响 occupancy
- `num_ctas`：协作 CTA 数
- `maxnreg`：最大寄存器数

## 5. `triton.Config` 扩展

### 5.1 `pipeline`

Triton 2.1 旧写法使用 `pipeline=` keyword；当前 Triton 3.0 不要直接复制该写法。

Triton 3.0 写法：

```python
triton.Config({"BLOCK_M": 64, "pipeline": "basic"}, num_stages=2, num_warps=4)
```

可选值：

- `basic`（默认）：N-buffer 优化，`num-stages` 增大时可能增加寄存器占用
- `cpasync`：mcTriton 的 cpasync 流水模式，具体 lowering 以当前 backend 为准；`num-stages` 增大时通常增加共享内存占用
- 空值：关闭 N-buffer 优化

### 5.2 `scenario`

Triton 2.1 旧写法使用 `scenario=` keyword；当前 Triton 3.0 不要直接复制该写法。

Triton 3.0 写法：

```python
triton.Config({"BLOCK_M": 64, "scenario": "flashattn-fwd"}, num_stages=2, num_warps=4)
```

支持参数：

- `flashattn-fwd`
- `flashattn-bwd`
- `mla`
- `unroll`
- `roll`
- `unprefetch`
- `fullstage`
- `storeCoalesce`

组合规则：

- 使用 `;` 连接，例如：`unprefetch;roll;fullstage`

冲突组合：

- `flashattn-fwd`、`flashattn-bwd`、`mla` 不能同组
- `unroll` 与 `roll` 不能同组

## 6. autotune 持久化

启用：

```bash
export TRITON_ENABLE_PERSISTENT_AUTOTUNE_CONFIGS=1
```

可选路径（默认 `$HOME/.triton/cache/configs`）：

```bash
export TRITON_AUTOTUNE_CONFIG_PATH=$USER_DEFINED_PERSISTENT_PATH
```

## 7. IR 获取与源码编译

获取编译后的 IR：

```python
src = triton.compiler.ASTSource(
    my_kernel,
    signature={"A": "*fp16", "B": "*fp16", "C": "*fp16", "M": "i32", "N": "i32"},
    constants={"BLOCK_M": 128, "BLOCK_N": 128},
)
compiled = triton.compile(src)
print(compiled.asm.keys())       # 以当前 backend 实际 keys 为准
print(compiled.asm.get("ttir"))  # Triton IR（高层：循环、内存访问）
print(compiled.asm.get("ttgir")) # Triton GPU IR（中层：thread/warp 映射）
for name, artifact in compiled.asm.items():
    print(name, type(artifact))
```

环境变量 dump：

```bash
export TRITON_CACHE_DIR=/tmp/triton_cache
# 生成文件以后端实际输出为准；先列目录和 compiled.asm.keys()，再读取存在的文件/key
```

缓存路径：以当前 `TRITON_CACHE_DIR` 和实际 dump 输出为准

## 8. 常用环境变量

关闭 shared memory swizzle：

```bash
export TRITON_DISABLE_SWIZZLE=1
```

该开关来自 V06 速查；本次验证未在当前 Triton Python 包源码找到该开关，使用前先在源码、编译日志或实验结果中确认生效。

恢复：

```bash
unset TRITON_DISABLE_SWIZZLE
```
