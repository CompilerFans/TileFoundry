---
name: maca-mxcc-options
description: "Use when a documented mxcc flag's meaning, valid values, precision/resource/runtime side effects, or tuning risk needs lookup, including -O3, --use-fast-math, --maxrregcount, --default-stream, -fgpu-rdc, -mllvm, or -resource-usage."
---

# MXMACA 编译器优化选项指南

版本：v1.1（2026-06-29）

本技能覆盖 mxcc 编译器的已文档化优化选项，帮助开发者在编译速度、数值精度和运行性能之间做出可验证权衡。本技能只解释 flag 本身；完整编译/设备链接流程转 `maca-mxcc-compiler-guide`，默认流串行化或 overlap 调优转 `maca-runtime-optimization`。结论优先回到 `maca-mxcc-compiler-guide` 的 V05 提取文本；当前环境可用性可用 `mxcc --help` 复核。

## 本技能覆盖范围

- 优化级别：`-O` / `-O3`
- 数值精度：`--use-fast-math`、`--ftz`、`--prec-div`、`--prec-sqrt`、`--fmad`
- 资源限制：`--maxrregcount`、`--maxsregcount`
- 流控制：`--default-stream`
- 调试：`-g`、`-device-debug`、`-lineinfo`
- 设备链接：`-fgpu-rdc`
- LLVM 透传：`-mllvm <value>`（只说明转发机制；具体后端子选项必须先用当前 `mxcc --help` 或 SDK 文档验证）
- 资源查看：`-resource-usage`

## 本技能不覆盖

- Builtin 函数 → `maca-mxcc-builtins`
- 编译流程 → `maca-mxcc-compiler-guide`
- C++ 编程 → `maca-cpp-programming`

---

## 1. 优化级别

### `-O` / `-O3`

```bash
mxcc -O3 kernel.maca -o kernel
```

| 选项 | 说明 |
|:-----|:-----|
| `-O3` | 最高优化（默认） |

**建议**：生产环境通常从 `-O3` 建立基线；其他优化级别是否可用以当前 SDK / `mxcc --help` 为准。性能结论必须来自同一计时口径下的 benchmark。

---

## 2. 数值精度控制

### 2.1 `--use-fast-math`

```bash
mxcc -O3 --use-fast-math kernel.maca -o kernel
```

等价于同时启用：
- `--ftz=true`（flush-to-zero）
- `--prec-div=false`（低精度除法）
- `--prec-sqrt=false`（低精度平方根）
- `--fmad=true`（浮点乘加收缩）

**适用场景**：
- 深度学习推理（对精度不敏感）
- 图形渲染
- 科学计算中精度要求不高的场景

**不适用场景**：
- 金融计算
- 需要 IEEE 754 严格合规的场景
- 调试阶段（会掩盖精度问题）

### 2.2 `--ftz {true|false}`

```bash
mxcc -O3 --ftz=true kernel.maca -o kernel
```

控制非规格化数（denormalized numbers）处理：
- `true`：非规格化数刷新为零（更快，但损失精度）
- `false`：保留非规格化数（默认，更精确）

**性能影响**：`--ftz=true` 可能减少非规格化数处理开销，但是否有收益必须用目标 kernel 的 benchmark 证明。

### 2.3 `--prec-div {true|false}`

```bash
mxcc -O3 --prec-div=false kernel.maca -o kernel
```

控制单精度除法精度：
- `true`：IEEE 754 兼容（默认）
- `false`：低精度但更快

### 2.4 `--prec-sqrt {true|false}`

```bash
mxcc -O3 --prec-sqrt=false kernel.maca -o kernel
```

控制单精度平方根精度：
- `true`：IEEE 754 兼容（默认）
- `false`：低精度但更快

### 2.5 `--fmad {true|false}`

```bash
mxcc -O3 --fmad=true kernel.maca -o kernel
```

控制浮点乘加收缩（FMA）：
- `true`：允许 `a * b + c` 合并为单条 FMA 指令（更快，但可能影响精度）
- `false`：分别执行乘法和加法

**注意**：FMA 收缩可能改变舍入行为，影响数值可重复性。

---

## 3. 资源限制

### 3.1 `--maxrregcount N`

```bash
mxcc -O3 --maxrregcount=64 kernel.maca -o kernel
```

限制 GPU 函数最大寄存器使用量：
- 减少寄存器 → 更多 block 并发 → 更高 occupancy
- 但可能触发 register spill → 额外 private/local memory spill 访问，通常会增加访存压力

**选择策略**：
- 先不设限制，观察实际使用量
- 如果 occupancy 受寄存器限制，逐步减少
- 最优值取决于具体 kernel，需要 benchmark

### 3.2 `--maxsregcount N`

```bash
mxcc -O3 --maxsregcount=32 kernel.maca -o kernel
```

限制 GPU 函数最大共享寄存器使用量。

---

## 4. 流控制

### `--default-stream`

```bash
mxcc -O3 --default-stream=per-thread kernel.maca -o kernel
```

| 值 | 说明 |
|:---|:-----|
| `legacy` | 默认流，所有操作隐式同步（默认） |
| `null` | 空流 |
| `per-thread` | 每线程独立流，减少隐式同步 |

**建议**：怀疑默认流隐式同步时再比较 `legacy` / `per-thread`；端到端收益需要用 stream/event 时间线证明。

---

## 5. 调试选项

### 5.1 `-g`

```bash
mxcc -g kernel.maca -o kernel
```

生成调试信息；设备侧和 host 侧调试能力以当前 `mxcc --help` / 文档为准。

### 5.2 `-device-debug`

```bash
mxcc -g -device-debug kernel.maca -o kernel
```

启用设备端调试支持（更详细的调试信息，但性能下降）。

### 5.3 `-lineinfo`

```bash
mxcc -O3 -lineinfo kernel.maca -o kernel
```

生成行号信息，支持 profiling 工具关联源码。它通常比 `-g` 更适合性能分析，但仍要用同口径 benchmark 确认不会改变目标场景表现。

**建议**：性能分析时使用 `-lineinfo`，不需要 `-g`。

---

## 6. 设备链接

### `-fgpu-rdc`

```bash
mxcc -fgpu-rdc -c kernel1.maca -o kernel1.o
mxcc -fgpu-rdc -c kernel2.maca -o kernel2.o
mxcc -fgpu-rdc --maca-link kernel1.o kernel2.o -o kernel
```

启用可重定位设备代码（Relocatable Device Code）：
- 跨编译单元的设备函数调用
- 设备全局变量共享
- 增加编译时间和二进制大小

**何时需要**：
- 多文件编译且有跨文件设备函数调用
- 使用设备全局变量

---

## 7. 高级编译选项

### 7.1 LLVM 透传选项（`-mllvm`）

`-mllvm <value>` 会把参数转发给 LLVM option processing。V05 文档和当前 `mxcc --help` 只证明存在这个转发入口，不能证明任意子选项都可用或安全。

使用规则：

- 只有在当前 SDK 文档、`mxcc --help`、或编译器实际接受该子选项时，才给出具体 `-mllvm` 子选项。
- 不要把未验证的后端开关写成通用最佳实践。
- 每次修改后都要保存编译命令、资源报告和性能计时，确认收益超过波动范围。

### 7.2 资源查看

```bash
mxcc -O3 -resource-usage kernel.maca -o kernel
```

`-resource-usage` 可显示 GPU 代码的 registers / memory 等资源使用情况。资源数据只能说明风险或约束，不能单独证明性能提升。

---

## 8. 最佳实践

### 8.1 开发阶段

```bash
mxcc -g -lineinfo kernel.maca -o kernel
```

### 8.2 性能分析

```bash
mxcc -O3 -lineinfo kernel.maca -o kernel
```

### 8.3 生产部署

```bash
mxcc -O3 kernel.maca -o kernel
```

若启用 `--use-fast-math`，必须同时做精度回归和性能对比。

### 8.4 需要精度保证

```bash
mxcc -O3 --fmad=false --prec-div=true --prec-sqrt=true kernel.maca -o kernel
```

---

## 9. 选项冲突与注意事项

| 选项组合 | 影响 |
|:---------|:-----|
| `-g` + `-O3` | 调试信息可能不完整 |
| `--use-fast-math` + `--prec-div=true` | `--use-fast-math` 会覆盖 `--prec-div` |
| `--maxrregcount` 太小 | 寄存器 spill，性能下降 |
| `--maxrregcount` 太大 | occupancy 低，并发不足 |
| `-fgpu-rdc` 不需要时 | 增加编译时间和二进制大小 |
| 未验证的 `-mllvm` 子选项 | 当前 SDK 可能不接受，或接受后语义不稳定 |

---

## 相关技能

| 场景 | 转到 |
|:-----|:-----|
| Builtin 函数 | `maca-mxcc-builtins` |
| 编译流程 | `maca-mxcc-compiler-guide` |
| 性能分析 | `maca-kernel-profiling` |
| Kernel 优化 | `maca-kernel-optimization` |
| 寄存器压力诊断 | `maca-kernel-doctor` |
