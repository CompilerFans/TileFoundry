# MACA Kernel Doctor

用于分析和优化 MetaX/XCORE1000 架构上的 MACA GPU 内核（kernel）的诊断工具。它可以检测性能反模式（anti-pattern）、计算占用率（occupancy），并提供优化建议。

![MACA Kernel Doctor analysis pipeline](docs/assets/image2-maca-kernel-doctor-pipeline.svg)

## 快速开始

```bash
# 最常用命令
maca-kt kernel.maca           # 分析源文件
maca-kt kernel.o              # 分析目标文件
maca-kt --static kernel.out   # 静态分析可执行文件
maca-kt --device              # 显示设备信息
```

## 功能特性

- **自动识别输入类型**：根据文件扩展名自动识别源文件（.maca/.cu）、对象文件（.o/.so）或可执行文件（.out）
- **简化的命令接口**：使用 `maca-kt` 命令直接分析文件，无需复杂的子命令
- **占用率计算（occupancy calculation）**：专为 XCORE1000 硬件定制的占用率计算器
- **12 条诊断规则**：覆盖寄存器压力、共享内存使用、block size 对齐、private memory、stack frame、访存宽度和小 kernel 等问题
- **内置 block size 建议**：在分析报告中自动提供优化建议
- **内置示例**：包含当前仓库中的一组可编译示例内核
- **GPU 设备查询（device query）**：支持通过 `macainfo`、`mx-smi` 和运行时 API 查询设备信息

## 项目定位与生态背景

公开资料中，MetaX 将 MXMACA/MACA 定位为面向曦云 GPU 的通用计算软件栈，并强调对 CUDA 生态迁移、深度学习框架和高性能计算工作负载的支持。社区资料也常以 CUDA-like 编程、`mxcc` 编译和 PyTorch/框架适配作为主要入口。

MACA Kernel Doctor 聚焦在更底层的 kernel 静态诊断：它读取 `mxcc --resource-usage` 或 ELF `.mc_fatbin` 中的 kernel 元数据，结合 XCORE1000 资源模型估算 occupancy，再把寄存器压力、共享内存、block size、private memory、stack frame 和访存宽度等问题整理成可执行建议。它不是 profiler 的替代品，而是适合在编译后或 CI 中快速发现明显 kernel 资源瓶颈的辅助工具。

参考信息：
- MetaX 官方平台介绍：<https://www.metax-tech.com/en/goods/platform.html?cid=4>
- MetaX-MACA/mcTVM：<https://github.com/MetaX-MACA/mcTVM>
- 本仓库可验证入口：`maca_kernel_doctor.py --help`、`lib/static_analyzer.py`、`lib/elf_parser.py`

## 维护注意事项

本项目当前主线是静态分析。`maca_kernel_doctor.py` 保持为兼容 CLI 入口，内部分析流程集中在 `_analyze_static()` 和报告输出辅助函数中。R008/R014 已区分证据来源：fatbin 中无法区分的 `private_memory_size` 只作为 R008 stack/spill 证据，避免同一字段重复报警；R014 仅用于明确的显式 private memory 证据。R013 依赖 `memory_access_widths`，普通 `.mc_fatbin` 路径可能没有该数据，报告会显示数据覆盖说明。

## 诊断规则详解

### 规则表格

| 规则 | 描述 | 阈值（**均为严重**） | 示例文件 |
|------|------|------------------|---------|
| R001 | MT 寄存器溢出（register spill） | MT > 64 | examples/01_register_spill.maca |
| R002 | ST 寄存器溢出 | ST > 32 | examples/01_register_spill.maca |
| R003 | 低占用率（low occupancy） | <50% / <25% | examples/02_low_occupancy_smem.maca |
| R004 | 共享内存过量（excessive shared memory） | >24KB / >32KB | examples/02_low_occupancy_smem.maca |
| R005 | Block size 未对齐（wavefront misalignment） | 非 64 的倍数 | examples/04_suboptimal_blocksize.maca |
| R006 | Block size 过小 | <64 | examples/04_suboptimal_blocksize.maca |
| R008 | Stack frame 分配（寄存器溢出） | 检测到编译器分配 stack frame | examples/01_register_spill.maca<br>examples/07_registers_private.maca |
| R009 | 缺少 `__launch_bounds__` | 未指定 `__launch_bounds__` | examples/01_register_spill.maca |
| R012 | 小内核延迟绑定（small kernel latency） | 计算量过小 | examples/05_tiny_kernel.maca |
| R013 | 访存指令宽度分析（memory access width analysis） | >70% 的访问 <64 位 | - |
| R014 | 显式 private 内存分配 | 检测到独立的 private memory 证据 | - |

> **说明**：寄存器溢出、stack frame 和明确的 private memory 使用都标记为 **CRITICAL 严重**，因为它们通常会落到全局内存并严重影响性能。

---

## 示例详细说明

### 01_register_spill.maca - 寄存器溢出 + Private memory

**问题分析**：
- 大量活跃变量导致高寄存器压力（98 MT + 108 ST）
- 函数调用 + 局部数组导致 528 bytes stack frame → 寄存器溢出到 private memory
- 缺少 `__launch_bounds__` 声明

**命令**：
```bash
maca-kt examples/01_register_spill.maca
```

**诊断提示**：
```
📊 分析摘要
  分析 1 个 kernel | 3 个严重 | 0 个警告 | 1 个提示

🚩 优先修复
  [1/1] _Z19registerSpillKernelPVfPVKfi 🔴🔴🔴 50%  R008,R001,R002 ← registers, Blocks:2

📝 详细信息
━━━ _Z19registerSpillKernelPVfPVKfi ━━━━━━━━━━━━━━━━━━━━━━━━
  文件: examples/01_register_spill.maca
  MT Regs: 98  ST Regs: 108  Shared: 0 B      MaxBlock: 512  限制因素: registers
  Private/Stack: 528 B

  资源使用分析:
    MT Regs: [███████████████░░░░░] 98/128
    ST Regs: [████████████████████] 108/64
    Shared:  [░░░░░░░░░░░░░░░░░░░░] 0KB/64KB
    Occupancy: [██████████░░░░░░░░░░] 50%

  🔴 R008 [严重] - Heavy stack frame usage (528 bytes/thread, 270336 bytes/block)
    修复: 编译器检测到大量 stack frame 分配: 528 bytes/thread, 270336 bytes/block。
    在 MXCC 中，stack frame 分配意味着寄存器溢出到全局内存，会严重影响性能。
    建议: 减少活跃变量数，使用 __launch_bounds__ 降低寄存器压力，或重构算法减少临时变量

  🔴 R001 [严重] - MT register count (98) very high
    修复: MT 寄存器数量 98 超过临界值 96，可能导致寄存器溢出。
    建议: 添加 __launch_bounds__(512, 2) 或拆分 kernel 减少活跃变量数

  🔴 R002 [严重] - ST register count (108) very high
    修复: ST 寄存器数量 108 超过临界值 48。建议: 减少地址计算复杂度或索引变量
```

**优化方案**：
1. 减少活跃变量数量，降低寄存器压力
2. 添加 `__launch_bounds__(BLOCK_SIZE, MAX_BLOCKS_PER_AP)` 指导编译器寄存器分配
3. 消除不必要的局部大数组分配

---

### 02_low_occupancy_smem.maca - 共享内存过量

**问题分析**：
- 每 block 使用 64KB 共享内存，每 AP 最多只能运行 1 个 block
- 占用率仅为 25%，硬件资源严重未充分利用

**命令**：
```bash
maca-kt examples/02_low_occupancy_smem.maca
```

**诊断提示**：
```
🔴 R004: Shared memory very large (64KB)
ℹ️ R009: No __launch_bounds__ specified
🚩 Occupancy: 25% | Limiting factor: shared_memory
```

**优化方案**：
1. 减少共享内存大小到 32KB 或更小
2. 重新设计算法，减少对共享内存的依赖
3. 使用寄存器或 L1 cache 替代部分共享内存

---

### 03_low_occupancy_regs.maca - 数学链导致的寄存器压力

**问题分析**：
- 使用 32KB 共享内存，每 AP 可运行 2 个 block
- 复杂的数学函数链（sin/cos/exp/log/sqrt）导致高寄存器使用
- 形成寄存器+共享内存复合瓶颈，占用率 50%

**命令**：
```bash
maca-kt examples/03_low_occupancy_regs.maca
```

**诊断提示**：
```
🟡 R004: Shared memory large (32KB)
ℹ️ R009: No __launch_bounds__ specified
🚩 Occupancy: 50% | Limiting factor: shared_memory
```

**优化方案**：
1. 使用 `__launch_bounds__(512, 2)` 优化寄存器分配
2. 合并数学运算，减少中间结果变量
3. 评估是否需要如此复杂的数学计算

---

### 04_suboptimal_blocksize.maca - 非波前对齐的 block size

**问题分析**：
- 使用 `__launch_bounds__(33)` 显式指定 block size 为 33
- 33 不是 wavefront 大小（64）的倍数
- 造成约 48% 的波前利用率浪费

**命令**：
```bash
maca-kt examples/04_suboptimal_blocksize.maca
```

**诊断提示**：
```
ℹ️ R005: Block size 33 is not a multiple of wavefront size 64
🟡 R006: Block size 33 is too small (<64)
🚩 Suggested: Use 64 or 128 as block size
```

**优化方案**：
1. 使用 64、128、256 等 64 的倍数
2. 重新设计算法以利用完整的波前
3. 使用 `__launch_bounds__(64)` 强制对齐

---

### 05_tiny_kernel.maca - 启动开销占主导的微型内核

**问题分析**：
- 每个线程仅执行单次乘法操作
- 计算时间 << 内核启动开销（10-50us）

**命令**：
```bash
maca-kt examples/05_tiny_kernel.maca
```

**诊断提示**：
```
ℹ️ R012 [提示] - Kernel is small (~32768 operations per AP)
  启动开销可能较显著

🚩 建议: 考虑与其他内核融合
```

**优化方案**：
1. 与其他小内核合并（kernel fusion）
2. 增加计算强度（例如添加更多迭代）
3. 使用批次处理减少内核启动次数

---

### 07_registers_private.maca - 寄存器溢出和私有内存使用

**问题分析**：
- 大量活跃变量导致寄存器溢出（register spilling）
- 使用大数组分配到私有内存（private memory）
- 函数调用导致 stack frame 使用

**命令**：
```bash
maca-kt examples/07_registers_private.maca
```

**诊断提示**：
```
  🔴 R008 [严重] - Stack frame detected (32 bytes/thread)
      修复: 编译器检测到 stack frame 分配: 32 bytes/thread。
      在 MXCC 中，stack frame 分配意味着寄存器溢出到全局内存，会影响性能。
      建议: 减少活跃变量数，使用 __launch_bounds__ 限制block大小以降低寄存器压力

  🔴 R001 [严重] - MT register count (77) is high, limiting occupancy
  🔴 R002 [严重] - ST register count (80) very high
```

**优化方案**：
1. 减少活跃变量数
2. 避免大数组分配到私有内存
3. 内联函数调用以消除 stack frame
4. 使用 `__launch_bounds__` 优化寄存器使用

---

## 优化流程示例

### 1. 分析源文件
```bash
# 自动编译并分析
maca-kt kernel.maca

# 获取详细报告
maca-kt kernel.maca --verbose
```

### 2. 获取 Block Size 建议
```bash
maca-kt kernel.o
```
Block size 建议自动包含在分析报告底部。示例输出：
```
  Block Size 建议
  ───────────────────────────────────────────────────────
  _Z19registerSpillKernelPVfPVKfi       → __launch_bounds__(64) = 56%
  _Z16lowOccRegsKernelPfPKfi            → __launch_bounds__(1024) = 100%
```

---

## 安装说明

克隆仓库并确保上述依赖可用：

```bash
git clone git@github.com:CompilerFans/maca_kernel_doctor.git
cd maca_kernel_doctor
```

安装 Python 依赖：

```bash
pip install -r requirements.txt
```

## 使用方法

### 基础用法

```bash
# 自动识别文件类型并分析
maca-kt kernel.maca           # 源文件分析（自动编译）
maca-kt kernel.o              # 对象文件静态分析
maca-kt --static kernel.out   # 可执行文件静态分析

# 显示帮助信息
maca-kt --help
```

### 源文件分析

```bash
# 源文件分析（自动识别 .maca 或 .cu）
maca-kt kernel.maca

# 显式指定源文件
maca-kt --src kernel.cu
```

### 编译模式

```bash
# 使用自定义编译命令（内部自动添加 --resource-usage）
maca-kt --compile "mxcc -O3 kernel.maca -o kernel.out"
```

### 高级选项

```bash
# kernel 名称模式匹配（支持通配符 * 和 ?）
maca-kt kernel.o --kernel "*Vector*"
maca-kt kernel.o --kernel "*register*" --kernel "*Math*"

# 指定 block size 用于占用率计算
maca-kt kernel.o --blocksize 256

# 详细输出
maca-kt kernel.o --verbose

# 仅显示摘要
maca-kt kernel.o --summary-only

# 禁用彩色输出
maca-kt kernel.o --no-color

# 生成汇编列表文件
maca-kt kernel.maca --asm

# 保存所有中间文件（IR、汇编等）
maca-kt kernel.maca --save-temps

# 仅生成设备代码（与 --asm 配合使用）
maca-kt kernel.maca --asm --device-only

# 汇编输出到标准输出流（与 --asm 配合使用）
maca-kt kernel.maca --asm --stdout
```

## 命令参考

| 命令 | 说明 | 示例 |
|------|------|------|
| `maca-kt <file>` | 自动识别并分析文件 | `maca-kt kernel.maca` |
| `maca-kt --src <file>` | 源文件分析 | `maca-kt --src kernel.cu` |
| `maca-kt --compile <cmd>` | 自定义编译命令 | `maca-kt --compile "mxcc -O3 k.maca"` |
| `maca-kt --static <file>` | 强制静态分析 | `maca-kt --static kernel.out` |
| `maca-kt --kernel <pattern>` | Kernel 名称过滤 | `maca-kt k.o --kernel "*Vector*"` |
| `maca-kt --blocksize <n>` | 指定 block size | `maca-kt k.o --blocksize 256` |
| `maca-kt --verbose` | 详细输出 | `maca-kt k.o --verbose` |
| `maca-kt --summary-only` | 仅显示摘要 | `maca-kt k.o --summary-only` |
| `maca-kt --no-color` | 禁用彩色 | `maca-kt k.o --no-color` |
| `maca-kt --compiler-diagnostics` | 保存编译器中间文件 | `maca-kt kernel.maca --compiler-diagnostics` |
| `maca-kt --asm` | 生成汇编列表文件 (mxcc -aop -S) | `maca-kt kernel.maca --asm` |
| `maca-kt --save-temps` | 保存所有中间文件 (mxcc -aop -save-temps) | `maca-kt kernel.maca --save-temps` |
| `maca-kt --device-only` | 仅生成设备代码（与 --asm 配合） | `maca-kt kernel.maca --asm --device-only` |
| `maca-kt --stdout` | 输出到标准输出流（与 --asm 配合） | `maca-kt kernel.maca --asm --stdout` |
| `maca-kt --device` | 显示设备信息 | `maca-kt --device` |

## 测试

运行完整的测试套件：

```bash
python -m pytest -q
```

调试单个规则或 CLI 路径时可运行：

```bash
python -m pytest tests/test_01_register_spill.py -v
python -m pytest tests/test_final_cmd.py -v
```

部分测试会在 MACA 工具链或可选样例缺失时 skip。修改示例内核后，先执行 `cd examples && make all` 重新生成 `.o/.out`。

## 项目结构

```
.
├── maca_kernel_doctor.py      # 主 CLI 入口
├── lib/                       # 核心分析模块
│   ├── elf_parser.py          # ELF / .mc_fatbin 解析器
│   ├── occupancy.py           # XCORE1000 占用率计算器
│   ├── static_analyzer.py     # 反模式检测规则
│   ├── report.py              # 彩色报告格式化
│   └── device_info.py         # macainfo / mx-smi 查询包装器
├── examples/                  # 示例内核
├── tests/                     # 测试文件
├── runtime/                   # GPU 查询辅助程序
└── skills/                    # 面向维护者的 agent skill 文档
```

## 许可证

MIT
