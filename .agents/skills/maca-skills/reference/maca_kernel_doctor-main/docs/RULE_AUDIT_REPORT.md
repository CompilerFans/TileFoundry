# GPU Kernel 诊断规则审核报告

> 当前状态说明（2026-06-30）：当前实现为静态分析 CLI。R010/R011 不在 active rule list 中；R014 表示“显式 private memory 分配”，不再表示 warp divergence。fatbin 中无法区分来源的 `.private_memory_size` 会归一为 R008 stack/private spill 证据，避免 R008/R014 对同一字段重复报警。

## 一、当前实现状态总结

### 1.1 分析规则概览 (R001-R014，R010/R011 未启用)

| 规则ID | 检测内容 | 阈值 | 严重级别 | 状态 |
|--------|----------|------|----------|------|
| R001 | MT寄存器溢出 | WARN:64, CRITICAL:96 | ✓ | 完整实现 |
| R002 | ST寄存器溢出 | WARN:32, CRITICAL:48 | ✓ | 完整实现 |
| R003 | 低占用率 | WARN:50%, CRITICAL:25% | ✓ | 完整实现 |
| R004 | 共享内存过量 | WARN:24KB, CRITICAL:32KB | ✓ | 完整实现* |
| R005 | Block size非波前对齐 | 非64倍数 | INFO | 完整实现 |
| R006 | Block size过小 | <64 | WARN | 完整实现 |
| R008 | Stack frame / spill evidence | 检测到即报告 | CRITICAL | 完整实现* |
| R009 | 缺少__launch_bounds__ | 多条件检测 | INFO | 完整实现* |
| R010 | 寄存器压力结构分析 | - | - | 已移除 |
| R011 | Barrier密度分析 | - | - | 已移除 |
| R012 | 小kernel延迟绑定 | <50K:WARN, <500K:INFO | ✓ | 完整实现* |
| R013 | 访存指令宽度分析 | >50%小位宽:WARN, >70%:CRITICAL | ✓ | 完整实现* |
| R014 | 显式 private memory 分配 | 检测到独立 private 证据 | CRITICAL | 完整实现* |

* 已修复审核发现的问题或新增功能

### 1.2 KernelMeta数据结构

```python
__slots__ = (
    "name",                  # kernel名称
    "mtreg_count",           # MT寄存器数量 (per-thread)
    "streg_count",           # ST寄存器数量 (per-thread)
    "share_memory_size",     # 共享内存大小 (bytes)
    "max_block_size",        # 最大block size
    "kernarg_size_bytes",    # kernel参数大小
    "kernarg_align_bytes",   # kernel参数对齐
    "private_memory_size",   # 私有内存大小
    "stack_frame",           # 栈帧大小
    "static_max_warps_peu",  # 每PEU最大warps
    "barrier_count",         # barrier数量 (未填充)
    "instruction_count",     # 指令数 (未填充)
    "memory_access_widths",  # 访存宽度分布 (未填充)
    "compute_density",       # 计算密度 (未填充)
)
```

### 1.3 Occupancy计算模型

**XCORE1000硬件参数：**
- AP数量: 104
- PEU/AP: 4
- Wavefront大小: 64
- 最大Waves/AP: 32
- 最大线程/AP: 2048
- 寄存器/AP: 131072
- 共享内存/AP: 64KB

**计算逻辑：**
```python
active_blocks = min(
    by_registers,    # regs_per_ap / (threads * regs_per_thread)
    by_smem,         # smem_per_ap / smem_per_block
    by_waves,        # max_waves_per_ap / waves_per_block
    by_threads       # max_threads_per_ap / block_size
)
occupancy = active_blocks * waves_per_block / max_waves_per_ap
```

---

## 二、规则审核与问题分析

### 2.1 规则完备性评估

#### ✅ 已完整实现的核心规则

1. **R001/R002 寄存器溢出检测** - 有效
   - 阈值设置合理：64/96 (MT), 32/48 (ST)
   - 提供具体优化建议

2. **R003 低占用率检测** - 有效
   - 避免了与R004的重复报警
   - 识别limiting factor

3. **R004 共享内存过量检测** - 有效
   - 动态计算降低smem后的occupancy提升
   - 提供具体数值建议

   - 覆盖了对齐、过小、过大三种情况
   - 阈值符合XCORE1000规范

5. **R008 Stack frame检测** - 有效
   - 能检测local memory spill
   - 严重级别设置为CRITICAL合适

6. **R009 缺少__launch_bounds__** - 有效
   - 启发式检测，避免误报
   - 提供具体的建议值

#### ⚠️ 需要改进的规则

**R010/R011 已移除**
- R010 与 R001/R002 重叠，active rule list 不再包含它。
- R011 依赖的 barrier 数据源未固定，active rule list 不再包含它。

**R012 小kernel延迟绑定**
- 问题：使用寄存器数量估算计算量不准确
- `estimated_operations_per_thread = meta.mtreg_count * 4`
- 建议：需要更好的估算方法或运行时检测

**R013 访存指令宽度分析**
- 问题：KernelMeta.memory_access_widths未被填充
- 当前代码：`if not memory_access_widths: return None`
- 结果：永远不会触发
- 需要：从ELF/汇编中解析访存指令

### 2.2 缺失的检测规则

#### 高优先级缺失

1. **Warp Divergence检测（不在当前静态规则中）**
   - 检测条件分支导致的warp内线程分歧
   - 影响：严重的性能下降
   - 建议：需要源码控制流分析或运行时数据；当前不映射到 R014

2. **Memory Coalescing检测**
   - 检测全局内存访问的非合并模式
   - 影响：带宽利用率低
   - 建议：需要运行时分析或编译器反馈

3. **Bank Conflict检测**
   - 检测shared memory的bank冲突
   - 影响：shared memory带宽下降
   - 建议：分析shared memory访问模式

4. **Occupancy饱和检测**
   - 当前只检测低occupancy
   - 建议：检测occupancy达到100%但仍有限制因素的情况
   - 例如：shared memory=0但block数量已达上限

5. **Grid Size优化建议**
   - 当前只分析block size
   - 建议：分析grid size与AP数量的匹配度

#### 中优先级缺失

6. **L1/L2 Cache使用分析**
   - 建议使用L1 cache替代部分shared memory
   - 检测是否有效利用cache hierarchy

7. **Atomic操作密度检测**
   - 过多的原子操作影响性能
   - 需要从编译输出获取信息

8. **Kernel Launch Frequency检测**
   - 多次小kernel启动的开销
   - 建议kernel fusion

9. **Register Spilling到Global Memory检测**
   - 区分spilling到LDS还是Global
   - Global spilling性能影响更严重

10. **动态并行分析**
    - Device-side kernel launch
    - 嵌套并行的影响

---

## 三、历史优化建议

本节保留早期审计思路，当前实现状态以文档顶部说明和 `lib/static_analyzer.py` 为准。

### 3.1 代码层面改进

#### 修复R010与R001/R002的重叠

```python
# 方案1：移除R010，将功能合并到R001/R002
def check_mtreg_overflow(meta, occ):
    """R001: MT register analysis with structure"""
    total_regs = meta.mtreg_count + meta.streg_count
    
    # 先检查单独的MT/ST溢出
    if meta.mtreg_count >= _MTREG_CRITICAL:
        return Finding("R001", Severity.CRITICAL, ...)
    if meta.mtreg_count >= _MTREG_WARN:
        return Finding("R001", Severity.WARN, ...)
    
    # 再检查总寄存器压力
    if total_regs >= 128:
        return Finding("R001", Severity.CRITICAL, 
            f"Combined register pressure ({total_regs}) very high", ...)
```

#### 改进R012的计算量估算

```python
def check_small_kernel_latency(meta, occ):
    """R012: 改进的计算量估算"""
    block_size = occ["block_size"]
    active_blocks = occ["active_blocks_per_ap"]
    
    # 更好的估算方法：
    # 1. 基于kernel参数大小估算
    arg_size = meta.kernarg_size_bytes or 0
    # 2. 基于shared memory大小估算
    smem = meta.share_memory_size
    # 3. 基于寄存器使用估算活跃变量
    active_vars = (meta.mtreg_count + meta.streg_count) * 0.5
    
    # 综合估算计算复杂度
    compute_intensity = (
        active_vars * 10 +      # 每个活跃变量的操作数
        smem / 1024 * 5 +       # 共享内存访问
        arg_size / 4 * 2        # 参数处理
    )
    
    total_compute = block_size * active_blocks * compute_intensity
    ...
```

### 3.2 数据源扩展

#### 填充barrier_count和instruction_count

```python
# 在elf_parser.py中添加
def _parse_barrier_info_from_assembly(assembly_content):
    """从汇编代码中提取barrier信息"""
    barrier_count = assembly_content.count("bar.sync")
    barrier_count += assembly_content.count("__syncthreads")
    return barrier_count

def _parse_instruction_stats(assembly_content):
    """从汇编代码中统计指令信息"""
    lines = assembly_content.split('\n')
    instruction_count = 0
    memory_access_widths = {}
    
    for line in lines:
        # 统计指令数
        if _is_instruction_line(line):
            instruction_count += 1
        
        # 分析访存指令宽度
        width = _extract_memory_access_width(line)
        if width:
            memory_access_widths[width] = memory_access_widths.get(width, 0) + 1
    
    return instruction_count, memory_access_widths
```

### 3.3 新增规则建议

#### Warp Divergence风险检测（未采用为当前规则）

```python
def check_warp_divergence_risk(meta, occ):
    """检测潜在的warp divergence（历史方案，未进入active rule list）"""
    # 基于启发式分析：
    # 1. 检查是否有__syncthreads()在条件分支内
    # 2. 检查kernel参数中是否有控制分支的参数
    
    # 简单启发式：如果occupancy低且寄存器使用中等，可能是divergence
    if occ["occupancy_pct"] < 50 and meta.mtreg_count < 64:
        return Finding("RX", Severity.WARN,
            "Potential warp divergence - low occupancy without clear resource constraint",
            "建议: 检查条件分支是否导致warp内线程分歧")
    return None
```

#### R015: Grid Size优化建议

```python
def check_grid_size_optimization(meta, occ, hw=None):
    """R015: 分析grid size与设备匹配度"""
    if hw is None:
        hw = XCORE1000
    
    # 假设grid size信息可用（需要从调用者传入）
    # 如果grid_size < num_ap，可能未充分利用设备
    # 如果grid_size >> num_ap且kernel很小，可能启动开销高
    
    # 建议：grid_size应该是AP数的倍数
    ...
```

### 3.4 报告增强

#### 增加可视化元素

1. **Occupancy分布图**
   - 按限制因素分类显示
   - 显示各kernel的occupancy分布

2. **资源使用热力图**
   - MT/ST/SMEM三项资源使用率
   - 快速识别瓶颈

3. **优化优先级排序**
   - 基于性能影响估算
   - 自动推荐修复顺序

---

## 四、优先级排序建议

### P0 - 立即修复

1. **移除或合并R010**，避免与R001/R002重复
2. **修复R011/R013**，使其能真正触发或明确标记为"需要编译器支持"

### P1 - 短期改进

3. **改进R012的计算量估算方法**
4. ~~添加R014 Warp Divergence检测~~ — 当前 R014 已用于显式 private memory，warp divergence 不适合静态元数据规则
5. **增强R009的建议**，提供多个block size选项

### P2 - 中期规划

6. **从汇编代码提取barrier和指令统计** ✅ 已完成
7. ~~添加R015 Grid Size优化~~ — 需要运行时grid配置，不适合静态分析
8. ~~添加内存合并访问检测~~ — 需要运行时内存访问模式分析
9. ~~添加Bank Conflict风险检测~~ — 需要分析shared memory访问模式逻辑

### P3 - 长期规划（需要运行时支持）

10. **集成MCpti运行时分析** — 动态profiling
11. **支持动态并行分析** — 运行时嵌套kernel检测
12. **提供可视化报告** — UI增强
13. **自动代码修改建议** — 需要源代码分析

### 静态分析边界说明

**适合静态分析的内容（基于编译器元数据）：**
- 寄存器使用量（R001, R002）
- 共享内存大小（R004）
- Occupancy计算（R003）
- Private memory/stack frame（R008）
- __launch_bounds__检测（R009）
- 访存指令宽度统计（R013）— 需汇编解析

**不适合静态分析的内容（需要运行时/源码分析）：**
- Warp divergence（控制流分析）
- Memory coalescing（运行时访问模式）
- Bank conflict（源码访问逻辑分析）
- Grid size优化（需要运行时grid配置）
- 实际性能瓶颈（需profiling）

---

## 五、测试覆盖评估

### 当前测试状态

- 有5个内置示例kernel用于验证（`--examples`）
- 缺少针对每个规则的独立测试用例
- 缺少边界条件测试

### 建议增加的测试用例

1. **边界条件测试**
   - MT=64, 96 (阈值边界)
   - SMEM=32KB, 48KB, 64KB (阈值边界)
   - Block size=64, 128, 1024 (边界)

2. **规则独立测试**
   - 每个规则一个专门的测试kernel
   - 验证规则能正确触发

3. **误报测试**
   - 正常kernel不应产生CRITICAL/WARN
   - 验证R003与R004的不重复触发

---

## 六、总结

### 当前优势

1. 核心规则（R001-R009）实现完整有效
2. Occupancy计算模型准确
3. 报告格式清晰，建议具体
4. 健康度评分直观

### 主要问题（已解决）

1. R010与R001/R002重叠 — ✅ 已修复，R010 已移出 active rule list
2. R011/R013依赖的数据源缺失 — ✅ R011 已移除，R013 已标注数据覆盖说明
3. R012估算方法粗糙 — ✅ 已改进，加入kernarg参数估算
4. ~~缺少warp divergence检测~~ — 已明确静态分析边界，不作为当前规则报告

### 改进方向（已完成）

1. ✅ 合并重复规则，R010 已移出 active rule list
2. ✅ 添加汇编解析函数_extract_stats_from_assembly()
3. ✅ R014 收敛为显式 private memory 规则
4. ✅ 示例文件审核完成，README更新
5. 长期：运行时分析需要集成mcProfiler等工具

---

## 七、审核问题修复记录 (2026-04-30)

### 已修复问题

| 问题ID | 描述 | 修复方案 | 状态 |
|--------|------|----------|------|
| Bug1 | R010与R001/R002重叠 | 移出 active rule list | ✅ 已修复 |
| Bug2 | R008/R014对同一private_memory证据重复报警 | parser记录证据来源，ambiguous fatbin证据只报R008 | ✅ 已修复 |
| Bug3 | R001建议值硬编码__launch_bounds__(256, 4) | 动态计算基于实际occupancy | ✅ 已修复 |
| Bug4 | R004阈值48KB偏高 | 调整为24KB(WARN), 32KB(CRITICAL) | ✅ 已修复 |
| Bug5 | R012阈值10K/100K可能过小 | 调整为50K(WARN), 500K(INFO) | ✅ 已修复 |
| Bug6 | limiting_factor检测可能在多约束相近时误导 | 增加多约束检测和优先级选择 | ✅ 已修复 |
| Bug7 | R009启发式可能不准确 | 增加occupancy<75%且registers限制条件 | ✅ 已修复 |
| 增强 | 报告未标注数据缺失的规则 | 添加数据覆盖说明章节 | ✅ 已实现 |

### 代码变更摘要

**lib/static_analyzer.py:**
- R001: 动态计算 __launch_bounds__ 建议
- R004: 调整阈值 (24KB/32KB)
- R008/R014: 区分 stack/private 证据来源
- R009: 增强启发式检测
- R012: 调整阈值 (50K/500K)

**lib/occupancy.py:**
- calc_max_active_blocks: 改进limiting_factor选择逻辑

**lib/report.py:**
- 新增 format_data_coverage_note() 函数
- format_full_report_new: 添加数据覆盖说明章节

### P1改进记录 (2026-05-01)

| 改进项 | 描述 | 状态 |
|--------|------|------|
| R012计算量估算改进 | 加入kernarg_size_bytes和arg_ops估算 | ✅ 已完成 |
| R014 显式private memory检测 | 仅在存在独立private证据时触发，避免与R008重复 | ✅ 已完成 |
| R009增强建议 | 调用suggest_block_size()提供多个block size选项 | ✅ 已完成 |
| 汇编代码分析 | 新增_extract_stats_from_assembly()提取barrier/指令/访存宽度 | ✅ 已完成 |

**lib/static_analyzer.py:**
- R009: 增强建议，包含多个block size选项
- R012: 改进计算量估算（加入kernarg参数）
- R014: 显式 private memory 检测

**lib/elf_parser.py:**
- 新增 _extract_stats_from_assembly(): 从汇编提取barrier_count、instruction_count、memory_access_widths
- 新增 _extract_memory_access_width(): 从汇编指令提取访存宽度
- analyze_source_with_compiler_diagnostics: 自动调用汇编分析填充KernelMeta

### 示例审核记录 (2026-05-01)

| 示例 | 实际触发规则 | 状态 |
|------|-------------|------|
| 01 | R008(CRITICAL), R001(CRITICAL), R002(CRITICAL), R009(INFO) | ✅ 匹配 |
| 02 | R004(CRITICAL), R012(WARN), R009(INFO) | ✅ 匹配 |
| 03 | R004(CRITICAL), R009(INFO), R012(INFO) | ✅ 匹配 |
| 04 | R005(INFO), R006(WARN)（需--blocksize 33） | ✅ 匹配 |
| 05 | R012(INFO) | ✅ 匹配 |
| 06 | R009(INFO), R012(INFO) | ✅ 匹配 |
| 09 | R004(CRITICAL), R012(WARN), R009(INFO) | ✅ 匹配 |
| 10 | R008/R001/R002(坏kernel), R012(小vector kernel) | ✅ 匹配 |

---

*审核日期: 2026-04-30*
*修复日期: 2026-04-30*
*P1改进日期: 2026-05-01*
*示例审核日期: 2026-05-01*
