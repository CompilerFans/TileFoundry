# MACA Kernel Doctor 技术分享大纲

## 分享目标
面向 kernel 开发者、性能优化同学和做 CI 质量门禁的同事，说明 `MACA Kernel Doctor` 为什么存在、能解决什么问题、以及它如何把编译后的资源信息变成可执行的优化顺序。

## 核心叙事
主线不是“工具功能介绍”，而是“开发者行为变化”：没有工具时，排查常靠猜测和反复 profiling；有工具后，先看静态证据、再按严重度排序、最后定向修复并回归验证。

## 建议结构

1. **封面与一句话目标**
   - 说明这是一个面向 MetaX / XCORE1000 的静态诊断工具。
   - 给出一句话：编译后快速找出 kernel 资源瓶颈。

2. **背景、动机与痛点**
   - 背景：寄存器、shared memory、block size、stack/private 都会影响 occupancy。
   - 动机：减少 trial-and-error，降低性能排查成本。
   - 痛点：反馈慢、证据散、容易误判方向。
   - 配图建议：`docs/assets/image5-maca-kernel-doctor-objectives.svg`

3. **有工具 vs 没有工具的行为对比**
   - 没有工具：先猜瓶颈，再跑 profiler，再回头修。
   - 有工具：先看摘要和规则排序，再做定向优化。
   - 配图建议：`docs/assets/image3-maca-kernel-doctor-before-after.svg`

4. **工具触点与原理**
   - 介入点：编译后、优化前、CI 回归时。
   - 数据链路：输入识别 -> 元数据解析 -> occupancy 计算 -> 规则诊断 -> 报告输出。
   - 配图建议：`docs/assets/image4-maca-kernel-doctor-touchpoints.svg` 和 `docs/assets/image2-maca-kernel-doctor-pipeline.svg`

5. **作用**
   - 快速筛查最值得先改的 kernel。
   - 给出优先级和 block size 建议。
   - 做回归守门，减少性能退化漏检。

6. **使用方式**
   - 常用命令：`maca-kt <kernel.maca>`、`maca-kt <kernel.o>`、`maca-kt --static <kernel.out>`。
   - 建议流程：先 `--summary-only`，再看详细规则，必要时补 `--compiler-diagnostics`。

7. **规则体系**
   - R001/R002：寄存器压力。
   - R003/R004：occupancy 与 shared memory。
   - R008/R014：区分 stack/spill 与显式 private memory 证据。
   - R013：依赖 `memory_access_widths`，需要有数据覆盖说明。

8. **典型例子**
   - `01_register_spill`: R001/R002/R008，说明 spill 与寄存器压力如何一起出现。
   - `02_low_occupancy_smem` / `04_suboptimal_blocksize`: 说明资源瓶颈和 block size 问题。
   - `07_registers_private`: 对比坏 kernel 与较轻量 kernel，帮助建立判断框架。

9. **实战经验**
   - 先找瓶颈类，再找证据，再找改法。
   - 不要只盯 occupancy 数字。
   - R008 / R014 / R013 必须结合数据来源看。

10. **总结**
    - 这个工具的价值是把“慢”拆成可操作的诊断项。
    - 它不是 profiler 的替代品，而是更早的决策前置层。
