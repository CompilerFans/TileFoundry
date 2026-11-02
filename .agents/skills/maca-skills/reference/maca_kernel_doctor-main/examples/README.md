# MACA Kernel Doctor 示例

本目录包含用于验证静态分析规则的示例内核。

## 示例列表

| 文件 | 实际触发规则 | 描述 |
|------|-------------|------|
| 01_register_spill.maca | R001/R002(CRITICAL), R008(CRITICAL), R009(INFO) | 寄存器压力 + stack/private spill 证据 |
| 02_low_occupancy_smem.maca | R004(CRITICAL), R009(INFO) | 64KB共享内存占满AP限制 |
| 03_low_occupancy_regs.maca | R004(CRITICAL), R009(INFO) | 32KB共享内存50% occupancy |
| 04_suboptimal_blocksize.maca | R005(INFO), R006(WARN) | Block size=33非wavefront对齐 |
| 05_tiny_kernel.maca | R012(INFO) | 极小kernel启动开销检测 |
| 06_executable_app.maca | — | 可执行程序分析示例 |
| 07_registers_private.maca | R008/R001/R002, R012 | 高寄存器压力与正常vector kernel对比 |
| 08_registers_private_bad.maca | R008/R001/R002 | 坏kernel示例（用于对比） |
| 09_streg_pressure.maca | R001/R002, R008 | ST寄存器压力测试 |
| 10_register_sweep.maca | — | 寄存器占用率扫描（配合 sweep 目标） |
| 11_asm_output.maca | R012(INFO) | 汇编输出示例（--asm 选项） |
| 12_save_temps.maca | R012(INFO) | 中间文件保存示例（--save-temps 选项） |

注：使用 `--blocksize 33` 分析04示例才能触发R005/R006

## 使用方法

```bash
# 编译所有示例
make all

# 分析单个示例（.o文件）
python3 ../maca_kernel_doctor.py 01_register_spill.o

# 分析源文件（自动编译）
python3 ../maca_kernel_doctor.py 01_register_spill.maca

# 指定block size
python3 ../maca_kernel_doctor.py 04_suboptimal_blocksize.o --blocksize 33

# 详细输出
python3 ../maca_kernel_doctor.py 01_register_spill.o -v

# 生成汇编文件
python3 ../maca_kernel_doctor.py 11_asm_output.maca --asm

# 输出汇编到标准输出
python3 ../maca_kernel_doctor.py 11_asm_output.maca --asm --stdout

# 仅生成设备代码
python3 ../maca_kernel_doctor.py 11_asm_output.maca --asm --device-only

# 保存中间文件
python3 ../maca_kernel_doctor.py 12_save_temps.maca --save-temps
```

## 规则说明

| 规则 | 检测内容 | 阈值 | 级别 |
|------|----------|------|------|
| R001 | MT寄存器过高 | ≥64 | CRITICAL |
| R002 | ST寄存器过高 | ≥32 | CRITICAL |
| R003 | Occupancy过低 | <50% | WARN/CRITICAL |
| R004 | 共享内存过量 | ≥24KB | WARN/CRITICAL |
| R005 | Block size非wavefront对齐 | 非64倍数 | INFO |
| R006 | Block size过小 | <64 | WARN |
| R008 | Stack frame / spill 证据 | 检测到即报告 | CRITICAL |
| R009 | 缺少__launch_bounds__ | 启发式 | INFO |
| R012 | 小kernel启动开销 | <500K ops | INFO/WARN |
| R013 | 访存宽度分析 | 需要 memory_access_widths | WARN/CRITICAL |
| R014 | 显式 private memory | 需要独立 private 证据 | CRITICAL |
