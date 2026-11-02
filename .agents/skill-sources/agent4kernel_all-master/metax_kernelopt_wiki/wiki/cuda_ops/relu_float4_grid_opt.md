---
case_id: "20260522_relu_001"
operator: "relu"
family: "elementwise"
bottleneck: "memory_bottleneck"
dtype: "fp32"
layout: "contiguous"
shape: [1024, 16384, 1, 1]
num_elements: 16777216
strategy: "float4 vectorized access with full-coverage grid (no stride loop), block=512"
semantic_preserving: true
input_value_specialized: false
precision: true
runtime_ratio_best: 0.454
runtime_ratio_final: 0.455
tags:
  - maca
  - c500
  - elementwise
  - memory_bottleneck
  - vectorized
---

# ReLU float4 全网格优化案例

## 环境
- Device: MACA C500
- Container: jxie_test
- 测试入口: opt_test/19_ReLU_run
- 输入规模: N=1024, C=16384, H=1, W=1 (16.7M elements)

## 优化目标
对 ReLU elementwise float32 kernel 进行性能优化。

## Baseline (Round 0)
- 策略: float4 向量化 + grid-stride loop, block=512, grid=1664(16×104 SM)
- time_before: 0.227 ms
- time_after: 0.105 ms  
- runtime_ratio: 0.463

## 最优策略 (Round 7)
- 策略: float4 向量化 + 全覆盖网格 (无 stride loop), block=512, grid=8192
- time_before: 0.226 ms
- time_after: 0.103 ms
- runtime_ratio: 0.455
- Speedup: 2.20x

## 关键发现
1. 全覆盖网格(无stride loop)略优于带stride loop的有界网格(0.455 vs 0.463)
2. `__ldg` 在MACA cu-bridge交叉编译环境中host编译失败
3. block_size=512 优于 256 和 1024
4. 每个线程处理8元素(2×float4)因寄存器压力导致性能下降(0.671)
5. persistence kernel (104 blocks)性能不如全覆盖网格

## 被拒绝的变体
- __ldg只读缓存 (host编译失败)
- block_size=256, grid_size=3328 (0.462)
- 8元素/线程 (寄存器压力, 0.671)
- block_size=1024 (0.471)
- persistence 104 blocks (0.472)
- stride loop 1664 blocks (0.463, 基准)

## 适用条件
- 大连续float32 elementwise算子
- 元素总数能被vector_width整除时效果最佳
