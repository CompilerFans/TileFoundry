# 使用说明

测试不同的SGEMM在不同的矩阵大小、不同优化策略下的性能，并与CUBLAS做对比。
输入和输出矩阵都是row-major。

## 使用步骤

1. 修改`Makefile`中的`KERNEL ?= sgemm_x_cublas`到对应的kernel。支持的Kernel列表如下：

sgemm_x_cublas           : cublas中的sgemm
sgemm_0_naive            : 最简单的三重循环实现
sgemm_1_shared_memory    ： 使用shared memory做tiling优化。本文件及之后的代码，可以修改TM和TN的值来测试不同的分块对性能的影响
sgemm_2_joint_tiling     ： 使用shared memory和warp和tiling
sgemm_3_loop_interchange ： 使用shared memory和warp和tiling和loop interchange
sgemm_4_double_buffer    ： 使用double buffer

2. 编译，可以后的可执行文件位于`bin/$(KERNEL).x`

   ```shell
   make
   ```

3. 运行

   ```shell
   make run
   ```

4. 生成kernel在不同的矩阵大小下的性能，并保存结果到`output/$(KERNEL).csv`文件

   ```shell
   make output
   ```

5. 根据output_$(EXE).csv文件生成性能曲线

   ```shell
   make plot
   ```

6. 使用nsight-compute分析kernel，并保存结果到`ncu/$(KERNEL).ncu-rep`文件

   ```shell
   make ncu_section
   ```

7. 使用nsight-compute分析kernel，抓取Makefile中ncu_metrics指定的metrics

   ```shell
   make ncu_metrics
   ```

## 比较所有kernel的性能
使用run_all.sh执行所有的测试用例，并将结果保存到`output/$(KERNEL).csv`文件。
   该脚本还将嗲用使用plot.py生成性能曲线COMPARE_ALL.png

   ```shell
   ./run_all.sh
   ```