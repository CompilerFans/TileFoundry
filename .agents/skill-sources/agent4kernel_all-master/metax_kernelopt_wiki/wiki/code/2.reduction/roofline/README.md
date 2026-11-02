# 基于实测性能绘制屋檐模型

本演示使用microbenchmark测试真实GPU上的显存带宽和计算性能，绘制屋檐模型。然后可视化地分析Reduction的性能瓶颈。

## 使用方法

0. 记录Reduction的测试性能

1. 编译并运行microbenchmark，测试真实GPU上的显存带宽和FP32 vector计算性能。
```bash
cd dram_bandwidth
make
./dram_bandwidth.x 

cd float_maxflops
make
./float_maxflops.x 
```
NVIDIA A100上的输出
```
$ ./dram_bandwidth.x 
BlockNum, ThreadsPerBlock: 108, 512
Memory Footprint = 216.000000 (MB)
32-bit Global BW = 1326.650879 (GB/s)
BlockNum, ThreadsPerBlock: 108, 512
Memory Footprint = 432.000000 (MB)
64-bit Global BW = 1454.741455 (GB/s)
BlockNum, ThreadsPerBlock: 108, 512
Memory Footprint = 864.000000 (MB)
128-bit Global BW = 1574.160400 (GB/s)

$ ./float_maxflops.x 
FLOP per SM = 123.451347 (flop/clk/SM)
Total Flops = 18.799172 TFLOPS
```
2. 绘制屋檐模型
基于第一步的测试结果，修改python/roofline.py中的数据，绘制屋檐模型。
```bash
cd python
# 修改roofline.py中的6~8行的数据
python3 roofline.py
``` 

3. 打开picture目录下的.png文件，查看reduction kernel的屋檐模型。

注意：roofline.py中的数据是在Nvidia A100上测试的。课堂上需要修改roofline.py中的数据。
