---
name: maca-cu-bridge-porting
description: "Use when porting CUDA source trees or build systems to MXMACA with cu-bridge/cucc, especially to choose between single-file, Makefile, CMake, or PTX migration paths, set CUDA_PATH and CUCC_PATH correctly, or identify migration blockers such as warpSize hard-coding or inline PTX."
---

# MACA cu-bridge Porting Guide

版本：v1.0（2026-03-14）

本技能面向 **CUDA 项目迁移到 MXMACA**，是 `maca-kernel-dev-and-opt` 工作流的迁移入口卫星。它负责把“已有 CUDA 代码怎样最快迁过来”拆成可执行路径：单文件、Makefile、CMake、含 PTX 内联汇编四类；迁移后进入 kernel 开发、性能归因或优化闭环时交回 `maca-kernel-dev-and-opt` 编排。

这不是 C++ 语法总指南，也不是 mxcc 选项总手册。

本仓库当前安装分发默认依赖本 skill 自带的精炼参考：

- `references/cu-bridge-build-notes.md`
- `references/cu-bridge-cmake-entry2-notes.md`

如果需要查看更完整的本地补充资料，可再读当前仓库存在的整理文档：

- `reference/cu-bridge-docs/cu-bridge总文档.md`
- `reference/cu-bridge-docs/CUCC_CMAKE_ENTRY=2 使用.md`

## 1. 先判断项目是否适合直接走 cu-bridge

优先适合：

- 主要使用 CUDA Runtime API / Driver API，目标是先完成可编译、可运行迁移。
- 工程已有 `.cu` 源码，且构建方式是单文件、Makefile 或 CMake。
- 需要尽快借助 `cucc`、`make_maca`、`cmake_maca` 建立第一版 MXMACA 构建链。

不应在这里深挖：

- kernel 语义、执行空间限定符、原子、cooperative groups 细节
  转到 `maca-cpp-programming`
- 编译选项、设备链接、CMake 规则、`mxcc` 选项
  转到 `maca-mxcc-compiler-guide`
- Runtime API 行为差异、流/事件/内存管理语义
  转到 `maca-runtime-api`
- 已经能跑，但性能差
  交回 `maca-kernel-dev-and-opt`，由主流程调用 `maca-kernel-profiling` 并决定是否进入 `maca-kernel-optimization`

## 2. 迁移前最先排雷

这几项优先级最高，应在给迁移建议前先问清：

### 2.1 wave32 -> wave64 返回值与变量类型检查

不要只把 `warpSize=32`、`lane<32` 或 `0xffffffff` 这类显式常量改掉；还要检查代码里是否存在“基于 wave32 的 builtin 返回值被 32-bit 变量承载”的旧逻辑。

高风险模式：

- `unsigned int mask = __activemask();`
- 自定义 wrapper / helper 把 `__activemask`、`__match_any_sync`、`__match_all_sync` 的结果定义成 `unsigned`、`uint32_t` 或 `int`；`__ballot_sync` 的签名以当前 MXMACA C++ 文档/头文件为准，不能盲目升级
- 结构体字段、缓存数组、去重 bitmask、peer mask 仍然用 32-bit 保存 wave 内线程集合
- mask 扩大后，后续位操作仍在用 `__popc`、`__ffs`、`__brev`、`1u << lane` 这类 32-bit 写法

迁移原则：

- 优先与 MXMACA builtin 的实际签名保持一致；至少保证 mask、返回值、中间变量和包装函数返回类型能承载 64-bit。
- `__activemask()` 返回 64 位 active mask；`__match_any_sync` / `__match_all_sync` 也应按 64-bit mask 处理。
- `__ballot_sync` 在当前打包的 C++ V03 Markdown 中仍列为 `unsigned` 返回；迁移 ballot wrapper 时先核对当前文档/头文件，不要把 activemask/match 的 64-bit 规则机械套到 ballot 上。
- 如果项目里存在返回 32-bit mask 的旧 wrapper，要按实际 builtin 签名和 wave64 语义重写，而不是只在调用点强转。
- 当 mask 变量升级到 64-bit 后，配套把位运算升级为 `__popcll`、`__ffsll`、`__brevll`、`1ULL << lane` 或等效 64-bit 写法。
- 不要只把 `0xffffffff` 改成 `0xffffffffffffffffUL`；如果承载变量、helper 返回类型、bitset 宽度没改，逻辑仍然会错。

最小排查片段：

```cpp
unsigned int mask = __activemask();
unsigned int peers = __match_any_sync(mask, key);
int leader = __ffs(peers) - 1;
int count = __popc(peers);
```

迁移后至少应变成“64-bit mask + 64-bit 位操作”这一类写法：

```cpp
unsigned long mask = __activemask();
unsigned long peers = __match_any_sync(mask, key);
int leader = __ffsll((long long)peers) - 1;
int count = __popcll((long long)peers);
```

代码级快速排查命令：

```bash
rg -n "warpSize|0xffffffff|0xffffffffffffffffUL|__activemask|__match_any_sync|__match_all_sync|__popc|__ffs|uint32_t|unsigned int" <your-project>
```

如果命中的是自定义 `WarpMask` / `lane_mask_t` / wrapper 返回类型，不要只改调用点；要把 typedef、函数返回值、结构体字段和后续位操作一起提升到 64-bit。

- 是否存在 warpSize 硬编码为 32 的逻辑。
- 是否使用 `__shfl_sync`、vote、reduce 等 wave / warp 原语，并默认 mask 只有 32 bit。
- 是否存在把 match / activemask 结果存进 `unsigned`、`uint32_t`、`int` 的逻辑；ballot 单独按当前签名核对。
- 是否存在基于 `__popc`、`__ffs`、`__brev`、32-bit shift 的 wave mask 后处理逻辑。
- kernel launch 是否写成带空格的 `<<< >>>` 变体；MXMACA 语法必须写成严格的 `<<<>>>`。
- 是否包含 NV PTX 内联汇编；若有，先判断是否需要 `ptx2cpp`。
- 是否包含一般 `asm inline`；这类通常不能指望自动迁移。
- 是否依赖观察到的隐式清零或未初始化内存内容；MXMACA 侧需要显式确认大块 global memory 的清零策略。
- 工程里是否已经有人手工替换过 CUDA 头文件、宏或 API；这类局部适配要先清掉，避免与 cu-bridge 冲突。

## 3. 迁移路径选择

### 3.1 单文件

适合没有 Makefile / CMakeLists 的最小程序：

```bash
export MACA_PATH=/opt/maca
export CUCC_PATH=$MACA_PATH/tools/cu-bridge
export CUDA_PATH=$MACA_PATH/tools/cu-bridge
export PATH=$PATH:${CUCC_PATH}/tools:${CUCC_PATH}/bin
export LIBRARY_PATH=${CUCC_PATH}/lib:$LIBRARY_PATH

cucc -o my_program my_program.cu
```

### 3.2 Makefile 工程

优先路径：

```bash
export MACA_PATH=/opt/maca
export CUCC_PATH=$MACA_PATH/tools/cu-bridge
export CUDA_PATH=$MACA_PATH/tools/cu-bridge
export PATH=$PATH:${CUCC_PATH}/tools:${CUCC_PATH}/bin
export LIBRARY_PATH=${CUCC_PATH}/lib:$LIBRARY_PATH

make_maca
```

### 3.3 CMake 工程

优先路径：

```bash
export MACA_PATH=/opt/maca
export CUCC_PATH=$MACA_PATH/tools/cu-bridge
export CUDA_PATH=$MACA_PATH/tools/cu-bridge
export PATH=$PATH:${CUCC_PATH}/tools:${CUCC_PATH}/bin
export LIBRARY_PATH=${CUCC_PATH}/lib:$LIBRARY_PATH
export CUCC_CMAKE_ENTRY=2

cmake_maca ..
make_maca
```

如果你走的是较新的 `CUCC_CMAKE_ENTRY=2` 路线，要明确这是一条“更方便但限制更多”的 CMake 入口。

### 3.3.1 CMake 两条路径怎么选

- 如果 `cmake_maca` 在 `CUCC_CMAKE_ENTRY=2` 下工作正常，可继续使用这一入口。
- 如果 `CUCC_CMAKE_ENTRY=2` 场景下报错，优先回退到老路径：安装 CUDA toolkit，去除环境变量 `CUCC_CMAKE_ENTRY=2`，再按传统 `cmake_maca` / `make_maca` 排查。
- 对 CMake 工程，很多时候要先把 `CUDA_PATH` 指到真实 CUDA toolkit，并用 `which nvcc` 确认当前 `nvcc` 真的是 CUDA toolkit 的编译器。
- `cmake --build` 在 cu-bridge 场景里不一定是最佳入口；优先切换到对应的 `make` 命令。
- `ninja 支持有限`，如果可以切换，优先转成 make。

### 3.3.2 `CUCC_CMAKE_ENTRY=2` 已知限制

- 不支持使用 `nvcc` 的 `try_compile` CMake 语句。
- CMake 阶段如果依赖 `nvcc` 去编译探测程序、判断当前设备能力或特性，这类结果对 MACA 侧通常没有参考意义，也可能直接失败。
- 如果工程用 `-DCMAKE_CXX_COMPILER=compiler_wrapper` 这类自定义 wrapper 方式包裹编译器，`cmake_maca` 目前不保证支持。
- 如果 `CMakeLists.txt` 把 `nvcc` 的绝对路径硬编码进 make 阶段，可考虑显式指定临时目录中的 `nvcc`：

```bash
export CUBRIDGE_HOME=/path/to/temp
cmake_maca -DCMAKE_CUDA_COMPILER=${CUBRIDGE_HOME}/cu-bridge/CUDA_DIR/bin/nvcc ..
```

### 3.4 含 PTX 内联汇编

先处理 PTX，再继续迁移：

```bash
mv inlinePTX.cu inlinePTX.cu.bak
which ptx2cpp
ptx2cpp inlinePTX.cu.bak inlinePTX.cu
```

注意：

- `ptx2cpp` 只能覆盖一部分模式，矩阵相关 PTX 指令仍可能需要人工改写。
- 做完 `ptx2cpp` 后，还要重新检查 `warpSize` / 预期输出是否仍基于 32 线程假设。

### 3.5 PyTorch / extension 构建入口

如果目标不是普通 CUDA 工程，而是 PyTorch 源码编译、wheel 构建或 `torch.utils.cpp_extension` 扩展编译，优先按这一条判断：

- PyTorch 场景先看 `mcPytorch` 文档和现有 wheel 能否满足需求，不要默认从官方 PyTorch 全量源码移植。
- 官方 PyTorch 源码级移植需要额外框架资料；本技能只提供 cu-bridge 构建和 CUDA 语义迁移检查点。
- DispatchKey、`USE_MACA`、`cpp_extension.py` 等路线必须以目标框架资料和实际源码为准，本仓库不把它们写成默认推荐。

PyTorch 场景下最常见的额外修改点：

- 在构建系统中补 `USE_MACA` 宏，而不是只停留在 `USE_CUDA`。
- 重新检查 `warpSize` 相关封装与 wave 原语调用。
- 重新检查 vote / match / activemask 返回值是否仍被 32-bit 变量或 helper 封装截断。
- 把 PTX 相关实现替换为可在 MXMACA 下编译的 C/C++ 实现。
- 检查设备字符串、动态库名称，以及 `torch/utils/cpp_extension.py` 中对 `nvcc` 的调用是否要替换为 `cucc`。

## 4. 编译报错先怎么自查

先区分是 cmake 还是 make 阶段，再决定下一步：

- 如果是 cmake 报错，先定位报错对应的 `CMakeLists.txt` 行和触发的探测逻辑，不要一上来就改大段工程脚本。
- 如果是 make 报错，先拿到真正失败的编译命令，而不是只看外层摘要日志。
- 如果是 pip / setup.py / extension 构建，先拆回底层到底是 cmake 失败还是 make 失败。

高价值自查动作：

- `export WCUDA_DEBUG=1`，查看原始编译命令和 `make_maca` / `cmake_maca` 转化后的实际命令。
- 如果当前用户不能在 `$HOME` 下建临时目录，先设置 `WCUDA_HOME=/path/to/tmpdir`。
- 对 `configure` 型工程，可先尝试 `pre_makefile configure ...` 包裹。
- 如果 `cmake_maca` 失败，先在纯 CUDA 环境下用 `cmake` / `make` 走通，确认原工程本身没问题。
- 如果 Makefile 里大量使用绝对路径，优先改成基于 `CUDA_PATH` 的相对引用。
- 如果环境里开了 ccache，先排除它的干扰；必要时关闭 direct mode，并检查 `CCACHE_NODIRECT` 相关设置。
- 遇到复杂编译失败时，优先写最小复现小 case，再决定是工具链问题还是工程自身问题。

这部分的随身版参考放在：

- `references/cu-bridge-build-notes.md`
- `references/cu-bridge-cmake-entry2-notes.md`

## 5. 环境与版本 sanity check

在真正修改工程前，先做最小环境确认：

- `which cucc`：必须能找到 `cucc`，否则先修 `PATH`。
- `which nvcc`：确认当前 `nvcc` 到底是 CUDA toolkit 的编译器，还是别的包装入口。
- `which make_maca`
- `which cmake_maca`
- `export | grep CUDA_PATH`
- `export | grep CUCC_PATH`
- `export | grep LIBRARY_PATH`

如果这几项本身就不对，先修环境，不要继续改工程。

推荐先落一份可复用的环境基线（迁移路径默认值）：

```bash
export MACA_PATH=/opt/maca
export CUCC_PATH=$MACA_PATH/tools/cu-bridge
export CUDA_PATH=$MACA_PATH/tools/cu-bridge
export PATH=$PATH:${CUCC_PATH}/tools:${CUCC_PATH}/bin
export LIBRARY_PATH=${CUCC_PATH}/lib:$LIBRARY_PATH
```

确认 `cucc` 可用后，再做最小 CUDA 编译冒烟：

```bash
cat >/tmp/cu_bridge_smoke.cu <<'EOF'
#include <cuda_runtime.h>
#include <stdio.h>
__global__ void k(int *x) { x[0] = 7; }
int main() {
  int *d = nullptr;
  if (cudaMalloc(&d, sizeof(int)) != cudaSuccess) return 1;
  k<<<1,1>>>(d);
  cudaError_t err = cudaDeviceSynchronize();
  cudaFree(d);
  if (err != cudaSuccess) return 2;
  puts("cu-bridge smoke compile/run ok");
  return 0;
}
EOF

cucc -o /tmp/cu_bridge_smoke /tmp/cu_bridge_smoke.cu
/tmp/cu_bridge_smoke
```

如果 `cucc` 存在且上述程序能编译通过（有设备时可继续运行成功），再进入工程级迁移。

还要确认工具来源和版本匹配：

- `cu-bridge` 已不再默认随 MACA 包一起发布，不要默认机器上一定已有正确版本。
- 如果遇到 `gitee 版与 SDK 版本不对应` 的情况，优先确认当前 SDK 对应的 cu-bridge 版本，再决定是否继续用公开仓库版本。

## 6. 环境变量与入口理解

- `MACA_PATH`：MXMACA 安装根目录。
- `CUCC_PATH`：cu-bridge 安装目录。
- `CUDA_PATH`：迁移场景下通常重定向到 cu-bridge，使工程里原本指向 CUDA Toolkit 的入口切换到 `cucc` / `nvcc` 兼容层。
- `PATH`：至少要把 `${CUCC_PATH}/tools` 和 `${CUCC_PATH}/bin` 放进去。
- `CUCC_CMAKE_ENTRY=2`：CMake 路径里常用，用于让 `cmake_maca` 进入对应入口。

需要区分两类场景：

- `cucc` 直接编译或简单工程迁移：常见做法是 `CUDA_PATH=${CUCC_PATH}`。
- 传统 CMake 迁移路径：可能需要真实 CUDA toolkit，此时应核对 `CUDA_PATH=/usr/local/cuda` 一类设置，并用 `which nvcc` 检查是否符合预期。

## 7. 回答顺序

输出建议按以下顺序组织：

1. 项目类型：单文件 / Makefile / CMake / PTX
   或 PyTorch / extension
2. 最先排雷项：`warpSize`、wave mask 返回值位宽、`<<<>>>`、PTX、手工适配代码、清零策略
3. 当前在 cmake / make / cucc / setup.py 哪一层失败
4. 最小环境变量集合：`MACA_PATH`、`CUCC_PATH`、`CUDA_PATH`、`PATH`
5. 第一条可执行迁移命令或第一条自查命令
6. 需要转交的后续 skill

## 8. 必须分流的情况

- 代码已经因为执行空间限定符、共享内存、原子、cooperative groups 报错
  转到 `maca-cpp-programming`
- 代码卡在 `mxcc`、设备链接、链接库顺序、构建系统规则
  转到 `maca-mxcc-compiler-guide`
- 代码行为与 CUDA Runtime 语义不一致
  转到 `maca-runtime-api`
- PyTorch 框架内部调度、算子注册、DispatchKey 设计已经超出“迁移入口”范围
  先给出最小迁移路线，再提示用户按框架源码继续定制
- 迁移完成后进入性能阶段
  交回 `maca-kernel-dev-and-opt`，由主流程调用 `maca-kernel-profiling`，必要时再进入 `maca-kernel-optimization`

## 9. 优先参考

- `references/cu-bridge-build-notes.md`
- `references/cu-bridge-cmake-entry2-notes.md`
- `references/cu-bridge-porting-map.md`
- `maca-cpp-programming`
- `maca-mxcc-compiler-guide`
- `maca-runtime-api`
