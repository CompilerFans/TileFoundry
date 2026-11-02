# cu-bridge Build Notes

这是打包到 skill 私有目录里的精炼版本，提炼自本地 cu-bridge 维护资料与使用说明；更完整原始材料可在 `reference/cu-bridge-docs/` 下查看。

## 优先自查顺序

先区分失败发生在：

- `cmake` 阶段
- `make` 阶段
- `cucc` 直接编译阶段
- `setup.py` / `pip` / extension 外层封装阶段

如果是 `pip` 或 `setup.py` 报错，先向下拆解，确认底层实际失败的是 `cmake` 还是 `make`。

## 最小环境检查

- `which cucc`
- `which nvcc`
- `which make_maca`
- `which cmake_maca`
- `export | grep CUDA_PATH`
- `export | grep CUCC_PATH`
- `export | grep LIBRARY_PATH`

如果这些检查本身不对，先修环境，再改工程。

推荐环境变量基线：

```bash
export MACA_PATH=/opt/maca
export CUCC_PATH=$MACA_PATH/tools/cu-bridge
export CUDA_PATH=$MACA_PATH/tools/cu-bridge
export PATH=$PATH:${CUCC_PATH}/tools:${CUCC_PATH}/bin
export LIBRARY_PATH=${CUCC_PATH}/lib:$LIBRARY_PATH
```

可先做最小编译冒烟，确认 `cucc` 与头文件/库路径链路正确：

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

## 高价值排障动作

- `export WCUDA_DEBUG=1`
  作用：查看原始编译命令，以及 `make_maca` / `cmake_maca` 转换后的实际命令。
- 如果当前用户不能在 `$HOME` 下创建临时目录，设置 `WCUDA_HOME=/path/to/tmpdir`。
- `configure` 型工程可用 `pre_makefile configure ...` 包裹。
- 如果 `cmake_maca` 报错，先在纯 CUDA 环境下用原始 `cmake` / `make` 跑通。
- 如果 Makefile 大量写死绝对路径，优先改成基于 `CUDA_PATH` 的相对引用。
- 如果环境里启用了 ccache，先排除干扰；必要时检查或设置 `CCACHE_NODIRECT`。
- 复杂编译问题优先构造最小复现小 case。

## 来源与版本匹配

- `cu-bridge` 已不再默认随 MACA 包发布。
- 如果遇到 `gitee 版与 SDK 版本不对应` 的情况，优先确认当前 SDK 对应的 cu-bridge 版本。
- 如果公开仓库版本与当前 SDK 不匹配，优先使用与 SDK 匹配的 vendor-provided 包，并记录来源和版本。
