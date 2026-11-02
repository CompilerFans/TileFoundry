# cu-bridge CMake Entry2 Notes

这是打包到 skill 私有目录里的精炼版本，提炼自本地 cu-bridge `CUCC_CMAKE_ENTRY=2` 使用说明与相关运维资料；更完整原始材料可在 `reference/cu-bridge-docs/` 下查看。

## 什么时候考虑 `CUCC_CMAKE_ENTRY=2`

- 想走较新的 `cmake_maca` 入口，减少对真实 CUDA toolkit 的依赖时可尝试。
- 如果这一路径报错，应优先回退到传统模式，而不是继续硬扛。

## 回退策略

如果 `CUCC_CMAKE_ENTRY=2` 下 `cmake_maca` 报错：

1. 安装 CUDA toolkit
2. 去除环境变量 `CUCC_CMAKE_ENTRY=2`
3. 回到传统 `cmake_maca` / `make_maca` 路径继续排查

## 已知限制

- 不支持依赖 `nvcc` 的 `try_compile`
- CMake 阶段如果通过 `nvcc` 编译探测程序、判断设备能力或特性，这类结果对 MACA 侧通常没有意义，也可能直接失败
- `cmake --build` 不一定是最佳入口，优先切换到对应的 `make`
- `ninja` 支持有限，能切换时优先转为 make
- 不保证支持 `-DCMAKE_CXX_COMPILER=compiler_wrapper` 这类自定义 wrapper 用法

## 额外提示

- 如果 `CMakeLists.txt` 把 `nvcc` 绝对路径硬编码进 make 阶段，可考虑显式指定临时目录中的 `nvcc`
- 如需查看真实转化后的编译命令，配合 `WCUDA_DEBUG=1` 一起使用
