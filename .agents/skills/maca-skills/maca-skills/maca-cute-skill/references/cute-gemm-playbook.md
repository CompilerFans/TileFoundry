# CuTe 核心 API 速查

## Layout 代数

```cpp
#include <cute/layout.hpp>
using namespace cute;

// 创建 layout
auto layout = make_layout(make_shape(M, N), make_stride(ld, 1));

// 编译期常量
Shape<_128, _64> static_shape;      // 全静态
Shape<int, int> dynamic_shape;      // 全动态
Shape<_128, int> mixed_shape;       // 混合

// Layout 代数
auto composition = compose(f, g);    // 复合
auto complement = complement(l, s);  // 补空间
auto product = blocked_product(a, b); // 分块积
auto zip = zip(a, b);                // 交错
```

## Tensor 创建

```cpp
#include <cute/tensor.hpp>

// Global tensor
auto mA = make_tensor(ptr, make_layout(make_shape(M, K), make_stride(ldA, 1)));

// Shared memory tensor
auto sA = make_tensor(make_smem_ptr(smem_ptr), make_layout(make_shape(BM, BK), make_stride(BK, 1)));

// Register fragment
auto rA = make_tensor<float>(make_shape(_16{}, _16{}));
```

## 分块与分区

```cpp
// CTA 级分块
auto tA = local_tile(mA, make_shape(BM, BN, BK), make_coord(bx, by, _));

// 线程级分区
auto tA_thr = local_partition(tA, make_layout(make_shape(NumThr, 1)), threadIdx.x);

// 获取 tile 维度
size<0>(tA)  // BM
size<1>(tA)  // BK
size<2>(tA)  // K tiles
```

## TiledCopy

```cpp
#include <cute/atom/copy_atom.hpp>

// Copy atom
using CopyAtom = Copy_Atom<DefaultCopy, float>;
// 或异步 copy
using CopyAtom = Copy_Atom<MACA_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>, float>;

// TiledCopy
auto tiled_copy = make_tiled_copy(CopyAtom{},
                                   Layout<Shape<_32, _8>>{},    // thread layout
                                   Layout<Shape<_4, _4>>{});    // value layout

// 使用
auto thr_copy = tiled_copy.get_slice(threadIdx.x);
auto src = thr_copy.partition_S(smem_tensor);
auto dst = thr_copy.partition_D(reg_tensor);
tiled_copy(src, dst);
```

## TiledMMA

```cpp
#include <cute/atom/mma_atom.hpp>

// MMA atom（需替换为 MACA 支持的指令）
using MMAAtom = MMA_Atom<MACA_16x16x16_F32F16F16F32>;  // MXMACA MMA atom (no _TN suffix)

// TiledMMA
auto tiled_mma = make_tiled_mma(MMAAtom{},
                                 Layout<Shape<_4, _1, _1>>{});  // warp layout

// 使用
auto thr_mma = tiled_mma.get_slice(threadIdx.x);
auto rA = thr_mma.partition_fragment_A(sA);
auto rB = thr_mma.partition_fragment_B(sB);
auto rC = thr_mma.partition_fragment_C(make_tensor<float>(make_shape(_16{}, _16{})));
gemm(tiled_mma, rA, rB, rC);
```

## Swizzle

```cpp
// Swizzle 消除 bank conflict
auto swizzle = Swizzle<BBits, MBase, SShift>{};
// BBits: 被 XOR 的位数
// MBase: XOR 的起始位
// SShift: XOR 的偏移

// 应用到 shared memory layout
auto smem_layout = composition(Swizzle<2, 0, 3>{},
                                make_layout(make_shape(BM, BK), make_stride(BK, 1)));
```
