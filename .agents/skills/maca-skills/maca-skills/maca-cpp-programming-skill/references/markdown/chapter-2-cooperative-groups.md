# Chapter 2: Cooperative Groups

- Source: `references/mxmaca-cpp-guide-cn-v05.pdf`
- PDF pages: `298`-`311`

## PDF Page 298 (Doc Page 290)

MXMACA® C++ 编程指南

2 Cooperative Groups
2.1 介绍
Cooperative Groups 是一个 MXMACA 编程模型的扩展，目的是组织线程之间的交互。Cooperative
Groups 允许开发者表达交互线程的粒度，帮助他们进行更有效的并行分解。

2.2 编程模型概念
Cooperative Groups 编程模型描述 MXMACA thread blocks 内部以及相互之间的同步模式。它为应用
提供定义他们自己的线程分组的方法，以及同步它们的接口。还提供新的强制执行特定限制的 launch
APIs 来保证同步的功能。这些原语在 MXMACA 中启用新的协作并行模型，包括生产者‑消费者并行性，
机会并行性，以及整个 Grid 的整体同步。
Cooperative Groups 编程模型由以下元素构成：
• 表示协作线程分组的数据类型；
• 获取 MXMACA launch API 定义的隐式分组的操作（比如 thread blocks）；
• 将现有分组划分为新分组的操作集合；
• 数据移动和操作的算法集合（比如 memcpy_async，reduce，scan）；
• 同步组内所有线程的操作；
• 检查组属性的操作；
• 暴露低级别、特定于组且通常由硬件加速的操作集合。
Cooperative Groups 中的主要概念是对象命名其中一部分的线程集。这种将组表示为一级程序对象的方
式改进了软件组合，因为集合函数可以接收表示参与线程组的显式对象。该对象还使程序员的意图明确，
从而消除了从而消除了代码脆弱的不合理架构假设、对编译器优化的不良限制以及与 GPU 的更好的兼
容性。
要编写高效的代码，最好使用专门的 group（通用会失去很多编译时优化）
，并通过引用将这些组对象传
递给打算以某种写作方式使用这些线程的函数。
要使用 Cooperative Groups，请包含头文件：
#include <maca_cooperative_groups.h>

并使用 Cooperative Groups 的命名空间：
using namespace cooperative_groups;
// 或 者 使 用 一 个 别 名 防 止 集 体 算 法 污 染 命 名 空 间
namespace cg = cooperative_groups;

2 Cooperative Groups

沐曦专有信息

PG‑23006‑020‑F5_V05 | 290

## PDF Page 299 (Doc Page 291)

MXMACA® C++ 编程指南

代码可以使用 mxcc 正常编译，但是如果你想使用 memcpy_async，reduce 或者 scan 的功能，并且你
的 host 侧编译器的默认方言不是 c++11 或更高，你需要在命令行添加–std=c++11。

2.2.1 组示例
为了说明组的概念，此示例尝试执行块范围的规约求和，如果没有 cooperative groups，写代码的时候
在实现上有隐藏的约束：
__device__ int sum(int *x, int n) {
__syncthreads();
return total;
}
__global__ void parallel_kernel(float *x) {
// ...
// 整 个 线 程 块 都 必 须 调 用sum
sum(x, n);
}

所有线程块的线程都必须到达 __syncthreads() barrier，但是这个约束对于想使用 sum 的开发者来说是
隐藏的。使用 Cooperative Groups，一个更好的实现方式：
__device__ int sum(const thread_block& g, int *x, int n) {
// ...
g.sync();
return total;
}
__global__void parallel_kernel(...) {
// ...
// 整 个 线 程 块 都 必 须 调 用sum
thread_block tb = this_thread_block();
sum(tb, x, n);
}

2.3 组类型
2.3.1 隐式组
隐式组代表内核的启动配置。无论内核是如何编写的，它始终具有一定数量的 thread、block 和 block
维度、单个 grid 和 grid 维度。另外，如果使用多设备协同启动 API，可以有多个 grid（每个设备一个
grid）
。这些组为分解成更细粒度的组提供了一个起点，这些组通常是硬件加速的，并且更专门用于开发
人员正在解决的问题。
尽管您可以在代码的任何位置创建隐式组，但这样做很危险。为隐式组创建句柄是一个集体操作–组中
的所有线程都必须参与。如果组不是在所有线程都到达的分支中创建的，则可能导致死锁或者数据损坏。
2 Cooperative Groups

沐曦专有信息

PG‑23006‑020‑F5_V05 | 291

## PDF Page 300 (Doc Page 292)

MXMACA® C++ 编程指南

因此，建议您预先为隐式组创建一个句柄（尽可能早，在任何分支发生之前）并在整个内核中使用这个
句柄。

2.3.1.1 Thread Block Group
大家对于这样的 thread block 定义的 thread group 已经非常了解了。Cooperative Group 扩展引入一
个新的数据类型，thread_block，来显示地表示 kernel 中的这一概念。
class thread_block;
// 如 下 方 式 构 造 ：
thread_block g = this_thread_block();
// Public 成 员 函 数 ：
static void sync(); // 同 步 组 内 的 线 程
static unsigned int thread_rank(); // 在[0, num_threads)区 间 内 为 调 用 线 程 排 序
static dim3 group_index(); // 在 启 动 的grid中 当 前block 的3-D index
static dim3 thread_index(); // 在 启 动 的block 中 当 前 thread 的3-D index
static dim3 dim_threads(); // 以units 为 单 位 的 启 动 的block 的 尺 寸
static unsigned int num_threads(); // 当 前 group中 总 的 线 程 数
// 传 统 成 员 函 数 （ 别 名 ） ：
static unsigned int size(); // 当 前 group 中 总 的 线 程 数 (num_threads的 别 名 )
static dim3 group_dim(); // 启 动 的 block 的 尺 寸 (dim_threads 的 别 名 )

例子：
/// 从global 内 存 加 载 数 据 到 shared 内 存
__global__ void kernel(int *globalInput) {
__shared__ int x;
thread_block g = this_thread_block();
// 选 一 个 leader
if (g.thread_rank() == 0) {
// 一 次 从 global 中 加 载 所 有 thread 需 要 的 数 据 到 shared
x = (*globalInput);
}
// 在 加 载 数 据 到 shared内 存 完 毕 之 后 ， 如 果block 中 所 有 的 线 程 需 要 使 用 这 个 数 据 ， 你 需
g.sync(); // 等 价 于 __syncthreads();
}
// 注 意 ： group 中 所 有 的 线 程 都 必 须 参 与 集 体 操 作 ， 否 则 行 为 是 未 定 义 的 。
// thread_block数 据 类 型 是 从 更 加 generic 的 类 型 thread_group 派 生 出 来 的 ， thread_group
// 可 以 用 来 表 示 更 广 泛 的group

2 Cooperative Groups

沐曦专有信息

PG‑23006‑020‑F5_V05 | 292

## PDF Page 301 (Doc Page 293)

MXMACA® C++ 编程指南

2.3.1.2 Grid Group
这个 group 对象表示在一个单独的 grid 中启动的所有 threads。除了 sync() 之外的接口任何时间都可以
调用，但是为了整个 grid 同步，你需要使用 cooperative launch API（mcLaunchCooperativeKernel）
。
class grid_group;
// 如 下 构 造 方 式 ：
grid_group g = this_grid();
// Public 成 员 函 数 ：
bool is_valid() const; // 返 回 当 前grid_group是 否 可 以 同 步
void sync() const; // 同 步 当 前 group中 所 有 的 线 程
static unsigned long long thread_rank(); // 调 用 线 程 在 [0, num_threads)上 的 排 序
static unsigned long long block_rank(); // 调 用 block 在[0, num_blocks)上 的 排 序
static unsigned long long num_threads(); // group 中threads的 总 数 目
static unsigned long long num_blocks(); // group 中block 的 总 数 目
static dim3 dim_blocks(); // 以units为 单 位 的 启 动 的block 的 大 小
static dim3 block_index(); // 在 启 动 的grid中 当 前block 的3-D index
// 传 统 成 员 函 数 （ 别 名 ）
static unsigned long long size(); // 当 前 group 中 总 的 线 程 数 (num_threads的 别 名 )
static dim3 group_dim(); // 启 动 的 grid的 尺 寸 (dim_blocks的 别 名 )

2.3.1.3 Multi Grid Group
这个 group 对象表示一个 multi‑device cooperative launch 里面所有 devices 的所有 threads。与
grid_group 不同，所有的 API 需要你使用合适的启动 API（mcLaunchCooperativeKernelMultiDevice）
。
class multi_grid_group;
// 如 下 构 造 方 式
// 内 核 必 须 通 过cooperative multi-device API启 动
multi_grid_group g = this_multi_grid();
// Public 成 员 函 数 ：
bool is_valid() const; // 返 回 当 前multi_grid_group是 否 可 以 同 步
void sync() const; // 同 步 当 前 group中 所 有 的 线 程
unsigned long long num_threads(); // group中threads 的 总 数 目
unsigned long long thread_rank(); // 调 用 线 程 在 [0, num_threads) 上 的 排 序
unsigned int grid_rank(); // 调 用 线 程 在 [0, num_grids)上 的 排 序
// 传 统 成 员 函 数 （ 别 名 ）
static unsigned long long size(); // 当 前 group 中 总 的 线 程 数 (num_threads的 别 名 )
// 描 述 : 所 有 devices不 推 荐 使 用 multi_grid_group。

2 Cooperative Groups

沐曦专有信息

PG‑23006‑020‑F5_V05 | 293

## PDF Page 302 (Doc Page 294)

MXMACA® C++ 编程指南

2.3.2 显式组
2.3.2.1 Thread Block Tile
一个模板化版本的 tiled group, 模板参数用来指定 tile 的 size，这样在编译时知道 size，才有可能实现
更优化的执行。
template <unsigned int Size, typename ParentT = void>
class thread_block_tile;
// 如 下 构 造 方 式
template <unsigned int Size, typename ParentT>
_CG_QUALIFIER thread_block_tile<Size, ParentT> tiled_partition(const ParentT &g)

Size 必须是 2 的幂，并且不大于 64。
Parent T 是分割出这个子 group 的父类型。它是自动推断的，但是存储这个信息的 void 值将会在 group
句柄中存储，而不是这个类型中。
// Public 成 员 函 数
void sync() const; // 同 步 group 内 的 线 程
unsigned long long num_threads() const; // group中 线 程 总 数
unsigned long long thread_rank() const; // 调 用 线 程 在 [0, num_threads) 上 的 排 序
unsigned long long meta_group_size() const; // 返 回 parent group 分 割 创 建 的 组 的 数 量
unsigned long long meta_group_rank() const; //
,→

从 父 group 划 分 的 tiles 集 合 中 的 组 的 线 性 秩

// （ 由 meta_group_size限 定 ）
T shfl_up(T var, int delta) const; // 参 考 Warp Shuffle Functions
T shfl_down(T var, int delta) const; // 参 考 Warp Shuffle Functions
T shfl_xor(T var, int delta) const; // 参 考 Warp Shuffle Functions
T any(int predicate) const; // 参 考 Warp Vote Functions
T all(int predicate) const; //参 考 Warp Vote Functions
T ballot(int predicate) const; // 参 考 Warp Vote Functions
T match_any(T val) const; // 参 考 Warp Match Functions
T match_all(T val, int &pred) const; // 参 考 Warp Match Functions
// 传 统 成 员 函 数 （ 别 名 ）
unsigned long long size() const; // 当 前 group 中 总 的 线 程 数 (num_threads的 别 名 )

在 C++11 及更高版本标准机型编译时，shfl, shfl_up, shfl_down 与 shfl_xor 这些函数接收任意类型的
对象。意味着只要满足以下条件，就可以 shuffle 非整数型的类型：
• 具有可复制性：比如，is_trivially_copyable<T>::value == true
• sizeof(T) <= 32
例子：
// 下 面 的 代 码 将 会 创 建 两 组tiled groups, size 分 别 是 32 和 4 ：
// 后 者 将 源 代 码 编 码 在 类 型 中 ， 而 前 者 将 其 存 储 在 句 柄 中
thread_block block = this_thread_block();
(下页继续)

2 Cooperative Groups

沐曦专有信息

PG‑23006‑020‑F5_V05 | 294

## PDF Page 303 (Doc Page 295)

MXMACA® C++ 编程指南

(续上页)

thread_block_tile<32> tile32 = tiled_partition<32>(block);
thread_block_tile<4, thread_block> tile4 = tiled_partition<4>(block);

注解: 这里要使用模板化的数据结构 thread_block_tile ，分组的 size 通过模板参数传递给
tiled_partition 而非函数参数。

Warp‑Synchronous 代码模型
开发者可能会写出之前隐式地假定 warp size 的 warp‑synchronize 代码，并且根据这个数字编写代码。
现在需要显式地指定这个数字。
__global__ void cooperative_kernel(...) {
// 获 取 默 认 的 “ 当 前 thread block” 分 组
thread_block my_block = this_thread_block();
// 细 分 为 32个thread 的 分 组 ， tiled 子 分 组
// tiled 子 分 组 将 父 分 组 均 匀 地 划 分 为 相 邻 的 thread 集 合
// — — 在 这 种 情 况 下 ， 每 个 分 组 有 一 个warp size 数 量 的thread
auto my_tile = tiled_partition<64>(my_block);
// 下 面 的 操 作 将 会 只 被 每 个 block 的 前 64个thread 组 成 的
// tiled 分 组 执 行
if （my_tile.meta_group_rank() == 0) {
// ...
my_tile.sync();
}
}

Single thread 分组
表示当前 thread 的分组可以通过 this_thread 这个函数获取：
thread_block_tile<1> this_thread();

下面的 memcpy_async API 使用一个 thread_group，来从源到目标拷贝一个元素：
#include <maca_cooperative_groups.h>
#include <maca_async.h>
cooperative_groups::memcpy_async(cooperative_groups::this_thread(),
dest, src, sizeof(int));

2 Cooperative Groups

沐曦专有信息

PG‑23006‑020‑F5_V05 | 295

## PDF Page 304 (Doc Page 296)

MXMACA® C++ 编程指南

2.3.2.2 Coalesced Groups
在 MXMACA 的 SIMT 架构下，在硬件层面，多处理器以一组 64 线程（称作 warps）的方式执行。如果
在应用代码中存在数据依赖的条件分支，导致一个 warp 内的 thread 岔道，那么 warp 串行地执行每个
分支，同时 disable 掉不在当前执行分支上的线程。在分支上的，保持 active 的线程被称作 coalesced。
Cooperative Groups 有能力去发现，并且创建一个包含所有的 coalesced 线程的分组。
通过 coalesced_threads() 构造这个分组的句柄是机会主义的。它返回那个调用点当时 active
thread 组成的集合，并且不保证哪一个 thread 是被返回的（只要他们是 active 的）
，或者说它们在整个
执行过程中将会保持 coalesced（它们在执行过程中作为一个集体，但是之后也可能再次分岔）。
class coalesced_group;
// 通 过 如 下 方 式 构 造 ：
coalesced_group active = coalesced_threads();
// Public 成 员 函 数 ：
void sync() const; // 同 步 group 内 的 线 程
unsigned long long num_threads() const; // group中 线 程 总 数
unsigned long long thread_rank() const; // 调 用 线 程 在 [0, num_threads) 上 的 排 序
unsigned long long meta_group_size() const; // 返 回 parent group 分 割 创 建 的 组 的 数 量
// 如 果 这 个group 是 通 过 查 询 活 动 线 程 集 创 建 的 ，
// 比 如 coalesced_threads(), meta_group_size() 值 为 1
unsigned long long meta_group_rank() const; // 从 父 group 划 分 的 tiles 集 合 中 的
// （ 由 meta_group_size限 定 ）
T shfl_up(T var, int delta) const; // 参 考 Warp Shuffle Functions
T shfl_down(T var, int delta) const; // 参 考 Warp Shuffle Functions
T shfl_xor(T var, int delta) const; // 参 考 Warp Shuffle Functions
T any(int predicate) const; // 参 考 Warp Vote Functions
T all(int predicate) const; //参 考 Warp Vote Functions
T ballot(int predicate) const; // 参 考 Warp Vote Functions
T match_any(T val) const; // 参 考 Warp Match Functions
T match_all(T val, int &pred) const; // 参 考 Warp Match Functions
// 传 统 成 员 函 数 （ 别 名 ）
unsigned long long size() const; // 当 前 group 中 总 的 线 程 数 (num_threads的 别 名

在 C++11 及更高版本标准机型编译时，shfl, shfl_up, shfl_down 与 shfl_xor 这些函数接收任意类型的
对象。意味着只要满足以下条件，就可以 shuffle 非整数型的类型：
• 具有可复制性：比如，is_trivially_copyable<T>::value == true
• sizeof(T) <= 32
例子：
__global__ void kernel(int *gIn) {
if (threadIdx.x == *gIn) {
coalesced_group active = coalesced_threads();
active.sync();
}
}

2 Cooperative Groups

沐曦专有信息

PG‑23006‑020‑F5_V05 | 296

## PDF Page 305 (Doc Page 297)

MXMACA® C++ 编程指南

Discovery Pattern
开发者通常需要与当前 active 的线程集合共事。没有对存在的线程进行假设，而是开发人员使用碰巧存
在的线程。可以通过下面的“聚合 warp 中线程之间的原子增量”的例子看出来：
{
unsigned int writemask = __activemask();
unsigned int total = __popc(writemask);
unsigned int prefix = __popc(writemask & __lanemask_lt());
// 发 现 laneID 最 小 的 active thread
int elected_lane = __ffs(writemask) - 1;
int base_offset = 0;
if (prefix == 0) {
base_offset = atomicAdd(p, total);
}
base_offset = __shfl_sync(writemask, base_offset, elected_lane);
int thread_offset = prefix + base_offset;
return thread_offset;
}

使用 Cooperative Groups 重新写这个功能如下：
{
using cg = namespace cooperative_groups;
cg::coalesced_group g = cg::coalesced_threads();
int prev;
if (g.thread_rank() == 0) {
prev = atomicAdd(p, g.num_threads());
}
prev = g.thread_rank() + g.shfl(prev, 0);
return prev;
}

2.4 组分割
2.4.1 tiled_partition
template <unsigned int Size, typename ParentT>
thread_block_tile<Size, ParentT> tiled_partition(const ParentT& g);
thread_group tiled_partition(const thread_group& parent, unsigned int tilesz);

tiled_partition 方 法 是 一 组 分 割 父 组 到 一 个 一 维 的， 行 优 先 的， 子 分 组 的 平 铺。 将 一 共 创 建
(size(parent) / tilesz) 个子分组，因此父组的 size 必须是可以被 Size 整除的数字。允许的父组
的类型是 thread_block 或者 thread_block_tile。

2 Cooperative Groups

沐曦专有信息

PG‑23006‑020‑F5_V05 | 297

## PDF Page 306 (Doc Page 298)

MXMACA® C++ 编程指南

实现可能导致调用的 thread 一直等到所有的父组的成员调用了这个操作，之后才恢复执行。功能限制于
本地的硬件条件，1/2/4/8/16/32/64，并且 cooperative_groups::size(parent) 必须比参数 Size
大。
例子：
/// 下 面 的 代 码 将 会 创 建 一 个 32-thread tile
thread_block block = this_thread_block();
thread_block_tile<32> tile32 = tiled_partition<32>(block);

我们也可以把这些组分割成更小的组，每个组的 size 是 4：
auto tile4 = tiled_partition<4>(tile32);
// 或 使 用 一 个 通 用 的 组
// thread_group tile4 = tiled_partition(tile32, 4);

假设我们要包含下面的代码行：
if (tile4.thread_rank() == 0) printf("Hello from tile4 rank 0\n");

那么这个表达将会被 block 中每第四个线程打印。

2.4.2 labeled_partition
coalesced_group labeled_partition(const coalesced_group& g, int label);
template <unsigned int Size>
coalesced_group labeled_partition(const thread_block_tile<Size>& g, int label);

labeled_partition 方法是一个分割父组到一个一维的子分组（组内线程都是 coalesced）的操作集
合。实现将会评估条件 label 然后把有同样 label 值的线程放到相同的组。
实现可能导致调用的 thread 一直等到所有的父组的成员调用了这个操作，之后才恢复执行。

注解: 这个功能仍然在测试中以后可能会有轻微改动。

2.4.3 binary_partition
coalesced_group binary_partition(const coalesced_group& g, bool pred);
template<unsigned int Size>
coalesced_group binary_partition(const thread_block_tile<Size>& g, bool pred);

binary_partition() 方法是一个分割父组到一个一维的子分组（组内线程都是 coalesced）的操作集
合。实现将会评估条件 pred 然后把有同样 pred 值的线程放到相同的组。它是 labeled_partition()
的一种特殊形式，label 只能为 0 或 1。
实现可能导致调用的 thread 一直等到所有的父组的成员调用了这个操作，之后才恢复执行。

2 Cooperative Groups

沐曦专有信息

PG‑23006‑020‑F5_V05 | 298

## PDF Page 307 (Doc Page 299)

MXMACA® C++ 编程指南

注解: 这个功能仍然在测试中以后可能会有轻微改动。

2.5 组操作集合
2.5.1 同步
2.5.1.1 sync

cooperative_groups::sync(T& group);

sync 函数同步指定的分组内的线程。T 可以是任何存在的分组类型，它们都支持同步操作。如果这个分
组是一个 grid_group 或者一个 multi_grid_group，内核必须使用合适的 cooperative 启动接口来启动。

2.5.2 数据移动
2.5.2.1 memcpy_async
memcpy_async 是一个组级别的内存拷贝操作集合，它对非阻塞的全局到共享内存的内存交换应用硬件
加速支持。对于分组内的特定的线程集合，memcpy_async 会通过单独的一个流水步骤移动指定数量的
字节或者输入类型的元素。此外，为了获取最佳的性能表现，需要全局以及共享内存按照 16 字节对齐。
只有当拷贝源是全局内存并且拷贝目标是共享内存，并且两块内存编码都必须是 16，8 或者 4 字节对齐
的时候这个操作才是异步的，否则它就是一个通常意义上的内存拷贝操作。异步内存拷贝的数据应该只
能在 wait 之后读取，表示把数据移动到共享内存的操作阶段已经结束了。
必须等待所有未处理的请求可能会失去一些灵活性（但是会获得简单性）
。为了有效地重叠数据传输和执
行，能够在等待和操作请求 N 的同时启动 N+1 memcpy_async 请求很重要。
用法 1
template <typename TyGroup, typename TyElem, typename TyShape>
void memcpy_async(
const TyGroup &group,
TyElem *__restrict__ _dst,
const TyElem *__restrict__ _src,
const TyShape &shape
);

执行 shape 字节数的数据拷贝。
用法 2
template <typename TyGroup, typename TyElem,
typename TyDstLayout, typename TySrcLayout>
void memcpy_async(
(下页继续)

2 Cooperative Groups

沐曦专有信息

PG‑23006‑020‑F5_V05 | 299

## PDF Page 308 (Doc Page 300)

MXMACA® C++ 编程指南

(续上页)

const TyGroup &group,
TyElem *__restrict__ dst,
const TyDstLayout &dstLayout,
const TyElel *__restrict__ src,
const TySrcLayout &srcLayout
);

执行 min(dstLayout, srcLayout) 个元素的拷贝。
代码生成要求： C++11
头文件 maca_async.h 需要被包含。
例子：
/// 这 个 例 子 在 block 上 把 elementsPerThreadBlock个 有 效 数 据 从 全 局 内 存 拷 贝 到
/// 限 制 大 小 的 共 享 内 存 （ elementsInShared） 。
#include <maca_cooperative_groups.h>
#include <maca_async.h>
namespace cg = cooperative_groups;
__global__ void kernel(int *global_data) {
cg::thread_block tb = cg::this_thread_block();
const size_t elementsPerThreadBlock = 16 * 1024;
const size_t elementsInShared = 128;
__shared__ int local_smem[elementsInShared];
size_t copy_count;
size_t index = 0;
while (index < elementsPerThreadBlock) {
cg::memcpy_async(tb, local_smem, elementsInShared, global_data + index,
elementsPerThreadBlock - index);
copy_count = min(elementsInShared, elementsPerThreadBlock - index);
cg::wait(tb);
// 操 作 local_smem
index += copy_count;
}
}

2 Cooperative Groups

沐曦专有信息

PG‑23006‑020‑F5_V05 | 300

## PDF Page 309 (Doc Page 301)

MXMACA® C++ 编程指南

2.6 Grid 同步
在介绍 Cooperative Groups 之前，MXMACA 编程模型只允许在内核完成边界处的 thread block 之间进
行同步。内核边界带来了一种隐含的状态无效，以及潜在的性能影响。
举个例子，在具体的应用场景，应用有很多的小内核，每一个内核表示一个流水进程中的一个状态。对
于当前的 MXMACA 编程模型这些内核的存在是必要的，以保证运行在一个确定的流水线状态的 thread
block 在下一个流水线状态之前输出了下一个流水线状态可能需要的数据。在这样的场景下，提供全
局 thread block 同步的能力将会允许应用重构以拥有当给定阶段完成时能在设备上同步的持久 thread
block。
想要一个内核的整个 grid 同步，你只需要简单的使用 grid.sync() 函数：
grid_group grid = this_grid();
grid.sync();

而且在启动内核的时候，使用 MXMACA 运行时启动 API mcLaunchCooperativeKernel 替代 «<…»>
执行配置语法是必要的。
例子：
要保证 GPU 上的 thread block 的共同驻留，启动的 block 的数量需要仔细思考。比如像下面的尽可能
多的启动 SM 可以启动的 thread block：
int device = 0;
mcDeviceProp deviceProp;
mcGetDeviceProperties(&deviceProp, dev);
mcLaunchCooperativeKernel((void*)my_kernel, deviceProp.multiProcessorCount,
numThreads, args);

或者，你可以通过使用占用计算器计算每个 SM 可以同时容纳多少 block 来最大限度地提高暴露的并行
性，如下所示：
/// 下 面 的 代 码 将 会 启 动 一 个 在 默 认 stream 上 的 最 大 限 度 占 用 GPU的 内 核
int numBlocksPerSm = 0;
// my_kernel 启 动 的 线 程 数 量
int numThreads = 128;
mcDeviceProp deviceProp;
mcGetDeviceProperties(&deviceProp, dev);
mcOccupancyMaxActiveBlocksPerMultiProcessor(&numBlocksPerSm,
my_kernel, numThreads, 0);
// 启 动
void* kernelArgs[] = { /* 添 加 内 核 参 数 */ };
dim3 dimBlock(numThreads, 1, 1);
dim3 dimGrid(deviceProp.multiProcessorCount * numBlocksPerSm, 1, 1);
mcLaunchCooperativeKernel((void*)my_kernel, dimGrid, dimBlock, kernelArgs);

推荐通过查询设备的 mcDevAttrCooperativeLaunch 属性来先确认设备支持 cooperative launch：

2 Cooperative Groups

沐曦专有信息

PG‑23006‑020‑F5_V05 | 301

## PDF Page 310 (Doc Page 302)

MXMACA® C++ 编程指南

int dev = 0;
int supportsCoopLaunch = 0;
mcDeviceGetAttribute(&supportsCoopLaunch, mcDevAttrCooperativeLaunch, dev);

如果设备 0 的属性显示支持 cooperative launch，supportsCoopLaunch 将会被设为 1。

2.7 多设备同步
为 了 支 持 使 用 Cooperative Groups 进 行 多 设 备 之 间 的 同 步， 必 须 使 用 MXMACA 启 动 接 口
mcLaunchCooperativeKernelMultiDevice。这个与现存的 MXMACA 接口明显不同的接口允许
一个主机线程在多个设备上启动一个内核。除了 mcLaunchCooperativeKernel 的限制与保证之外，
这个接口有其他的语法：
• 这个接口保证启动是原子的，比如：如果这个接口调用成功，提供的线程块的数量将会在所有指定的
设备上启动。
• 通过这个接口启动的函数必须是相同的。驱动不会在这一点上有显示的检查，因为是不可行的。这一
点需要应用来保证。
• 在提供的 mcLaunchParams 中没有映射到相同设备的两个条目。
• 这个启动的所有目标设备必须有相同的计算能力——主要版本以及次要版本。
• 所有设备上每个 grid 的 block size, grid size 以及共享内存的数量都必须相同。这意味着每个设备上
可以启动的 block 数量的最大值是受有最少 SM 数量的设备的限制的。
• 任何用户定义的 __device__ ，__constant__ 或者 __managed__ 的出现在模块中的设备侧全局
变量拥有正在启动的 CU 函数，并在每个设备上独立实例化。用户有责任给这些全局变量合适的初始
化。
可 以 通 过 启 用 对 等 访 问 （通 过 对 所 有 参 与 的 设 备 设 置 mcCtxEnablePeerAccess 或 者
mcDeviceEnablePeerAccess ）
。
启 动 参 数 应 该 使 用 一 个 结 构 体 的 数 组 定 义 （一 个 设 备 一 个 结 构 体 对 象） ， 并 且 使 用
mcLaunchCooperativeKernelMultiDevice 启动。
例子：
mcDeviceProp deviceProp;
mcGetDeviceCount(&numGpus);
// 每 个 设 备 的 启 动 参 数
mcLaunchParams *launchParams =
(mcLaunchParams*)malloc(sizeof(mcLaunchParams) * numGpus);
mcStream_t *streams = (mcStream_t*)malloc(sizeof(mcStream_t) * numGpus);
// 启 动 过 程 中 拷 贝 内 核 启 动 参 数
// 也 可 以 使 用 每 个 设 备 独 立 的 内 核 参 数 拷 贝 ， 但 是 函 数/ 内 核 的 签 名 以 及 名 字 必 须 相 同
void* kernelArgs = { /* 添 加 内 核 参 数 */ }
(下页继续)

2 Cooperative Groups

沐曦专有信息

PG‑23006‑020‑F5_V05 | 302

## PDF Page 311 (Doc Page 303)

MXMACA® C++ 编程指南

(续上页)

for (int i = 0; i < numGpus; i++) {
mcSetDevice(i);
// 每 个 设 备 的 stream ， 但 是 每 个 设 备 也 可 以 使 用 默 认 的 NULL stream
mcStreamCreate(&streams[i]);
// 循 环 其 他 设 备 以 及 设 置 mcDeviceEnablePeerAccess 以 获 取 一 个 更 快 的 barrier的 实 现
}
// 所 有 设 备 必 须 相 同 的 计 算 能 力 并 且 有 相 同 的 启 动 配 置
// 这 里 查 询 设 备0 是 必 要 的
mcGetDeviceProperties(&deviceProp[i], 0);
dim3 dimBlock(numThreads, 1, 1);
dim3 dimGrid(deviceProp.multiProcessorCount, 1, 1);
for (int i = 0; i < numGpus; i++) {
launchParamsList[i].func = (void*)my_kernel;
launchParamsList[i].gridDim = dimGrid;
launchParamsList[i].blockDim = dimBlock;
launchParamsList[i].sharedMem = 0;
launchParamsList[i].stream = streams[i];
launchParamsList[i].args = kernelArgs;
}
mcLaunchCooperativeKernelMultiDevice(launchParams, numGpus);

此外，就像 grid 级别的同步，设备侧代码看起来也很像：
multi_grid_group multi_grid = this_multi_grid();
multi_grid.sync();

但是代码需要用独立编译的方式，传递‑rdc=true 到 mxcc。
推荐通过查询设备的 mcDevAttrCooperativeMultiDeviceLaunch 属性来先确认设备支持多设备
cooperative launch：
int dev = 0;
int supportsMdCoopLaunch = 0;
mcDeviceGetAttribute(&supportsMdCoopLaunch,
mcDevAttrCooperativeMultiDeviceLaunch, dev);

如果设备 0 的属性显示支持多设备 cooperative launch，supportsMdCoopLaunch 将会被设为 1。

2 Cooperative Groups

沐曦专有信息

PG‑23006‑020‑F5_V05 | 303

