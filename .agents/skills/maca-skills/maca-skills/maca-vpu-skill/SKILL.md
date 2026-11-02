---
name: maca-vpu
description: "Use when writing, porting, reviewing, or debugging C/C++ code against the MetaX GPU video codec VPU hardware APIs, including device management (mcInit/mcSetDevice/mcDeviceDestroy), memory types (mcVpuMemType/mcVpuFrameInfo), encode flow (mcVpueOpen/mcVpueCtrl/mcVpuePutFrame/mcVpueGetFrame), decode flow (mcVpudOpen/mcVpudClose), multi-process codec, or VPU FFmpeg integration. Grounded in the official 视频编解码VPU编程指南 (CN_V05)."
---

# MXMACA 视频编解码 VPU 编程指南

版本：v1.0（2026-08-15）

本技能覆盖沐曦通用 GPU 视频编解码 VPU 硬件加速的软件开发方法：设备管理、内存管理、视频编码/解码流程与代码示例、多进程编解码、VPU 与 FFmpeg 集成。

证据口径：官方《视频编解码 VPU 编程指南》（PG-23005-020-F5_V05）随本 skill 打包：

- `references/maca-vpu-programming-guide-cn-v05.pdf`（原文，33 页）
- `references/maca_vpu_programming_guide_cn_v05.txt`（提取文本，带 `===== Page N =====` 标记）

用 `rg "mcVpueOpen|mcVpudOpen|mcVpuFrameInfo|mcVPUEncParamterType" references/maca_vpu_programming_guide_cn_v05.txt` 检索并引用 Page 标记。

## 系统架构（Page 2）

VPU 硬件编解码单元由 MCRUNTIME（`mcr/` 头文件）暴露给用户：设备管理（`mcInit`/`mcSetDevice`）、内存管理、编码（`mcVpue*`）与解码（`mcVpud*`）API。

## 设备管理（Page 3）

1. `mcInit()` 初始化设备。
2. `mcSetDevice()` 选择运行设备（device ID）。
3. 全部任务完成后 `mcDeviceDestroy()` 反初始化。

## 内存管理（Page 3-4）

- `mcVpuMemType` 枚举表示视频数据存储位置/类型：

```c
typedef enum {
    mcMemHost,        // 主机内存
    mcMemDevice,      // 设备内存
    mcHost3Plane,     // 主机内存，3 个地址分开存 YUV 通道
    mcDevice3Plane,   // 设备内存，3 个地址分开存 YUV 通道
    mcMemMappedHost,  // 主机和设备都可访问的地址
} mcVpuMemType;
```

- 帧数据用 `mcVpuFrameInfo` 结构体表示，含 `mem_type` 成员。
- `mcMemHost` / `mcMemDevice` / `mcMemMappedHost` 三种类型下，`addr` 和 `len` 分别为有效地址与长度。
- **解码暂不支持 `mcHost3Plane` 和 `mcDevice3Plane`。**

## 视频编码（Page 5-8）

### 支持编码标准（Page 5）

H.264、HEVC（H.265）、AV1、AVS2、JPEG 等（含 High 10 Profile / Level 6.2 等高级配置）。

### 编码流程（Page 5-6）

1. `mcInit()` 初始化设备。
2. `mcSetDevice()` 选择设备。
3. `mcVpueOpen(&encInst)` 声明编码器资源对象并初始化。
4. `mcVpueCtrl(encInst, mcSetEncAll, (void*)&cfg)` 配置编码参数（`mcVPUEncParamterType`）：

```c
mcVPUInst encInst;
mcVpueOpen(&encInst);
mcVPUEncParamterType cfg;
memset(&cfg, 0, sizeof(mcVPUEncParamterType));  // 配置清零
cfg.code_type = mcVpuH264;      // 编码标准
cfg.width  = 1920;              // 原始图片宽
cfg.height = 1080;              // 原始图片高
cfg.pixfmt = mcEncYuv420Planar; // 原始图片 yuv/rgb 格式
mcVpueCtrl(encInst, mcSetEncAll, (void*)&cfg);
```

5. `mcVpuePutFrame()` 将原始数据发送到编码器开始编码。原始/编码后数据都用 `mcVpuFrameInfo` 表示；`addr` 指向有效原始数据，`len` 为有效帧长。**输入帧 `addr` 内存由用户申请与释放。**
6. `mcVpueGetFrame()` 获取编码后数据（保存在 `mcVpuFrameInfo.addr`，长度在 `len`）。**该内存由编码器申请，用户使用后需调用 `mcVpueCtrl(encInst, mcFreeOutputFrame, (void*)&output_frame)` 释放。**

### 编码高级配置（Page 7-8）

`mcVpueCtrl` API 携带 `mcSetEncAll` 与 `mcVPUEncParamterType` 类型参数配置编码器（码率、GOP、profile/level 等字段见结构体定义）。

## 视频解码（Page 13-15）

### 支持解码标准（Page 13）

HEVC（H.265）、AVC（H.264）、AV1、AVS2、JPEG。

### 解码流程（Page 14）

1. `mcInit()` 初始化设备。
2. `mcSetDevice()` 设置 device ID。
3. 使用解码相关 API，如 `mcVpudOpen` 与 `mcVpudClose` 等。
4. 全部任务完成后 `mcDeviceDestroy()` 反初始化。

### 代码示例（Page 15）

```c
#include "mcr/mc_type.h"
#include "mcr/mc_vpu_api.h"
#include "mcr/mc_runtime_api.h"

mcVPUInst inst;
mcVpuFrameInfo frame;
mcVPUDecParameterType config;
// mcVpudOpen(&inst, ...) -> 循环: 送入码流 -> mcVpudGetFrame 取解码帧 -> mcVpudClose
```

## 多进程编解码（Page 18）

支持多进程同时使用 VPU 编解码资源（进程级隔离与资源管理见该节）。

## VPU 与 FFmpeg 集成（Page 19-21）

5.1 节给出 FFmpeg 编码/解码流程与代码示例（FFmpeg 命令行层使用见 `maca-ffmpeg` 技能）。

## 调试信息 / 术语（Page 22-27）

调试信息输出与术语/缩略语见 6.1-6.2 节。

## 使用原则

- 头文件：`mcr/mc_vpu_api.h`、`mcr/mc_runtime_api.h`、`mcr/mc_type.h`。
- 编码输入帧内存用户自管；编码输出帧内存编码器分配、需用 `mcFreeOutputFrame` 释放。
- 解码输入按 `mcVpuMemType` 选对内存类型；`mcHost3Plane`/`mcDevice3Plane` 暂不支持解码。
- 命令行级编解码优先走 `maca-ffmpeg`；底层 VPU C API 走本技能。

## 相关技能

| 场景 | 转到 |
|:-----|:-----|
| FFmpeg 命令行级编解码 | `maca-ffmpeg` |
| JPEG 硬件编解码库 mcJPEG | `maca-mcjpeg` |
| 运行时/设备上下文 API | `maca-runtime-api` |
| 平台/设备准备 | `maca-platform-guide`、`maca-mx-smi` |
