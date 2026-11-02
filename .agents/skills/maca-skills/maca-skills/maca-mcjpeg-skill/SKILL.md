---
name: maca-mcjpeg
description: "Use when writing, porting, reviewing, or debugging code against the mcJPEG hardware JPEG codec library on MetaX GPUs, including decode flow (mcjpegCreateSimple/mcjpegJpegStateCreate/mcjpegGetImageInfo/mcjpegDecode), encode flow (mcjpegEncoderStateCreate/mcjpegEncoderParamsCreate/mcjpegEncodeYUV/mcjpegEncodeImage/mcjpegEncodeRetrieveBitstream), output formats, chroma subsampling, or device allocators. Grounded in the official mcJPEG 编程指南 (CN_V03)."
---

# MXMACA mcJPEG 编程指南

版本：v1.0（2026-08-15）

本技能覆盖沐曦通用 GPU 上的 mcJPEG 硬件 JPEG 编解码库 API：解码流程、编码流程、类型/枚举声明与设备内存分配器。

证据口径：官方《mcJPEG 编程指南》（CN_V03）随本 skill 打包：

- `references/maca-mcjpeg-programming-guide-cn-v03.pdf`（原文，31 页）
- `references/maca_mcjpeg_programming_guide_cn_v03.txt`（提取文本，带 `===== Page N =====` 标记）

用 `rg "mcjpegDecode|mcjpegEncode|mcjpegStatus" references/maca_mcjpeg_programming_guide_cn_v03.txt` 检索并引用 Page 标记。

## 概述（Page 1-2）

mcJPEG 提供硬件 JPEG 解码器与编码器，支持多 GPU。

- **解码器**：解析 JPEG 图像（宽/高/分量数/色度子采样），输出多种格式。
- **编码器**：YUV/RGB 输入编码为 JPEG 码流。
- **多 GPU 支持**：可绑定多个设备句柄（见 `mcjpegCreateEx` 设备分配器）。

## JPEG 解码

### 解码流程（Page 3-5）

1. `mcjpegCreateSimple()` 或 `mcjpegCreateEx()` 创建 mcJPEG 库句柄。
2. `mcjpegJpegStateCreate(handle, &jpeg_handle)` 创建 JPEG 状态。
3. `mcjpegGetImageInfo()` 解析图像宽/高/分量数/色度子采样（用于分配输出 GPU 内存）。
4. `mcjpegDecode()` 解码到输出缓冲区。
5. `mcjpegJpegStateDestroy()` + `mcjpegDestroy()` 释放。

### 辅助函数（Page 5）

```c
mcjpegStatus_t mcjpegGetProperty(libraryPropertyType type, int *value);
mcjpegStatus_t mcjpegCreate(mcjpegBackend_t backend, mcjpegHandle_t *handle, mcjpeg_dev_allocator allocator);
mcjpegStatus_t mcjpegCreateSimple(mcjpegHandle_t *handle);
mcjpegStatus_t mcjpegCreateEx(mcjpegBackend_t backend, mcjpegDevAllocator_t *dev_allocator,
                              mcjpegPinnedAllocator_t *pinned_allocator, unsigned int flags,
                              mcjpegHandle_t *handle);
mcjpegStatus_t mcjpegDestroy(mcjpegHandle_t handle);
mcjpegStatus_t mcjpegJpegStateCreate(mcjpegHandle_t handle, mcjpegJpegState_t *jpeg_handle);
mcjpegStatus_t mcjpegJpegStateDestroy(mcjpegJpegState handle);
```

### 解码 API（Page 13-14）

```c
mcjpegStatus_t mcjpegGetImageInfo(
    mcjpegHandle_t handle, const unsigned char *data, size_t length,
    int *nComponents, mcjpegChromaSubsampling_t *subsampling,
    int *widths, int *heights);

mcjpegStatus_t mcjpegDecode(
    mcjpegHandle_t handle, mcjpegJpegState_t jpeg_handle,
    const unsigned char *data, size_t length,
    mcjpegOutputFormat_t output_format,
    mcjpegImage_t *destination, mcStream_t stream);
```

`mcjpegDecode` 支持 `mcStream_t` 指定异步任务流。

### 输出格式（Page 11，表 2.1）

| `mcjpegOutputFormat_t` | 含义 |
|:--|:--|
| `MCJPEG_OUTPUT_UNCHANGED` | 返回原图格式，不做转换 |
| `MCJPEG_OUTPUT_RGB` | planar RGB |
| `MCJPEG_OUTPUT_BGR` | planar BGR |
| `MCJPEG_OUTPUT_RGBI` | 交错 RGB |
| `MCJPEG_OUTPUT_BGRI` | 交错 BGR |
| `MCJPEG_OUTPUT_Y` | 仅 Y 分量 |
| `MCJPEG_OUTPUT_YUV` | YUV planar |

## JPEG 编码

### 编码先决步骤（Page 19-20）

1. `mcjpegEncoderStateCreate()` 创建编码器状态。
2. `mcjpegEncoderParamsCreate()` 创建编码参数句柄。
3. `mcjpegEncoderParamsSetEncoding()` 设置编码格式；`mcjpegEncoderParamsSetQuality()` 设置质量；`mcjpegEncoderParamsSetSamplingFactors()` 设置采样因子。
4. `mcjpegEncodeGetBufferSize()` 查询输出码流大小。
5. `mcjpegEncodeYUV()` / `mcjpegEncodeImage()` 编码。
6. `mcjpegEncodeRetrieveBitstream()` / `mcjpegEncodeRetrieveBitstreamDevice()` 取码流。
7. `mcjpegEncoderParamsDestroy()` + `mcjpegEncoderStateDestroy()` 释放。

### 编码 API（Page 19-25）

```c
mcjpegStatus_t mcjpegEncoderStateCreate(mcjpegHandle_t handle, mcjpegEncoderState_t *enc_state);
mcjpegStatus_t mcjpegEncoderStateDestroy(mcjpegEncoderState_t enc_state);
mcjpegStatus_t mcjpegEncoderParamsCreate(mcjpegEncoderState_t enc_state, mcjpegEncoderParams_t *params);
mcjpegStatus_t mcjpegEncoderParamsDestroy(mcjpegEncoderParams_t params);
mcjpegStatus_t mcjpegEncoderParamsSetEncoding(mcjpegEncoderParams_t params, mcjpegInputFormat_t fmt);
mcjpegStatus_t mcjpegEncoderParamsSetQuality(mcjpegEncoderParams_t params, int quality);
mcjpegStatus_t mcjpegEncoderParamsSetSamplingFactors(mcjpegEncoderParams_t params, ...);
mcjpegStatus_t mcjpegEncodeGetBufferSize(mcjpegEncoderParams_t params, size_t *size);
mcjpegStatus_t mcjpegEncodeYUV(mcjpegEncoderParams_t params, const void *input, void *output);
mcjpegStatus_t mcjpegEncodeImage(mcjpegEncoderParams_t params, const mcjpegImage_t *image, void *output);
mcjpegStatus_t mcjpegEncodeRetrieveBitstream(mcjpegEncoderParams_t params, void *output, size_t *size);
mcjpegStatus_t mcjpegEncodeRetrieveBitstreamDevice(mcjpegEncoderParams_t params, void *output, size_t *size);
```

## 类型与枚举

- `mcjpegBackend_t`：`MCJPEG_BACKEND_DEFAULT = 0`（Page 22）
- `mcjpegStatus_t`：API 返回码（Page 7）
- `mcjpegChromaSubsampling_t`：JPEG 色度子采样（Page 8-9）
- `mcjpegImage_t`：图像描述（Page 6）
- 设备内存分配器：`mcjpegDevAllocator_t`、`mcjpegPinnedAllocator_t`（Page 5-6）

## 使用原则

- 先 `mcjpegGetImageInfo()` 解析尺寸再分配输出 GPU 内存，避免按猜测尺寸分配。
- 解码输出格式按下游需求选择（RGB/BGR 双 planar 与 interleaved 四选，YUV/Y 用于视频管线）。
- 编码质量/采样因子通过 params 辅助函数设置，编码输出码流通过 `mcjpegEncodeRetrieveBitstream*` 取回。

## 相关技能

| 场景 | 转到 |
|:-----|:-----|
| FFmpeg 命令行级编解码（含 mjpeg_mxenc/mjpeg_mxvid） | `maca-ffmpeg` |
| 底层视频编解码 VPU 编程 API | `maca-vpu` |
| 设备/上下文运行时 API | `maca-runtime-api` |
| 平台/设备准备 | `maca-platform-guide`、`maca-mx-smi` |
