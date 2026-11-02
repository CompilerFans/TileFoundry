---
name: maca-ffmpeg
description: "Use when building, reviewing, or debugging FFmpeg command lines on MetaX/MXMACA hardware, including metax hardware encoders/decoders (h264_mxenc, hevc_mxenc, mjpeg_mxenc, h264_mxvid, hevc_mxvid, av1_mxvid, avs2_mxvid, mjpeg_mxvid), host/device hwaccel modes, metax hardware filters (scale_metax, overlay_metax, drawbox_metax, crop_metax, hwupload_metax), or composite transcode pipelines. Grounded in the official FFmpeg 命令行使用手册 (CN_V04)."
---

# MXMACA FFmpeg 命令行使用手册

版本：v1.0（2026-08-15）

本技能覆盖 MXMACA® 软件栈下 FFmpeg 命令行工具的使用方法：MetaX 硬件编码器/解码器、host/device 两种 hwaccel 模式、MetaX 硬件 filter，以及复合型转码/合成命令行。

证据口径：官方《FFmpeg 命令行使用手册》（OG-23052-020-F5_V04，2026-03-27）随本 skill 打包：

- `references/maca-ffmpeg-commandline-guide-cn-v04.pdf`（原文，20 页）
- `references/maca_ffmpeg_commandline_guide_cn_v04.txt`（提取文本，带 `===== Page N =====` 标记）

用 `rg "scale_metax|hevc_mxenc|hwaccel" references/maca_ffmpeg_commandline_guide_cn_v04.txt` 检索并引用 Page 标记。

## 适用产品（Page 1）

MXC500 系列（曦云 C500、C500X、C550、C550-PL、C588），曦思 N260，曦索 X206。

## 硬件编解码器

- **编码器**（Page 2）：`h264_mxenc`、`hevc_mxenc`、`mjpeg_mxenc`。用 `ffmpeg -h encoder=hevc_mxenc` 查看参数。
- **解码器**（Page 6）：`h264_mxvid`、`hevc_mxvid`、`av1_mxvid`、`avs2_mxvid`、`mjpeg_mxvid`。解码只支持 **NV12** 像素格式输出，支持 8-bit 与 10-bit 位深。

### 编码参数要点（Page 2-5，以 `-h encoder=...` 输出为准）

- `-preset`：`veryfast(0)/faster(1)/fast(2)/medium(3)/slow(4)/slower(5)`；h264 默认 `faster`，hevc 默认 `fast`
- `-profile`：h264 支持 `auto/baseline/main/high/high10`；hevc 支持 `auto/main/mainstillpicture/main10/rext`
- `-level`：h264 到 6.2（`-1`=auto）；hevc 到 6.2（`-1`=auto）
- `-tune`：`auto/psnr`
- `-rc`：`auto/cbr/vbr/crf/constqp`（码率控制模式）
- 支持像素格式：`yuv420p yuv420p10le nv12 p010le metax`

## 解码 / 转码：host vs device 模式（Page 6-7）

硬解硬编有 2 种模式：

- **device 模式**：解码后图像一直保存在 device 内存，供编码器/filter 使用（性能更高）：
  ```bash
  ffmpeg -hwaccel metax -hwaccel_output_format metax -c:v hevc_mxvid -i input.ts -c:v hevc_mxenc -c:a copy -y output.mp4
  ```
- **host 模式**：解码后 yuv 拷贝到系统内存，供其他模块使用（性能低于 device 模式）：
  ```bash
  ffmpeg -c:v hevc_mxvid -i input.ts -c:v hevc_mxenc -c:a copy -y output.mp4
  ```

## 支持卡选择（Page 8）

用 `-init_hw_device` 选择设备，`metax:0` 表示第一张卡：

```bash
ffmpeg -init_hw_device metax:0 -hwaccel metax -hwaccel_output_format metax -c:v hevc_mxvid -i input.ts -c:v hevc_mxenc -c:a copy -y output.mp4
```

## 硬件 Filter（Page 9-13）

每个 filter 可用 `ffmpeg -h filter=<name>` 查看当前版本参数。关键参数：

| Filter | 用途 | 关键参数 |
|:--|:--|:--|
| `scale_metax` | 转换图像格式和分辨率 | `w/h`（默认 iw/ih）、`format`、`in_left/top/right/bottom`、`out_left/top/right/bottom`、`flags`（sync/blur/bicubic/bilinear）、`window_size`（3 或 5，默认 3） |
| `scale_metax_bsh` | 转换格式/分辨率，速度较快 | 同 `scale_metax`；适用于缩放宽高与原视频接近的场景 |
| `overlay_metax` | 图像叠加/融合 | `x/y`（覆盖位置，默认 0）、`b`（是否融合，默认 0 不融合） |
| `drawbox_metax` | 画框 | `x/y`、`w/width`、`h/height`、`c/color`（默认 black）、`t/thickness`（默认 3） |
| `crop_metax` | 裁剪 | `w/out_w`、`h/out_h`、`x/y`（默认居中 `(in-out)/2`） |
| `hwupload_metax` | 图像从系统内存拷到设备内存，配合其他 filter | `device`（硬件卡编号，默认 0） |

### filter 使用示例

host 模式缩放（需先 `hwupload_metax`，再 `hwdownload`）：
```bash
ffmpeg -c:v h264_mxvid -i 1920x1080_24fps_h264_mm01.mp4 -vf hwupload_metax,scale_metax=w=960:h=540:format=yuv420p,hwdownload -c:v hevc_mxenc -y output.mp4
```

device 模式缩放（device 帧直接进 filter，无需 hwupload/hwdownload）：
```bash
ffmpeg -hwaccel metax -hwaccel_output_format metax -c:v h264_mxvid -i 1920x1080_24fps_h264_mm01.mp4 -vf scale_metax=w=640:h=320:format=yuv420p -c:v hevc_mxenc -y output.mp4
```

叠加水印（host/device 混合，Page 11）：
```bash
ffmpeg -c:v h264_mxvid -i 1920x1080_24fps_h264_mm01.mp4 -i 001_176x144_I420_b.jpeg \
  -filter_complex "[0:v]hwupload_metax[base],[1:v]hwupload_metax[overlay],[base][overlay]overlay_metax=x=20:y=20" \
  -c:v h264_mxenc -y output_jpeg.mp4
```

## 复合型 FFmpeg 命令行（Page 14-15）

### 多路视频合成一路（2x2 拼接，Page 14）
4 路 1080p 缩放后按位置 overlay 合成 1 路 1080p：
```bash
ffmpeg -hwaccel mxvid -c:v h264_mxvid -i xxx0.mp4 -hwaccel mxvid -c:v h264_mxvid -i xxx1.mp4 \
  -hwaccel mxvid -c:v h264_mxvid -i xxx2.mp4 -hwaccel mxvid -c:v h264_mxvid -i xxx3.mp4 \
  -filter_complex "[0:v]scale_metax=w=1920:h=1080[base];[0:v]scale_metax=w=960:h=540[v1];[1:v]scale_metax=w=960:h=540[v2];[2:v]scale_metax=w=960:h=540[v3];[3:v]scale_metax=w=960:h=540[v4];[base][v1]overlay_metax=x=0:y=0[o1];[o1][v2]overlay_metax=x=960:y=0[o2];[o2][v3]overlay_metax=x=0:y=540[o3];[o3][v4]overlay_metax=x=960:y=540" \
  -c:v h264_mxenc -y -f mp4 xxx4.mp4
```

### 一路视频转码多路（Page 14）
用 `-map 0` + 不同 `-preset/-rc/-b:v` 输出 4 路：
```bash
ffmpeg -i xxx0.mp4 -map 0 -c:v hevc_mxenc -preset faster -rc vbr -b:v 1M -y output1.mp4 \
  -map 0 -c:v hevc_mxenc -preset fast -rc vbr -b:v 2M -y output2.mp4 \
  -map 0 -c:v hevc_mxenc -preset medium -rc vbr -b:v 2M -y output3.mp4 \
  -map 0 -c:v hevc_mxenc -preset fast -rc crf -qp 23 -y output4.mp4
```

### PNG 添加水印（Page 14）
PNG 需转 `bgra` 后走 `hwupload_metax,scale_metax=format=bgra`，合成后再转回 `nv12`：
```bash
ffmpeg -hwaccel mxvid -c:v h264_mxvid -i Bosphorus.mp4 -i 0023.png \
  -filter_complex "[0:v]scale_metax=format=bgra[in0];[1:v]hwupload_metax,scale_metax=format=bgra[in1];[in0][in1]overlay_metax=x=960:y=540:b=1[ov3];[ov3]scale_metax=format=nv12" \
  -c:v h264_mxenc -f mp4 -y BrosOver.mp4
```

### 多路解码 / 多路转码（Page 14-15）
多路解码：每路输入用 `-hwaccel metax -c:v h264_mxvid -i`，各用 `-map N:v` 输出 yuv。
多路转码：多路输入分别 `-map N` + `-c:v hevc_mxenc` 输出多路 mp4。

## 使用原则

- 先看 `ffmpeg -h encoder=<name>` / `-h decoder=<name>` / `-h filter=<name>`，以本机版本输出为准；本技能给出的是手册记载的参数集合。
- 硬解硬编尽量走 **device 模式**（`-hwaccel metax -hwaccel_output_format metax`）以获得更高性能；host 模式用于需要系统内存输出/其他模块消费的场景。
- 硬件 filter 在 host 模式需 `hwupload_metax`（+ 必要时 `hwdownload`），device 模式可直接作用于 device 帧。

## 相关技能

| 场景 | 转到 |
|:-----|:-----|
| 底层视频编解码 VPU 编程 API（非命令行） | `maca-vpu` |
| JPEG 硬件编解码库 mcJPEG 编程 API | `maca-mcjpeg` |
| 平台/设备准备 | `maca-platform-guide`、`maca-mx-smi` |
| 运行时/设备上下文 API | `maca-runtime-api` |
