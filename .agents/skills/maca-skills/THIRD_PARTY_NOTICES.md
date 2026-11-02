# Third-Party Notices

本文件用于记录本仓库当前直接引用、分发或明确借鉴的第三方项目、资料与品牌资源。若上游声明发生变化，应以上游仓库、官网或原始文档中的最新说明为准。

## 1. External Repositories

### 1.1 `reference/agent-gpu-skills`

- 用途：作为 GPU Agent Skill 的结构组织、README 版式与部分方法论索引参考。
- 上游仓库：`https://github.com/slowlyC/agent-gpu-skills`
- 本仓库形式：当前 checkout 未包含该目录；仅作为历史/设计参考来源说明。
- 当前说明：如后续重新引入该目录，应同步补充本地 license / notice 核对。

### 1.2 `reference/cu-bridge`

- 用途：作为 CUDA -> MXMACA 迁移流程、工具链与示例命令参考。
- 上游仓库：`https://gitee.com/metax-maca/cu-bridge`
- 本仓库形式：当前 checkout 未包含该目录；当前分发依赖 `reference/cu-bridge-docs/` 中的 Markdown/图片/绘图资料与 skill 私有精炼参考。
- 许可：上游项目公开声明为 Apache License 2.0；当前 checkout 未打包上游 `LICENSE.txt`，如重新引入应同步保留。

### 1.3 `reference/cuda-agent`

- 用途：作为 CUDA 工程任务组织方式、问题描述风格与优化表达的参考材料。
- 本仓库形式：本地参考目录
- 当前说明：当前目录中未提供完整上游 license / notice 材料，因此本仓库仅保留引用说明，不在此替上游做许可判断。

## 2. Official Brand Assets

### 2.1 MetaX Official Logo

- 文件：`docs/assets/metax-logo-official.svg`
- 来源：`https://www.metax-tech.com/img/logo.svg`
- 用途：README 项目展示中的企业品牌识别
- 说明：该资源用于项目说明与来源标识，不意味着本仓库对 MetaX 品牌拥有任何额外权利。

## 3. Supplementary Technical Materials

### 3.1 `reference/cu-bridge-docs`

- 用途：保存本地整理的 cu-bridge 补充资料、图片/绘图和文档摘录，供维护和 skill 打包时参考。
- 内容来源：本地维护资料、官方文档导出件与内部整理件
- 说明：这些资料主要作为补充参考存在，不自动等同于开源再许可；若需对外分发或复用，应逐项确认原始来源和权利边界。

## 4. Referenced External Documentation

本仓库多个 skill 的 `references/*.md` 会引用公开在线资料，包括但不限于：

- NVIDIA CUDA C++ Best Practices Guide
- NVIDIA Nsight Compute Profiling Guide
- NVIDIA Nsight Systems User Guide
- NVIDIA CUDALibrarySamples / NVBench 等公开仓库
- MetaX 官网与公开项目页

这些内容当前主要以链接、引用路径或方法论映射的形式出现，并未完整镜像到本仓库。对于这类资料，本仓库仅做来源引用，不主张其版权或许可。

## 5. Practical Rule

- 需要分发的内容，优先放入本仓库自有文档或 skill 私有 `references/`
- 引用第三方仓库或官网内容时，保留来源链接与必要说明
- 如果上游未提供明确 license，不要擅自写成“按某许可证分发”
- 如需扩大第三方内容的拷贝范围，先补充来源核对与许可确认
