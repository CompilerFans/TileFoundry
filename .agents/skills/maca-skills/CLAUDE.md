# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

面向 MetaX GPU / MXMACA 平台的 Agent Skills 集合（26 个 skill）。每个 skill 是 `maca-skills/` 下的独立目录，至少包含 `SKILL.md`（技能定义）；多数 skill 还会带 `references/`（参考文档），但少数工具类 skill 只提供 `SKILL.md` 和 `agents/`。默认安装到 Codex，同时兼容 Claude Code、Gemini CLI 与 Cursor。

参考资料来源：
- `reference/cu-bridge-docs/`：本地整理的 cu-bridge 补充资料
- `reference/cuda-agent/`：本地 CUDA agent 参考材料
- `reference/metax-docs/`：MetaX GPU 官方 PDF 总参考源

当前仓库没有 `.gitmodules`，不需要执行 submodule 初始化。

根目录文档分工：`README.md` / `README_EN.md` 是面向用户的主文档（主流程 mermaid 图、PDCA 四阶段、7 条 skill 调用链），`maca-skills-summary.md` 是 skill 能力总览，`INSTALL.md` 是安装指南，`AGENTS.md` 是面向通用 agent 的姊妹指南（内容与本文件平行），`docs/maca-kernel-workflow-skill-stages.csv` 是主流程阶段↔skill 分工的机器可读清单（改路由关系时同步维护）。

## 常用命令

```bash
# 安装 skill
bash install.sh                    # Codex（默认）-> ~/.agents/skills/
bash install.sh --agent claude     # Claude Code -> ~/.claude/skills/
bash install.sh --agent gemini     # Gemini CLI -> ~/.gemini/skills/
bash install.sh --agent cursor     # Cursor -> ~/.cursor/skills/
bash install.sh --copy             # 全量复制模式（不使用软链接）

# 脚本语法检查（本仓库没有自动化测试套件，改 install.sh / update-docs.sh 后先跑这个）
bash -n install.sh update-docs.sh

# 文档更新（依赖 pypdf: python -m pip install pypdf）
bash update-docs.sh                                                          # 批量刷新
python scripts/extract_pdf_text.py --pdf <in>.pdf --out <out>.txt --force    # 单个刷新

# 参考内容检索
rg -n "关键词" maca-skills/*/references/*.txt
```

## 仓库结构

每个 skill 目录结构：

```
maca-skills/maca-<topic>-skill/
├── SKILL.md              # 技能定义（frontmatter + 使用指南），会被复制到目标工具
├── agents/
│   └── openai.yaml       # OpenAI 兼容 agent 的显示配置（display_name, short_description, default_prompt）
├── references/           # 参考文档（按 skill 需要提供）
│   ├── *.pdf             # 原始 PDF（部分 skill）
│   ├── *.txt             # 提取后的可检索文本，带 ===== Page N ===== 标记
│   └── *.md              # 手写的索引/地图/检查清单（方法论类 skill）
└── scripts/              # 专用脚本（仅 maca-cpp-programming-skill 包含）
```

完整的 skill 列表见 `install.sh` 中的 `SKILLS` 关联数组，或直接 `ls maca-skills/`。

## 安装机制

`install.sh` 的**混合模式**（默认）：
- skill 目录本身：在目标路径创建真实目录
- `SKILL.md`：复制真实文件（大多数 agent 工具不识别软链接）
- `references/`、`scripts/` 等子目录（如存在）：软链接回本仓库，便于 `update-docs.sh` 更新后自动同步

修改 `SKILL.md` 后需重新执行 `install.sh` 才会同步到目标工具；修改 `references/` 内容则通过软链接自动生效。

## Skill 分类与路由

23 个 skill 按职责分为 5 组，但路由主干是 `maca-kernel-dev-and-opt`，其他组都是围绕这条主线展开的专题能力：

- **平台与运维**（2）：`maca-platform-guide`、`maca-mx-smi`
- **编程与工具链**（9）：`maca-cpp-programming`、`maca-runtime-api`、`maca-triton`、`maca-tilelang`、`maca-cute`、`maca-mxcc-compiler-guide`、`maca-mxcc-builtins`、`maca-mxcc-options`、`maca-cu-bridge-porting`
- **性能优化**（7）：`maca-kernel-profiling`、`maca-kernel-doctor`、`maca-profiling-tools`、`maca-kernel-optimization`、`maca-parallel-patterns`、`maca-runtime-optimization`、`maca-gemm-optimization`
- **库与框架**（4）：`maca-mcblas-api`、`maca-cub`、`maca-mcthrust-api`、`maca-mcpytorch`
- **媒体编解码**（3）：`maca-ffmpeg`、`maca-mcjpeg`、`maca-vpu`
- **编排主干**（1）：`maca-kernel-dev-and-opt`

Skill 之间有显式路由关系（SKILL.md 中的 triage 规则）；默认先进入 `maca-kernel-dev-and-opt`，再按问题类型分流到实现、profiling、优化或诊断 skill。比如 `maca-kernel-optimization` 会把瓶颈未明的问题交回主流程，由主流程再导向 `maca-kernel-profiling`，把结构选择问题交回 `maca-parallel-patterns`。

另有 3 个待建（TBC）skill 占位：`maca-benchmark-design`、`maca-perf-model`、`maca-test-framework`，仅在 README 与 workflow CSV 中登记，尚未实现。

## 参考资料的两种模式

- **API 类 skill**：同时提供 PDF 原文和提取后的 `.txt`，用 `rg` + 页码标记（`===== Page N =====`）检索。含：mcblas、mccub、mcthrust、runtime-api、mxcc-compiler-guide、mxcc-builtins、mx-smi、mcpytorch、platform-guide、profiling-tools、cpp-programming（后者另带手写 guide-map.md、Markdown 章节导出与 memcpy_async API 使用手册），以及 ffmpeg、mcjpeg、vpu（媒体编解码三件套）。
- **方法论类 skill**：使用手写的 `.md` 地图/索引/检查清单，无 PDF 提取物。含：kernel-dev-and-opt（工作流检查清单）、kernel-optimization、kernel-profiling、kernel-doctor、parallel-patterns、runtime-optimization、gemm-optimization、cu-bridge-porting、cute、triton、tilelang。

新增 PDF 的固定流程：放入对应 skill 的 `references/`（snake_case 文件名）→ 在 `update-docs.sh` 注册 `extract` 调用 → 在 `install.sh` 的 `verify_agent` 中加 `check` 验证项。

## 添加新 Skill 的步骤

1. 在 `maca-skills/` 下新建 `maca-<topic>-skill/` 目录，创建 `SKILL.md`，并按需添加 `references/`。
2. 在 `install.sh` 的 `SKILLS` 关联数组中注册：`SKILLS[maca-<topic>]="maca-skills/maca-<topic>-skill"`。
3. 创建 `agents/openai.yaml` 配置显示信息。
4. 如有 PDF 需提取：在 `update-docs.sh` 中追加 `extract_pdf_text.py` 调用，并在 `install.sh` 的 `verify_agent` 中增加 `check` 验证项。

## SKILL.md 格式规范

顶部需包含 YAML frontmatter：

```yaml
---
name: maca-<topic>         # kebab-case，与 install.sh SKILLS 数组 key 一致（不带 -skill 后缀）
description: <单行描述>    # Agent 用于触发 skill 的匹配描述
---
```

注意命名差异：目录名使用 `maca-<topic>-skill`（带 `-skill` 后缀），frontmatter `name` 和 `install.sh` key 使用 `maca-<topic>`（不带后缀）。

## 编码风格与命名约定

- 提取的 `.txt` 文件名使用 snake_case。
- Python 4 空格缩进，Bash 使用 POSIX 风格 + 大写配置变量。
- 注释用中文或双语，仅在有帮助时添加。

## 验证原则（无自动化测试套件）

本仓库没有 `tests/` 目录，验证方式为脚本内置检查 + 手工 spot-check：

- 改 `install.sh` / `update-docs.sh` 后先跑 `bash -n install.sh update-docs.sh` 做语法检查。
- 安装验证：重装目标 agent 后检查脚本末尾的 verify 输出（SKILL.md 与关键 references 的存在性检查，应全部 OK）。
- 更新 references 后：`bash update-docs.sh` 重新生成提取文本，再 `rg` spot-check（页码标记 `===== Page N =====` 是否保留、函数名是否可检索）。
- 低影响的文档措辞、元数据文案改动：手工验证即可，不额外增加独立测试。

## Commit 与 PR 规范

- 短祈使句主题，适用时加 `feat:` / `docs:` 前缀。
- 每个 commit 限定在一个 skill 或一个维护任务。
- PR 需说明：哪些 skill 目录变了、生成文本是否已刷新、如何验证结果。
- 仅在 skill 的用户行为有变化时才附示例查询或截图。
