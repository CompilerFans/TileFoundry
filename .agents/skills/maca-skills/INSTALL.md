# 安装指南

## 安装目标

```bash
bash install.sh                    # Codex (默认)
bash install.sh --agent claude     # Claude Code
bash install.sh --agent gemini     # Gemini CLI
bash install.sh --agent cursor     # Cursor
```

## 安装前准备

当前仓库没有 `.gitmodules`，安装不需要初始化 submodule。随仓库分发的参考资料包括：

- `reference/cu-bridge-docs/`：本地整理的 cu-bridge 补充资料
- `reference/cuda-agent/`：紧凑 CUDA/GPU 方法论参考
- `reference/metax-docs/`：MetaX GPU 官方 PDF 总参考源

`maca-cu-bridge-porting` 默认使用 skill 私有 `references/` 中的精炼迁移说明，不依赖额外 submodule。

如果你的目标是算子 / Kernel 开发与优化，默认先按 `maca-kernel-dev-and-opt` 的主流程使用其它专题 skill，再做迁移、实现或调优分流。

## 安装方式

默认使用**混合模式**安装：

- skill 目录：真实目录（多数工具不识别软链接目录）
- `SKILL.md`：复制真实文件（多数工具不识别软链接的 SKILL.md）
- 其余文件（`references/`、`scripts/` 等）：软链接到项目目录，便于更新同步

使用 `--copy` 进行全量复制（适用于无法软链接的场景）：

```bash
bash install.sh --copy
```

## 文档更新（可选）

本仓库已内置从 PDF 提取的可检索文本（`references/*.txt`）。如需重新生成：

```bash
bash update-docs.sh
```

## 验证

安装脚本会做基础验证（`SKILL.md` 与关键 references 是否存在）：

```bash
bash install.sh
```
