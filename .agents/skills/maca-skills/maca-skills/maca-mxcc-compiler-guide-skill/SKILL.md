---
name: maca-mxcc-compiler-guide
description: "Use when mxcc build workflow questions involve command structure, supported input files, compile/link stages, separate compilation, device linking, build/link errors, examples, compiler terminology, or V05 guide lookup."
---

# mxcc 编译器用户指南 (CN V05)

本技能是 `maca-kernel-dev-and-opt` 工作流下的编译构建卫星；当主流程已经确定要进入编译、链接或构建排障阶段时，再用本技能做指南检索与页码引用。具体编译选项含义和调优取舍转到 `maca-mxcc-options`。

## When to use
- Questions about `mxcc` command structure, supported input files, compile/link stages, device linker behavior, or examples for MuXi/MetaX GPUs.
- Questions that reference OG-23026-020-F5_V05 or the 2025-02-18 V05 guide.

## Primary reference
- `references/mxcc_compiler_user_guide_cn_v05.txt`
  - Contains extracted text with page markers like `===== Page N =====`.
  - 对应仓库总参考：`reference/metax-docs/曦云系列_通用GPU_mxcc编译器用户指南_CN_V05.pdf`

## Workflow
1. Extract keywords from the user question (option flags, 章节标题, terms).
2. Search the reference using `rg`:
   - `rg -n "关键词" references/mxcc_compiler_user_guide_cn_v05.txt`
   - For flags, include `--` before the pattern, e.g. `rg -n -- "--use-fast-math" references/mxcc_compiler_user_guide_cn_v05.txt`.
   - 只有当 option flag 出现在编译/链接流程上下文中才在本技能内检索；flag 含义、取值、性能或精度取舍转到 `maca-mxcc-options`。
3. Read nearby lines and note the closest page marker for citation.
4. Answer in Chinese unless the user asks otherwise. Include the page number when you cite details.
5. If the question appears to target a different version, state this skill is V05 (2025-02-18) and ask whether they want other versions.

## Extraction limitations
- Text was extracted with `pypdf`, so tables and formatting may be flattened.
- If a table or option list is unclear, call it out and, if needed, re-check the PDF page.

## Do not
- Do not invent options or behaviors not present in the V05 guide.
- Do not assume compatibility with other SDK versions without evidence.

## 编译器 builtin 函数

V05 mxcc 编译器用户指南不是 `__builtin_mxc_*` API 手册。遇到 builtin、MMA 指令、全局加载、shared-memory transpose、shuffle 或 byte permutation 问题，转到 `maca-mxcc-builtins`，并在当前 SDK 头文件中现场核对符号。

## 编译器优化选项

具体选项含义、数值精度取舍、寄存器/资源限制和 `-mllvm` 透传转到 `maca-mxcc-options`。本技能只在编译流程示例中引用必要选项，并按 V05 指南定位页码。

## 编译器工具链常见用法

### 单文件编译
```bash
mxcc -O3 kernel.maca -o kernel
```

本技能示例优先使用 V05 指南明确覆盖的 `.maca` 输入。若当前 SDK/项目还接受 `.cu`，先用 `mxcc --help` 或实际编译验证，再把它作为项目局部事实记录。

### 分离编译 + 链接
```bash
mxcc -c a.maca -o a.o
mxcc -c b.maca -o b.o
mxcc a.o b.o -o a.out
```

### 设备链接（跨文件设备函数调用）
```bash
mxcc -fgpu-rdc -c a.maca -o a.o
mxcc -fgpu-rdc -c b.maca -o b.o
mxcc -fgpu-rdc --maca-link a.o b.o -o a.out
```

### 调试构建
```bash
mxcc -g -device-debug -lineinfo kernel.maca -o kernel
```

### 预处理查看宏展开
```bash
mxcc -E kernel.maca
```

> 示例见参考文档 Page 18-19（第 5 章）。

## 相关技能

- 编译后 kernel 性能分析 → `maca-kernel-profiling`
- CUDA → MXMACA 迁移 → `maca-cu-bridge-porting`
- Runtime API 查询 → `maca-runtime-api`
- mcBLAS API → `maca-mcblas-api`
- mcCUB API → `maca-cub`
