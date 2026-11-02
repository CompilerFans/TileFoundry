#!/bin/bash
# MACA Skill 安装脚本
# 用法: bash install.sh [--agent codex|claude|gemini|cursor] [--copy]
#
# 默认安装到 Codex。使用 --agent 选择目标工具。
#
# 安装模式（默认混合模式）:
#   - skill 目录: 真实目录（多数工具不识别软链接目录）
#   - SKILL.md: 复制真实文件
#   - references、scripts 等子目录/文件: 软链接到项目目录
# --copy  全量复制模式（适用于无法软链接的场景）

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

AGENT="codex"
COPY_MODE=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --agent) AGENT="$2"; shift 2 ;;
        --copy)  COPY_MODE=true; shift ;;
        -h|--help)
            echo "用法: bash install.sh [--agent codex|claude|gemini|cursor] [--copy]"
            echo ""
            echo "安装到:"
            echo "  bash install.sh                    # Codex (默认)"
            echo "  bash install.sh --agent claude     # Claude Code (~/.claude/skills/)"
            echo "  bash install.sh --agent gemini     # Gemini CLI (~/.gemini/skills/)"
            echo "  bash install.sh --agent cursor     # Cursor (~/.cursor/skills/)"
            echo ""
            echo "选项:"
            echo "  --copy  全量复制（适用于无法软链接的场景）"
            exit 0
            ;;
        *) echo "未知参数: $1"; exit 1 ;;
    esac
done

get_skill_dir() {
    case $1 in
        cursor) echo "${HOME}/.cursor/skills" ;;
        claude) echo "${HOME}/.claude/skills" ;;
        codex)  echo "${HOME}/.agents/skills" ;;
        gemini) echo "${HOME}/.gemini/skills" ;;
        *)      echo "Unknown agent: $1" >&2; return 1 ;;
    esac
}

if [ ! -d "$SCRIPT_DIR/maca-skills/maca-triton-skill" ]; then
    echo "错误: 未找到 maca-skills/maca-triton-skill/ 目录"
    echo "请在项目根目录下运行此脚本"
    exit 1
fi

declare -A SKILLS
SKILLS[maca-triton]="maca-skills/maca-triton-skill"
SKILLS[maca-platform-guide]="maca-skills/maca-platform-guide-skill"
SKILLS[maca-mcblas-api]="maca-skills/maca-mcblas-api-skill"
SKILLS[maca-mx-smi]="maca-skills/maca-mx-smi-skill"
SKILLS[maca-mcpytorch]="maca-skills/maca-mcpytorch-skill"
SKILLS[maca-mxcc-compiler-guide]="maca-skills/maca-mxcc-compiler-guide-skill"
SKILLS[maca-cpp-programming]="maca-skills/maca-cpp-programming-skill"
SKILLS[maca-runtime-api]="maca-skills/maca-runtime-api-skill"
SKILLS[maca-cu-bridge-porting]="maca-skills/maca-cu-bridge-porting-skill"
SKILLS[maca-cub]="maca-skills/maca-cub-skill"
SKILLS[maca-mcthrust-api]="maca-skills/maca-mcthrust-api-skill"
SKILLS[maca-kernel-optimization]="maca-skills/maca-kernel-optimization-skill"
SKILLS[maca-kernel-profiling]="maca-skills/maca-kernel-profiling-skill"
SKILLS[maca-kernel-doctor]="maca-skills/maca-kernel-doctor-skill"
SKILLS[maca-profiling-tools]="maca-skills/maca-profiling-tools-skill"
SKILLS[maca-parallel-patterns]="maca-skills/maca-parallel-patterns-skill"
SKILLS[maca-runtime-optimization]="maca-skills/maca-runtime-optimization-skill"
SKILLS[maca-gemm-optimization]="maca-skills/maca-gemm-optimization-skill"
SKILLS[maca-tilelang]="maca-skills/maca-tilelang-skill"
SKILLS[maca-cute]="maca-skills/maca-cute-skill"
SKILLS[maca-kernel-dev-and-opt]="maca-skills/maca-kernel-dev-and-opt-skill"
SKILLS[maca-mxcc-builtins]="maca-skills/maca-mxcc-builtins-skill"
SKILLS[maca-mxcc-options]="maca-skills/maca-mxcc-options-skill"
SKILLS[maca-ffmpeg]="maca-skills/maca-ffmpeg-skill"
SKILLS[maca-mcjpeg]="maca-skills/maca-mcjpeg-skill"
SKILLS[maca-vpu]="maca-skills/maca-vpu-skill"

install_to_agent() {
    local agent=$1
    local SKILL_DIR
    SKILL_DIR=$(get_skill_dir "$agent")

    echo "================================"
    echo "安装到 $agent ($SKILL_DIR)"
    echo "================================"
    echo ""

    mkdir -p "$SKILL_DIR"

    for skill_name in "${!SKILLS[@]}"; do
        src_dir="${SKILLS[$skill_name]}"
        src_path="$SCRIPT_DIR/$src_dir"
        target="$SKILL_DIR/$skill_name"

        echo "--- $skill_name ---"

        if [ -L "$target" ]; then
            rm "$target"
        elif [ -d "$target" ]; then
            rm -rf "$target"
        fi

        if [ ! -d "$src_path" ]; then
            echo "  跳过: $src_dir/ 不存在"
            continue
        fi

        if [ "$COPY_MODE" = true ]; then
            cp -r "$src_path" "$target"
            echo "  已复制: $src_path -> $target"
        else
            mkdir -p "$target"
            cp "$src_path/SKILL.md" "$target/SKILL.md"
            echo "  已复制: SKILL.md"

            for item in "$src_path"/*; do
                basename="$(basename "$item")"
                [ "$basename" = "SKILL.md" ] && continue
                [[ "$basename" == update-*.sh ]] && continue
                ln -sf "$item" "$target/$basename"
                echo "  已链接: $basename"
            done
        fi
    done
    echo ""
}

install_to_agent "$AGENT"

echo "================================"
echo "验证"
echo "================================"
echo ""

verify_agent() {
    local agent=$1
    local SKILL_DIR
    SKILL_DIR=$(get_skill_dir "$agent")
    local PASS=0 FAIL=0

    echo "--- $agent ($SKILL_DIR) ---"

    check() {
        if [ -e "$1" ]; then
            echo "  OK: $2"
            PASS=$((PASS + 1))
        else
            echo "  缺失: $2"
            FAIL=$((FAIL + 1))
        fi
    }

    for skill_name in "${!SKILLS[@]}"; do
        check "$SKILL_DIR/$skill_name/SKILL.md" "$skill_name/SKILL.md"
    done

    check "$SKILL_DIR/maca-mxcc-compiler-guide/references/mxcc_compiler_user_guide_cn_v05.txt" "mxcc 参考文本"
    check "$SKILL_DIR/maca-mxcc-builtins/references/mxmaca_builtin_functions_guide_cn_v01.txt" "builtin 函数指南参考文本"
    check "$SKILL_DIR/maca-ffmpeg/references/maca_ffmpeg_commandline_guide_cn_v04.txt" "FFmpeg 命令行手册参考文本"
    check "$SKILL_DIR/maca-mcjpeg/references/maca_mcjpeg_programming_guide_cn_v03.txt" "mcJPEG 编程指南参考文本"
    check "$SKILL_DIR/maca-vpu/references/maca_vpu_programming_guide_cn_v05.txt" "VPU 编程指南参考文本"
    check "$SKILL_DIR/maca-platform-guide/references/maca_quick_start_guide_cn_v13.txt" "平台快速上手参考文本"
    check "$SKILL_DIR/maca-mcblas-api/references/maca_mcblas_api_reference_cn_v04.txt" "mcBLAS API 参考文本"
    check "$SKILL_DIR/maca-mx-smi/references/maca_mx_smi_guide_cn_v13.txt" "mx-smi 参考文本"
    check "$SKILL_DIR/maca-mcpytorch/references/maca_mcpytorch_user_guide_cn_v14.txt" "mcPyTorch 参考文本"
    check "$SKILL_DIR/maca-profiling-tools/references/maca_mcprofiler_guide_cn_v05.txt" "mcProfiler 参考文本"
    check "$SKILL_DIR/maca-profiling-tools/references/maca_mctracer_guide_cn_v07.txt" "mcTracer 参考文本"
    check "$SKILL_DIR/maca-runtime-api/references/mxmaca_runtime_api_reference_cn_v03.txt" "MXMACA runtime API 参考文本"
    check "$SKILL_DIR/maca-runtime-api/references/mxmaca_runtime_api_programming_guide_cn_v13.txt" "运行时 API 编程指南参考文本"
    check "$SKILL_DIR/maca-cu-bridge-porting/references/cu-bridge-porting-map.md" "cu-bridge 迁移索引"
    check "$SKILL_DIR/maca-cub/references/mccub_api_reference_cn_v05.txt" "CUB/mcCUB API 参考文本"
    check "$SKILL_DIR/maca-mcthrust-api/references/mcthrust_api_reference_cn_v03.txt" "mcThrust API 参考文本"
    check "$SKILL_DIR/maca-kernel-optimization/references/kernel-optimization-map.md" "kernel 优化索引"
    check "$SKILL_DIR/maca-kernel-optimization/references/mctlass-derived-playbook.md" "mcTlass kernel 优化案例"
    check "$SKILL_DIR/maca-kernel-profiling/references/kernel-profiling-map.md" "kernel profiling 索引"
    check "$SKILL_DIR/maca-kernel-doctor/references/maca-kernel-doctor-map.md" "kernel doctor 索引"
    check "$SKILL_DIR/maca-parallel-patterns/references/parallel-patterns-map.md" "并行模式索引"
    check "$SKILL_DIR/maca-runtime-optimization/references/runtime-optimization-map.md" "runtime 优化索引"
    check "$SKILL_DIR/maca-gemm-optimization/references/gemm-optimization-map.md" "GEMM 优化索引"
    check "$SKILL_DIR/maca-cpp-programming/references/guide-map.md" "C++ 编程指南索引"
    check "$SKILL_DIR/maca-cpp-programming/references/memcpy_async_api_guide.txt" "memcpy_async 手册参考文本"
    check "$SKILL_DIR/maca-triton/references/mctriton-v06-reference.md" "mcTriton 速查"
    check "$SKILL_DIR/maca-cute/references/cute-gemm-playbook.md" "CuTe GEMM playbook"
    check "$SKILL_DIR/maca-tilelang/references/tilelang-api-quickref.md" "TileLang API 速查"
    check "$SKILL_DIR/maca-tilelang/references/tilelang-maca-diff.md" "TileLang MACA 差异对照"
    check "$SKILL_DIR/maca-tilelang/references/tilelang-optimization-playbook.md" "TileLang 优化检查清单"
    check "$SKILL_DIR/maca-tilelang/references/tilelang-typical-patterns.md" "TileLang 典型模式"
    check "$SKILL_DIR/maca-kernel-dev-and-opt/references/kernel-workflow-checklist.md" "Kernel 优化工作流检查清单"
    check "$SCRIPT_DIR/reference/cuda-agent/SKILL.md" "本地 CUDA/GPU 方法论参考"
    check "$SCRIPT_DIR/reference/cu-bridge-docs/cu-bridge总文档.md" "本地 cu-bridge 补充参考"
    check "$SCRIPT_DIR/reference/metax-docs/曦云系列_通用GPU_MXMACA运行时API参考_CN_V03.pdf" "MetaX 官方 PDF 参考源"

    echo "  验证: $PASS 通过, $FAIL 失败"
    echo ""

    if [ $FAIL -gt 0 ]; then
        echo "  提示: 缺失 references 可能影响 skill 搜索功能。"
        echo "    - 可运行 'bash update-docs.sh' 重新生成 PDF 提取文本"
        echo ""
    fi
}

verify_agent "$AGENT"

echo "安装完成."
