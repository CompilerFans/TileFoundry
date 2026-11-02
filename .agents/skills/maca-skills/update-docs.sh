#!/bin/bash
# 重新生成可检索的 references/*.txt（从 skill 内的 PDF 提取）
#
# 依赖:
#   python3 (>=3.8)
#   pypdf: python3 -m pip install pypdf

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
EXTRACT_SCRIPT="$SCRIPT_DIR/scripts/extract_pdf_text.py"
MISSING=0
PYTHON_BIN="${PYTHON_BIN:-python3}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Missing dependency: $PYTHON_BIN" >&2
    exit 1
fi

if ! "$PYTHON_BIN" -c "import pypdf" >/dev/null 2>&1; then
    echo "Missing dependency: pypdf (install with: $PYTHON_BIN -m pip install pypdf)" >&2
    exit 1
fi

extract() {
    local pdf="$SCRIPT_DIR/maca-skills/$1/references/$2"
    local txt="$SCRIPT_DIR/maca-skills/$1/references/$3"
    if [ -f "$pdf" ]; then
        echo "Extracting: $2 -> $3"
        "$PYTHON_BIN" "$EXTRACT_SCRIPT" --pdf "$pdf" --out "$txt" --force
    else
        echo "Missing: $pdf"
        MISSING=1
    fi
}

# 1. Programming & Runtime
extract "maca-runtime-api-skill" "mxmaca-runtime-api-reference-cn-v03.pdf" "mxmaca_runtime_api_reference_cn_v03.txt"
extract "maca-runtime-api-skill" "runtime-api-programming-guide-cn-v13.pdf" "mxmaca_runtime_api_programming_guide_cn_v13.txt"
extract "maca-cpp-programming-skill" "mxmaca-cpp-guide-cn-v05.pdf" "mxmaca_cpp_guide_cn_v05.txt"
extract "maca-cpp-programming-skill" "memcpy-async-api-guide.pdf" "memcpy_async_api_guide.txt"

# 2. Algorithm Libraries
extract "maca-mcblas-api-skill" "maca-mcblas-api-reference-cn-v04.pdf" "maca_mcblas_api_reference_cn_v04.txt"
extract "maca-cub-skill" "mccub-api-reference-cn-v05.pdf" "mccub_api_reference_cn_v05.txt"
extract "maca-mcthrust-api-skill" "mcthrust-api-reference-cn-v03.pdf" "mcthrust_api_reference_cn_v03.txt"

# 3. Compiler & Porting
extract "maca-mxcc-compiler-guide-skill" "mxcc-compiler-user-guide-cn-v05.pdf" "mxcc_compiler_user_guide_cn_v05.txt"
extract "maca-mxcc-builtins-skill" "mxmaca-builtin-functions-guide-cn-v01.pdf" "mxmaca_builtin_functions_guide_cn_v01.txt"

# 4. Platform & Tools
extract "maca-mx-smi-skill" "maca-mx-smi-guide-cn-v13.pdf" "maca_mx_smi_guide_cn_v13.txt"
extract "maca-platform-guide-skill" "maca-quick-start-guide-cn-v13.pdf" "maca_quick_start_guide_cn_v13.txt"
extract "maca-platform-guide-skill" "maca-mx-smi-guide-cn-v13.pdf" "maca_mx_smi_guide_cn_v13.txt"
extract "maca-platform-guide-skill" "maca-user-guide-cn-v23.pdf" "maca_user_guide_cn_v23.txt"
extract "maca-mcpytorch-skill" "maca-mcpytorch-user-guide-cn-v14.pdf" "maca_mcpytorch_user_guide_cn_v14.txt"
extract "maca-profiling-tools-skill" "maca-mcprofiler-guide-cn-v05.pdf" "maca_mcprofiler_guide_cn_v05.txt"
extract "maca-profiling-tools-skill" "maca-mctracer-guide-cn-v07.pdf" "maca_mctracer_guide_cn_v07.txt"

# 5. Media & Codecs
extract "maca-ffmpeg-skill" "maca-ffmpeg-commandline-guide-cn-v04.pdf" "maca_ffmpeg_commandline_guide_cn_v04.txt"
extract "maca-mcjpeg-skill" "maca-mcjpeg-programming-guide-cn-v03.pdf" "maca_mcjpeg_programming_guide_cn_v03.txt"
extract "maca-vpu-skill" "maca-vpu-programming-guide-cn-v05.pdf" "maca_vpu_programming_guide_cn_v05.txt"

if [ "$MISSING" -ne 0 ]; then
    echo "One or more registered PDF sources are missing." >&2
    exit 1
fi

echo "Done."
