#!/usr/bin/env python3
"""MACA Kernel Doctor — GPU kernel 性能诊断工具

最终简洁设计：
  1. 自动根据文件后缀识别类型
  2. --compile 作为显式选项
  3. --kernel 用于模式匹配
  4. 内部编译源文件时自动追加 --resource-usage

使用示例:
  # 1. 源文件分析（自动根据后缀识别 .maca/.cu）
  maca-kt kernel.maca                             # 自动编译并分析
  maca-kt kernel.cu                               # CUDA源文件
  maca-kt --src kernel.maca                       # 显式指定源文件

  # 2. 自定义编译命令（内部自动添加 --resource-usage）
  maca-kt --compile "mxcc -O3 -DDEBUG kernel.maca -o kernel.out"

  # 3. 二进制文件分析（自动根据后缀识别）
  maca-kt kernel.o                                # 静态分析（.o/.obj）

  # 4. kernel 模式匹配
  maca-kt kernel.o --kernel "*register*"
  maca-kt kernel.o --kernel "*Vector*" --kernel "*Math*"
"""

import argparse
import fnmatch
import os
import sys
import subprocess
import re

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lib.elf_parser import parse_fatbin, parse_resource_usage, analyze_binary
from lib.occupancy import calc_occupancy
from lib.static_analyzer import analyze_kernel, Severity
from lib.device_info import get_device_info, format_device_info
from lib.report import format_full_report_new

MXCC = "/opt/maca/mxgpu_llvm/bin/mxcc"

SOURCE_EXTS = (".maca", ".cu", ".cpp", ".c", ".hip")


def _get_kernels(path, mxcc_args=None, show_compiler_diagnostics=False, mxcc_path=None):
    """自动识别文件类型，提取 kernel 元数据。

    源文件 (.maca/.cu/.cpp/.c/.hip) → 自动编译 + 解析
    二进制 (.o/.so) → 解析 ELF .mc_fatbin section
    """
    if not os.path.isfile(path):
        print(f"  [!] 文件不存在: {path}", file=sys.stderr)
        return []

    is_source = path.endswith(SOURCE_EXTS)
    compiler_path = mxcc_path or MXCC
    try:
        if is_source:
            if show_compiler_diagnostics:
                from lib.elf_parser import analyze_source_with_compiler_diagnostics
                kernels, compiler_info = analyze_source_with_compiler_diagnostics(path, compiler_path, mxcc_args)
                if compiler_info.get("intermediate_files"):
                    print(f"\n  [诊断信息]")
                    for name in compiler_info.get("intermediate_files", {}):
                        print(f"    {name} 文件可用")
                return kernels
            else:
                return analyze_binary(path, compile_if_source=True, mxcc_path=compiler_path, mxcc_args=mxcc_args)
        else:
            kernels = parse_fatbin(path)
            if not kernels:
                kernels = parse_resource_usage(path, compiler_path, mxcc_args=mxcc_args)
            return kernels
    except Exception as e:
        print(f"  [!] 分析 {path} 失败: {e}", file=sys.stderr)
        return []


def _is_mxcc_command(token):
    """检查 token 是否表示 mxcc 编译器"""
    return os.path.basename(token) == "mxcc"


def _extract_demangled_name(kernel_name):
    """从简单 Itanium C++ 符号中提取基础名字"""
    if not kernel_name.startswith("_Z"):
        return kernel_name

    match = re.match(r"_Z(\d+)(.*)", kernel_name)
    if not match:
        return kernel_name

    try:
        length = int(match.group(1))
    except ValueError:
        return kernel_name

    suffix = match.group(2)
    if length <= 0 or length > len(suffix):
        return kernel_name
    return suffix[:length]


def _kernel_matches_patterns(kernel_name, kernel_patterns):
    """检查 kernel 名称是否匹配任一通配符模式"""
    if not kernel_patterns:
        return True

    demangled = _extract_demangled_name(kernel_name)
    for pattern in kernel_patterns:
        if fnmatch.fnmatch(kernel_name, pattern) or fnmatch.fnmatchcase(kernel_name, pattern):
            return True
        if demangled != kernel_name and (
            fnmatch.fnmatch(demangled, pattern) or fnmatch.fnmatchcase(demangled, pattern)
        ):
            return True
    return False


def _analyze_static(paths, block_size=None, mxcc_args=None, kernel_patterns=None, mxcc_path=None, show_compiler_diagnostics=False):
    """静态分析：提取 kernel 元数据 → 计算占用率 → 诊断问题 → 生成建议"""
    all_findings = {}
    all_meta = {}
    kernel_source_files = {}

    for path in paths:
        kernels = _get_kernels(
            path,
            mxcc_args=mxcc_args,
            show_compiler_diagnostics=show_compiler_diagnostics or path.endswith(SOURCE_EXTS),
            mxcc_path=mxcc_path,
        )
        if not kernels:
            continue

        for meta in kernels:
            if not _kernel_matches_patterns(meta.name, kernel_patterns):
                continue

            bs = block_size or meta.max_block_size or 256
            occ = calc_occupancy(bs, meta.mtreg_count, meta.streg_count, meta.share_memory_size)
            findings = analyze_kernel(meta, occ, block_size=bs)

            all_findings[meta.name] = findings
            all_meta[meta.name] = (meta, occ)
            kernel_source_files[meta.name] = os.path.abspath(path)

    return all_meta, all_findings, kernel_source_files


def _print_suggestions(all_meta, use_color=True):
    """打印 block size 建议"""
    from lib.occupancy import suggest_block_size
    C = "\033["
    BOLD = f"{C}1m" if use_color else ""
    GREEN = f"{C}92m" if use_color else ""
    YELLOW = f"{C}93m" if use_color else ""
    DIM = f"{C}2m" if use_color else ""
    RST = f"{C}0m" if use_color else ""

    lines = [f"\n  {BOLD}Block Size 建议{RST}"]
    lines.append(f"  {'─'*55}")

    for name, (meta, occ) in all_meta.items():
        if occ["occupancy_pct"] >= 100:
            continue
        suggestions = suggest_block_size(meta.mtreg_count, meta.streg_count, meta.share_memory_size)
        if suggestions:
            best_bs = suggestions[0][0]
            best_occ = suggestions[0][1]
            display_name = name[:35] + ".." if len(name) > 35 else name
            if use_color:
                if best_occ >= 75:
                    occ_str = f"{GREEN}{best_occ:.0f}%{RST}"
                elif best_occ >= 50:
                    occ_str = f"{YELLOW}{best_occ:.0f}%{RST}"
                else:
                    occ_str = f"{C}91m{best_occ:.0f}%{RST}"
            else:
                occ_str = f"{best_occ:.0f}%"
            lines.append(f"  {display_name:<37} → __launch_bounds__({best_bs}) = {occ_str}")

    if len(lines) > 2:
        print("\n".join(lines))


def _emit_analysis_report(path_meta, path_findings, path_source, args, device_info):
    """Print analysis output and return the CLI exit code."""
    has_critical = any(
        f.severity == Severity.CRITICAL
        for findings in path_findings.values()
        for f in findings
    )

    if path_meta:
        use_color = not args.no_color
        print(format_full_report_new(
            device_info, path_meta, path_findings, path_source,
            use_color=use_color, verbose=args.verbose, summary_only=args.summary_only
        ))

        if not args.summary_only:
            _print_suggestions(path_meta, use_color)
    else:
        print("\n未发现可分析的 kernel。")

    return 1 if has_critical else 0


def cmd_device(args):
    """显示 GPU 设备信息"""
    info = get_device_info()
    print(format_device_info(info))

    gpu_query = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "runtime", "gpu_query")
    if os.path.isfile(gpu_query) and os.access(gpu_query, os.X_OK):
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = "/opt/maca/lib:" + env.get("LD_LIBRARY_PATH", "")
        result = subprocess.run([gpu_query], capture_output=True, text=True, env=env)
        if result.returncode == 0 and result.stdout.strip():
            print(result.stdout)
        elif result.stderr:
            print(f"  [gpu_query 错误: {result.stderr.strip()}]", file=sys.stderr)
    else:
        print("\n  提示: 编译 runtime/gpu_query.maca 获取详细的 AP/共享内存/占用率信息:")
        print("       cd runtime && make gpu_query")


def main():
    """主入口函数"""
    parser = argparse.ArgumentParser(
        prog="maca-kt",
        description="MACA Kernel Doctor — GPU kernel 性能诊断工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""使用示例:
  # 1. 源文件分析（只识别 .maca 或 .cu 后缀）
  maca-kt kernel.maca
  maca-kt --src kernel.maca

  # 2. 自定义编译命令（内部自动添加 --resource-usage）
  maca-kt --compile "mxcc -O3 kernel.maca -o kernel.out"

  # 3. 二进制文件分析（只识别 .o/.obj 后缀）
  maca-kt kernel.o
  maca-kt --static kernel.out

  # 4. kernel 模式匹配
  maca-kt kernel.o --kernel "*register*"
  maca-kt kernel.o --kernel "*Vector*" --kernel "*Math*"

  # 5. 特殊命令
  maca-kt --device                   # 显示设备信息
""",
    )

    # 特殊命令组（互斥）
    special_group = parser.add_mutually_exclusive_group()
    special_group.add_argument("--src", type=str, metavar="SRC",
        help="源代码文件 (.maca/.cu)")
    special_group.add_argument("--compile", type=str, metavar="CMD",
        help="编译命令（内部自动添加 --resource-usage）")
    special_group.add_argument("target", nargs="?", metavar="TARGET",
        help="目标文件：自动识别类型（.maca/.cu/.o）")

    # 通用选项
    parser.add_argument("--kernel", type=str, action="append", metavar="PATTERN",
        help="kernel 名称模式（支持通配符 * 和 ?，可重复使用）")
    parser.add_argument("--blocksize", type=int, metavar="N",
        help="指定 block size 用于占用率计算")
    parser.add_argument("--verbose", "-v", action="store_true",
        help="详细输出信息")
    parser.add_argument("--summary-only", action="store_true",
        help="仅显示摘要")
    parser.add_argument("--no-color", action="store_true",
        help="禁用彩色输出")
    parser.add_argument("--timeout", type=int, default=30,
        help="编译超时时间（秒）")
    parser.add_argument("--static", action="store_true",
        help="静态分析模式（适用于二进制文件）")
    parser.add_argument("--compiler-diagnostics", action="store_true",
        help="保存编译器中间文件（IR, 汇编）用于诊断")
    parser.add_argument("--asm", action="store_true",
        help="生成汇编列表文件 (mxcc -aop -S)")
    parser.add_argument("--save-temps", action="store_true",
        help="保存所有中间文件 (mxcc -aop -save-temps)")
    parser.add_argument("--device-only", action="store_true",
        help="仅生成设备代码（与 --asm 配合使用）")
    parser.add_argument("--stdout", action="store_true",
        help="输出到标准输出流（与 --asm 配合使用）")

    # 特殊命令
    parser.add_argument("--device", action="store_true",
        help="显示设备信息")

    args = parser.parse_args()

    # 处理特殊命令
    if args.device:
        cmd_device(None)
        return

    # 处理常规分析
    if args.src or (args.target and args.target.endswith((".maca", ".cu"))):
        # 源文件分析
        source_file = args.src or args.target
        if not os.path.exists(source_file):
            print(f"错误: 文件不存在: {source_file}", file=sys.stderr)
            return 1

        compiler_path = MXCC

        # 处理 --asm 和 --save-temps 选项
        if args.asm or args.save_temps:
            from lib.elf_parser import generate_assembly, save_temps
            output_dir = os.path.dirname(os.path.abspath(source_file)) or "."

            if args.asm:
                if args.stdout:
                    # 输出到标准输出流
                    asm_content = generate_assembly(source_file, None, compiler_path,
                                                    device_only=args.device_only, to_stdout=True)
                    if asm_content:
                        print(asm_content)
                    else:
                        print("错误: 汇编生成失败", file=sys.stderr)
                        return 1
                else:
                    asm_path = generate_assembly(source_file, output_dir, compiler_path,
                                                 device_only=args.device_only)
                    if asm_path:
                        print(f"汇编文件已生成: {asm_path}")
                    else:
                        print("错误: 汇编文件生成失败", file=sys.stderr)
                        return 1

            if args.save_temps:
                temps_dir = save_temps(source_file, output_dir, compiler_path)
                if temps_dir:
                    print(f"中间文件已保存到: {temps_dir}")
                else:
                    print("错误: 中间文件保存失败", file=sys.stderr)
                    return 1

            # 如果只是生成汇编/中间文件，不进行分析
            if not args.target:
                return 0

        device_info = get_device_info()

        path_meta, path_findings, path_source = _analyze_static(
            [source_file],
            block_size=args.blocksize,
            kernel_patterns=args.kernel,
            show_compiler_diagnostics=args.compiler_diagnostics,
        )

        return _emit_analysis_report(path_meta, path_findings, path_source, args, device_info)

    elif args.compile:
        # 编译命令模式
        compile_cmd = args.compile
        print(f"执行编译命令: {compile_cmd}")

        # 自动添加 --resource-usage
        if "--resource-usage" not in compile_cmd:
            if " -o " in compile_cmd or " --output " in compile_cmd:
                compile_cmd = re.sub(r" -o\s+", " --resource-usage -o ", compile_cmd)
            else:
                compile_cmd += " --resource-usage"

        try:
            compile_result = subprocess.run(
                compile_cmd,
                shell=True,
                capture_output=True,
                text=True,
                timeout=args.timeout
            )
            if compile_result.returncode != 0:
                print(f"编译失败:\n{compile_result.stderr}", file=sys.stderr)
                return 1
            print("编译成功")

            print("\n=== 编译器输出 ===")
            if compile_result.stdout:
                print(compile_result.stdout)
            if compile_result.stderr:
                print(compile_result.stderr)

            # 尝试查找输出的二进制文件
            out_match = re.search(r"-o\s*(\S+)", compile_cmd)
            if out_match:
                binary_file = out_match.group(1)
                if os.path.exists(binary_file):
                    print(f"\n发现输出文件: {binary_file}")
                    # 自动分析
                    device_info = get_device_info()

                    path_meta, path_findings, path_source = _analyze_static(
                        [binary_file],
                        block_size=args.blocksize,
                        kernel_patterns=args.kernel,
                    )

                    return _emit_analysis_report(path_meta, path_findings, path_source, args, device_info)
            else:
                print("未指定输出文件，跳过自动分析")
                return 0

        except Exception as e:
            print(f"编译过程异常: {e}", file=sys.stderr)
            return 1

    elif args.target:
        # 自动检测类型
        if os.path.isfile(args.target):
            # 检查是否是特殊命令（通过文件名识别）
            if args.target == "device":
                cmd_device(None)
                return

            # 静态分析目标文件
            device_info = get_device_info()

            path_meta, path_findings, path_source = _analyze_static(
                [args.target],
                block_size=args.blocksize,
                kernel_patterns=args.kernel,
            )

            return _emit_analysis_report(path_meta, path_findings, path_source, args, device_info)

        else:
            print(f"错误: 文件不存在: {args.target}", file=sys.stderr)
            return 1

    else:
        # 无参数显示设备信息和帮助
        cmd_device(None)
        print("\n" + "="*60)
        parser.print_help()
        return


if __name__ == "__main__":
    sys.exit(main())
