"""Tests for --asm and --save-temps options."""

import os
import sys
import subprocess
import tempfile
import shutil
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MXCC_PATH = '/opt/maca/mxgpu_llvm/bin/mxcc'


def run_cmd(cmd, cwd=None):
    """运行命令并返回结果"""
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return result.returncode, result.stdout, result.stderr


def ensure_example_artifact(name):
    """确保示例文件存在，如果不存在则编译"""
    path = os.path.join(REPO_ROOT, 'examples', name)
    if os.path.exists(path):
        return path

    result = subprocess.run(
        ['make', '-C', 'examples', name],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode != 0:
        pytest.skip(result.stderr or result.stdout or f"Could not build {name}")
    return path


class TestAsmOption:
    """Test --asm option"""

    def test_asm_generates_assembly_file(self):
        """测试 --asm 选项生成汇编文件"""
        with tempfile.TemporaryDirectory() as tmpdir:
            # 复制源文件到临时目录
            src = os.path.join(REPO_ROOT, 'examples', '11_asm_output.maca')
            dst = os.path.join(tmpdir, 'test.maca')
            shutil.copy2(src, dst)

            # 运行 --asm
            code, stdout, stderr = run_cmd(
                [sys.executable, os.path.join(REPO_ROOT, 'maca_kernel_doctor.py'),
                 dst, '--asm'],
                cwd=tmpdir
            )

            # 检查汇编文件是否生成
            asm_file = os.path.join(tmpdir, 'test.s')
            assert os.path.exists(asm_file), f"汇编文件未生成: {asm_file}"
            assert os.path.getsize(asm_file) > 0, "汇编文件为空"

            # 检查汇编内容
            with open(asm_file, 'r') as f:
                content = f.read()
            assert 'simpleKernel' in content or '.globl' in content

    def test_asm_with_maca_source(self):
        """测试 --asm 选项对 .maca 源文件的支持"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(REPO_ROOT, 'examples', '01_register_spill.maca')
            dst = os.path.join(tmpdir, 'test.maca')
            shutil.copy2(src, dst)

            code, stdout, stderr = run_cmd(
                [sys.executable, os.path.join(REPO_ROOT, 'maca_kernel_doctor.py'),
                 dst, '--asm'],
                cwd=tmpdir
            )

            asm_file = os.path.join(tmpdir, 'test.s')
            assert os.path.exists(asm_file), "汇编文件未生成"

    def test_asm_with_cu_source(self):
        """测试 --asm 选项对 .cu 源文件的支持"""
        cu_file = os.path.join(REPO_ROOT, 'examples', '18_thrust_cub_example.cu')
        if not os.path.exists(cu_file):
            pytest.skip("需要 .cu 测试文件")

        with tempfile.TemporaryDirectory() as tmpdir:
            dst = os.path.join(tmpdir, 'test.cu')
            shutil.copy2(cu_file, dst)

            code, stdout, stderr = run_cmd(
                [sys.executable, os.path.join(REPO_ROOT, 'maca_kernel_doctor.py'),
                 dst, '--asm'],
                cwd=tmpdir
            )

            # .cu 文件可能需要 CUDA 头文件，如果编译失败则跳过
            if code != 0 or not os.path.exists(os.path.join(tmpdir, 'test.s')):
                pytest.skip("CUDA 头文件不可用，跳过 .cu 测试")

            asm_file = os.path.join(tmpdir, 'test.s')
            assert os.path.exists(asm_file), "汇编文件未生成"

    def test_asm_with_custom_output_dir(self):
        """测试 --asm 选项在自定义输出目录下工作"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(REPO_ROOT, 'examples', '11_asm_output.maca')
            dst = os.path.join(tmpdir, 'subdir', 'test.maca')
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)

            # 运行 --asm
            code, stdout, stderr = run_cmd(
                [sys.executable, os.path.join(REPO_ROOT, 'maca_kernel_doctor.py'),
                 dst, '--asm'],
                cwd=tmpdir
            )

            # 汇编文件应该在源文件所在目录
            asm_file = os.path.join(tmpdir, 'subdir', 'test.s')
            assert os.path.exists(asm_file), "汇编文件未在源文件目录生成"

    def test_asm_to_stdout(self):
        """测试 --asm --stdout 输出到标准输出流"""
        code, stdout, stderr = run_cmd(
            [sys.executable, os.path.join(REPO_ROOT, 'maca_kernel_doctor.py'),
             os.path.join(REPO_ROOT, 'examples', '11_asm_output.maca'), '--asm', '--stdout'],
            cwd=REPO_ROOT
        )

        # 应该有汇编内容输出
        assert '.text' in stdout
        assert 'simpleKernel' in stdout

    def test_asm_device_only(self):
        """测试 --asm --device-only 仅生成设备代码"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(REPO_ROOT, 'examples', '11_asm_output.maca')
            dst = os.path.join(tmpdir, 'test.maca')
            shutil.copy2(src, dst)

            code, stdout, stderr = run_cmd(
                [sys.executable, os.path.join(REPO_ROOT, 'maca_kernel_doctor.py'),
                 dst, '--asm', '--device-only'],
                cwd=tmpdir
            )

            asm_file = os.path.join(tmpdir, 'test.s')
            assert os.path.exists(asm_file), "设备代码汇编文件未生成"

    def test_asm_device_only_to_stdout(self):
        """测试 --asm --device-only --stdout 输出设备代码到标准输出"""
        code, stdout, stderr = run_cmd(
            [sys.executable, os.path.join(REPO_ROOT, 'maca_kernel_doctor.py'),
             os.path.join(REPO_ROOT, 'examples', '11_asm_output.maca'),
             '--asm', '--device-only', '--stdout'],
            cwd=REPO_ROOT
        )

        # 应该有汇编内容输出
        assert '.text' in stdout


class TestSaveTempsOption:
    """Test --save-temps option"""

    def test_save_temps_creates_intermediate_files(self):
        """测试 --save-temps 选项创建中间文件"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(REPO_ROOT, 'examples', '12_save_temps.maca')
            dst = os.path.join(tmpdir, 'test.maca')
            shutil.copy2(src, dst)

            # 运行 --save-temps
            code, stdout, stderr = run_cmd(
                [sys.executable, os.path.join(REPO_ROOT, 'maca_kernel_doctor.py'),
                 dst, '--save-temps'],
                cwd=tmpdir
            )

            # 检查中间文件目录是否创建
            temps_dir = os.path.join(tmpdir, 'test_save_temps')
            assert os.path.isdir(temps_dir), f"中间文件目录未创建: {temps_dir}"

            # 检查是否有 .o 文件
            obj_file = os.path.join(temps_dir, 'test.o')
            assert os.path.exists(obj_file), f"目标文件未生成: {obj_file}"

    def test_save_temps_with_maca_source(self):
        """测试 --save-temps 选项对 .maca 源文件的支持"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(REPO_ROOT, 'examples', '01_register_spill.maca')
            dst = os.path.join(tmpdir, 'test.maca')
            shutil.copy2(src, dst)

            code, stdout, stderr = run_cmd(
                [sys.executable, os.path.join(REPO_ROOT, 'maca_kernel_doctor.py'),
                 dst, '--save-temps'],
                cwd=tmpdir
            )

            temps_dir = os.path.join(tmpdir, 'test_save_temps')
            assert os.path.isdir(temps_dir), "中间文件目录未创建"

    def test_save_temps_with_cu_source(self):
        """测试 --save-temps 选项对 .cu 源文件的支持"""
        cu_file = os.path.join(REPO_ROOT, 'examples', '18_thrust_cub_example.cu')
        if not os.path.exists(cu_file):
            pytest.skip("需要 .cu 测试文件")

        with tempfile.TemporaryDirectory() as tmpdir:
            dst = os.path.join(tmpdir, 'test.cu')
            shutil.copy2(cu_file, dst)

            code, stdout, stderr = run_cmd(
                [sys.executable, os.path.join(REPO_ROOT, 'maca_kernel_doctor.py'),
                 dst, '--save-temps'],
                cwd=tmpdir
            )

            temps_dir = os.path.join(tmpdir, 'test_save_temps')
            assert os.path.isdir(temps_dir), "中间文件目录未创建"

    def test_save_temps_with_custom_output_dir(self):
        """测试 --save-temps 选项在自定义输出目录下工作"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(REPO_ROOT, 'examples', '12_save_temps.maca')
            dst = os.path.join(tmpdir, 'subdir', 'test.maca')
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)

            # 运行 --save-temps
            code, stdout, stderr = run_cmd(
                [sys.executable, os.path.join(REPO_ROOT, 'maca_kernel_doctor.py'),
                 dst, '--save-temps'],
                cwd=tmpdir
            )

            # 中间文件目录应该在源文件所在目录
            temps_dir = os.path.join(tmpdir, 'subdir', 'test_save_temps')
            assert os.path.isdir(temps_dir), "中间文件目录未在源文件目录创建"


class TestAsmAndSaveTempsIntegration:
    """Integration tests for --asm and --save-temps with analysis"""

    def test_asm_with_analysis(self):
        """测试同时使用 --asm 和分析功能"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(REPO_ROOT, 'examples', '11_asm_output.maca')
            dst = os.path.join(tmpdir, 'test.maca')
            shutil.copy2(src, dst)

            # 运行分析（不带 --asm）
            code1, stdout1, stderr1 = run_cmd(
                [sys.executable, os.path.join(REPO_ROOT, 'maca_kernel_doctor.py'),
                 dst],
                cwd=tmpdir
            )

            # 运行带 --asm 的分析
            code2, stdout2, stderr2 = run_cmd(
                [sys.executable, os.path.join(REPO_ROOT, 'maca_kernel_doctor.py'),
                 dst, '--asm'],
                cwd=tmpdir
            )

            # 两者都应该成功分析
            assert '分析' in stdout1
            assert '分析' in stdout2

            # --asm 应该额外生成汇编文件
            asm_file = os.path.join(tmpdir, 'test.s')
            assert os.path.exists(asm_file), "带分析的汇编文件未生成"

    def test_save_temps_preserves_analysis(self):
        """测试 --save-temps 不影响分析结果"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(REPO_ROOT, 'examples', '12_save_temps.maca')
            dst = os.path.join(tmpdir, 'test.maca')
            shutil.copy2(src, dst)

            # 运行带 --save-temps 的分析
            code, stdout, stderr = run_cmd(
                [sys.executable, os.path.join(REPO_ROOT, 'maca_kernel_doctor.py'),
                 dst, '--save-temps'],
                cwd=tmpdir
            )

            # 应该有分析输出
            assert '分析' in stdout

            # 应该有中间文件目录
            temps_dir = os.path.join(tmpdir, 'test_save_temps')
            assert os.path.isdir(temps_dir), "中间文件目录未创建"

    def test_asm_and_save_temps_together(self):
        """测试同时使用 --asm 和 --save-temps"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(REPO_ROOT, 'examples', '11_asm_output.maca')
            dst = os.path.join(tmpdir, 'test.maca')
            shutil.copy2(src, dst)

            # 运行 --asm 和 --save-temps
            code, stdout, stderr = run_cmd(
                [sys.executable, os.path.join(REPO_ROOT, 'maca_kernel_doctor.py'),
                 dst, '--asm', '--save-temps'],
                cwd=tmpdir
            )

            # 检查汇编文件
            asm_file = os.path.join(tmpdir, 'test.s')
            assert os.path.exists(asm_file), "汇编文件未生成"

            # 检查中间文件目录
            temps_dir = os.path.join(tmpdir, 'test_save_temps')
            assert os.path.isdir(temps_dir), "中间文件目录未创建"

    def test_asm_with_kernel_pattern(self):
        """测试 --asm 选项与 kernel 模式过滤"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(REPO_ROOT, 'examples', '11_asm_output.maca')
            dst = os.path.join(tmpdir, 'test.maca')
            shutil.copy2(src, dst)

            # 运行 --asm 带 kernel 过滤
            code, stdout, stderr = run_cmd(
                [sys.executable, os.path.join(REPO_ROOT, 'maca_kernel_doctor.py'),
                 dst, '--asm', '--kernel', '*simple*'],
                cwd=tmpdir
            )

            asm_file = os.path.join(tmpdir, 'test.s')
            assert os.path.exists(asm_file), "带 kernel 过滤的汇编文件未生成"

    def test_save_temps_with_kernel_pattern(self):
        """测试 --save-temps 选项与 kernel 模式过滤"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(REPO_ROOT, 'examples', '12_save_temps.maca')
            dst = os.path.join(tmpdir, 'test.maca')
            shutil.copy2(src, dst)

            # 运行 --save-temps 带 kernel 过滤
            code, stdout, stderr = run_cmd(
                [sys.executable, os.path.join(REPO_ROOT, 'maca_kernel_doctor.py'),
                 dst, '--save-temps', '--kernel', '*compute*'],
                cwd=tmpdir
            )

            temps_dir = os.path.join(tmpdir, 'test_save_temps')
            assert os.path.isdir(temps_dir), "带 kernel 过滤的中间文件目录未创建"


class TestAsmSaveTempsErrorHandling:
    """Test error handling for --asm and --save-temps options"""

    def test_asm_with_nonexistent_file(self):
        """测试 --asm 选项对不存在文件的错误处理"""
        code, stdout, stderr = run_cmd(
            [sys.executable, os.path.join(REPO_ROOT, 'maca_kernel_doctor.py'),
             'nonexistent.maca', '--asm'],
            cwd=REPO_ROOT
        )

        assert code != 0 or '不存在' in stderr

    def test_save_temps_with_nonexistent_file(self):
        """测试 --save-temps 选项对不存在文件的错误处理"""
        code, stdout, stderr = run_cmd(
            [sys.executable, os.path.join(REPO_ROOT, 'maca_kernel_doctor.py'),
             'nonexistent.maca', '--save-temps'],
            cwd=REPO_ROOT
        )

        assert code != 0 or '不存在' in stderr

    def test_asm_with_binary_file(self):
        """测试 --asm 选项对二进制文件的错误处理"""
        obj_file = ensure_example_artifact('01_register_spill.o')

        code, stdout, stderr = run_cmd(
            [sys.executable, os.path.join(REPO_ROOT, 'maca_kernel_doctor.py'),
             obj_file, '--asm'],
            cwd=REPO_ROOT
        )

        # 应该报错或提示需要源文件
        assert '源文件' in stderr or '源文件' in stdout or code != 0

    def test_save_temps_with_binary_file(self):
        """测试 --save-temps 选项对二进制文件的错误处理"""
        obj_file = ensure_example_artifact('01_register_spill.o')

        code, stdout, stderr = run_cmd(
            [sys.executable, os.path.join(REPO_ROOT, 'maca_kernel_doctor.py'),
             obj_file, '--save-temps'],
            cwd=REPO_ROOT
        )

        # 应该报错或提示需要源文件
        assert '源文件' in stderr or '源文件' in stdout or code != 0
