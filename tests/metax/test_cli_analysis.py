"""Exercise the public analysis CLI on an unsharded MACA module."""

from tilefoundry import cli


def test_unsharded_maca_compute_cost_and_memory(tmp_path, capsys) -> None:
    source = tmp_path / "maca_smoke.py"
    source.write_text(
        'from tilefoundry.dsl import *\n'
        'from tilefoundry_metax import MacaTarget\n'
        '@module(entry="main", target=MacaTarget())\n'
        'class Smoke:\n'
        '    @func\n'
        '    def main(x: Tensor[(128,), "f32"]) -> Tensor[(128,), "f32"]:\n'
        '        return tf.square(x)\n',
        encoding="utf-8",
    )

    assert cli.main(["analyze", f"{source}:Smoke", "--compute-cost", "--memory"]) == 0
    report = capsys.readouterr()
    assert report.err == ""
    assert "target=metax.c500" in report.out
    assert "flops=f32:128@logical,128@total" in report.out
    assert "gmem:r512B/w512B@logical,r512B/w512B@total" in report.out


def test_unsharded_maca_performance(tmp_path, capsys) -> None:
    source = tmp_path / "maca_performance.py"
    source.write_text(
        'from tilefoundry.dsl import *\n'
        'from tilefoundry_metax import MacaTarget\n'
        '@module(entry="main", target=MacaTarget())\n'
        'class Smoke:\n'
        '    @func\n'
        '    def main(x: Tensor[(128,), "f32"]) -> Tensor[(128,), "f32"]:\n'
        '        return tf.square(x)\n',
        encoding="utf-8",
    )

    assert cli.main(["analyze", f"{source}:Smoke", "--performance"]) == 0
    report = capsys.readouterr()
    assert report.err == ""
    assert "target=metax.c500" in report.out
    assert "performance" in report.out


def test_maca_performance_reports_unpriced_special_work(tmp_path, capsys) -> None:
    source = tmp_path / "maca_special.py"
    source.write_text(
        'from tilefoundry.dsl import *\n'
        'from tilefoundry_metax import MacaTarget\n'
        '@module(entry="main", target=MacaTarget())\n'
        'class Smoke:\n'
        '    @func\n'
        '    def main(x: Tensor[(128,), "f32"]) -> Tensor[(128,), "f32"]:\n'
        '        return tf.rsqrt(x)\n',
        encoding="utf-8",
    )

    assert cli.main(["analyze", f"{source}:Smoke", "--performance"]) == 0
    report = capsys.readouterr()
    assert report.err == ""
    assert "complete=false" in report.out
    assert "unpriced-services=service:special" in report.out
