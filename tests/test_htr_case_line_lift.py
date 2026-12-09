"""Запас угору в хмарному читанні: лише Регентові й лише коли раннер знає прапор."""
from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "gpurunner" / "_embedded" / "htr_case_runner.py"


def _fn():
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_pp_line_lift_args")
    ns: dict = {"Path": Path}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(SRC), "exec"), ns)
    return ns["_pp_line_lift_args"]


def test_regent_gets_the_lift_when_the_runner_knows_the_flag(tmp_path):
    new = tmp_path / "new.py"
    new.write_text('ap.add_argument("--pp-line-lift", type=float)', encoding="utf-8")
    assert _fn()("/models/regent_v6.safetensors", new) == ["--pp-line-lift", "0.1"]


def test_other_models_read_as_before(tmp_path):
    new = tmp_path / "new.py"
    new.write_text('ap.add_argument("--pp-line-lift", type=float)', encoding="utf-8")
    for m in ("pysar_cyr_v31.pt", "diak_cyr_v15.safetensors", "skryba_pp_v4.safetensors", "logofet_ro_v11.safetensors"):
        assert _fn()(f"/models/{m}", new) == []


def test_old_runner_without_the_flag_reads_without_lift(tmp_path, capsys):
    old = tmp_path / "old.py"
    old.write_text("ap.add_argument('--script')", encoding="utf-8")
    assert _fn()("/models/regent_v6.safetensors", old) == []
    assert "без запасу" in capsys.readouterr().out
    assert _fn()("/models/regent_v6.safetensors", tmp_path / "missing.py") == []
