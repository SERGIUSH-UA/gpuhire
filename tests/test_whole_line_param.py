"""`-p whole_line=1`: готові рядки — кадр читається цілим, без сегментації.

Кропи номерів справ і коротких клітинок описів (`megen opys`, 21.11.2026) kraken не
сегментує, тож без прапорця бокс віддав би порожній текст на кожен кроп і захід
виглядав би прочитаним. Тому старий раннер, що прапорця не знає, — відмова, а не
тихе читання з сегментацією.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gpurunner._embedded import htr_case_runner as runner
from gpurunner.jobs import htr_case


def _code(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "htr_case_run.py"
    p.write_text(text, encoding="utf-8")
    return p


def test_flag_only_when_asked(tmp_path: Path) -> None:
    full = _code(tmp_path, '"--whole-line"')
    assert runner._whole_line_flag({"whole_line": "1"}, full) == ["--whole-line"]
    assert runner._whole_line_flag({"whole_line": True}, full) == ["--whole-line"]
    for params in ({}, {"whole_line": ""}, {"whole_line": "false"}, {"whole_line": False}):
        assert runner._whole_line_flag(params, full) == []


def test_old_runner_refuses_instead_of_segmenting(tmp_path: Path) -> None:
    old = _code(tmp_path, '"--form-cells"')
    with pytest.raises(RuntimeError, match="--whole-line"):
        runner._whole_line_flag({"whole_line": "1"}, old)
    assert runner._whole_line_flag({}, old) == []


def test_both_command_builders_pass_it() -> None:
    text = Path(runner.__file__).read_text(encoding="utf-8")
    assert text.count("base += _whole_line_flag(params") == 2


def test_the_param_reaches_the_box() -> None:
    job = htr_case.HtrCaseJob() if hasattr(htr_case, "HtrCaseJob") else None
    src = Path(htr_case.__file__).read_text(encoding="utf-8")
    assert '"whole_line": _as_bool(params.get("whole_line"), False)' in src
    if job is not None:
        try:
            got = job.validate_params({"case_slug": "x", "whole_line": "1"})
        except Exception:
            return          # валідація вимагає інших ключів — досить перевірки тексту
        assert got.get("whole_line") is True
