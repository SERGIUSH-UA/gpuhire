"""Зібраний модуль job'а компілюється як ЗВИЧАЙНИЙ python-файл (так його запускає Vast)."""
from __future__ import annotations

from gpurunner.jobs.paddleocr import PaddleOCRJob


def test_paddleocr_module_compiles_as_plain_file() -> None:
    job = PaddleOCRJob()
    params = job.validate_params({"urls": ["https://example.org/a.pdf"]})
    code = job.render_remote_code(params)
    compile(code, "job.py", "exec")          # SyntaxError тут = падіння на боксі Vast
    lines = [ln for ln in code.split("\n") if ln.strip() and not ln.startswith("#")]
    assert lines[0].startswith("from __future__ import")
