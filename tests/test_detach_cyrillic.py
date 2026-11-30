"""Відчеплений запуск для справи з кирилицею в назві.

Наші справи звуться `spr-47а` і `spr-84г`. Доти пускач WSH писався в ASCII,
і такий захід падав `UnicodeEncodeError` ще до планувальника — тобто оренди
не було, роботи не було, а на диску лишався порожній `.vbs`.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from gpurunner.supervise import detach


@pytest.mark.skipif(os.name != "nt", reason="schtasks і WSH лише на Windows")
@pytest.mark.parametrize("session", ["htr-spr-47а-0921-2200", "htr-spr-84г-q2-0921-0048"])
def test_hidden_task_survives_cyrillic_case_names(tmp_path: Path, monkeypatch, session: str) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(detach.subprocess, "run",
                        lambda argv, **kw: calls.append(list(argv)))
    script = tmp_path / f"{session}.cmd"

    xml: list[str] = []

    def run(argv, **kw):
        calls.append(list(argv))
        if "/xml" in argv:
            xml.append(Path(argv[argv.index("/xml") + 1]).read_text(encoding="utf-16"))

    monkeypatch.setattr(detach.subprocess, "run", run)
    started = detach.schedule_hidden(session, script, ['echo "тест"'])

    assert started.is_file() and started.stat().st_size > 0
    assert started.name.startswith(f"{session}.")
    # Пускач мусить нести шлях цілим, а не в теоретичному ASCII (з 21.11.2026
    # пускач — `pythonw`, і шлях їде в аргументах задачі, що читає XML UTF-16).
    assert f'"{started}"' in xml[0]
    assert calls, "задача планувальника не створювалась"
