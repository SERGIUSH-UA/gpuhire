"""Облік після забору запускає сам наглядач; кошторис — одним JSON (10.09.2026).

Обгортка «одна команда» вирішує про автозапуск за кошторисом сухого прогону, а
розбирати таблицю rich рядками означало б ламати автозапуск кожною новою
колонкою. Облік після заходу (реєстр справ, індекс тексту) жив на пам'яті
агента й після 8591 робився руками.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from gpurunner.supervise.htr import Supervisor
from gpurunner.supervise.plan import load_plan
from tests.test_supervise_flow import DONE, FakeBackend, make_plan


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GPURUNNER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("GPURUNNER_BOXES_FILE", str(tmp_path / "boxes.jsonl"))
    monkeypatch.setenv("GPURUNNER_BOXES_OVERRIDES", str(tmp_path / "over.json"))


def _hook(marker: Path) -> dict:
    return {"cmd": [sys.executable, "-c",
                    f"open(r'{marker}', 'w', encoding='utf-8').write('ok')"]}


def _run(sup: Supervisor, backend: FakeBackend) -> int:
    sup.backend = backend  # type: ignore[assignment]
    sup._read_progress = lambda: (DONE, True)  # type: ignore[method-assign]
    sup._progress_age = lambda p: 1.0  # type: ignore[method-assign]
    sup._instance_state = lambda: "running"  # type: ignore[method-assign]
    return sup.run()


def test_post_fetch_runs_after_a_complete_run(tmp_path: Path) -> None:
    marker = tmp_path / "cases_built.txt"
    plan = replace(make_plan(tmp_path), post_fetch=[_hook(marker)])
    backend = FakeBackend(pages=100, texts=100)
    assert _run(Supervisor(plan, backend=backend, tick_sec=0), backend) == 0  # type: ignore[arg-type]
    assert marker.read_text(encoding="utf-8") == "ok"


def test_post_fetch_does_not_run_on_an_incomplete_case(tmp_path: Path) -> None:
    """Неповна справа в реєстрі — застарілий зріз, що виглядає як відповідь."""
    marker = tmp_path / "cases_built.txt"
    plan = replace(make_plan(tmp_path), post_fetch=[_hook(marker)])
    backend = FakeBackend(pages=100, texts=99, complete=False)
    _run(Supervisor(plan, backend=backend, tick_sec=0), backend)  # type: ignore[arg-type]
    assert not marker.exists()


def test_a_failing_hook_is_an_incident_not_a_failed_run(tmp_path: Path) -> None:
    plan = replace(make_plan(tmp_path),
                   post_fetch=[{"cmd": [sys.executable, "-c", "raise SystemExit(4)"]}])
    backend = FakeBackend(pages=100, texts=100)
    sup = Supervisor(plan, backend=backend, tick_sec=0)  # type: ignore[arg-type]
    assert _run(sup, backend) == 0
    assert any(i.kind == "post_fetch_failed" for i in sup.state.incidents)


def test_plan_loader_knows_post_fetch(tmp_path: Path) -> None:
    raw = {
        "assets_url": "https://r2/assets.tgz", "budget_usd": 1.0, "max_hours": 4.0,
        "cases": [{"case": "spr-1", "pages_url": "https://r2/x.tar", "n_pages": 3,
                   "out_dir": str(tmp_path)}],
        "post_fetch": [{"cmd": ["consumer.exe", "cases", "build"], "cwd": str(tmp_path)},
                       {"cwd": "без команди — відкидається"}],
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    plan = load_plan(path)
    assert plan.post_fetch == [raw["post_fetch"][0]]
    assert not [w for w in plan.warnings if "post_fetch" in w]


def test_dry_run_json_is_one_parseable_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                            capsys: pytest.CaptureFixture[str]) -> None:
    from gpurunner import cli
    from gpurunner.backends import vast

    monkeypatch.setattr(vast, "VastBackend",
                        lambda: FakeBackend(pages=100, texts=100, credit=6.5))
    cli._htr_dry_run(make_plan(tmp_path), json_out=True)
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1
    data = json.loads(out[0])
    assert data["credit"] == 6.5 and data["pages"] == 100 and not data["empty"]
    assert data["best"]["cost"] == pytest.approx(0.20)
    assert data["best"]["shards"] >= 1


def test_dry_run_json_prices_the_other_pace_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                capsys: pytest.CaptureFixture[str]) -> None:
    """Вибір «швидко чи дешево» робиться на числах: поруч із кошторисом свого
    режиму — той самий ринок в іншому."""
    from gpurunner import cli
    from gpurunner.backends import vast

    monkeypatch.setattr(vast, "VastBackend",
                        lambda: FakeBackend(pages=100, texts=100, credit=6.5))
    cli._htr_dry_run(replace(make_plan(tmp_path), pace="cheap", target_pph=0.0), json_out=True)
    data = json.loads(capsys.readouterr().out.strip())
    assert data["pace"] == "cheap"
    assert data["other_pace"]["pace"] == "fast"
    assert data["other_pace"]["empty"] or data["other_pace"]["best"]["cost"] > 0


def test_dry_run_json_echoes_the_rent_knobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                            capsys: pytest.CaptureFixture[str]) -> None:
    """Обгортка звіряє відлуння: старий наглядач ручок не знає й мовчки
    орендував би не те — домашній хост чи чужу машину."""
    from gpurunner import cli
    from gpurunner.backends import vast

    monkeypatch.setattr(vast, "VastBackend",
                        lambda: FakeBackend(pages=100, texts=100, credit=6.5))
    plan = make_plan(tmp_path)
    cli._htr_dry_run(replace(plan, params={**(plan.params or {}),
                                           "datacenter_only": "true"}), json_out=True)
    data = json.loads(capsys.readouterr().out.strip())
    assert data["datacenter_only"] is True and data["machine_id"] == 0
    cli._htr_dry_run(replace(plan, machine_id=150661), json_out=True)
    data = json.loads(capsys.readouterr().out.strip())
    assert data["datacenter_only"] is False and data["machine_id"] == 150661


def test_dry_run_passes_the_plan_compute_floor_to_the_market(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    """🔴 Кошторис і наглядач мусять відсівати ті самі карти: dry-run без мінімуму
    архітектури обіцяв GTX 1080, яких середовище плану не тягне."""
    from gpurunner import cli
    from gpurunner.backends import vast

    bk = FakeBackend(pages=100, texts=100, credit=6.5)
    caps: list = []
    real = bk.find_candidates

    def spy(**kw):
        caps.append(kw.get("min_compute_cap"))
        return real(**kw)

    bk.find_candidates = spy  # type: ignore[method-assign]
    monkeypatch.setattr(vast, "VastBackend", lambda: bk)
    plan = make_plan(tmp_path)
    cli._htr_dry_run(replace(plan, params={**(plan.params or {}),
                                           "min_compute_cap": 7.0}), json_out=True)
    capsys.readouterr()
    assert caps and all(c == 7.0 for c in caps)


def test_dry_run_reports_the_search_quota_not_an_empty_market(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    """06.10.2026: вичерпана квота пошуку Vast друкувалась як `market_empty`."""
    import time as _t

    import typer

    from gpurunner import cli
    from gpurunner.backends import vast
    from gpurunner.core.backend import SearchQuotaExceeded

    bk = FakeBackend(pages=100, texts=100, credit=6.5)

    def refuse(**kw):
        raise SearchQuotaExceeded("quota", limit=20000, remaining=0, retry_after=8181.0,
                                  reset_at=_t.time() + 8181.0)

    bk.find_candidates = refuse  # type: ignore[method-assign]
    monkeypatch.setattr(vast, "VastBackend", lambda: bk)
    with pytest.raises(typer.Exit) as info:
        cli._htr_dry_run(make_plan(tmp_path), json_out=True)
    assert info.value.exit_code == 9
    data = json.loads(capsys.readouterr().out.strip())
    assert data["quota"]["limit"] == 20000 and "квота" in data["reason"]


# ── 🚪 on_exit: замовник закриває свій запис заходу (24.11.2026) ─────────────
def _session_hook(marker: Path, code: str = "") -> dict:
    """Пише в маркер аргумент — ім'я сесії, підставлене наглядачем."""
    body = f"import sys; open(r'{marker}', 'w', encoding='utf-8').write(sys.argv[1]); {code}"
    return {"cmd": [sys.executable, "-c", body, "{session}"]}


def test_on_exit_runs_with_the_session_and_after_the_final_state(tmp_path: Path) -> None:
    """Гачок бачить уже остаточний стан сесії — вердикт записано до нього."""
    marker = tmp_path / "exit.txt"
    state_seen = tmp_path / "state_seen.txt"
    plan = replace(make_plan(tmp_path), on_exit=[_session_hook(marker)])
    backend = FakeBackend(pages=100, texts=100)
    sup = Supervisor(plan, backend=backend, tick_sec=0)  # type: ignore[arg-type]
    real = sup._run_on_exit

    def spy() -> None:
        state_seen.write_text(str(sup.state.verdict), encoding="utf-8")
        real()
    sup._run_on_exit = spy  # type: ignore[method-assign]
    assert _run(sup, backend) == 0
    assert marker.read_text(encoding="utf-8") == sup.state.session
    assert state_seen.read_text(encoding="utf-8") == "ok"


def test_on_exit_runs_on_an_incomplete_case_too(tmp_path: Path) -> None:
    """На відміну від `post_fetch` — за будь-якого вердикту: незавершений запис
    замовника однаково треба закрити."""
    marker = tmp_path / "exit.txt"
    plan = replace(make_plan(tmp_path), on_exit=[_session_hook(marker)])
    backend = FakeBackend(pages=100, texts=99, complete=False)
    _run(Supervisor(plan, backend=backend, tick_sec=0), backend)  # type: ignore[arg-type]
    assert marker.exists()


def test_a_failing_exit_hook_changes_nothing_in_the_state(tmp_path: Path) -> None:
    """🔴 Збій на виході — лише рядок у лозі: нотатка з дією для людини читалась
    би замовником як жива машина."""
    marker = tmp_path / "exit.txt"
    plan = replace(make_plan(tmp_path),
                   on_exit=[_session_hook(marker, "raise SystemExit(5)")])
    backend = FakeBackend(pages=100, texts=100)
    sup = Supervisor(plan, backend=backend, tick_sec=0)  # type: ignore[arg-type]
    before = None

    real = sup._run_on_exit

    def spy() -> None:
        nonlocal before
        before = len(sup.state.incidents)
        real()
    sup._run_on_exit = spy  # type: ignore[method-assign]
    assert _run(sup, backend) == 0
    assert len(sup.state.incidents) == before
    assert not sup.state.human_action_required


def test_plan_loader_knows_on_exit_and_its_capability_mark(tmp_path: Path) -> None:
    raw = {
        "assets_url": "https://r2/assets.tgz", "budget_usd": 1.0, "max_hours": 4.0,
        "cases": [{"case": "spr-1", "pages_url": "https://r2/x.tar", "n_pages": 3,
                   "out_dir": str(tmp_path)}],
        "on_exit_hooks": 1,
        "on_exit": [{"cmd": ["consumer.exe", "cloud", "settle", "--session", "{session}"]},
                    {"cwd": "без команди — відкидається"}],
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    plan = load_plan(path)
    assert plan.on_exit == [raw["on_exit"][0]]
    assert not [w for w in plan.warnings if "on_exit" in w]
