"""Бронь машин між паралельними наглядачами (`core.claims`).

Обхід пускає до восьми партій разом, і всі наглядачі ранжують ринок
однаково: без броні двоє-троє цілили в ту саму пропозицію, програвші ловили
`400 offer_taken` і губили місце в шортлисті. Обіцянки:

- бронь атомарна: другу сесію на ту саму машину не пускає;
- мертвий власник і протухла бронь нічого не тримають;
- `find_candidates` обходить машини, які бронюють ІНШІ сесії (і зірки, і
  ринок), а закріплену машину — ні;
- наглядач бронює перед орендою, віддає бронь на невдачі, тримає її, поки
  живий бокс, і знімає наприкінці; чужа бронь — не вирок машині.
"""

from __future__ import annotations

import dataclasses
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gpurunner.backends import vast as vast_mod
from gpurunner.backends.vast import VastBackend
from gpurunner.core import claims
from gpurunner.core.backend import BackendError
from gpurunner.core.offer_score import Need
from gpurunner.supervise.htr import Supervisor
from tests.test_supervise_flow import DONE, FakeBackend, make_plan, run


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GPURUNNER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("GPURUNNER_BOXES_FILE", str(tmp_path / "boxes.jsonl"))
    monkeypatch.setenv("GPURUNNER_BOXES_OVERRIDES", str(tmp_path / "over.json"))


def _foreign(machine_id: int, *, session: str = "other", pid: int | None = None,
             age_sec: float = 0.0, ttl_sec: int = claims.DEFAULT_TTL_SEC) -> None:
    """Бронь іншої сесії. Типово — живого процесу (батька pytest)."""
    path = claims._path(machine_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "machine_id": machine_id, "offer_id": 1, "owner": "htr-other",
        "session": session, "pid": os.getppid() if pid is None else pid,
        "ts": time.time() - age_sec, "ttl_sec": ttl_sec, "note": "",
    }), encoding="utf-8")


def _dead_pid() -> int:
    import subprocess
    import sys

    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


# ---- сховище броні -----------------------------------------------------------


def test_second_session_cannot_claim_the_same_machine() -> None:
    assert claims.claim(150784, session="A", owner="htr-A")
    assert not claims.claim(150784, session="B", owner="htr-B")
    assert claims.claim(150784, session="A")            # своя — продовження
    assert set(claims.held_by_others(session="B")) == {150784}
    assert claims.held_by_others(session="A") == {}


def test_dead_owner_holds_nothing() -> None:
    _foreign(20242, pid=_dead_pid())
    assert claims.held_by_others(session="A") == {}
    assert claims.claim(20242, session="A")
    assert claims.holder(20242)["session"] == "A"


def test_expired_claim_of_a_live_process_is_void() -> None:
    """🔴 Живий pid TTL не скасовує: бронь продовжує серцебиття, і забута
    бронь живого процесу не має звужувати ринок сусідам годинами."""
    _foreign(20242, age_sec=claims.DEFAULT_TTL_SEC + 5)
    assert claims.held_by_others(session="A") == {}
    assert claims.claim(20242, session="A")


def test_release_touches_only_own_claims() -> None:
    claims.claim(1, session="A")
    claims.claim(2, session="A")
    _foreign(3)
    assert not claims.release(3, session="A")
    assert claims.release(1, session="A")
    assert sorted(claims.release_session("A")) == [2]
    assert set(claims.held_by_others(session="A")) == {3}


# ---- find_candidates ----------------------------------------------------------

OFFER = {"id": 10, "machine_id": 20242, "gpu_name": "Tesla V100", "num_gpus": 1,
         "cpu_cores_effective": 32, "gpu_ram": 32 * 1024, "cpu_ram": 128 * 1024,
         "disk_space": 3000, "dph_total": 0.2, "reliability2": 0.99,
         "inet_down": 900, "geolocation": "Sweden, SE", "compute_cap": 700}


def _backend(monkeypatch: pytest.MonkeyPatch, offers: list[dict], stars: list[int]):
    calls: list[dict] = []
    bk = VastBackend()

    def search_offers(**kw: Any) -> list[dict]:
        calls.append(kw)
        ids = list(kw.get("machine_ids") or [])
        return [o for o in offers if not ids or o["machine_id"] in ids]

    monkeypatch.setattr(bk, "search_offers", search_offers)
    monkeypatch.setattr(vast_mod.boxes, "starred", lambda **kw: [
        SimpleNamespace(machine_id=m, reason="зірка") for m in stars])
    return bk, calls


def test_market_skips_machines_claimed_by_other_sessions(monkeypatch, capsys) -> None:
    other = dict(OFFER, id=11, machine_id=148664, dph_total=0.25)
    bk, calls = _backend(monkeypatch, [OFFER, other], stars=[20242])
    _foreign(20242)
    need = Need(pages=600, max_hours=8, budget_usd=5.0)
    sel = bk.find_candidates(gpu="V100", need=need, claim_session="mine")

    assert {c.machine_id for c in sel.candidates} == {148664}
    # Зірку під чужою бронею навіть не опитуємо адресно.
    assert not [c for c in calls if c.get("machine_ids") == [20242]]
    out = capsys.readouterr().out
    assert "20242" in out and "бронює" in out

    # Без сесії (CLI, сторонні викликачі) — фільтра немає.
    sel = bk.find_candidates(gpu="V100", need=need)
    assert 20242 in {c.machine_id for c in sel.candidates}


def test_own_claim_does_not_hide_the_machine(monkeypatch) -> None:
    bk, _ = _backend(monkeypatch, [OFFER], stars=[])
    claims.claim(20242, session="mine")
    sel = bk.find_candidates(gpu="V100", need=Need(pages=600, max_hours=8, budget_usd=5.0),
                             claim_session="mine")
    assert [c.machine_id for c in sel.candidates] == [20242]


def test_pinned_machine_is_not_filtered_in_search(monkeypatch) -> None:
    bk, _ = _backend(monkeypatch, [OFFER], stars=[])
    _foreign(20242)
    sel = bk.find_candidates(gpu="V100", need=Need(pages=600, max_hours=8, budget_usd=5.0),
                             machine_ids=[20242], claim_session="mine")
    assert sel.best is not None and sel.best.machine_id == 20242


# ---- наглядач ---------------------------------------------------------------


class ClaimSpy(FakeBackend):
    """Фейковий бекенд, що бачить броні в мить оренди й поки бокс живий."""

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.rented: list[int] = []
        self.claims_at_rent: list[dict] = []
        self.claim_while_alive: dict | None = None
        self.session = ""

    def submit_to_offer(self, job, params, *, gpu, offer, **kw) -> Any:
        self.rented.append(int(offer["machine_id"]))
        self.claims_at_rent.append({
            m: (claims.holder(m) or {}).get("session") for m in (38902, 38903)})
        return super().submit_to_offer(job, params, gpu=gpu, offer=offer, **kw)

    def fetch_outputs(self, handle, out_dir: Path) -> list[Path]:
        if self.claim_while_alive is None:
            self.claim_while_alive = claims.holder(self.rented[-1]) or {}
        return super().fetch_outputs(handle, out_dir)

    def find_candidates(self, **kw: Any):
        sel = super().find_candidates(**kw)
        # Як справжній бекенд: різні оффери — різні машини.
        for i, c in enumerate(sel.candidates):
            c.offer["machine_id"] = 38902 + i
        return sel


def test_supervisor_skips_a_machine_another_session_is_renting(tmp_path: Path) -> None:
    backend = ClaimSpy(pages=100, texts=100)
    backend.n_candidates = 2
    _foreign(38902)
    sup = Supervisor(make_plan(tmp_path), backend=backend, tick_sec=0)  # type: ignore[arg-type]
    assert run(sup, backend, DONE) == 0

    assert backend.rented == [38903]                    # чужу не чіпали
    assert backend.claims_at_rent[0][38903] == sup.state.session
    # Чужа бронь — не вирок: у реєстр боксів нічого не пішло.
    boxes_file = tmp_path / "boxes.jsonl"
    assert not boxes_file.exists() or "38902" not in boxes_file.read_text(encoding="utf-8")
    # Свою бронь тримали, поки бокс жив, і зняли наприкінці; чужа — на місці.
    assert backend.claim_while_alive.get("session") == sup.state.session
    assert claims.holder(38903) is None
    assert claims.holder(38902)["session"] == "other"


def test_failed_rent_gives_the_claim_back(tmp_path: Path) -> None:
    backend = ClaimSpy(pages=100, texts=100)
    backend.n_candidates = 2
    err = BackendError("оффер уже зайняли (HTTP 400)")
    err.outcome = "offer_taken"  # type: ignore[attr-defined]
    backend.submit_errors.append(err)
    sup = Supervisor(make_plan(tmp_path), backend=backend, tick_sec=0)  # type: ignore[arg-type]
    assert run(sup, backend, DONE) == 0

    assert backend.rented == [38902, 38903]
    first, second = backend.claims_at_rent
    assert first[38902] == sup.state.session            # бронь стояла ДО запиту
    assert second[38902] is None                         # після offer_taken віддана
    assert second[38903] == sup.state.session


def test_pinned_machine_held_by_another_session_is_offer_taken(tmp_path: Path) -> None:
    backend = ClaimSpy(pages=100, texts=100)
    _foreign(38902)
    plan = dataclasses.replace(make_plan(tmp_path), machine_id=38902)
    sup = Supervisor(plan, backend=backend, tick_sec=0)  # type: ignore[arg-type]
    run(sup, backend, DONE)

    assert backend.rented == []
    assert sup.state.verdict == "market_empty"
    kinds = [i.get("kind") if isinstance(i, dict) else getattr(i, "kind", "")
             for i in sup.state.incidents]
    assert "offer_taken" in kinds
    assert claims.holder(38902)["session"] == "other"


def test_heartbeat_renews_the_claim_of_a_live_box(tmp_path: Path) -> None:
    backend = ClaimSpy(pages=100, texts=100)
    sup = Supervisor(make_plan(tmp_path), backend=backend, tick_sec=0)  # type: ignore[arg-type]
    sup._handle = object()  # type: ignore[assignment]
    sup._offer = {"machine_id": 38902}
    sup._renew_claim()
    first = claims.holder(38902)
    assert first["session"] == sup.state.session
    time.sleep(0.01)
    sup._renew_claim()
    assert claims.holder(38902)["ts"] > first["ts"]
