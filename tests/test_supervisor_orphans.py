"""Сироти невдалих оренд наглядача — відкладена перевірка знищення.

`_destroy_orphan` шле `DELETE` одразу, але 404 на свіжий інстанс `cancel`
читає як «немає», а інстанс з'являється згодом і лишається (07.12.2026:
63929407 — 88 год за диск). Чекати тут хвилинами наглядач не може, тож сирота
лишається в стані (`state.orphans`) і перепитується на кожному тіку: видно —
`DELETE` ще раз, доказове «немає» двічі поспіль — знято з обліку.
"""

from __future__ import annotations

import sys
from typing import Any

import pytest

from gpurunner.core.backend import BackendError
from gpurunner.supervise import htr as htr_mod
from gpurunner.supervise.htr import Supervisor
from gpurunner.supervise.state import EXIT_ORPHANS
from tests.test_supervise_flow import DONE, FakeBackend, make_plan, run


class _Clock:
    def __init__(self) -> None:
        self.t = 1_000_000.0

    def __call__(self) -> float:
        return self.t


class _VastLike:
    """Лише те, чим сторож сиріт питає Vast: присутність і `DELETE`."""

    def __init__(self, clock: _Clock) -> None:
        self.clock = clock
        self.alive: dict[str, float] = {}     # id → з якої миті видно у видачі
        self.deletes: list[str] = []
        self.undying: set[str] = set()

    def _presence(self, iid: str) -> tuple[str, dict[str, Any] | None, bool]:
        if iid in self.alive and self.clock() >= self.alive[iid]:
            return "present", {"actual_status": "exited"}, False
        return "absent", None, False

    def _delete_instance(self, iid: str) -> bool:
        self.deletes.append(iid)
        if iid in self.alive and self.clock() >= self.alive[iid]:
            if iid not in self.undying:
                del self.alive[iid]
            return True
        return False


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Стан наглядача (`state.save`) — у тимчасовій теці, не в справжній."""
    monkeypatch.setenv("GPURUNNER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("GPURUNNER_BOXES_FILE", str(tmp_path / "boxes.jsonl"))
    monkeypatch.setenv("GPURUNNER_BOXES_OVERRIDES", str(tmp_path / "over.json"))


@pytest.fixture
def sup(tmp_path, monkeypatch: pytest.MonkeyPatch):
    clock = _Clock()
    monkeypatch.setattr(htr_mod.time, "time", clock)
    s = Supervisor(make_plan(tmp_path), backend=FakeBackend(pages=100, texts=100),  # type: ignore[arg-type]
                   tick_sec=0)
    vast = _VastLike(clock)
    s.backend = vast  # type: ignore[assignment]
    return s, vast, clock


def _tick(s: Supervisor, clock: _Clock, sec: float = 10.0) -> None:
    clock.t += sec
    s._sweep_orphans()


def test_orphan_that_appears_after_a_404_is_destroyed_on_later_ticks(sup) -> None:
    s, vast, clock = sup
    vast.alive["777"] = clock() + 120          # невидимий 2 хв, потім з'являється
    err = BackendError("instance 777 is RUNNING AND BILLING but setup failed")
    err.instance_id = "777"  # type: ignore[attr-defined]
    err.born = clock()  # type: ignore[attr-defined]
    s.backend.cancel = lambda h, **kw: None  # type: ignore[attr-defined]  # 404 → «немає»
    s._destroy_orphan(err)
    assert [o["instance_id"] for o in s.state.orphans] == ["777"]
    for _ in range(40):
        _tick(s, clock)
        if not s.state.orphans:
            break
    assert "777" not in vast.alive, "🔴 сирота, що з'явилась після 404, знищена повторно"
    assert not s.state.orphans


def test_absence_of_a_fresh_orphan_is_not_trusted_before_the_grace(sup) -> None:
    s, _vast, clock = sup
    s._track_orphan("888", born=clock())
    for _ in range(5):                          # 50 с — ще свіжий
        _tick(s, clock)
    assert s.state.orphans, "«немає» про свіжий інстанс — не доказ"
    for _ in range(30):
        _tick(s, clock)
    assert not s.state.orphans


def test_a_stuck_orphan_raises_a_loud_incident_once(sup) -> None:
    s, vast, clock = sup
    vast.alive["999"] = clock()
    vast.undying = {"999"}
    s._track_orphan("999", born=clock())
    for _ in range(100):                        # ~17 хв
        _tick(s, clock)
    alarms = [i for i in s.state.incidents if i.kind == "orphan_alive"]
    assert len(alarms) == 1 and "burn --destroy 999" in (alarms[0].action or "")
    assert s.state.orphans and len(vast.deletes) > 5


def test_sweep_never_raises_and_never_blocks(sup) -> None:
    s, vast, clock = sup

    def broken(iid: str) -> Any:
        raise BackendError("API лежить")

    vast._presence = broken  # type: ignore[method-assign]
    s._track_orphan("1", born=clock())
    _tick(s, clock)
    assert s.state.orphans                      # невідомо — лишається, без винятку


def test_unconfirmed_orphans_are_named_at_the_end(sup) -> None:
    s, vast, clock = sup
    vast.alive["5"] = clock()
    vast.undying = {"5"}
    s._track_orphan("5", born=clock())
    s._orphans_left_flag()
    notes = [i for i in s.state.incidents if i.kind == "orphan_unconfirmed"]
    assert notes and "burn --destroy 5" in (notes[0].action or "")
    assert s.state.human_action_required, "сирота наприкінці — рішення людини"
    assert "burn --destroy 5" in (s.state.human_action or "")


def test_a_non_vast_backend_is_left_alone(tmp_path) -> None:
    s = Supervisor(make_plan(tmp_path), backend=FakeBackend(pages=100, texts=100),  # type: ignore[arg-type]
                   tick_sec=0)
    s._track_orphan("1", born=None)
    s._sweep_orphans()                          # FakeBackend без `_presence` — тиша
    assert s.state.orphans



def test_ambiguous_rent_is_searched_without_blocking_and_destroyed(sup) -> None:
    """Неоднозначна відмова `PUT /asks` у наглядача: номера немає — шукаємо за
    міткою/машиною/часом на тіках (без очікування в циклі) і гасимо знайдене."""
    s, vast, clock = sup
    found: list[dict[str, Any]] = []
    vast.find_ambiguous = lambda amb: list(found)  # type: ignore[attr-defined]
    err = BackendError("Vast зараз не приймає оренду (HTTP 502)")
    err.ambiguous = {"label": "gpurunner-htr_case-x-abcd1234",  # type: ignore[attr-defined]
                     "machine_id": 501, "since": clock(), "unique": True}
    s._destroy_orphan(err)
    assert s.state.orphans and s.state.orphans[0].get("ambiguous")
    _tick(s, clock)
    assert s.state.orphans[0].get("ambiguous"), "ще не з'явився — шукаємо далі"
    vast.alive["31337"] = clock()
    found.append({"id": 31337, "start_date": clock() - 30})
    _tick(s, clock)
    assert "31337" not in vast.alive, "знайдений інстанс знищено"
    assert s.state.orphans[0].get("instance_id") == "31337"
    for _ in range(5):
        _tick(s, clock)
    assert not s.state.orphans


def test_ambiguous_rent_with_nothing_created_expires(sup) -> None:
    s, vast, clock = sup
    vast.find_ambiguous = lambda amb: []  # type: ignore[attr-defined]
    s._track_ambiguous({"label": "x-1a2b3c", "machine_id": 1, "since": clock(), "unique": True})
    for _ in range(45):                       # 450 с > вікно видимості + 120 с
        _tick(s, clock)
    assert not s.state.orphans


def test_two_matches_of_an_ambiguous_rent_destroy_nothing(sup) -> None:
    """Кілька інстансів з тією самою разовою міткою на машині — котрий наш, не
    доведено: нічого не гасимо, інцидент, а наприкінці — людина."""
    s, vast, clock = sup
    vast.find_ambiguous = lambda amb: [{"id": 1, "start_date": clock()},  # type: ignore[attr-defined]
                                       {"id": 2, "start_date": clock()}]
    vast.alive.update({"1": clock(), "2": clock()})
    s._track_ambiguous({"label": "gpurunner-htr_case-x-1a2b3c4d", "machine_id": 501,
                        "since": clock(), "unique": True})
    for _ in range(5):
        _tick(s, clock)
    assert vast.deletes == [] and {"1", "2"} <= set(vast.alive)
    kinds = [i.kind for i in s.state.incidents]
    assert kinds.count("orphan_ambiguous") == 1, "гучно, але раз"
    s._orphans_left_flag()
    assert s.state.human_action_required and "gpurunner burn" in (s.state.human_action or "")


def test_an_ambiguous_rent_with_a_fixed_label_is_not_searched(sup) -> None:
    """Стала мітка (без разового суфікса спроби) — лише попередження, без гасіння."""
    s, vast, clock = sup
    vast.find_ambiguous = lambda amb: [{"id": 3, "start_date": clock()}]  # type: ignore[attr-defined]
    vast.alive["3"] = clock()
    s._track_ambiguous({"label": "hraf-budova", "machine_id": 501, "since": clock()})
    _tick(s, clock)
    assert vast.deletes == [] and "3" in vast.alive
    assert any(i.kind == "orphan_ambiguous" and "не разова" in i.detail
               for i in s.state.incidents)


def test_an_ambiguous_rent_is_not_dropped_while_the_list_is_down(sup) -> None:
    """Невдалий список ≠ «нічого не створено»: сирота лишається й наприкінці
    вимагає людини; доти вона зникала за вікном видимості мовчки."""
    s, vast, clock = sup

    def down(amb: dict[str, Any]) -> list[dict[str, Any]]:
        raise BackendError("Vast.ai GET /instances/ failed: 503 (fake)")

    vast.find_ambiguous = down  # type: ignore[attr-defined]
    s._track_ambiguous({"label": "gpurunner-htr_case-x-1a2b3c4d", "machine_id": 501,
                        "since": clock(), "unique": True})
    for _ in range(60):                       # 600 с — далеко за вікном
        _tick(s, clock)
    assert s.state.orphans, "невідомо — не «нічого»"
    assert any(i.kind == "orphan_ambiguous" and "НЕ ПЕРЕВІРЕНО" in i.detail
               for i in s.state.incidents)


def test_a_found_ambiguous_instance_goes_into_the_session_bill(sup) -> None:
    s, vast, clock = sup
    vast.find_ambiguous = lambda amb: [{"id": 31337, "start_date": clock()}]  # type: ignore[attr-defined]
    vast.alive["31337"] = clock()
    s._track_ambiguous({"label": "gpurunner-htr_case-x-1a2b3c4d", "machine_id": 501,
                        "since": clock(), "unique": True})
    _tick(s, clock)
    assert "31337" in s.state.instances, "рахунок сесії (`instance_charges`) бачить і його"


class _OrphanSpyBackend(FakeBackend):
    """Справжній потік наглядача + `on_created`, як у `VastBackend.submit_to_offer`."""

    def submit_to_offer(self, job, params, *, gpu, offer, verify=None,  # type: ignore[override]
                        on_created=None, require_self_destruct=False):
        if on_created is not None:
            on_created("42", offer)
        return super().submit_to_offer(job, params, gpu=gpu, offer=offer, verify=verify,
                                       on_created=None,
                                       require_self_destruct=require_self_destruct)


def test_the_tick_of_the_watch_loop_sweeps_the_orphans(tmp_path) -> None:
    """Сироти перевіряються на тіках нагляду, а не лише між кандидатами й у кінці."""
    backend = FakeBackend(pages=100, texts=100)
    s = Supervisor(make_plan(tmp_path), backend=backend, tick_sec=0)  # type: ignore[arg-type]
    callers: list[str] = []
    real = s._sweep_orphans

    def spy() -> None:
        callers.append(sys._getframe(1).f_code.co_name)
        real()

    s._sweep_orphans = spy  # type: ignore[method-assign]
    run(s, backend, DONE)
    assert "_run_queue" in callers, callers


def test_rented_at_survives_the_box_rebuild_after_the_rent(tmp_path) -> None:
    """`rented_at` ставить `on_created`, а перебудова `state.box` після оренди
    (`_box_view`) доти його затирала — і `htr recover/stop --cancel-box` не знали
    віку бокса."""
    backend = _OrphanSpyBackend(pages=100, texts=100)
    s = Supervisor(make_plan(tmp_path), backend=backend, tick_sec=0)  # type: ignore[arg-type]
    seen: list[Any] = []
    s.backend = backend  # type: ignore[assignment]
    s._read_progress = lambda: (seen.append(dict(s.state.box or {})), (DONE, True))[1]  # type: ignore[method-assign]
    s._progress_age = lambda p: 1.0  # type: ignore[method-assign]
    s._instance_state = lambda: "running"  # type: ignore[method-assign]
    s.run()
    assert seen, "потік дійшов до нагляду"
    box = seen[0]
    assert box.get("instance_id") == "42"
    assert isinstance(box.get("rented_at"), float) and box["rented_at"] > 1e9


def test_a_restarted_session_carries_its_orphans_and_ends_asking_the_human(tmp_path) -> None:
    """Перезапуск тієї ж сесії: сирота з диска не губиться; не підтверджена до
    кінця — вердикт роботи лишається, але `human_action_required` і команда."""
    from gpurunner.supervise.state import SupervisorState

    old = SupervisorState(session="sess-orph")
    old.orphans = [{"instance_id": "777", "born": 1.0, "since": 1.0, "checked": 0.0,
                    "last_delete": 1.0, "absent": 0, "seen": False,
                    "deleted_after_seen": False, "alarmed": False}]
    old.save()
    backend = FakeBackend(pages=100, texts=100)
    s = Supervisor(make_plan(tmp_path), session="sess-orph", backend=backend,  # type: ignore[arg-type]
                   tick_sec=0)
    code = run(s, backend, DONE)
    assert [o.get("instance_id") for o in s.state.orphans] == ["777"]
    assert "777" in s.state.instances
    assert s.state.verdict == "ok", "робота дійшла до кінця — вердикт її"
    assert code == EXIT_ORPHANS and s.state.to_dict()["exit_code"] == EXIT_ORPHANS,         "🔴 код виходу не нуль: сирота може тарифікуватись"
    assert s.state.human_action_required, "🔴 сирота без підтвердження — рішення людини"
    assert "gpurunner burn --destroy 777" in (s.state.human_action or "")
    assert any(i.kind == "orphan_unconfirmed" for i in s.state.incidents)


class _FlowVast(FakeBackend):
    """Потік наглядача з Vast-подібною перевіркою сиріт: перший кандидат дає
    невдалу оренду з номером, інстанс у видачі ніколи не з'являється."""

    def __init__(self, clock: _Clock) -> None:
        super().__init__(pages=100, texts=100)
        self.clock = clock
        self.n_candidates = 2
        err = BackendError("instance 777: бокс не піднявся (fake)")
        err.instance_id = "777"  # type: ignore[attr-defined]
        err.born = clock()  # type: ignore[attr-defined]
        err.outcome = "ssh_unreachable"  # type: ignore[attr-defined]
        self.submit_errors = [err]
        self.orphan_deletes: list[str] = []

    def _presence(self, iid: str) -> tuple[str, dict[str, Any] | None, bool]:
        return "absent", None, False

    def _delete_instance(self, iid: str) -> bool:
        self.orphan_deletes.append(iid)
        return False


def test_an_orphan_confirmed_gone_before_the_end_leaves_a_clean_ok(
        tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Законний захід: перший кандидат упав, сирота доведено зникла (чекаємо
    вікно свіжості наприкінці, а не кличемо людину даремно) — `ok`, код 0."""
    import time as _time

    clock = _Clock()
    clock.t = _time.time()
    monkeypatch.setattr(htr_mod.time, "time", clock)

    def fake_sleep(sec: float) -> None:
        clock.t += float(sec)

    monkeypatch.setattr(htr_mod.time, "sleep", fake_sleep)
    backend = _FlowVast(clock)
    s = Supervisor(make_plan(tmp_path), backend=backend, tick_sec=0)  # type: ignore[arg-type]
    code = run(s, backend, DONE)
    assert s.state.verdict == "ok"
    assert not s.state.orphans, "сироту доведено зникла"
    assert not s.state.human_action_required and code == 0
    assert not any(i.kind == "orphan_unconfirmed" for i in s.state.incidents)
