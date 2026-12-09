"""Довісок несе гроші під свої сторінки (14.11.2026).

Вада: обхід довісив 15 справ (≈3,9 тис. стор.) на живий бокс, наглядач прийняв
їх при залишку в центи («будь-який залишок > 0»), і бюджетний запобіжник за
виміряним темпом зупинив захід: «вийде $0.47 при бюджеті $0.50 — спиняю зараз».
Довішене лишилось непрочитаним. Тепер:

- `htr append --add-budget` кладе надбавку в рядок довіска, наглядач додає її
  до `plan.budget_usd` і `cfg.budget_usd` разом зі справою;
- без надбавки (чи з малою) наглядач рахує ТИМ САМИМ прогнозом, що й `decide`,
  і, якщо сторінки не влазять, бере справу в кінець черги з приміткою
  `append_tail` (відгук №23: бокс за прогнозом більше не гаситься).
"""

from __future__ import annotations

import pytest

from gpurunner.supervise import append as append_mod
from gpurunner.supervise.decide import Cfg, Obs, decide

pytestmark = pytest.mark.usefixtures("data_dir")


class _FakeSupervisor:
    from gpurunner.supervise.htr import Supervisor

    _absorb_appended = Supervisor._absorb_appended
    _retry_appended = Supervisor._retry_appended
    _send_appended = Supervisor._send_appended
    _box_transport = False

    def __init__(self) -> None:
        self._append_retry: dict = {}


#: Прогрес живого бокса, схожий на сесію 14.11: темп дозрів, 6-та справа з 6.
PROGRESS = {"phase": "running", "case": "c6", "case_index": 6, "cases_total": 6,
            "n_pages_expected": 100, "pages_done": 60, "wall_sec": 1200,
            "pages_per_hour": 3347}


def _sup(monkeypatch, *, budget: float, spent: float, dph: float = 0.30):
    from gpurunner.supervise import htr as htr_mod
    from gpurunner.supervise.plan import CasePlan, Plan
    from gpurunner.supervise.state import CaseState, SupervisorState

    cases = [CasePlan(case=f"c{i}", pages_url="", n_pages=100, out_dir="")
             for i in range(1, 7)]
    sup = _FakeSupervisor()
    sup._handle = object()
    sup.plan = Plan(assets_url="", cases=cases, budget_usd=budget, max_hours=8.0)
    sup.cfg = Cfg(budget_usd=budget, max_hours=8.0)
    sup.state = SupervisorState(session="s1")
    sup.state.cases = [CaseState(case=c.case, n_pages_expected=100) for c in cases]
    sup._appended_seen = {c.case for c in cases}
    sup._rent_queue = sup.plan.cases
    sup._locked = []
    sup._owner = "тест"
    sup.spent_usd = spent
    sup.settled_usd = 0.0
    sup._bill_factor = 1.0
    sup._box_progress = dict(PROGRESS)
    sup._measured_pph = 3347.0
    sup._dph = lambda: dph
    # 5 справ позаду по 100 сторінок — як рахує справжній наглядач
    sup._queue_pages_passed = lambda progress: 500
    sup._traffic_left_usd = lambda progress: 0.0
    sup._offer = {}
    sup.started = htr_mod.time.monotonic()
    sup._accrue = lambda: None
    sup._say = lambda line: None
    sup.pushed = []
    sup._push_append = lambda payload: sup.pushed.append(payload) or True
    monkeypatch.setattr(htr_mod.locks, "acquire",
                        lambda *a, **kw: type("L", (), {"resource": "r"})())
    return sup


def _obs_after(sup) -> Obs:
    """Те, що `decide` побачить на наступному тіку після довіска."""
    progress = dict(PROGRESS, cases_total=len(sup.plan.cases))
    return Obs(progress=progress, spent_usd=sup.spent_usd, dph=sup._dph(),
               queue_pages_total=sum(c.n_pages for c in sup._rent_queue),
               queue_pages_before=500, elapsed_h=0.5)


def test_an_append_beyond_the_forecast_is_taken_with_a_note(monkeypatch) -> None:
    """Відгук №23: залишок є ($0.20), а 3 900 сторінок за прогнозом у нього не
    влазять. Доти — відмова, бо `decide` гасив бокс за прогнозом; тепер бокс
    гаситься лише фактом витрат, тож справа стає в кінець черги з приміткою."""
    sup = _sup(monkeypatch, budget=0.50, spent=0.30)
    append_mod.enqueue("s1", {"case": "нова", "n_pages": 3900})

    sup._absorb_appended()

    assert sup.plan.cases[-1].case == "нова"
    assert sup.pushed and sup.pushed[0]["case"] == "нова"
    assert sup.plan.budget_usd == pytest.approx(0.50)
    notes = [i for i in sup.state.incidents if i.kind == "append_tail"]
    assert notes and "htr budget" in notes[0].action
    action, why = decide(_obs_after(sup), sup.cfg)
    assert action != "destroy_budget", why


def test_the_add_budget_is_applied_and_the_run_is_not_stopped(monkeypatch) -> None:
    """Довісок із надбавкою: справа в плані й на боксі, межа піднята в плані й у
    `cfg`, а `decide` на наступному тіку бюджетом НЕ гасить."""
    sup = _sup(monkeypatch, budget=0.50, spent=0.30)
    append_mod.enqueue("s1", {"case": "нова", "n_pages": 3900, "add_budget_usd": 0.50})

    sup._absorb_appended()

    assert sup.plan.cases[-1].case == "нова"
    assert sup.pushed and sup.pushed[0]["case"] == "нова"
    assert sup.plan.budget_usd == pytest.approx(1.00)
    assert sup.cfg.budget_usd == pytest.approx(1.00)
    assert sup._appended_usd == pytest.approx(0.50)
    action, why = decide(_obs_after(sup), sup.cfg)
    assert action != "destroy_budget", why


def test_an_append_when_the_money_is_gone_is_refused(monkeypatch) -> None:
    """Гроші вже скінчились — довісок відмовлено, і межа не росте."""
    sup = _sup(monkeypatch, budget=0.50, spent=0.50)
    append_mod.enqueue("s1", {"case": "нова", "n_pages": 3900})

    sup._absorb_appended()

    assert sup.pushed == []
    assert sup.plan.budget_usd == pytest.approx(0.50)
    assert any(i.kind == "append_refused" for i in sup.state.incidents)


def test_htr_budget_raises_a_live_run_once(monkeypatch) -> None:
    """`htr budget`: надбавка піднімає межу живого заходу рівно один раз."""
    from gpurunner.supervise.htr import Supervisor

    sup = _sup(monkeypatch, budget=0.50, spent=0.30)
    sup._absorb_budget = Supervisor._absorb_budget.__get__(sup)
    sup._budget_view = lambda: {}
    append_mod.add_budget("s1", 2.0, "поповнено баланс")

    sup._absorb_budget()
    sup._absorb_budget()

    assert sup.plan.budget_usd == pytest.approx(2.50)
    assert sup.cfg.budget_usd == pytest.approx(2.50)
    assert [i.kind for i in sup.state.incidents] == ["budget_raised"]


def test_a_small_append_that_fits_the_left_money_needs_no_add(monkeypatch) -> None:
    """Старий виклик без надбавки не зламано: що влазить у залишок — береться."""
    sup = _sup(monkeypatch, budget=0.50, spent=0.30)
    append_mod.enqueue("s1", {"case": "мала", "n_pages": 100})

    sup._absorb_appended()

    assert sup.plan.cases[-1].case == "мала"
    assert sup.plan.budget_usd == pytest.approx(0.50)


def test_without_a_measured_pace_only_the_old_checks_apply(monkeypatch) -> None:
    """Темпу ще немає (бокс не дозрів) — прогнозувати нема з чого: справа
    береться, а гроші стереже `decide`, щойно темп дозріє."""
    sup = _sup(monkeypatch, budget=0.50, spent=0.30)
    sup._box_progress = {"phase": "downloading", "case_index": 1, "cases_total": 6}
    sup._measured_pph = 0.0
    append_mod.enqueue("s1", {"case": "нова", "n_pages": 3900})

    sup._absorb_appended()

    assert sup.plan.cases[-1].case == "нова"


def test_restart_reapplies_the_add_exactly_once(monkeypatch) -> None:
    """Перезапуск наглядача тієї ж сесії: план із диска має початковий бюджет,
    журнал довіска не чиститься — надбавка повертається разом зі справою, один раз."""
    append_mod.enqueue("s1", {"case": "нова", "n_pages": 3900, "add_budget_usd": 0.50})
    first = _sup(monkeypatch, budget=0.50, spent=0.30)
    first._absorb_appended()
    first._absorb_appended()            # повторний тік — нічого нового
    assert first.plan.budget_usd == pytest.approx(1.00)

    again = _sup(monkeypatch, budget=0.50, spent=0.30)   # той самий план із диска
    again._absorb_appended()
    assert again.plan.budget_usd == pytest.approx(1.00)
    assert [c.case for c in again.plan.cases].count("нова") == 1


@pytest.mark.parametrize("raw", [None, "", "сміття", -1, float("nan"), float("inf")])
def test_garbage_add_counts_as_none(raw) -> None:
    from gpurunner.supervise.htr import _append_add_usd

    assert _append_add_usd({"add_budget_usd": raw}) == 0.0


# ---- попередня перевірка команди ---------------------------------------------


def _state(**budget) -> dict:
    return {
        "session": "s1",
        "budget": {"cap_usd": 0.50, "spent_usd": 0.30, "bill_factor": 1.0,
                   "appended_usd": 0.0, **budget},
        "box": {"dph_total": 0.30, "fleet": {"active": 7, "rates": {"7": 3347}}},
        "cases": [{"case": "c6", "n_pages_expected": 100, "pages_done": 60}],
    }


def test_precheck_refuses_the_add_for_an_old_supervisor() -> None:
    """🔴 Живий наглядач старшої версії ключа `appended_usd` у бюджеті не має й
    надбавку мовчки загубив би — довісок знову став би «без грошей»."""
    st = _state()
    del st["budget"]["appended_usd"]
    assert "старшої версії" in append_mod.precheck(st, 3900, 0.50)
    # без надбавки старий наглядач — як і раніше, лише перевірка грошей
    assert "старшої версії" not in append_mod.precheck(st, 100, 0.0)


def test_forecast_names_the_shortage_and_the_add_cures_it() -> None:
    assert append_mod.precheck(_state(), 3900, 0.0) == ""
    assert "бракує" in append_mod.forecast_short(_state(), 3900, 0.0)
    assert append_mod.forecast_short(_state(), 3900, 0.50) == ""


def test_precheck_without_a_measured_pace_does_not_block() -> None:
    st = _state()
    st["box"] = {"dph_total": 0.30}
    assert append_mod.precheck(st, 3900, 0.0) == ""


def _plan_file(tmp_path):
    import json

    assets = tmp_path / "a.tgz"
    assets.write_bytes(b"a")
    pages = tmp_path / "nova.tar"
    pages.write_bytes(b"x")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({
        "transport": "box", "assets_path": str(assets), "budget_usd": 1.0, "max_hours": 1.0,
        "cases": [{"case": "nova", "n_pages": 3900, "out_dir": str(tmp_path / "o"),
                   "pages_path": str(pages), "ckpt_prefix": "ckpt/nova", "ckpt_slots": 4}],
    }), encoding="utf-8")
    return plan


def _live_state(appended_key: bool = True) -> None:
    from gpurunner.supervise.state import CaseState, SupervisorState

    st = SupervisorState(session="S")
    st.budget = _state()["budget"]
    if not appended_key:
        del st.budget["appended_usd"]
    st.box = _state()["box"]
    st.cases = [CaseState(case="c6", n_pages_expected=100, pages_done=60)]
    st.save()


def test_cli_carries_the_add_into_the_queue(tmp_path) -> None:
    from typer.testing import CliRunner

    from gpurunner.cli import app

    _live_state()
    res = CliRunner().invoke(app, ["htr", "append", "--plan", str(_plan_file(tmp_path)),
                                   "--case", "nova", "--session", "S", "--add-budget", "0.5"])
    assert res.exit_code == 0, res.output
    assert append_mod.drain("S", set())[0]["add_budget_usd"] == pytest.approx(0.5)


def test_cli_warns_but_queues_beyond_the_forecast(tmp_path) -> None:
    from typer.testing import CliRunner

    from gpurunner.cli import app

    _live_state()
    res = CliRunner().invoke(app, ["htr", "append", "--plan", str(_plan_file(tmp_path)),
                                   "--case", "nova", "--session", "S"])
    assert res.exit_code == 0, res.output
    assert "бракує" in res.output
    assert [r["case"] for r in append_mod.drain("S", set())] == ["nova"]


def test_cli_budget_puts_the_add_in_the_journal(tmp_path) -> None:
    from typer.testing import CliRunner

    from gpurunner.cli import app

    _live_state()
    res = CliRunner().invoke(app, ["htr", "budget", "--session", "S", "--usd", "3"])
    assert res.exit_code == 0, res.output
    rows = append_mod.drain_budget("S", set())
    assert [r["add_usd"] for r in rows] == [3.0]


def test_cli_refuses_the_add_to_an_old_supervisor(tmp_path) -> None:
    from typer.testing import CliRunner

    from gpurunner.cli import app

    _live_state(appended_key=False)
    res = CliRunner().invoke(app, ["htr", "append", "--plan", str(_plan_file(tmp_path)),
                                   "--case", "nova", "--session", "S", "--add-budget", "0.5"])
    assert res.exit_code == 2
    assert append_mod.drain("S", set()) == []
