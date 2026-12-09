"""Зупинені інстанси й перевірка знищення — інцидент 07.12.2026.

Інстанс 63929407 (RTX 3090, мітка `hraf-budova`) 88 годин стояв
`actual_status=exited` / `intended_status=stopped` і платив за диск. Його не
бачила жодна перевірка «що горить» (фільтр running/loading/created), а
невдала оренда, з якої він лишився, вважала його знищеним.

Дві вади, два замки:
1. `live_instances()` і `gpurunner burn` бачать усе, що тарифікується, і
   розрізняють «горить карта» від «платиш лише за диск».
2. `rent_box` / `destroy_box` після `DELETE` перепитують API: 404 і «немає у
   видачі» про інстанс молодший за `BOX_VISIBLE_GRACE_SEC` — не доказ;
   інстанс, що з'явився, гаситься ще раз; не зник — гучна відмова.

Мережі немає: фейковий HTTP-шар (`_request`) і віртуальний годинник
(`conftest.vast_virtual_clock`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from gpurunner.backends import vast as vast_mod
from gpurunner.backends.vast import (
    BOX_VISIBLE_GRACE_SEC,
    DestroyUnconfirmed,
    DestroyUnconfirmedOffline,
    VastBackend,
    billing_of,
    burn_dph_of,
)
from gpurunner.core.backend import BackendError, NetworkError

OFFER = {"id": 111, "machine_id": 501, "host_id": 7501, "gpu_name": "RTX 3090",
         "num_gpus": 1, "gpu_ram": 24576.0, "dph_total": 0.21, "cpu_cores_effective": 32.0,
         "cpu_ram": 65536.0, "disk_space": 200.0, "geolocation": "Poland, PL"}

#: Рядок інциденту — так, як його віддає `GET /instances/`.
STOPPED = {"id": 63929407, "label": "hraf-budova", "gpu_name": "RTX 3090", "num_gpus": 1,
           "actual_status": "exited", "intended_status": "stopped", "cur_state": "stopped",
           "status_msg": "success, running pytorch/pytorch_2.6", "dph_total": 0.19,
           "storage_total_cost": 0.0074, "geolocation": "Spain, ES"}
RUNNING = {"id": 5001, "label": "gpurunner-htr_case-abcd1234", "gpu_name": "RTX 3090",
           "num_gpus": 1, "actual_status": "running", "intended_status": "running",
           "cur_state": "running", "dph_total": 0.21, "storage_total_cost": 0.01,
           "geolocation": "Poland, PL"}


def _err(status: int) -> BackendError:
    e = BackendError(f"{status} (fake)")
    e.status_code = status  # type: ignore[attr-defined]
    e.body = ""  # type: ignore[attr-defined]
    return e


class _Vast(VastBackend):
    """Фейковий Vast із видимістю в часі.

    `rows` — інстанси, що існують. Інстанс видно в API лише з моменту
    `visible_from[id]` (свіжий інстанс кілька хвилин відсутній у видачі), а
    `DELETE` невидимого — 404, і він ЛИШАЄТЬСЯ: так виглядає гіпотеза
    інциденту. `undying` — ті, що на `DELETE` відповідають 200 і не зникають.
    """

    def __init__(self) -> None:
        super().__init__()
        self.rows: dict[str, dict[str, Any]] = {}
        self.visible_from: dict[str, float] = {}
        self.undying: set[str] = set()
        self.requests: list[tuple[str, str]] = []
        self.list_fails = False
        self.wait_raises: BaseException | None = None
        self.hide_new_for = 0.0       # скільки секунд щойно створений невидимий
        #: з якої миті `DELETE` бере інстанс (типово — щойно він видимий); окремо
        #: від видимості: видача може відставати від того, що Vast уже знає
        self.delete_from: dict[str, float] = {}
        self.delete_after: float | None = None    # для щойно створеного
        self.network_down = False
        self.list_body: dict[str, Any] | None = None   # підміна відповіді списку
        #: неоднозначний `PUT /asks`: "net_after_create" — інстанс створено, а
        #: відповідь загубилась; "503_no_create" — 5xx, нічого не створено
        self.put_mode: str | None = None

    def _api_key(self) -> str:
        return "test-key"

    def _visible(self, iid: str) -> bool:
        return iid in self.rows and self._wall() >= self.visible_from.get(iid, 0.0)

    def _deletable(self, iid: str) -> bool:
        if iid not in self.rows:
            return False
        start = self.delete_from.get(iid)
        return self._visible(iid) if start is None else self._wall() >= start

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        self.requests.append((method, path))
        if self.network_down:
            raise NetworkError(f"Vast.ai {method} {path} failed: getaddrinfo failed (fake)")
        if re.fullmatch(r"/asks/\d+/", path):
            iid = "424242"
            if self.put_mode == "503_no_create":
                raise _err(503)
            self.rows[iid] = {"id": 424242, "label": kwargs["json"]["label"],
                              "actual_status": "loading", "intended_status": "running",
                              "dph_total": 0.21, "gpu_name": "RTX 3090",
                              "machine_id": OFFER["machine_id"],
                              "start_date": self._wall()}
            self.visible_from[iid] = self._wall() + self.hide_new_for
            if self.delete_after is not None:
                self.delete_from[iid] = self._wall() + self.delete_after
            if self.put_mode == "net_after_create":
                raise NetworkError("Vast.ai PUT failed: read timeout (fake) — запит дійшов")
            return {"success": True, "new_contract": 424242}
        if path == "/instances/" and method == "GET":
            if self.list_fails:
                raise _err(503)
            if self.list_body is not None:
                return self.list_body
            return {"instances": [dict(r) for i, r in self.rows.items() if self._visible(i)]}
        if m := re.fullmatch(r"/instances/(\d+)/", path):
            iid = m.group(1)
            if method == "DELETE":
                if not self._deletable(iid):
                    raise _err(404)
                if iid not in self.undying:
                    self.rows.pop(iid, None)
                return {"success": True}
            return {"instances": dict(self.rows[iid]) if self._visible(iid) else None}
        return {"success": True}

    def _wait_for_ssh(self, handle: Any, *, timeout: int = 900) -> Any:
        if self.wait_raises is not None:
            raise self.wait_raises
        raise AssertionError("тести тут лише про невдалу оренду")

    def deletes(self) -> int:
        return sum(1 for m, _ in self.requests if m == "DELETE")


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GPURUNNER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("GPURUNNER_CONFIG_DIR", str(tmp_path / "config"))
    priv = tmp_path / "id_ed25519"
    priv.write_text("PRIVATE", encoding="utf-8")
    (tmp_path / "id_ed25519.pub").write_text("ssh-ed25519 AAAA test", encoding="utf-8")
    monkeypatch.setenv("GPURUNNER_VAST_SSH_KEY", str(priv))


def _ssh_dead() -> BackendError:
    dead = BackendError("SSH не відповідає (fake)")
    dead.outcome = "ssh_unreachable"  # type: ignore[attr-defined]
    return dead


# ---- 1. що тарифікується --------------------------------------------------------


def test_billing_class_and_price() -> None:
    assert billing_of(RUNNING) == "gpu" and burn_dph_of(RUNNING) == 0.21
    assert billing_of(STOPPED) == "disk" and burn_dph_of(STOPPED) == 0.0074
    # зупинка запитана, але контейнер ще працює — карта ще зайнята
    assert billing_of({**STOPPED, "actual_status": "running"}) == "gpu"
    # контейнер упав, а Vast не вважає інстанс зупиненим — непевне рахуємо як карту
    assert billing_of({"actual_status": "exited", "intended_status": "running"}) == "gpu"
    assert billing_of({"actual_status": "weird-new-state"}) == "gpu"
    # ціни диска немає — «невідомо», а не нуль і не ціна карти
    assert burn_dph_of({k: v for k, v in STOPPED.items() if k != "storage_total_cost"}) is None


def test_live_instances_sees_stopped_and_offline_boxes() -> None:
    bk = _Vast()
    bk.rows = {"5001": dict(RUNNING), "63929407": dict(STOPPED),
               "77": {"id": 77, "actual_status": "offline", "intended_status": "running",
                      "dph_total": 0.3}}
    rows = {str(r["id"]): r for r in bk.live_instances()}
    assert set(rows) == {"5001", "63929407", "77"}, "🔴 тарифікується все, що не знищене"
    assert rows["63929407"]["_billing"] == "disk" and rows["63929407"]["_burn_dph"] == 0.0074
    assert rows["5001"]["_billing"] == "gpu" and rows["5001"]["_burn_dph"] == 0.21
    assert {str(r["id"]) for r in bk.live_instances(gpu_only=True)} == {"5001", "77"}


def test_live_instances_api_failure_is_an_error_not_an_empty_list() -> None:
    bk = _Vast()
    bk.list_fails = True
    with pytest.raises(BackendError):
        bk.live_instances()


def test_balance_names_stopped_boxes_without_inflating_the_gpu_burn() -> None:
    class _Bk(_Vast):
        def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
            if path == "/users/current":
                return {"credit": 5.0}
            return super()._request(method, path, **kwargs)

    bk = _Bk()
    bk.rows = {"5001": dict(RUNNING), "63929407": dict(STOPPED)}
    detail = bk.balance().detail
    assert "0.210 $/h" in detail
    assert "1 зупинених" in detail and "0.0074" in detail


def _burn(monkeypatch: pytest.MonkeyPatch, bk: _Vast, *args: str) -> Any:
    from gpurunner import cli

    monkeypatch.setattr(vast_mod, "VastBackend", lambda: bk)
    return CliRunner().invoke(cli.app, ["burn", *args])


def test_burn_shows_a_stopped_instance_in_its_own_red_line(monkeypatch) -> None:
    bk = _Vast()
    bk.rows = {"63929407": dict(STOPPED)}
    out = _burn(monkeypatch, bk)
    assert out.exit_code == 0, out.output
    # приймач скілів («активних інстансів на Vast: 0») не друкується, коли є зупинений
    assert "активних інстансів на Vast: 0" not in out.output
    assert "ЗУПИНЕНИХ інстансів на Vast: 1" in out.output
    assert "0.0074" in out.output and "hraf-budova" in out.output
    assert "gpurunner burn --destroy 63929407" in out.output
    assert "на диску може лежати незабрана робота" in out.output


def test_burn_zero_only_when_nothing_is_billed(monkeypatch) -> None:
    out = _burn(monkeypatch, _Vast())
    assert "активних інстансів на Vast: 0" in out.output
    assert "нічого не тарифікується" in out.output


def test_burn_json_counts_stopped_as_active(monkeypatch) -> None:
    bk = _Vast()
    bk.rows = {"5001": dict(RUNNING), "63929407": dict(STOPPED)}
    out = _burn(monkeypatch, bk, "--json")
    data = json.loads(out.stdout[out.stdout.index("{"):])
    assert data["active"] == 2, "«0» мусить означати «нічого не платимо»"
    assert data["gpu_active"] == 1 and data["stopped"] == 1
    assert data["burn_usd_per_hour"] == 0.21 and data["disk_usd_per_hour"] == 0.0074
    billing = {str(i["id"]): i["billing"] for i in data["instances"]}
    assert billing == {"5001": "gpu", "63929407": "disk"}


def test_burn_destroy_stopped_needs_a_label_prefix(monkeypatch) -> None:
    bk = _Vast()
    bk.rows = {"63929407": dict(STOPPED)}
    out = _burn(monkeypatch, bk, "--destroy-stopped")
    assert out.exit_code == 2
    assert bk.deletes() == 0


def test_burn_destroy_stopped_touches_only_our_stopped_boxes(monkeypatch) -> None:
    bk = _Vast()
    bk.rows = {
        "63929407": dict(STOPPED),                                         # наш, зупинений
        "5001": {**RUNNING, "label": "hraf-budova-2"},                     # наш, але горить карта
        "8": {**STOPPED, "id": 8, "label": "чужий-експеримент"},           # чужа мітка
        "9": {**STOPPED, "id": 9, "label": ""},                            # мітки немає — не доказ
    }
    dry = _burn(monkeypatch, bk, "--destroy-stopped", "--label-prefix", "hraf", "--dry-run")
    assert dry.exit_code == 0 and bk.deletes() == 0
    assert "63929407" in dry.output and "5001" not in dry.output
    out = _burn(monkeypatch, bk, "--destroy-stopped", "--label-prefix", "hraf")
    assert out.exit_code == 0, out.output
    assert set(bk.rows) == {"5001", "8", "9"}
    assert {p for m, p in bk.requests if m == "DELETE"} == {"/instances/63929407/"}


def test_burn_destroy_refuses_a_live_card_without_force(monkeypatch) -> None:
    bk = _Vast()
    bk.rows = {"5001": dict(RUNNING)}
    out = _burn(monkeypatch, bk, "--destroy", "5001")
    assert out.exit_code != 0, "відмова — не успіх: агент читає код виходу"
    assert bk.deletes() == 0 and "5001" in bk.rows
    out = _burn(monkeypatch, bk, "--destroy", "5001", "--force")
    assert out.exit_code == 0 and "5001" not in bk.rows


# ---- 2. перевірка знищення ----------------------------------------------------


def test_404_on_a_fresh_instance_does_not_close_the_rent(vast_virtual_clock) -> None:
    """Гіпотеза інциденту: `DELETE` свіжого → 404, інстанс з'являється згодом.

    Доти це було `destroyed=True`, а бокс лишався на рахунку.
    """
    bk = _Vast()
    bk.hide_new_for = 120.0
    bk.wait_raises = _ssh_dead()
    with pytest.raises(BackendError) as exc:
        bk.rent_box(OFFER, disk_gb=40, label="hraf-budova")
    assert "424242" not in bk.rows, "🔴 інстанс, що з'явився після 404, знищено повторно"
    assert exc.value.destroyed is True  # type: ignore[attr-defined]
    assert bk.deletes() >= 3, "v0 404 · v1 404 · і ще раз, коли інстанс з'явився"
    # побачили у видачі й DELETE дістав 200 — зникнення вже доказ, вікна свіжості не чекаємо
    assert vast_virtual_clock[0] < BOX_VISIBLE_GRACE_SEC


def test_absence_of_a_fresh_instance_is_believed_only_after_the_grace(vast_virtual_clock) -> None:
    bk = _Vast()
    bk.hide_new_for = 10_000.0          # так і не з'явився у видачі
    bk.wait_raises = _ssh_dead()
    with pytest.raises(BackendError) as exc:
        bk.rent_box(OFFER, disk_gb=40, label="x")
    assert exc.value.destroyed is True  # type: ignore[attr-defined]
    assert vast_virtual_clock[0] >= BOX_VISIBLE_GRACE_SEC - 1, "не повірили «немає» раніше вікна"


def test_an_instance_that_will_not_die_fails_loudly(vast_virtual_clock, capsys) -> None:
    bk = _Vast()
    bk.undying = {"424242"}             # DELETE → 200, а інстанс стоїть (зупинений)
    bk.wait_raises = _ssh_dead()
    with pytest.raises(BackendError) as exc:
        bk.rent_box(OFFER, disk_gb=40, label="hraf-budova")
    assert exc.value.destroyed is False  # type: ignore[attr-defined]
    assert exc.value.outcome == "ssh_unreachable"  # type: ignore[attr-defined]
    msg = str(exc.value)
    assert msg.startswith("🔴 instance 424242 НЕ ЗНИЩЕНО"), "попередження — першим рядком"
    assert "gpurunner burn --destroy 424242" in msg
    assert bk.deletes() > 2, "поки інстанс видно, DELETE повторюється"
    assert "НЕ ЗНИЩЕНО" in capsys.readouterr().out


def test_second_ctrl_c_during_the_check_still_prints_the_kill_command(capsys) -> None:
    bk = _Vast()
    bk.hide_new_for = 10_000.0
    bk.wait_raises = KeyboardInterrupt()

    def interrupted(self: Any, sec: float) -> None:
        raise KeyboardInterrupt

    bk._pause = interrupted.__get__(bk)  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt):
        bk.rent_box(OFFER, disk_gb=40, label="x")
    assert "gpurunner burn --destroy 424242" in capsys.readouterr().out


def test_destroy_box_stays_idempotent_for_a_long_gone_instance(vast_virtual_clock) -> None:
    bk = _Vast()
    bk.destroy_box(63929407)            # давно знищено: 404, видачі немає, вік невідомий
    assert bk.deletes() == 2            # v0 і v1
    assert vast_virtual_clock[0] == 0.0, "без хвилин очікування на повторному гасінні"


def test_destroy_box_raises_when_a_stopped_box_stays(vast_virtual_clock) -> None:
    bk = _Vast()
    bk.rows = {"63929407": dict(STOPPED, start_date=1.0)}
    bk.undying = {"63929407"}
    with pytest.raises(DestroyUnconfirmed) as exc:
        bk.destroy_box(63929407, label_prefix="hraf")
    assert exc.value.destroyed is False  # type: ignore[attr-defined]
    assert exc.value.outcome == "destroy_unconfirmed"  # type: ignore[attr-defined]


def test_destroy_box_of_an_old_visible_box_confirms_quickly(vast_virtual_clock) -> None:
    bk = _Vast()
    bk.rows = {"63929407": dict(STOPPED, start_date=1.0)}
    bk.destroy_box(63929407, label_prefix="hraf")
    assert "63929407" not in bk.rows
    assert vast_virtual_clock[0] < 60, "старий інстанс не чекає вікна свіжості"


def test_unknown_api_answer_is_not_absence(vast_virtual_clock) -> None:
    """Список упав — це «невідомо», а не «немає»: перевірка не закривається."""
    bk = _Vast()
    bk.rows = {"63929407": dict(STOPPED, start_date=1.0)}
    bk.list_fails = True

    def api_down(self: Any, iid: str | int) -> None:
        raise _err(500)

    bk.box_info = api_down.__get__(bk)  # type: ignore[method-assign]
    with pytest.raises(DestroyUnconfirmed):
        bk.destroy_box(63929407)


def test_balance_does_not_hide_other_gpu_class_states() -> None:
    class _Bk(_Vast):
        def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
            if path == "/users/current":
                return {"credit": 5.0}
            return super()._request(method, path, **kwargs)

    bk = _Bk()
    bk.rows = {"5": {"id": 5, "actual_status": "exited", "intended_status": "running",
                     "dph_total": 9.99}}
    detail = bk.balance().detail
    assert "9.99" not in detail, "сума карт — лише running/loading, як і доти"
    assert "ще 1 інстансів у стані exited" in detail


def test_a_transient_first_delete_failure_goes_into_the_check(vast_virtual_clock) -> None:
    """5xx на першому `DELETE` — не здача: перевірка повторює, поки інстанс видно."""
    bk = _Vast()
    bk.rows = {"63929407": dict(STOPPED, start_date=1.0)}
    real = bk._request
    failed = []

    def flaky(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        if method == "DELETE" and len(failed) < 2:          # v0 і v1 першої спроби
            failed.append(path)
            raise _err(503)
        return real(method, path, **kwargs)

    bk._request = flaky  # type: ignore[method-assign]
    bk.destroy_box(63929407)
    assert "63929407" not in bk.rows


# ---- htr recover: зупинений бокс сесії -------------------------------------------


@pytest.fixture
def recover_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """`gpurunner htr recover` без мережі: план, стан сесії й бокс з фейкового Vast."""
    import types
    from datetime import UTC, datetime, timedelta

    from gpurunner.htr import fetch_ckpt
    from gpurunner.htr import recover as rec
    from gpurunner.supervise import htr as sup_htr
    from gpurunner.supervise import plan as plan_mod
    from gpurunner.supervise import state as state_mod

    plan = types.SimpleNamespace(heartbeat_url="", cases=[], autodestroy_hours=1.0)
    monkeypatch.setattr(plan_mod, "load_plan", lambda p: plan)
    monkeypatch.setattr(fetch_ckpt, "cases_from_plan", lambda p: [])
    monkeypatch.setattr(sup_htr, "plan_knob_str", lambda *a, **k: "")
    monkeypatch.setattr(rec, "read_beat", lambda url: None)
    monkeypatch.setattr(rec, "last_store_write", lambda *a, **k: 0.0)
    monkeypatch.setattr(rec, "session_instances", lambda *a, **k: [])
    path = state_mod.state_path("s1")
    path.parent.mkdir(parents=True, exist_ok=True)
    died = (datetime.now(tz=UTC) - timedelta(hours=2)).isoformat()
    path.write_text(json.dumps({"box": {"instance_id": "63929407", "dph_total": 0.19},
                                "updated": died}), encoding="utf-8")
    bk = _Vast()
    bk.rows = {"63929407": dict(STOPPED, start_date=1.0)}
    monkeypatch.setattr(vast_mod, "VastBackend", lambda: bk)
    plan_file = tmp_path / "plan.json"
    plan_file.write_text("{}", encoding="utf-8")

    def invoke(*args: str) -> Any:
        from gpurunner import cli

        return CliRunner().invoke(cli.app, ["htr", "recover", "--plan", str(plan_file),
                                            "--session", "s1", *args])
    return bk, invoke


def test_recover_names_a_stopped_box_and_does_not_advise_adopting_it(recover_env) -> None:
    _bk, invoke = recover_env
    out = invoke("--dry-run")
    assert "ЗУПИНЕНИЙ (exited)" in out.output and "погашено" not in out.output
    assert "перезапусти наглядача" not in out.output, "зупинений не підхоплюють"
    assert "бокс досі живий" not in out.output, "ціна карти «до цієї миті» — не про диск"


def test_recover_cancel_box_destroys_and_confirms(recover_env) -> None:
    bk, invoke = recover_env
    out = invoke("--cancel-box")
    assert "погашено й перевірено" in out.output, out.output
    assert "63929407" not in bk.rows


def test_recover_cancel_box_says_loudly_when_the_box_stays(recover_env) -> None:
    bk, invoke = recover_env
    bk.undying = {"63929407"}
    out = invoke("--cancel-box")
    assert out.exit_code == 5
    assert "НЕ погашено" in out.output and "погашено й перевірено" not in out.output



# ---- рецензія: мережа, бита відповідь, доказ зникнення ---------------------------


def test_network_outage_is_a_network_error_so_recovery_waits(vast_virtual_clock,
                                                              monkeypatch) -> None:
    """🔴 Обрив НАШОЇ мережі не можна ковтати в «невідомо → здаюсь за 180 с».

    `retry_through_outage` (`htr recover --cancel-box`) чекає мережу лише на
    `NetworkError`; доти перевірка знищення перетворювала обрив на звичайний
    `DestroyUnconfirmed`, і годинне очікування не вмикалось.
    """
    from gpurunner.core import net

    bk = _Vast()
    bk.rows = {"63929407": dict(STOPPED, start_date=1.0)}
    bk.network_down = True
    with pytest.raises(DestroyUnconfirmedOffline) as exc:
        bk.destroy_box(63929407)
    assert isinstance(exc.value, NetworkError) and isinstance(exc.value, DestroyUnconfirmed)

    def network_back(deadline: float) -> bool:
        bk.network_down = False
        return True

    monkeypatch.setattr(net, "wait_for_network", network_back)
    monkeypatch.setattr(net, "sleep", lambda s: None)
    bk.network_down = True
    tries: list[int] = []

    def call() -> None:
        tries.append(1)
        bk.destroy_box(63929407)

    net.retry_through_outage(call, max_wait_sec=3600.0)
    assert len(tries) == 2 and "63929407" not in bk.rows


def test_api_errors_not_caused_by_the_network_stay_plain_unconfirmed(vast_virtual_clock) -> None:
    bk = _Vast()
    bk.rows = {"63929407": dict(STOPPED, start_date=1.0)}
    bk.undying = {"63929407"}
    with pytest.raises(DestroyUnconfirmed) as exc:
        bk.destroy_box(63929407)
    assert not isinstance(exc.value, NetworkError)


@pytest.mark.parametrize("body", [{}, {"success": True}, {"instances": None},
                                  {"instances": "oops"}])
def test_a_broken_listing_is_an_error_not_an_empty_account(body) -> None:
    """Порожня чи не-JSON відповідь 200 стає в `_request_once` `{}` — це не «нуль»."""
    bk = _Vast()
    bk.rows = {"63929407": dict(STOPPED)}
    bk.list_body = body
    with pytest.raises(BackendError):
        bk.live_instances()


def test_a_seen_box_that_vanishes_after_a_200_delete_is_gone_without_the_grace(
        vast_virtual_clock) -> None:
    """Свіжий, але ВИДИМИЙ інстанс + DELETE 200 → зникнення вже доказ (не лаг видачі)."""
    bk = _Vast()
    bk.rows = {"7": {**RUNNING, "id": 7}}
    bk.destroy_box(7, born=bk._wall())
    assert "7" not in bk.rows
    assert vast_virtual_clock[0] < 60, "не чекали вікна свіжості 300 с"


def _scripted(bk: _Vast, seq: list[str]) -> None:
    """`_presence` за сценарієм; останній елемент повторюється до кінця."""
    it = iter(seq)
    last = [seq[-1]]

    def presence(self: Any, iid: str) -> tuple[str, Any, bool]:
        state = next(it, last[0])
        return {"present": ("present", {"actual_status": "exited"}, False),
                "absent": ("absent", None, False),
                "unknown": ("unknown", None, False)}[state]

    bk._presence = presence.__get__(bk)  # type: ignore[method-assign]


def test_unknown_between_absences_does_not_reset_the_streak(vast_virtual_clock) -> None:
    bk = _Vast()
    _scripted(bk, ["absent", "unknown", "absent", "present"])
    bk.destroy_box(9, born=1.0)          # давній інстанс; «present» не має бути досягнуто
    assert vast_virtual_clock[0] == 2 * vast_mod.DESTROY_POLL_SEC


def test_deadline_after_a_proof_absence_and_only_unknowns_is_success(vast_virtual_clock) -> None:
    bk = _Vast()
    _scripted(bk, ["absent", "unknown"])
    bk.destroy_box(9, born=1.0)          # останнє визначене — доказове «немає»


def test_deadline_after_a_present_and_only_unknowns_is_unconfirmed(vast_virtual_clock) -> None:
    bk = _Vast()
    _scripted(bk, ["present", "unknown"])
    with pytest.raises(DestroyUnconfirmed):
        bk.destroy_box(9, born=1.0)


def test_fresh_invisible_box_gets_deleted_again_while_the_listing_lags(
        vast_virtual_clock) -> None:
    """Видача відстає, а `DELETE` уже бере інстанс: повтор `DELETE` свіжого
    невидимого — єдине, що його гасить, поки `GET` мовчить."""
    bk = _Vast()
    bk.hide_new_for = 10_000.0           # у видачі так і не з'явиться
    bk.delete_after = 60.0               # але з 60-ї секунди Vast його вже знає
    bk.wait_raises = _ssh_dead()
    with pytest.raises(BackendError):
        bk.rent_box(OFFER, disk_gb=40, label="x")
    assert "424242" not in bk.rows, "🔴 без повторного DELETE інстанс лишився б"


def test_billing_of_created_but_stopped_is_disk() -> None:
    assert billing_of({"actual_status": "created", "intended_status": "stopped"}) == "disk"
    assert billing_of({"actual_status": "scheduling", "cur_state": "stopped"}) == "disk"
    assert billing_of({"actual_status": "loading", "intended_status": "stopped"}) == "gpu"
    assert billing_of({"actual_status": "created", "intended_status": "running"}) == "gpu"


def test_burn_label_prefix_guards_an_explicit_destroy(monkeypatch) -> None:
    bk = _Vast()
    bk.rows = {"8": {**STOPPED, "id": 8, "label": "чужий-експеримент"},
               "9": {**STOPPED, "id": 9, "label": ""}}
    out = _burn(monkeypatch, bk, "--destroy", "8", "--destroy", "9", "--label-prefix", "hraf")
    assert out.exit_code != 0 and bk.deletes() == 0
    assert set(bk.rows) == {"8", "9"}
    # один відхилено, другий знищено — код однаково ненульовий
    bk.rows["63929407"] = dict(STOPPED)
    out = _burn(monkeypatch, bk, "--destroy", "8", "--destroy", "63929407",
                "--label-prefix", "hraf")
    assert out.exit_code != 0 and "63929407" not in bk.rows and "8" in bk.rows
    out = _burn(monkeypatch, bk, "--destroy", "8", "--label-prefix", "hraf", "--force")
    assert out.exit_code == 0 and "8" not in bk.rows


def test_burn_destroy_of_an_unseen_id_does_not_claim_a_kill(monkeypatch) -> None:
    bk = _Vast()
    out = _burn(monkeypatch, bk, "--destroy", "123")
    assert out.exit_code == 0
    assert "знищено й перевірено" not in out.output
    assert "не було й немає" in out.output


def test_recover_passes_the_rent_time_from_the_state(recover_env, monkeypatch) -> None:
    bk, invoke = recover_env
    from gpurunner.supervise import state as state_mod

    path = state_mod.state_path("s1")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["box"]["rented_at"] = 1234.5
    path.write_text(json.dumps(data), encoding="utf-8")
    seen: list[Any] = []
    real = bk.destroy_box
    bk.destroy_box = lambda iid, **kw: (seen.append(kw.get("born")), real(iid, **kw))  # type: ignore[method-assign]
    invoke("--cancel-box")
    assert seen == [1234.5]


def test_htr_stop_cancel_box_really_destroys(monkeypatch) -> None:
    """Доти `htr stop --cancel-box` друкував «гашу бокс…» і лише показував список."""
    from gpurunner import cli
    from gpurunner.supervise import detach as detach_mod
    from gpurunner.supervise import state as state_mod

    monkeypatch.setattr(detach_mod, "kill", lambda *a, **k: [])
    monkeypatch.setattr(detach_mod, "release_locks", lambda *a, **k: [])
    path = state_mod.state_path("s2")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"session": "s2", "pid": 0,
                                "box": {"instance_id": "63929407", "machine_id": 1}}),
                    encoding="utf-8")
    bk = _Vast()
    bk.rows = {"63929407": dict(STOPPED, start_date=1.0)}
    monkeypatch.setattr(vast_mod, "VastBackend", lambda: bk)
    out = CliRunner().invoke(cli.app, ["htr", "stop", "--session", "s2", "--cancel-box"])
    assert out.exit_code == 0, out.output
    assert "63929407" not in bk.rows and "погашено й перевірено" in out.output
    bk.rows = {"63929407": dict(STOPPED, start_date=1.0)}
    bk.undying = {"63929407"}
    out = CliRunner().invoke(cli.app, ["htr", "stop", "--session", "s2", "--cancel-box"])
    assert out.exit_code == 5 and "НЕ погашено" in out.output


def test_cli_cancel_of_a_fresh_vast_run_confirms_the_kill(monkeypatch, vast_virtual_clock) -> None:
    """`gpurunner cancel <handle>`: 404 на свіжий інстанс — не «знищено».

    Доти `cancel()` читав 404 як знищення; інстанс, що з'являвся згодом,
    лишався. Тепер Vast-хендл іде через `_assert_ours` + `destroy_box`.
    """
    from gpurunner import cli
    from gpurunner.core import manifest
    from gpurunner.core.models import JobHandle

    monkeypatch.setenv("GPURUNNER_OWNER", "htr-A")
    h = JobHandle(backend="vast", remote_id="424242", job_name="htr_case", gpu="any")
    manifest.add(h)
    bk = _Vast()
    bk.rows = {"424242": {"id": 424242, "label": f"gpurunner-htr_case-{h.id[:8]}",
                          "actual_status": "loading", "dph_total": 0.2}}
    bk.visible_from = {"424242": bk._wall() + 120}      # свіжий: 2 хв невидимий
    monkeypatch.setattr(cli, "get_backend", lambda name: (lambda: bk))
    out = CliRunner().invoke(cli.app, ["cancel", h.id[:8]])
    assert out.exit_code == 0, out.output
    assert "424242" not in bk.rows, "🔴 інстанс, що з'явився після 404, знищено"



# ---- неоднозначний провал PUT /asks ------------------------------------------------


def test_ambiguous_put_that_did_create_an_instance_is_found_and_destroyed(
        vast_virtual_clock) -> None:
    """Обрив після того, як запит дійшов: інстанс є, номера немає. Шукаємо за
    міткою, машиною й часом і гасимо — доти він лишався поза будь-яким обліком."""
    bk = _Vast()
    bk.put_mode = "net_after_create"
    bk.hide_new_for = 90.0                       # з'являється у видачі не одразу
    with pytest.raises(BackendError) as exc:
        bk.rent_box(OFFER, disk_gb=40, label="hraf-budova")
    assert "424242" not in bk.rows, "🔴 інстанс неоднозначної оренди знищено"
    assert exc.value.instance_id == "424242"  # type: ignore[attr-defined]
    assert exc.value.destroyed is True  # type: ignore[attr-defined]


def test_ambiguous_put_that_created_nothing_waits_the_window_and_reraises(
        vast_virtual_clock) -> None:
    bk = _Vast()
    bk.put_mode = "503_no_create"
    with pytest.raises(BackendError) as exc:
        bk.rent_box(OFFER, disk_gb=40, label="hraf-budova")
    assert exc.value.outcome == "market_busy"  # type: ignore[attr-defined]
    assert vast_virtual_clock[0] >= BOX_VISIBLE_GRACE_SEC - 1, "дивились усе вікно видимості"
    assert bk.deletes() == 0


def test_a_plain_offer_race_is_not_ambiguous(vast_virtual_clock) -> None:
    """400/404 «оффер зайняли» — Vast відмовив до створення: шукати нічого."""
    bk = _Vast()

    def taken(method: str, path: str, **kw: Any) -> dict[str, Any]:
        raise _err(400)

    bk._request = taken  # type: ignore[method-assign]
    with pytest.raises(BackendError) as exc:
        bk.rent_box(OFFER, disk_gb=40, label="x")
    assert exc.value.outcome == "offer_taken"  # type: ignore[attr-defined]
    assert not getattr(exc.value, "ambiguous", None)
    assert vast_virtual_clock[0] == 0.0


def test_find_ambiguous_needs_label_machine_and_time_together() -> None:
    bk = _Vast()
    since = 1_000_000.0
    amb = {"label": "hraf-budova", "machine_id": 501, "since": since}
    base = {"label": "hraf-budova", "machine_id": 501, "start_date": since + 5,
            "actual_status": "loading"}
    bk.rows = {
        "1": {**base, "id": 1},                                   # наш
        "2": {**base, "id": 2, "machine_id": 777},                # інша машина
        "3": {**base, "id": 3, "start_date": since - 3600},       # давній (минула спроба)
        "4": {**base, "id": 4, "label": "nysh-rent-x"},           # інша мітка
        "5": {k: v for k, v in {**base, "id": 5}.items() if k != "start_date"},  # час не доведено
    }
    assert [str(r["id"]) for r in bk.find_ambiguous(amb)] == ["1"]


def test_two_candidates_are_not_destroyed(vast_virtual_clock) -> None:
    bk = _Vast()
    since = bk._wall()
    amb = {"label": "hraf-budova-1a2b3c", "machine_id": 501, "since": since, "unique": True}
    row = {"label": "hraf-budova-1a2b3c", "machine_id": 501, "start_date": since,
           "actual_status": "loading"}
    bk.rows = {"1": {**row, "id": 1}, "2": {**row, "id": 2}}
    with pytest.raises(BackendError, match="КІЛЬКА"):
        bk.reap_ambiguous(amb)
    assert set(bk.rows) == {"1", "2"} and bk.deletes() == 0


# ---- рецензія 2: разова мітка, «невідомо ≠ немає», неблокуючий пошук ---------------


def test_a_parallel_rent_with_the_same_base_label_is_not_destroyed(vast_virtual_clock) -> None:
    """Наш `PUT` нічого не створив (502), а паралельна сесія з тією самою сталою
    міткою (`hraf-budova`) щойно взяла ту саму машину. Доти пошук неоднозначної
    оренди за сталою міткою знаходив її й ГАСИВ чужий живий бокс."""
    bk = _Vast()
    real = bk._request
    sent: list[str] = []

    def req(method: str, path: str, **kw: Any) -> dict[str, Any]:
        if method == "PUT":
            sent.append(kw["json"]["label"])
            for iid, label in (("777", "hraf-budova-a1b2c3"),   # інша сесія, нова версія
                               ("778", "hraf-budova")):         # інша сесія, стара версія
                bk.rows[iid] = {"id": int(iid), "label": label,
                                "machine_id": OFFER["machine_id"], "actual_status": "running",
                                "intended_status": "running", "start_date": bk._wall(),
                                "dph_total": 0.21}
            raise _err(502)
        return real(method, path, **kw)

    bk._request = req  # type: ignore[method-assign]
    with pytest.raises(BackendError) as exc:
        bk.rent_box(OFFER, disk_gb=40, label="hraf-budova")
    assert re.fullmatch(r"hraf-budova-[0-9a-f]{6}", sent[0]), "мітка разова для спроби"
    assert sent[0] != "hraf-budova-a1b2c3"
    assert {"777", "778"} <= set(bk.rows), "🔴 чужу паралельну оренду не чіпаємо"
    assert bk.deletes() == 0
    assert exc.value.outcome == "market_busy"  # type: ignore[attr-defined]


def test_ambiguous_put_with_the_list_down_all_window_is_loud_not_nothing(
        vast_virtual_clock) -> None:
    """`PUT` дійшов і створив інстанс, а список інстансів лежить усе вікно: «не
    створився» сказати не можна — гучна помилка з міткою, машиною й `burn`."""
    bk = _Vast()
    bk.put_mode = "net_after_create"
    real = bk._request

    def req(method: str, path: str, **kw: Any) -> dict[str, Any]:
        if method == "GET" and path == "/instances/":
            raise NetworkError("Vast.ai GET /instances/ failed: still down (fake)")
        return real(method, path, **kw)

    bk._request = req  # type: ignore[method-assign]
    with pytest.raises(BackendError) as exc:
        bk.rent_box(OFFER, disk_gb=40, label="hraf-budova")
    text = str(exc.value)
    assert exc.value.outcome == "ambiguous_unverified"  # type: ignore[attr-defined]
    assert exc.value.destroyed is False  # type: ignore[attr-defined]
    assert "НЕ ПЕРЕВІРЕНО" in text and "gpurunner burn" in text
    assert "машина 501" in text and "hraf-budova-" in text
    assert vast_virtual_clock[0] >= BOX_VISIBLE_GRACE_SEC, "чекали вікно, а не здались"


def test_not_created_needs_a_successful_list_after_the_window(vast_virtual_clock) -> None:
    """Список лежав, а після вікна видимості прочитався порожнім — тоді й лише
    тоді «нічого не створено»."""
    bk = _Vast()
    bk.put_mode = "503_no_create"
    real = bk._request
    t0 = bk._wall()

    def req(method: str, path: str, **kw: Any) -> dict[str, Any]:
        if method == "GET" and path == "/instances/" and bk._wall() < t0 + 200:
            raise NetworkError("down (fake)")
        return real(method, path, **kw)

    bk._request = req  # type: ignore[method-assign]
    with pytest.raises(BackendError) as exc:
        bk.rent_box(OFFER, disk_gb=40, label="hraf-budova")
    assert exc.value.outcome == "market_busy"  # type: ignore[attr-defined]


def test_a_label_without_a_one_off_suffix_is_only_warned_about(vast_virtual_clock) -> None:
    """Стала мітка — не доказ: знахідку не гасимо, лише гучно кажемо, що робити."""
    bk = _Vast()
    since = bk._wall()
    bk.rows = {"9": {"id": 9, "label": "hraf-budova", "machine_id": 501,
                     "start_date": since, "actual_status": "running"}}
    with pytest.raises(BackendError, match="мітка не разова") as exc:
        bk.reap_ambiguous({"label": "hraf-budova", "machine_id": 501, "since": since})
    assert "gpurunner burn" in str(exc.value)
    assert "9" in bk.rows and bk.deletes() == 0


def test_a_one_off_label_needs_no_start_date() -> None:
    """Разова мітка сама доводить власність: `start_date` свіжого інстансу на
    живих даних не перевірено, тож без нього рядок теж береться."""
    bk = _Vast()
    amb = {"label": "hraf-budova-0f0f0f", "machine_id": 501, "since": 1_000_000.0,
           "unique": True}
    bk.rows = {"1": {"id": 1, "label": "hraf-budova-0f0f0f", "machine_id": 501,
                     "actual_status": "loading"},
               "2": {"id": 2, "label": "hraf-budova-0f0f0f", "machine_id": 777,
                     "actual_status": "loading"}}
    assert [str(r["id"]) for r in bk.find_ambiguous(amb)] == ["1"]


def test_deferred_ambiguous_rent_does_not_block_and_is_settled_at_the_end(
        vast_virtual_clock) -> None:
    """`defer_ambiguous`: перебір кандидатів не стоїть ~5 хв на кожній
    неоднозначній відмові — пошук у черзі, а наприкінці доводиться до кінця."""
    bk = _Vast()
    bk.defer_ambiguous = True
    bk.put_mode = "net_after_create"
    bk.hide_new_for = 90.0
    with pytest.raises(NetworkError) as exc:
        bk.rent_box(OFFER, disk_gb=40, label="hraf-budova")
    assert getattr(exc.value, "ambiguous_deferred", False)
    assert vast_virtual_clock[0] < 1.0, "не блокує"
    assert len(bk.ambiguous_pending()) == 1
    assert bk.sweep_ambiguous() == [] and bk.ambiguous_pending(), "ще невидимий — у черзі"
    assert vast_virtual_clock[0] < 1.0, "крок без очікування"
    assert bk.sweep_ambiguous(final=True) == []
    assert "424242" not in bk.rows, "🔴 знайдено й знищено в кінці"
    assert not bk.ambiguous_pending()


def test_deferred_ambiguous_with_the_list_down_is_a_loud_problem(vast_virtual_clock) -> None:
    bk = _Vast()
    bk.defer_ambiguous = True
    bk.put_mode = "net_after_create"
    real = bk._request

    def req(method: str, path: str, **kw: Any) -> dict[str, Any]:
        if method == "GET" and path == "/instances/":
            raise _err(503)
        return real(method, path, **kw)

    bk._request = req  # type: ignore[method-assign]
    with pytest.raises(NetworkError):
        bk.rent_box(OFFER, disk_gb=40, label="hraf-budova")
    problems = bk.sweep_ambiguous(final=True)
    assert len(problems) == 1 and "НЕ ПЕРЕВІРЕНО" in problems[0]
    assert not bk.ambiguous_pending()


def _add_orphans(session: str, orphans: list[dict[str, Any]]) -> None:
    from gpurunner.supervise import state as state_mod

    path = state_mod.state_path(session)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["orphans"] = orphans
    path.write_text(json.dumps(data), encoding="utf-8")


def test_recover_names_the_orphans_and_destroys_them_with_cancel_box(recover_env) -> None:
    """Наглядач помер — сирот невдалих оренд більше ніхто не перевіряє: `recover`
    їх називає, а з `--cancel-box` гасить із перевіркою й віком (`born`)."""
    bk, invoke = recover_env
    bk.rows["555"] = dict(STOPPED, id=555, start_date=1.0)
    _add_orphans("s1", [{"instance_id": "555", "born": 1.0},
                        {"ambiguous": {"label": "gpurunner-htr_case-x-1a2b3c4d",
                                       "machine_id": 501, "since": 1.0, "unique": True}}])
    out = invoke("--dry-run")
    assert "сироти невдалих оренд сесії: 2" in out.output
    assert "gpurunner burn --destroy 555" in out.output
    assert "мітка «gpurunner-htr_case-x-1a2b3c4d»" in out.output
    assert "555" in bk.rows, "сухий прогін нічого не гасить"
    seen: list[Any] = []
    real = bk.destroy_box
    bk.destroy_box = lambda iid, **kw: (seen.append((iid, kw.get("born"))), real(iid, **kw))  # type: ignore[method-assign]
    bk.rows["556"] = {"id": 556, "label": "gpurunner-htr_case-x-1a2b3c4d", "machine_id": 501,
                      "actual_status": "running", "intended_status": "running",
                      "start_date": 2.0, "dph_total": 0.2}
    out = invoke("--cancel-box")
    assert ("555", 1.0) in seen and "555" not in bk.rows
    assert "556" not in bk.rows, "🔴 неоднозначну сироту (разова мітка наглядача) знайдено й погашено"
    assert out.exit_code == 0, out.output
    from gpurunner.supervise import state as state_mod

    saved = json.loads(state_mod.state_path("s1").read_text(encoding="utf-8"))
    assert saved["orphans"] == [] and saved["verdict"] == "ok"
    assert not saved.get("human_action_required")


def test_recover_writes_the_verdict_before_exit_5_on_an_unresolved_orphan(
        recover_env) -> None:
    """Сирота не вирішилась (список лежить): код 5, але ПІСЛЯ підсумку — вердикт і
    прапор людині вже в стані, інакше запис Нишпорки висить відкритим."""
    bk, invoke = recover_env
    _add_orphans("s1", [{"ambiguous": {"label": "gpurunner-htr_case-x-1a2b3c4d",
                                       "machine_id": 501, "since": 1.0, "unique": True}}])
    bk.rows = {}                       # бокс сесії вже погашено; лишилась сирота
    real = bk._request
    lists = [0]

    def req(method: str, path: str, **kw: Any) -> dict[str, Any]:
        if method == "GET" and path == "/instances/":
            lists[0] += 1
            if lists[0] > 1:           # крок 2 («машина») прочитав, далі список ліг
                raise _err(503)
        return real(method, path, **kw)

    bk._request = req  # type: ignore[method-assign]
    out = invoke("--cancel-box")
    assert out.exit_code == 5, out.output
    from gpurunner.supervise import state as state_mod

    saved = json.loads(state_mod.state_path("s1").read_text(encoding="utf-8"))
    assert saved["verdict"] == "ok", "вердикт записано до виходу"
    assert len(saved["orphans"]) == 1
    assert saved["human_action_required"] and "gpurunner burn" in saved["human_action"]


def test_recover_without_cancel_box_still_flags_the_human(recover_env) -> None:
    """Список сиріт не змінився (без `--cancel-box`), а прапора в стані мертвого
    наглядача немає — recover мусить його поставити, а не писати голе `ok`."""
    _bk, invoke = recover_env
    _add_orphans("s1", [{"instance_id": "555", "born": 1.0}])
    out = invoke()
    assert out.exit_code == 0, out.output
    from gpurunner.supervise import state as state_mod

    saved = json.loads(state_mod.state_path("s1").read_text(encoding="utf-8"))
    assert saved["verdict"] == "ok" and saved["orphans_unconfirmed"]
    assert saved["human_action_required"] and "burn --destroy 555" in saved["human_action"]


def test_htr_stop_destroys_the_orphans_with_cancel_box(monkeypatch) -> None:
    from gpurunner import cli
    from gpurunner.supervise import detach as detach_mod
    from gpurunner.supervise import state as state_mod

    monkeypatch.setattr(detach_mod, "kill", lambda *a, **k: [])
    monkeypatch.setattr(detach_mod, "release_locks", lambda *a, **k: [])
    path = state_mod.state_path("s3")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"session": "s3", "pid": 0, "box": {},
                                "orphans": [{"instance_id": "556", "born": 1.0}]}),
                    encoding="utf-8")
    bk = _Vast()
    bk.rows = {"556": dict(STOPPED, id=556, start_date=1.0)}
    monkeypatch.setattr(vast_mod, "VastBackend", lambda: bk)
    out = CliRunner().invoke(cli.app, ["htr", "stop", "--session", "s3"])
    assert "burn --destroy 556" in out.output and "556" in bk.rows
    out = CliRunner().invoke(cli.app, ["htr", "stop", "--session", "s3", "--cancel-box"])
    assert out.exit_code == 0, out.output
    assert "556" not in bk.rows and "погашено й перевірено" in out.output
    assert json.loads(path.read_text(encoding="utf-8"))["orphans"] == [], "знищену — геть"
    path.write_text(json.dumps({"session": "s3", "pid": 0, "box": {},
                                "orphans": [{"instance_id": "556", "born": 1.0}]}),
                    encoding="utf-8")
    bk.rows = {"556": dict(STOPPED, id=556, start_date=1.0)}
    bk.undying = {"556"}
    out = CliRunner().invoke(cli.app, ["htr", "stop", "--session", "s3", "--cancel-box"])
    assert out.exit_code == 5 and "НЕ погашено" in out.output
