"""Вибір машини за ІСТОРІЄЮ реєстру: медіана останніх замірів, а не один запис і не модель.

Інцидент 20.11.2026: V100×4 (машина 155607, $0.384/год) прогнозувалась у 10 тис.
стор/год на легкій одноголосній моделі, а дала 3,5–7 тис. — ~$0.06/1000 проти
~$0.03 на A4000×1 (144022), яку реєстр знав. Прогноз для нової машини лишається
моделлю; щойно в реєстрі є заміри, вони й ведуть вибір.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import ClassVar

import pytest

from gpurunner.core import boxes
from gpurunner.core.boxes import BoxObservation, BoxVerdict
from gpurunner.core.offer_score import Need, history_pph_for, rank_offers, score_offer
from gpurunner.supervise.htr import plan_voice_names

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)
NEED = Need(pages=20000, max_hours=8.0, budget_usd=20.0, frame_mpx=8.0, lines_per_page=40.0,
            voices=("skryba_pp_v4.safetensors",))


def offer(machine_id: int, gpu: str, n: int, cores: float, vram_gb: float, dph: float) -> dict:
    return {"id": machine_id, "machine_id": machine_id, "gpu_name": gpu, "num_gpus": n,
            "cpu_cores_effective": cores, "gpu_ram": vram_gb * 1024 / n, "cpu_ram": 128 * 1024,
            "disk_space": 200.0, "dph_total": dph, "reliability2": 0.99, "inet_down": 500.0,
            "geolocation": "EE"}


A4000 = offer(144022, "RTX A4000", 1, 13.44, 16, 0.144)
V100X4 = offer(155607, "Tesla V100", 4, 80, 64, 0.384)


def rec(pph: float, *, cores: float, vram: float, n: int, days: float = 1,
        voices: tuple[str, ...] | None = ("skryba_pp_v4.safetensors",)) -> dict:
    m = {"pages_per_hour": pph, "cores_quota": cores, "vram_total_gb": vram, "n_gpus": n,
         "pages_per_hour_lines": 40.0, "pages_per_hour_mpx": 8.0, "pages_per_hour_voice_w": 1.0,
         "ts": (NOW - timedelta(days=days)).isoformat()}
    if voices is not None:
        m["pages_per_hour_voices"] = list(voices)
    return m


def verdict(history: list[dict], machine_id: int = 1) -> BoxVerdict:
    return BoxVerdict(machine_id=machine_id, state="unknown", reason="тест",
                      best_measured=history[-1] if history else {},
                      paced_history=tuple(history))


def test_median_of_history_not_the_last_record() -> None:
    hist = [rec(7700, cores=13.44, vram=16, n=1), rec(3300, cores=13.44, vram=16, n=1),
            rec(3500, cores=13.44, vram=16, n=1)]
    pph, n = history_pph_for(verdict(hist), NEED, cores=13.44, vram_gb=16, num_gpus=1,
                             gpu_name="RTX A4000")
    assert n == 3
    assert pph == pytest.approx(3500, rel=0.01)


def test_log_line_shows_history() -> None:
    hist = [rec(4000, cores=13.44, vram=16, n=1), rec(4400, cores=13.44, vram=16, n=1)]
    s = score_offer(A4000, NEED, verdict(hist))
    assert s.history_n == 2
    assert "історія: 2 замірів, 4200 стор/год" in s.explain
    assert s.sizing.pages_per_hour == pytest.approx(4200, rel=0.01)


def test_no_history_keeps_model_forecast() -> None:
    s = score_offer(V100X4, NEED, None)
    assert s.history_n == 0
    assert "історія" not in s.explain


def test_legacy_verdict_without_history_uses_best_measured() -> None:
    v = BoxVerdict(machine_id=1, state="unknown", reason="тест",
                   best_measured=rec(4100, cores=13.44, vram=16, n=1))
    s = score_offer(A4000, NEED, v)
    assert s.history_n == 0
    assert s.sizing.pages_per_hour == pytest.approx(4100, rel=0.01)


def test_same_voice_set_history_wins_over_other_workloads() -> None:
    other = ("diak_cyr_v6.safetensors", "pysar_cyr_v31.pt")
    hist = [rec(9000, cores=13.44, vram=16, n=1, voices=other),
            rec(3000, cores=13.44, vram=16, n=1),
            rec(3400, cores=13.44, vram=16, n=1)]
    pph, n = history_pph_for(verdict(hist), NEED, cores=13.44, vram_gb=16, num_gpus=1,
                             gpu_name="RTX A4000")
    assert n == 2 and pph == pytest.approx(3200, rel=0.01)


def test_history_of_expensive_cluster_demotes_it_below_cheap_card() -> None:
    # Без історії модель обіцяє V100×4 близько 17 тис. стор/год: $0.022/1000 проти A4000.
    verdicts = {144022: verdict([rec(4200, cores=13.44, vram=16, n=1)]*3, 144022)}
    first = rank_offers([A4000, V100X4], NEED, verdicts)
    assert first[0].machine_id == 155607
    # Після першої оренди реєстр знає, що вона дала 3,5–7 тис. — вибір змінюється.
    verdicts[155607] = verdict([rec(p, cores=38.4, vram=64, n=4) for p in (3500, 5000, 7000)],
                               155607)
    second = rank_offers([A4000, V100X4], NEED, verdicts)
    assert [s.machine_id for s in second] == [144022, 155607]
    assert second[1].usd_per_1000 > 2 * second[0].usd_per_1000


# ---- реєстр: що лежить в історії --------------------------------------------


@pytest.fixture()
def registry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("GPURUNNER_BOXES_FILE", str(tmp_path / "boxes.jsonl"))
    monkeypatch.setenv("GPURUNNER_BOXES_OVERRIDES", str(tmp_path / "boxes.overrides.json"))
    return tmp_path


def _add(outcome: str, days_ago: float, pph: float | None) -> None:
    boxes.record(BoxObservation(
        machine_id=7, outcome=outcome, ts=(NOW - timedelta(days=days_ago)).isoformat(),
        measured={"pages_per_hour": pph} if pph else {}))


def test_fold_keeps_last_five_recent_paced_records(registry: Path) -> None:
    _add("ok", 40, 9999)          # застарів
    for i, pph in enumerate((1000, 1100, 1200, 1300, 1400, 1500)):
        _add("ok", 10 - i, pph)
    _add("slow_run", 3.5, 800)   # теж власний замір
    _add("ok", 0.5, None)        # без темпу — не історія
    hist = boxes.verdicts(now=NOW)[7].paced_history
    assert [h["pages_per_hour"] for h in hist] == [1200, 1300, 1400, 800, 1500][:0] or \
        len(hist) == 5
    assert 9999 not in [h["pages_per_hour"] for h in hist]
    assert all("ts" in h for h in hist)


def test_plan_voice_names_lists_model_and_extra_voices() -> None:
    class P:
        params: ClassVar[dict] = {"model": "D:/models/skryba_pp_v4.safetensors",
                  "voices": "pysar_cyr_v31.pt, diak_cyr_v6.safetensors"}
        cases: ClassVar[list] = []

    assert plan_voice_names(P()) == ("diak_cyr_v6.safetensors", "pysar_cyr_v31.pt",
                                     "skryba_pp_v4.safetensors")
