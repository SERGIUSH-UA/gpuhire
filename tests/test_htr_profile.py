"""Профіль заходу (`gpurunner htr profile`): хронологія, рівний хід, навантаження, ціна."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from gpurunner.htr import profile as PF


def _meta(d: Path, t0: float, n: int, step: float) -> None:
    d.mkdir(parents=True)
    pages = {f"{k:04d}.jpg": {"sec": step, "at": t0 + k * step} for k in range(n)}
    (d / "_htr_meta.json").write_text(json.dumps({"pages": pages}), encoding="utf-8")


def test_steady_pace_load_and_money(tmp_path: Path) -> None:
    t0 = 1_800_000_000.0
    _meta(tmp_path / "a", t0, 20, 4.0)              # 20 сторінок по 4 с → 900 стор/год
    tel = [{"t": t0 - 600, "ev": "start"},
           {"t": t0 - 300, "ev": "step", "what": "пакети друку: Paddle", "sec": 200.0},
           {"t": t0 - 30, "ev": "vl_server_up", "sec": 120.0}]
    tel += [{"t": t0 + k * 5, "ev": "sample", "gpu": [{"util": 30, "mem_util": 5, "mem_mb": 14000,
                                                       "power_w": 150}],
             "cpu": [100, 5, 3, 2], "vllm": {"num_requests_running": 1.0,
                                              "num_requests_waiting": 0.0}}
            for k in range(16)]
    prof = PF.build(tel, PF.page_times([tmp_path / "a"]), usd_per_hour=0.27, billed_usd=0.1)

    assert prof.reading["pages"] == 20
    assert prof.reading["pph_steady"] == 900
    assert prof.load["gpu_util_mean"] == 30
    assert prof.load["cpu_busiest_core_mean_pct"] == 100
    assert prof.money["usd_per_1000_steady"] == 0.3
    assert prof.money["usd_per_1000_whole_run"] == 5.0
    assert any("одне ядро" in n for n in prof.notes)
    whats = [w for w, _ in prof.phases]
    assert "сетап: пакети друку: Paddle" in whats
    assert "сетап: vLLM-сервер (ваги, компіляція)" in whats


def test_log_marks_are_utc_and_cross_midnight(tmp_path: Path) -> None:
    log = tmp_path / "s.log"
    log.write_text("\n".join([
        "23:59:50 [supervise] чинні ручки: …",
        "23:59:58 [supervise] 💵 інстанс 1 створено — гроші пішли",
        "00:01:00 [supervise] бокс піднявся за 54 с, доставка наших даних 7 с",
        "00:10:00 [supervise] x → T:/out/x",
    ]), encoding="utf-8")
    day = datetime(2026, 11, 21, 23, 0, tzinfo=UTC)
    m = PF.log_marks(log, day)

    assert m["rented"] - m["start"] == 8
    assert (m["boot_sec"], m["delivery_sec"]) == (54, 7)
    assert m["placed_last"] - m["start"] == 610
