"""Кластери бачить вибір машини, і лог каже, чому обрано саме цю (18.11.2026).

8× V100 за $0.49 ($0.061 на карту, найдешевше на ринку) не потрапляв у жоден
із двох зрізів видачі: за ціною бокса його витісняли одиночні карти, за ядрами —
багатоядерні машини. Третій зріз — бокси від `CLUSTER_MIN_CARDS` карт.
"""
from __future__ import annotations

from typing import Any

import pytest

from gpurunner.backends import vast as vast_mod
from gpurunner.backends.vast import CLUSTER_MIN_CARDS, VastBackend
from gpurunner.core.offer_score import Need, Selection, market_digest

SINGLE = {"id": 1, "machine_id": 100, "gpu_name": "Tesla V100", "num_gpus": 1,
          "cpu_cores_effective": 10, "gpu_ram": 32 * 1024, "cpu_ram": 48 * 1024,
          "disk_space": 200, "dph_total": 0.13, "reliability2": 0.99,
          "inet_down": 900, "geolocation": "Missouri, US", "compute_cap": 700}
CLUSTER = dict(SINGLE, id=2, machine_id=155651, num_gpus=8, cpu_cores_effective=80,
               gpu_ram=32 * 1024, cpu_ram=480 * 1024, dph_total=0.491,
               geolocation="Washington, US")


def _backend(monkeypatch: pytest.MonkeyPatch):
    calls: list[dict[str, Any]] = []
    bk = VastBackend()

    def search_offers(**kw: Any) -> list[dict]:
        calls.append(kw)
        # Ринок, як 18.11: видача, обрізана лімітом, кластера не містить,
        # доки не попросити бокси від 4 карт.
        if int(kw.get("num_gpus") or 1) >= CLUSTER_MIN_CARDS:
            return [CLUSTER]
        return [SINGLE]

    monkeypatch.setattr(bk, "search_offers", search_offers)
    monkeypatch.setattr(vast_mod.boxes, "starred", lambda **kw: [])
    return bk, calls


def test_cluster_pass_brings_multi_gpu_boxes(monkeypatch) -> None:
    bk, calls = _backend(monkeypatch)
    sel = bk.find_candidates(gpu="V100", need=Need(pages=6000, max_hours=8, budget_usd=5.0))
    seen = {c.machine_id for c in sel.candidates} | {c.machine_id for c in sel.rejected}
    assert 155651 in seen
    assert any(int(c.get("num_gpus") or 1) >= CLUSTER_MIN_CARDS for c in calls)


def test_digest_names_top_and_cluster(monkeypatch) -> None:
    bk, _ = _backend(monkeypatch)
    sel = bk.find_candidates(gpu="V100", need=Need(pages=6000, max_hours=8, budget_usd=5.0))
    lines = market_digest(sel, top=1)
    assert lines[0].startswith("#1 ")
    assert any("×8" in line and "155651" in line and "/карту" in line for line in lines)


def test_digest_says_when_no_cluster() -> None:
    assert market_digest(Selection()) == ["кластерів під ці вимоги на ринку немає"]


def test_gpu_allowlist_is_one_in_query(monkeypatch) -> None:
    """`-p gpus=V100,RTX3090`: один запит `gpu_name in [...]`, а не запит на карту
    (квота пошуку Vast — 20 000 рядків на добу)."""
    queries: list[dict] = []
    bk = VastBackend()
    monkeypatch.setattr(bk, "_search_bundles", lambda q: queries.append(q) or [])
    bk.search_offers(gpu="V100,RTX3090", limit=10)
    bk.search_offers(gpu="V100", limit=10)
    bk.search_offers(gpu="any", limit=10)
    assert queries[0]["gpu_name"] == {"in": ["Tesla V100", "RTX 3090"]}
    assert queries[1]["gpu_name"] == {"eq": "Tesla V100"}
    assert "gpu_name" not in queries[2]


def test_skip_other_pace_flag() -> None:
    from types import SimpleNamespace

    from gpurunner.cli import _skip_other_pace
    assert _skip_other_pace(SimpleNamespace(params={"skip_other_pace": "true"}, cases=[])) is True
    assert _skip_other_pace(SimpleNamespace(params={}, cases=[])) is False


def test_plan_gpu_prefers_params_list() -> None:
    from types import SimpleNamespace

    from gpurunner.supervise.plan import plan_gpu
    assert plan_gpu(SimpleNamespace(gpu="any", params={"gpus": "V100"})) == "V100"
    assert plan_gpu(SimpleNamespace(gpu="any", params={})) == "any"
