"""Реєстр не зберігає списки підписаних посилань: інакше `load()` парсить гігабайти."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from gpurunner.core import JobHandle, manifest


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GPURUNNER_DATA_DIR", str(tmp_path))


URLS = [f"https://r2.example/ckpt/{i}?sig=abc" for i in range(500)]


def _queue_handle() -> JobHandle:
    return JobHandle(backend="vast", remote_id="123", job_name="htr_case", gpu="V100", params={
        "ckpt_urls": URLS, "resume_urls": URLS,
        "cases": [{"case": f"c{i}", "pages_url": "u", "ckpt_urls": URLS, "resume_urls": URLS}
                  for i in range(3)],
    })


def test_saved_row_keeps_counts_not_urls() -> None:
    h = _queue_handle()
    manifest.add(h)
    back = next(x for x in manifest.load() if x.id == h.id)
    assert "ckpt_urls" not in back.params and back.params["ckpt_urls_n"] == 500
    assert [c["case"] for c in back.params["cases"]] == ["c0", "c1", "c2"]
    assert all("resume_urls" not in c and c["resume_urls_n"] == 500 for c in back.params["cases"])
    assert h.params["cases"][0]["ckpt_urls"] == URLS      # сам handle у пам'яті не чіпається


def test_old_fat_rows_are_slimmed_once(tmp_path: Path) -> None:
    h = _queue_handle()
    manifest.add(h)
    db = manifest.db_path()
    with sqlite3.connect(db) as conn:                      # рядок зі старої версії: посилання в ньому
        conn.execute("UPDATE runs SET params=? WHERE id=?", (json.dumps(h.params), h.id))
        conn.execute("PRAGMA user_version=0")
    manifest.compact()        # міграція при відкритті бази стискає сама; compact ще й звільняє місце
    with sqlite3.connect(db) as conn:
        size = conn.execute("SELECT length(params) FROM runs WHERE id=?", (h.id,)).fetchone()[0]
    assert size < 2_000
