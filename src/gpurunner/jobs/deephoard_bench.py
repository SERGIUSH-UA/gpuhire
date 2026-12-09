"""DeepHoardBenchJob — сторонній пошук прізвищ DeepHoard (v2.0) на парах заміру, на одній орендованій карті.

Навіщо: порівняння пошуку Нишпорки з DeepHoard (github DenisGradov/DeepHoard) на однакових парах
(кадр, прізвище). Локально (GTX 1650, 4 ГБ) його пошук на карту не стає й іде процесором — години на кадр
заміру; тут — карта від 16 ГБ, як радить його README.

Вхід — тека ``bench`` (Vast: ``-p inputs='{"bench": "<тека>"}'``):
``deephoard_app.tar`` (дерево програми з релізу, без середовищ і ваг), ``frames.tar`` (кадри ``<id>.jpg``),
``pary_*.json`` (пари, у корені теки: підтеки вхід не везе), ``deephoard_progin.py`` (драйвер прогону його ж кодом).
Програма ставиться на боксі її власним установником (``start.py --install``: uv, два середовища, ваги ~8 ГБ).
Вихід — ``dh_bundle.tgz`` (runs, timing, логи кожного прогону), ``dh_timing.json``, ``dh.log``.
Якість рахується вдома, окремим скриптом замовника заміру.
"""
from __future__ import annotations

from datetime import timedelta
from typing import Any, ClassVar

from gpurunner.core.job import Job


class DeepHoardBenchJob(Job):
    """DeepHoard surname search over evaluation pairs: install + timed runs on one GPU."""

    name: ClassVar[str] = "deephoard_bench"
    description: ClassVar[str] = (
        "Third-party DeepHoard 2.0 surname search over evaluation pairs (frame, surname) on ONE GPU box: "
        "its own installer, timed runs, per-pair scores for comparison at home."
    )
    supported_backends: ClassVar[tuple[str, ...]] = ("vast",)

    def requirements(self) -> list[str]:
        # установник DeepHoard ставить усе сам (uv, .venv-htr, .venv-rfdetr, torch під карту)
        return []

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {
            # які прогони: pilot (3 кадри 904, звірка балів із CPU), fs, p904, real (прізвища real_surnames), more (+1 прізвище), genres (pary_g*.json), gold (pary_gold*.json), xeval (читачі CRNN і e10 на _xeval_*.tgz)
            "runs": str(params.get("runs", "pilot,fs,p904")).strip(),
            # 🔴 Прізвища — лише з параметрів виклику: пакет публічний, типових прізвищ у коді не тримати.
            "real_surnames": str(params.get("real_surnames", "")).strip(),
            "more_surname": str(params.get("more_surname", "")).strip(),
            "gold_surnames": str(params.get("gold_surnames", "")).strip(),
            "xeval_models": str(params.get("xeval_models", "crnn,e10")).strip(),
            "xeval_batch": int(params.get("xeval_batch", 32)),
        }
        runs = {r.strip() for r in str(out["runs"]).split(",") if r.strip()}
        for run, key in (("real", "real_surnames"), ("more", "more_surname"), ("gold", "gold_surnames")):
            if run in runs and not out[key]:
                raise ValueError(f"run '{run}' needs '-p {key}=<прізвища через кому>'")
        return out

    def estimate_runtime(self, params: dict[str, Any]) -> timedelta:
        # ~25 хв установки (8 ГБ ваг) + ~220 кадрів по ~10 с із ~77 прізвищами + реалістичні прогони
        return timedelta(minutes=90)

    def expected_outputs(self, params: dict[str, Any]) -> list[str]:
        return ["dh_bundle.tgz", "dh_timing.json", "dh.log"]

    def colab_input_dirs(self, params: dict[str, Any]) -> dict[str, str]:
        return {"bench": "bench"}

    def render_remote_code(self, params: dict[str, Any], *, shard_index: int = 0,
                           total_shards: int = 1) -> str:
        normalized = self.validate_params(params)
        if total_shards > 1:
            raise ValueError("deephoard_bench doesn't support sharding")
        return self.render_kaggle_code("deephoard_bench_runner.py", normalized)
