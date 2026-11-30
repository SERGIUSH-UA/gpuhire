"""📈 Профіль заходу: де пішов час і гроші, і хто на кого чекав.

Джерела (усе вже лежить удома після забору):
- `_telemetry.jsonl` боксу (`telemetry_sec`; для друку — типово раз на 5 с):
  вибірки карти, процесора по ядрах, мережі, диска, черги vLLM і події фаз
  та кроків сетапу (`step`, `vl_server_up`);
- `_htr_meta.json` кожної справи: `at` (час запису сторінки) і `sec`;
- лог наглядача (`<сесія>.log`): створення інстансу, «бокс піднявся за N с,
  доставка M с», розкладка справ;
- стан наглядача (`<сесія>.json`): ціна години боксу й рахунок.

Число, заради якого все це, — ціна тисячі сторінок двічі: на рівному ході
(лише читання) і за весь захід із холодним стартом. Різниця між ними — це
накладні, які оптимізуються окремо від рушія.
"""
from __future__ import annotations

import itertools
import json
import re
import statistics
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

#: Скільки перших сторінок не рахувати в рівний хід: розгін конвеєра.
WARMUP_PAGES = 5


@dataclass
class Profile:
    phases: list[tuple[str, float]] = field(default_factory=list)   # (що, секунд)
    reading: dict[str, Any] = field(default_factory=dict)
    load: dict[str, Any] = field(default_factory=dict)
    money: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"phases": [{"what": w, "sec": round(s, 1)} for w, s in self.phases],
                "reading": self.reading, "load": self.load, "money": self.money,
                "notes": self.notes}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def page_times(out_dirs: list[Path]) -> list[tuple[float, float]]:
    """[(коли записано, секунд на сторінку)] з `_htr_meta.json` усіх справ, за часом."""
    got = []
    for d in out_dirs:
        try:
            meta = json.loads((d / "_htr_meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for rec in (meta.get("pages") or {}).values():
            if isinstance(rec, dict) and rec.get("at"):
                got.append((float(rec["at"]), float(rec.get("sec") or 0)))
    return sorted(got)


_LOG_RE = re.compile(r"^(\d\d:\d\d:\d\d) \[supervise\] (.*)$")
_LOG_MARKS = (
    ("start", re.compile(r"чинні ручки")),
    ("rented", re.compile(r"інстанс \S+ створено")),
    ("box_up", re.compile(r"бокс піднявся за (\d+) с, доставка наших даних (\d+) с")),
    ("placed", re.compile(r" → .*")),
    ("released", re.compile(r"погаш|знищено|cancel", re.I)),
)


def log_marks(log: Path, day: datetime) -> dict[str, Any]:
    """Мітки з лога наглядача: перша поява кожної (крім `placed` — остання).

    Час у лозі — UTC без дати (`HH:MM:SS`); дата — `day` (UTC), а перехід через
    північ ловиться тим, що час іде назад більш ніж на 12 год.
    """
    marks: dict[str, Any] = {}
    base = day.astimezone(UTC).date()
    prev = None
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _LOG_RE.match(line.strip())
        if not m:
            continue
        hh, text = m.groups()
        t = datetime.combine(base, datetime.strptime(hh, "%H:%M:%S").time(),
                             tzinfo=UTC).timestamp()
        if prev is not None and t < prev - 12 * 3600:
            base = base + timedelta(days=1)
            t += 86400
        prev = t
        for name, rx in _LOG_MARKS:
            mm = rx.search(text)
            if not mm:
                continue
            if name == "placed":
                marks["placed_last"] = t
                marks.setdefault("placed_first", t)
            elif name == "box_up":
                marks.setdefault("box_up", t)
                marks.setdefault("boot_sec", int(mm.group(1)))
                marks.setdefault("delivery_sec", int(mm.group(2)))
            else:
                marks.setdefault(name, t)
    return marks


def _mean(xs: list[float]) -> float | None:
    return round(statistics.fmean(xs), 1) if xs else None


def build(telemetry: list[dict[str, Any]], pages: list[tuple[float, float]], *,
          marks: dict[str, Any] | None = None, usd_per_hour: float = 0.0,
          billed_usd: float = 0.0) -> Profile:
    prof = Profile()
    marks = marks or {}
    events = [e for e in telemetry if e.get("ev") != "sample"]
    samples = [e for e in telemetry if e.get("ev") == "sample"]
    t_start = next((e["t"] for e in events if e.get("ev") == "start"), None)

    # ── хронологія ──
    if marks.get("start") and marks.get("rented"):
        prof.phases.append(("ринок (до оренди)", marks["rented"] - marks["start"]))
    if marks.get("boot_sec") is not None:
        prof.phases.append(("бокс піднявся (образ, SSH)", float(marks["boot_sec"])))
        prof.phases.append(("доставка даних на бокс", float(marks["delivery_sec"])))
    for e in events:
        if e.get("ev") == "step":
            prof.phases.append((f"сетап: {e.get('what')}", float(e.get("sec") or 0)))
        elif e.get("ev") == "vl_server_up":
            prof.phases.append(("сетап: vLLM-сервер (ваги, компіляція)", float(e.get("sec") or 0)))
    # 🔴 Конвеєр Paddle віддає сторінки ПАЧКОЮ: усі 44 сторінки опису 300 записано за
    # 0.4 с (22.11.2026), тож проміжки між `at` — не темп. Коли сторінки злиплись (у
    # середньому < 1 с на сторінку), вікно читання — від переходу раннера в «running».
    run_t = next((e["t"] for e in events if e.get("ev") == "phase" and e.get("phase") == "running"),
                 None) or next((e["t"] for e in samples if e.get("phase") == "running"), None)
    batched = bool(pages) and len(pages) > 2 and (pages[-1][0] - pages[0][0]) < len(pages) * 1.0
    if pages:
        first, last = pages[0][0], pages[-1][0]
        if batched and run_t is not None and run_t < first:
            first = run_t
            pages = [(run_t, 0.0), *pages[1:]]
            prof.notes.append("сторінки віддано пачкою — вікно читання від фази «running» "
                              "(разом із підйомом конвеєра Paddle)")
        if t_start is not None:
            prof.phases.append(("від старту раннера до першої сторінки", first - t_start))
        prof.phases.append(("читання (перша → остання сторінка)", last - first))
        if marks.get("placed_last"):
            prof.phases.append(("забір і розкладка (остання сторінка → розкладено)",
                                marks["placed_last"] - last))

    # ── читання ──
    if pages:
        n = len(pages)
        span = pages[-1][0] - pages[0][0]
        steady = pages[WARMUP_PAGES:] if n > WARMUP_PAGES + 2 and not batched else pages
        s_span = steady[-1][0] - steady[0][0]
        gaps = [b[0] - a[0] for a, b in itertools.pairwise(pages)]
        prof.reading = {
            "pages": n,
            "span_sec": round(span, 1),
            "pph_all": round(3600 * (n - 1) / span) if span > 0 else None,
            "pph_steady": round(3600 * (len(steady) - 1) / s_span) if s_span > 0 else None,
            "gap_median_sec": round(statistics.median(gaps), 2) if gaps else None,
            "gap_max_sec": round(max(gaps), 1) if gaps else None,
            # довгі паузи між сторінками — конвеєр спорожнів (межа переліку, справи)
            "stalls_over_10s": sum(1 for g in gaps if g > 10),
        }

    # ── навантаження в читанні ──
    if pages and samples:
        lo, hi = pages[0][0], pages[-1][0]
        win = [s for s in samples if lo <= s["t"] <= hi]
        gpu = [c for s in win for c in (s.get("gpu") or [])[:1]]
        cores = [s.get("cpu") or [] for s in win]
        busiest = [max(c) for c in cores if c]
        total = [statistics.fmean(c) for c in cores if c]
        vllm = [s.get("vllm") or {} for s in win]
        prof.load = {
            "samples": len(win),
            "gpu_util_mean": _mean([g["util"] for g in gpu]),
            "gpu_util_p10": (round(sorted(g["util"] for g in gpu)[len(gpu) // 10]) if gpu else None),
            "gpu_idle_share": (round(sum(1 for g in gpu if g["util"] < 10) / len(gpu), 2)
                               if gpu else None),
            "gpu_mem_mb_max": max((g["mem_mb"] for g in gpu), default=None),
            "gpu_power_w_mean": _mean([g["power_w"] for g in gpu if g.get("power_w")]),
            "cpu_mean_pct": _mean(total),
            "cpu_busiest_core_mean_pct": _mean(busiest),
            "cores_seen": max((len(c) for c in cores), default=0),
            "vllm_running_mean": _mean([v["num_requests_running"] for v in vllm
                                        if "num_requests_running" in v]),
            "vllm_waiting_mean": _mean([v["num_requests_waiting"] for v in vllm
                                        if "num_requests_waiting" in v]),
            "net_rx_mbps_mean": _mean([s.get("net_rx_bps", 0) * 8 / 1e6 for s in win]),
            "disk_rd_mbps_mean": _mean([s.get("disk_rd_bps", 0) / 1e6 for s in win]),
        }
        toks = [v for v in vllm if "generation_tokens_total" in v]
        if len(toks) >= 2 and hi > lo:
            prof.load["gen_tokens_per_sec"] = round(
                (toks[-1]["generation_tokens_total"] - toks[0]["generation_tokens_total"])
                / max(1e-3, win[-1]["t"] - win[0]["t"]), 1)
        # хто на кого чекає — підказка, не вирок
        g = prof.load.get("gpu_util_mean") or 0
        b = prof.load.get("cpu_busiest_core_mean_pct") or 0
        if g < 60 and b > 85:
            prof.notes.append("карта простоює, а одне ядро процесора зайняте майже весь час — "
                              "вузьке місце однопотокове (розкладка, передобробка, клієнт)")
        elif g < 60 and (prof.load.get("vllm_running_mean") or 0) < 2:
            prof.notes.append("карта простоює, і в сервера мало запитів одночасно — "
                              "конвеєр не подає роботу (батч, конкурентність, паузи між переліками)")
        elif g >= 85:
            prof.notes.append("карта зайнята — швидше дасть лише інша карта або легша робота на ній")

    # ── гроші ──
    if usd_per_hour:
        prof.money["usd_per_hour"] = round(usd_per_hour, 4)
        pph = prof.reading.get("pph_steady")
        if pph:
            prof.money["usd_per_1000_steady"] = round(1000 * usd_per_hour / pph, 4)
    if billed_usd and prof.reading.get("pages"):
        prof.money["billed_usd"] = round(billed_usd, 4)
        prof.money["usd_per_1000_whole_run"] = round(1000 * billed_usd / prof.reading["pages"], 4)
    return prof


def from_session(session: str, *, state_dir: Path, out_dirs: list[Path] | None = None,
                 telemetry: Path | None = None) -> Profile:
    """Профіль за ім'ям сесії наглядача: стан, лог, теки справ і телеметрія з них."""
    state_path = state_dir / f"{session}.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    dirs = out_dirs or [Path(c["out_dir"]) for c in state.get("cases") or [] if c.get("out_dir")]
    tel = telemetry
    if tel is None:
        tel = next((d / "_telemetry.jsonl" for d in dirs if (d / "_telemetry.jsonl").is_file()),
                   None)
    rows = read_jsonl(tel) if tel else []
    pages = page_times(dirs)
    first_t = pages[0][0] if pages else (rows[0].get("t") if rows else None)
    # лог починається ДО першої сторінки: дата — зі старту сесії в стані, інакше з телеметрії
    started = str((state.get("budget") or {}).get("rent_started") or "")
    try:
        day = datetime.fromisoformat(started) if started else None
    except ValueError:
        day = None
    if day is None:
        day = (datetime.fromtimestamp(first_t, tz=UTC) if first_t
               else datetime.now(UTC))
    log = state_dir / f"{session}.log"
    marks = log_marks(log, day) if log.is_file() else {}
    box = state.get("box") or {}
    budget = state.get("budget") or {}
    prof = build(rows, pages, marks=marks, usd_per_hour=float(box.get("dph_total") or 0),
                 billed_usd=float(budget.get("billed_usd") or budget.get("spent_usd") or 0))
    if not rows:
        prof.notes.append("телеметрії боксу немає (`_telemetry.jsonl`): навантаження не виміряно")
    if box.get("gpu"):
        prof.money["gpu"] = f"{box.get('gpu')}×{box.get('num_gpus') or 1}"
        prof.money["machine_id"] = box.get("machine_id")
    return prof


def render(prof: Profile) -> str:
    lines = ["Хронологія:"]
    for what, sec in prof.phases:
        lines.append(f"  {sec:8.0f} с  {what}")
    if prof.reading:
        r = prof.reading
        lines.append(f"Читання: {r['pages']} стор. за {r['span_sec']:.0f} с · "
                     f"{r.get('pph_all')} стор/год усього, {r.get('pph_steady')} рівним ходом · "
                     f"медіана між сторінками {r.get('gap_median_sec')} с, найдовша пауза "
                     f"{r.get('gap_max_sec')} с, пауз > 10 с: {r.get('stalls_over_10s')}")
    if prof.load:
        lines.append("Навантаження в читанні: " + ", ".join(
            f"{k}={v}" for k, v in prof.load.items() if v is not None))
    if prof.money:
        lines.append("Гроші: " + ", ".join(f"{k}={v}" for k, v in prof.money.items()))
    for n in prof.notes:
        lines.append(f"→ {n}")
    return "\n".join(lines)
