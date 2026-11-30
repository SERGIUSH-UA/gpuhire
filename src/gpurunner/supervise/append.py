"""Черга довіска: справи, дописані до ЖИВОГО заходу (ДОРОБКА 48).

Навіщо: холодний старт коштує ≈8 хв оренди плюс очікування ринку, а справа на
100 сторінок — 3.5 хв роботи. Накладні у 2.5 раза більші за саму роботу, і
платяться щоразу, коли справа згадалась пізніше.

## Чому саме файл-черга, а не прямий запис на бокс

Спокуса — дати команді `htr append` самій дописати рядок на бокс по SSH. Так
робити НЕ МОЖНА, і причина не в акуратності:

🔴 Забір результату йде `zip(plan.cases, state.cases)`. Справа, про яку знає
бокс, але не знає наглядач, порахується, приїде в стейджинг і **нікуди не
розкладеться** — оплачена й тихо втрачена. Рівно той клас мовчазних втрат, проти
якого писалась решта запобіжників.

Тому єдиний писар на бокс — наглядач. Команда лише кладе справу в цю чергу, а
наглядач на своєму тіку забирає її, вносить у план і в облік, і аж тоді штовхає
на бокс. Черга при цьому переживає і перезапуск команди, і смерть наглядача.

## Формат

JSONL, по справі на рядок. Дописування короткого рядка з ``O_APPEND`` атомарне,
тож читач ніколи не побачить половини запису; спільний JSON-масив довелося б
перечитувати-переписувати, і гонка з'явилася б на рівному місці.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from gpurunner.supervise.state import state_dir


def queue_path(session: str) -> Path:
    """Файл-черга заходу. Лежить поруч зі станом — те саме життя, той самий власник."""
    return state_dir() / f"{session}.append.jsonl"


def enqueue(session: str, case: dict[str, Any]) -> Path:
    """Покласти справу в чергу довіска.

    ⚠ Тут НЕМАЄ перевірки бюджету й строку. Вона свідомо лишається за
    наглядачем: між дописуванням і тіком минає час, за який захід міг з'їсти
    решту бюджету, тож остаточне слово мусить казати той, хто бачить стан у
    момент штовхання. Команда перевіряє те саме наперед — щоб людина почула
    відмову одразу, а не через хвилину.
    """
    name = str(case.get("case") or "").strip()
    if not name:
        raise ValueError("справа без імені: у черзі довіска вона нічого не означає")
    path = queue_path(session)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(case, ensure_ascii=False) + "\n")
    return path


def drain(session: str, seen: set[str]) -> list[dict[str, Any]]:
    """Справи з черги, яких наглядач ще не бачив.

    🔴 Ідемпотентність за ІМЕНЕМ: повторний запис (людина натиснула двічі,
    команду перезапустили) не сміє додати справу вдруге — на боксі це прямі
    гроші за вже зроблене.

    ⚠ Файл НЕ чиститься: він і є журнал того, що просили довісити. Чистка
    зробила б чергу залежною від того, чи вижив наглядач між читанням і
    записом, — а це та сама втрата, лише в іншому місці.
    """
    path = queue_path(session)
    if not path.is_file():
        return []
    try:
        raw_lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []

    fresh: list[dict[str, Any]] = []
    for raw in raw_lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            case = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(case, dict):
            continue
        name = str(case.get("case") or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        fresh.append(case)
    return fresh


def budget_path(session: str) -> Path:
    """Журнал надбавок бюджету живого заходу (`htr budget`)."""
    return state_dir() / f"{session}.budget.jsonl"


def add_budget(session: str, usd: float, why: str = "") -> dict[str, Any]:
    """Покласти надбавку бюджету для живого заходу; наглядач візьме її на тіку.

    Як і черга довіска, журнал не чиститься: перезапуск сесії бере початковий
    бюджет плану й перечитує надбавки — кожну рівно один раз (за `id`).
    Відгук №23: доти бюджет фіксувався на старті, і щоб його підняти, бокс
    треба було знищити й орендувати заново.
    """
    import uuid

    if not usd > 0:
        raise ValueError("надбавка бюджету мусить бути більшою за нуль")
    row = {"id": uuid.uuid4().hex, "add_usd": round(float(usd), 4),
           "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "why": why}
    path = budget_path(session)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def drain_budget(session: str, seen: set[str]) -> list[dict[str, Any]]:
    """Надбавки, яких наглядач ще не взяв (за `id`)."""
    path = budget_path(session)
    if not path.is_file():
        return []
    fresh: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        rid = str((row or {}).get("id") or "") if isinstance(row, dict) else ""
        try:
            usd = float(row.get("add_usd") or 0) if rid else 0.0
        except (TypeError, ValueError):
            usd = 0.0
        if not rid or rid in seen or usd <= 0:
            continue
        seen.add(rid)
        fresh.append(row)
    return fresh


#: Запас, який бюджетний запобіжник наглядача тримає на забір (`Cfg.reserve_usd`).
RESERVE_USD = 0.05


def precheck(state: dict[str, Any], pages: int, add_usd: float) -> str:
    """Попередня перевірка грошей довіска за станом заходу; порожньо — перешкод не видно.

    Остаточне слово за наглядачем (`_absorb_appended` — тим самим прогнозом, що
    й бюджетний запобіжник). Тут — лише те, що видно зі стану, щоб людина чи
    обхід почули відмову одразу, а не через хвилину:

    1. надбавку не розуміє живий наглядач старшої версії — він мовчки загубив
       би її, і довісок знову став би «без грошей» (14.11.2026);
    2. залишок разом із надбавкою вже нульовий;
    Прогноз грошей (решта черги разом із довіском за виміряним темпом) — не
    відмова, а попередження (`forecast_short`): бокс за прогнозом більше не
    гаситься, тож справа, що не влазить, читається в кінці черги, доки є гроші
    (відгук №23).
    """
    budget = state.get("budget") or {}
    if add_usd > 0 and "cap_usd" in budget and "appended_usd" not in budget:
        return ("наглядач цього заходу старшої версії — надбавки бюджету не знає й "
                "загубив би її; довісити нема як, справу — новій оренді")
    cap = budget.get("cap_usd")
    spent = float(budget.get("spent_usd") or 0.0)
    if isinstance(cap, (int, float)) and float(cap) + add_usd - spent <= 0:
        return f"бюджет заходу вичерпано (лишилось ${float(cap) + add_usd - spent:.2f})"
    return ""


def forecast_short(state: dict[str, Any], pages: int, add_usd: float) -> str:
    """Попередження: за виміряним темпом флоту (без розгонів і трафіку — тобто
    оптимістично) решта черги з довіском не влазить у бюджет. Порожньо — влазить
    або темпу ще немає."""
    budget = state.get("budget") or {}
    cap = budget.get("cap_usd")
    spent = float(budget.get("spent_usd") or 0.0)
    if not isinstance(cap, (int, float)) or pages <= 0:
        return ""
    box = state.get("box") or {}
    fleet = box.get("fleet") or {}
    rates: dict[str, float] = {}
    for k, v in (fleet.get("rates") or {}).items():
        try:
            if float(v) > 0:
                rates[str(k)] = float(v)
        except (TypeError, ValueError):
            continue
    pph = rates.get(str(fleet.get("active"))) or max(rates.values(), default=0.0)
    dph = float(box.get("dph_total") or 0.0) * float(budget.get("bill_factor") or 1.0)
    if pph <= 0 or dph <= 0:
        return ""
    left = sum(max(0, int(c.get("n_pages_expected") or 0) - int(c.get("pages_done") or 0))
               for c in (state.get("cases") or []) if not c.get("complete"))
    projected = spent + (left + pages) / pph * dph
    limit = float(cap) + add_usd - RESERVE_USD
    if projected > limit:
        return (f"за темпом {pph:.0f} стор/год решта черги ({left} стор.) і довісок "
                f"({pages} стор.) — щонайменше ${projected:.2f} при бюджеті "
                f"${float(cap) + add_usd:.2f}; бракує ${projected - limit:.2f}: справа стане "
                f"в кінець черги, а що не вміститься, дочитає наступний захід "
                f"(більше грошей — `--add-budget` або `htr budget`)")
    return ""
