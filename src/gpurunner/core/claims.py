"""Бронь машин Vast між паралельними наглядачами на одній машині.

Обхід (`megen sweep run`) пускає до восьми партій разом, і кожен наглядач
ранжує ринок однаково: спершу «зіркові» машини реєстру, далі ринок. Двоє-троє,
що орендують одночасно, цілять у ту саму пропозицію — переможець бере, решта
ловлять `400 offer_taken`, губить місце в шортлисті й найкращі машини.

Бронь — це заява «цю машину зараз беру я» ДО запиту оренди:

- один файл на машину в `locks_dir()/claims/`, у ньому
  `{machine_id, offer_id, owner, session, pid, ts, ttl_sec, note}` — той самий
  механізм, що в `core.locks`: створення через `O_EXCL` (перегони виграє рівно
  один), самопояснювальний вміст, без сторонніх залежностей;
- бронь ЧИННА, лише поки живий процес-власник **і** вона не старша за свій
  TTL. На відміну від замка, живий pid TTL не скасовує: бронь продовжує
  серцебиття наглядача, поки в нього є бокс на цій машині, — забута бронь
  живого процесу сама зникає за TTL і не звужує ринок сусідам годинами;
- мертвий власник не тримає нічого: його бронь ігнорується одразу.

Чужу бронь читач лише ОБХОДИТЬ: машину не звинувачено, у реєстр боксів нічого
не пишеться. Наглядачі старих версій броні не знають — вони її не ставлять і
не читають, тобто з ними все лишається як доти (гонка ловиться `offer_taken`).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from gpurunner.core import locks

#: Скільки бронь живе без продовження. Серцебиття наглядача — 30 с, тож
#: 10 хв переживають і довгий запит оренди, і підйом SSH між тіками.
DEFAULT_TTL_SEC = 600

#: Нечитабельний файл (його саме пишуть) молодший за це — вважаємо зайнятим.
_TORN_GRACE_SEC = 5.0


def claims_dir() -> Path:
    return locks.locks_dir() / "claims"


def _path(machine_id: int) -> Path:
    return claims_dir() / f"vast-machine-{int(machine_id)}.claim"


def _read_path(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def holder(machine_id: int) -> dict[str, Any] | None:
    """Хто бронює машину (сирий запис, без перевірки чинності)."""
    return _read_path(_path(machine_id))


def void_reason(rec: dict[str, Any], *, now: float | None = None) -> str:
    """Чому бронь НЕ чинна — або порожньо, якщо чинна."""
    pid = int(rec.get("pid") or 0)
    if pid and not locks._alive(pid):
        return f"процес власника (pid {pid}) мертвий"
    ttl = float(rec.get("ttl_sec") or DEFAULT_TTL_SEC)
    age = (time.time() if now is None else now) - float(rec.get("ts") or 0)
    if age > ttl:
        return f"бронь протухла ({int(age)} с без продовження)"
    return ""


def _is_mine(rec: dict[str, Any], session: str) -> bool:
    """Своя — та сама сесія і цей процес (або колишній, уже мертвий).

    Та сама сесія з ІНШОГО живого процесу — подвійний старт, а не «своя»
    (те саме правило, що в `locks.acquire`).
    """
    if str(rec.get("session") or "") != session or not session:
        return False
    pid = int(rec.get("pid") or 0)
    return pid in (0, os.getpid()) or not locks._alive(pid)


def describe(rec: dict[str, Any]) -> str:
    """Короткий опис утримувача для рядка в лозі."""
    age = int(time.time() - float(rec.get("ts") or 0))
    who = rec.get("owner") or "?"
    return f"сесія {rec.get('session') or '?'} ({who}, {age} с тому)"


def claim(
    machine_id: int,
    *,
    session: str,
    owner: str = "",
    offer_id: Any = None,
    ttl_sec: int = DEFAULT_TTL_SEC,
    note: str = "",
) -> bool:
    """Забронювати машину або продовжити СВОЮ бронь. False — тримає інша сесія.

    Атомарність — `O_EXCL` на створенні; протухлу чи мертву чужу бронь
    перебираємо (з повторним читанням перед видаленням).
    """
    path = _path(machine_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "machine_id": int(machine_id),
        "offer_id": offer_id,
        "owner": owner,
        "session": session,
        "pid": os.getpid(),
        "ts": time.time(),
        "ttl_sec": int(ttl_sec),
        "note": note,
    }
    blob = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    for _ in range(3):
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            rec = _read_path(path)
            if rec is None:
                # Файл саме пишеться — або битий. Свіжий битий = зайнято.
                try:
                    age = time.time() - path.stat().st_mtime
                except OSError:
                    continue          # уже зник — пробуємо ще
                if age < _TORN_GRACE_SEC:
                    return False
                path.unlink(missing_ok=True)
                continue
            if _is_mine(rec, session):
                try:
                    path.write_bytes(blob)       # продовження своєї броні
                except OSError:
                    return False
                return True
            if not void_reason(rec):
                return False
            # Перед видаленням — ще раз: між читанням і видаленням чужа сесія
            # могла поставити свіжу бронь.
            again = _read_path(path)
            if again is not None and again.get("ts") != rec.get("ts"):
                continue
            path.unlink(missing_ok=True)
            continue
        with os.fdopen(fd, "wb") as fh:
            fh.write(blob)
        return True
    return False


def release(machine_id: int, *, session: str) -> bool:
    """Зняти СВОЮ бронь машини. Чужої не чіпаємо."""
    path = _path(machine_id)
    rec = _read_path(path)
    if rec is None or str(rec.get("session") or "") != session or not session:
        return False
    path.unlink(missing_ok=True)
    return True


def release_session(session: str) -> list[int]:
    """Зняти всі броні сесії (кінець заходу). Повертає звільнені машини."""
    freed: list[int] = []
    directory = claims_dir()
    if not session or not directory.is_dir():
        return freed
    for path in directory.glob("*.claim"):
        rec = _read_path(path)
        if rec is None or str(rec.get("session") or "") != session:
            continue
        path.unlink(missing_ok=True)
        freed.append(int(rec.get("machine_id") or 0))
    return freed


def held_by_others(*, session: str) -> dict[int, dict[str, Any]]:
    """Машини, які зараз ЧИННО бронюють інші сесії: `{machine_id: запис}`.

    Протухлі й мертві броні по дорозі прибираються.
    """
    out: dict[int, dict[str, Any]] = {}
    directory = claims_dir()
    if not directory.is_dir():
        return out
    now = time.time()
    for path in directory.glob("*.claim"):
        rec = _read_path(path)
        if rec is None:
            continue
        if void_reason(rec, now=now):
            again = _read_path(path)
            if again is not None and again.get("ts") == rec.get("ts"):
                path.unlink(missing_ok=True)
            continue
        if _is_mine(rec, session):
            continue
        try:
            mid = int(rec.get("machine_id") or 0)
        except (TypeError, ValueError):
            continue
        if mid:
            out[mid] = rec
    return out
