"""Наглядач хмарного HTR: орендує, стежить, доганяє, звіряє, гасить.

Це і є той контур керування, у якому раніше сидів агент. Він живе весь захід
і має один вихід назовні — `state.json`.

Машина станів однієї справи, і порядок у ній жорсткий:

    вибрати бокс → орендувати → ПРОБА ЗАЛІЗА → залити → рахувати
        → done → fetch → VERIFY → (неповно? догін → fetch → verify) → гасити

Дві точки в цьому ланцюгу непорушні:

- **проба перед заливкою.** Усе до неї коштує секунди, усе після — хвилини й
  гігабайти. Машина, що збрехала про залізо, гаситься раніше, ніж отримає
  перший байт даних, і потрапляє в реєстр.
- **verify перед гасінням.** Бокс не знищується, доки не підтверджено, що
  результат цілий. Саме тому, що конвеєр колись забрав 203 сторінки з 323 і
  погасив машину, на якій лежали решта 120.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import posixpath
import re
import secrets
import shlex
import shutil
import subprocess
import threading
import time
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import IO, Any, ClassVar, cast

from gpurunner.backends import vast_market
from gpurunner.backends.vast import GO_UNTIL_NAME, GO_WAIT_FLOOR_SEC, VastBackend
from gpurunner.backends.vast import REMOTE_ROOT as BOX_ROOT
from gpurunner.config import registry_dir
from gpurunner.core import boxes, claims, locks, manifest, net, print_engine, uplink
from gpurunner.core.backend import BackendError, SearchQuotaExceeded
from gpurunner.core.htr_sizing import (
    CARD_GB_PER_SHARD,
    ENGINE_PRINT,
    LINES_PER_PAGE_ASSUMED,
    PRINT_MIN_VRAM_GB,
    gb_per_shard_for,
    gb_per_shard_start_for,
    seg_peak_gb,
    voice_weight,
)
from gpurunner.core.htr_sizing import GB_PER_SHARD as GB_PER_SHARD_DEFAULT
from gpurunner.core.models import JobHandle, JobStatus
from gpurunner.core.offer_score import (
    Need,
    ScoredOffer,
    machine_id_of,
    market_digest,
    offer_down_cost,
    offer_dph,
)
from gpurunner.jobs.htr_case import HTRCaseJob
from gpurunner.supervise import append as append_mod
from gpurunner.supervise import delivery as delivery_mod
from gpurunner.supervise import gate as gate_mod
from gpurunner.supervise import wrapup as wrapup_mod
from gpurunner.supervise.decide import (
    RESEAT_BASE_SEC,
    RESEAT_NET_MBPS,
    SOFT_DEAD_STATES,
    UNDERDELIVER_SHARE,
    UNDERDELIVER_WARMUP_PAGES,
    UNDERDELIVER_WARMUP_SEC,
    Cfg,
    Obs,
    decide,
    ne_vmistytsia,
)
from gpurunner.supervise.plan import CasePlan, Plan, plan_gpu
from gpurunner.supervise.state import (
    EXIT_BY_VERDICT,
    EXIT_FAILED,
    CaseState,
    SupervisorState,
    new_session,
    state_dir,
)
from gpurunner.supervise.verify import verify_case

#: Як часто опитувати бокс.
TICK_SEC = 30
#: Як часто серцебиття оновлює стан, коли основний цикл мовчить (підйом боксу,
#: очікування SSH, забір). Частіше за тік — щоб «тихо» не читалось як «мертво».
HEARTBEAT_SEC = 30
#: Скільки справ забір тягне зі сховища одночасно (кожна — свій `curl`).
FETCH_PARALLEL = 16
#: Скільки чекати між невдалою орендою і наступною спробою.
#: Скільки тримається замок ринку. Мусить покривати весь сабміт: пошук,
#: `PUT /asks/`, підняття боксу й очікування SSH (до 900 с).
#: 🔴 Було 1800: TTL мусив покривати ВЕСЬ сабміт разом з очікуванням SSH. Відколи
#: замок віддається одразу після створення інстансу (`_note_billing_started`),
#: вікно тримання — це секунди `PUT /asks/`, і довгий TTL лишився чистою шкодою:
#: сесія, що вмерла з замком у руках, морозила ринок для решти на пів години.
_RENT_LOCK_TTL_SEC = 300
#: Скільки чекаємо на зайнятий ринок, перш ніж перейти до іншого кандидата.
_RENT_LOCK_WAIT_SEC = 600
RETRY_SLEEP_SEC = 20
#: Як часто перепитувати ринок під час чекання. Кожен добір з'їдає ~230 рядків
#: денної квоти пошуку акаунта; щохвилинне опитування кількох наглядачів
#: вичерпало її 06.10.2026.
MARKET_POLL_SEC = 300.0
#: Як часто пробувати обхідний добір «швидше, ніж чекати» (див.
#: `_done_before_the_wait_ends`).
QUICK_POLL_SEC = 900.0

#: Хендл реєстру, старший за це, не питаємо про живість: захід довший за добу
#: не буває, а покинуті записи «running» інакше коштували б запиту до Vast кожен.
HELD_HANDLE_MAX_AGE_H = 24.0


#: Скільки терпимо фазу забору цілком. Замір: одна справа — 2379 дрібних файлів,
#: черга з восьми — ~13 тисяч; при 50-100 мс на обмін самі лише оберти дають
#: 11-22 хвилини, і це ще НОРМАЛЬНИЙ забір. Півгодини — вже не повільно, а
#: нікуди; те, що приїхало, лишається, решту добирає `htr fetch-ckpt`.
FETCH_PHASE_MAX_SEC = 1800.0

#: Стеля на ту саму фазу забору, коли згортаємось на прохання (`wrap-up`).
#: Людина чекає й оренда цокає, а чого не вистачить — добере
#: `gpurunner htr fetch-ckpt` з чекпоінтів у R2. 28.10.2026 запасний SFTP-забір
#: у `wrap-up` висів повні 30 хв (машину гасили 36 хв замість хвилини).
WRAPUP_FETCH_MAX_SEC = 180.0

#: Межі стелі на ОДИН перенос, с. Не робочий час, а рамки аварії: нижня — щоб
#: дрібний перенос не різався на моргання мережі, верхня — щоб зависання не
#: коштувало годин оренди.
TRANSFER_CEILING_MIN_SEC = 120
TRANSFER_CEILING_MAX_SEC = 3600

#: Канал, який припускаємо, поки свого заміру ще немає, МБ/с. Песимістично: це
#: найгірша десята частка реєстру, а не типове значення.
_SLOW_CHANNEL_MBS = 0.5


#: Як часто везти чекпоінти зі складу на машині додому. П'ять хвилин — це
#: ціна втрати при раптовій смерті машини, а не технічна межа: сам забір
#: коштує хвилини каналу, тож частіше нема сенсу.
BOX_CKPT_SYNC_SEC = 300

#: Яку частку ОРЕНДИ дозволено з'їсти доставці даних на машину без згоди
#: людини — див. `supervise/delivery.py`.
DELIVERY_MAX_SHARE = delivery_mod.DELIVERY_MAX_SHARE

#: Доки ПЕРШИЙ чекпоінт не приїхав додому, питаємо машину щотіку. Порожня тека
#: чекпоінтів у перші хвилини — штатний стан (раннер ще сегментує), а з'їдений
#: на ній п'ятихвилинний слот означає, що найуразливіший відрізок заходу —
#: початок — лишається без жодної точки відновлення вдома. Сама перевірка
#: коштує один `ls` по вже піднятому з'єднанню.
BOX_CKPT_FIRST_SEC = 0.0


class _StopAsked(Exception):
    """Попросили згорнути захід посеред пошуку чи оренди машини."""

    def __init__(self, why: str) -> None:
        super().__init__(why)
        self.why = why


class GateRejected(BackendError):
    """Машина не пройшла ворота заліза. Несе `outcome` для реєстру."""

    def __init__(self, result: gate_mod.GateResult) -> None:
        super().__init__(result.detail)
        self.outcome = result.outcome
        self.result = result


#: Ручки, які дослідник задає через `-p` і які МУСЯТЬ дійти до підбору оффера,
#: воріт і наглядача. Ключ — ім'я в `params`, значення — поле `Plan`.
_PARAM_KNOBS = {
    "vram_gb_per_shard": "gb_per_shard",
    "max_usd_per_1000_pages": "max_usd_per_1000_pages",
    "max_cost_per_case": "max_cost_per_case",
}


def _iso(ts: float | None) -> str | None:
    """Епоха → ISO UTC до секунди; None лишається None."""
    if not ts:
        return None
    return datetime.fromtimestamp(ts, tz=UTC).isoformat(timespec="seconds")


def plan_knob(plan: Any, name: str) -> float | None:
    """Значення ручки З УСІХ місць, де її можна задати: `-p`, справа, поле плану.

    🔴🔴 Ручка, задана через `-p`, лягає в `params` — і поле `Plan` лишається
    порожнім. Наглядач читав ТІЛЬКИ поле, тож `-p max_usd_per_1000_pages=0.30`
    не діяв узагалі: стеля лишалась дефолтною $0.20. Доки ворота ціну не
    перевіряли, це було невидимо; з 2026-08-19 воно означає, що на матеріалі,
    який чесно коштує $0.34-0.60 за тисячу (кадр-РОЗВОРОТ, ~4 шарди), відсіявся
    б увесь ринок і захід не поїхав би взагалі.

    Та сама вада вже була у `vram_gb_per_shard` і лагодилась точково; тепер
    читалка спільна, щоб наступна ручка не повторила історію.
    """
    field = _PARAM_KNOBS.get(name, name)
    for src in (getattr(plan, "params", None), *(c.params for c in plan.cases)):
        value = (src or {}).get(name)
        if value:
            return float(value)
    value = getattr(plan, field, None)
    return float(value) if value else None


def plan_knob_str(plan: Any, name: str) -> str:
    """Рядкова ручка плану (`params` плану, потім справ); порожньо — не задано."""
    for src in (getattr(plan, "params", None), *(c.params for c in plan.cases)):
        value = (src or {}).get(name)
        if value not in (None, ""):
            return str(value)
    return ""


def plan_flag(plan: Any, name: str) -> bool:
    """Так/ні-ручка плану (`-p datacenter_only=true`); розбір — `parse_flag`."""
    from gpurunner.supervise.plan import parse_flag

    return parse_flag(plan_knob_str(plan, name), name)


def _staging_root() -> Path:
    """Куди складати забране ДО розкладання по справах.

    🔴🔴 АБСОЛЮТНИЙ шлях, і це не косметика. Доти тут стояло `Path("out")`, тобто
    тека відносно поточного каталогу процесу. Поки наглядача запускали руками з
    каталогу репозиторію, воно працювало; відчеплена задача планувальника не має
    робочого каталогу взагалі й дістає `C:\\Windows\\System32`, де створити теку
    не можна. Спіймано бойовим експериментом 04.09.2026: бокс убито навмисно,
    наглядач правильно виявив смерть — і ВПАВ на `PermissionError: 'out'`, а
    рятувальний забір упав слідом. Сто готових сторінок урятували тільки
    чекпоінти в R2.

    Той самий клас, що й `out_dir` у плані: відносний шлях розкладається від
    того, ХТО запустив, а не від того, чому належить робота.
    """
    from gpurunner.config import data_dir

    return data_dir() / "htr" / "staging"


def _fallback_out_root() -> Path:
    """Куди класти справу, якщо план не сказав. Теж абсолютно й теж під наглядом."""
    from gpurunner.config import data_dir

    return data_dir() / "htr" / "out"


#: Скільки місця лишаємо тексту помилки в повідомленні про впалу справу.
ERR_LIMIT = 300


def short_error(text: str, *, limit: int = ERR_LIMIT) -> str:
    """Помилка справи так, щоб у неї влізла ПРИЧИНА, а не адреса.

    🔴🔴 Обрізання з початку з'їдало рівно те, заради чого повідомлення й
    існує. Помилка завантаження виглядає як `curl <presigned-URL> → rc=23`, а
    підписане посилання R2 саме по собі довше за 400 символів: у ліміт 300
    влізав шматок підпису й нічого більше. 21.09.2026 три справи поспіль
    упали з однаковим «curl https://…X-Amz-SignedHeader», і причина не
    збереглася НІДЕ — ні в стані, ні в журналі. Діагноз за таким рядком
    ставиться навмання: перше, що спало на думку, — «посилання протухло»,
    хоча в ньому ж написано `X-Amz-Expires=86400`, тобто доба.

    Тому URL згортається до впізнаваного (`…/cases/spr-576.tar?…`), а те, що
    лишилось, обрізається З СЕРЕДИНИ: початок і хвіст однаково потрібні, бо
    причина буває і там, і там.
    """
    import re

    def _fold(m: re.Match[str]) -> str:
        url = m.group(0)
        head, _, query = url.partition("?")
        tail = head.rsplit("/", 1)[-1] or head
        return f"…/{tail}?…" if query else f"…/{tail}"

    text = re.sub(r"https?://\S+", _fold, str(text)).strip()
    if len(text) <= limit:
        return text
    keep = limit - 3
    head = keep * 2 // 3
    return text[:head] + "…" + text[len(text) - (keep - head):]


def need_target_pph(plan: Any) -> float:
    """Ціль темпу заходу, стор/год; 0 — без цілі (старі плани, явний нуль і
    закріплена машина: її обрала людина, ринкова ціль тут не суддя)."""
    if int(getattr(plan, "machine_id", 0) or 0):
        return 0.0
    return float(getattr(plan, "target_pph", 0.0) or 0.0)


def plan_image(plan: Any) -> str:
    """Образ контейнера, яким поїде цей план (Vast: `image_for` за його параметрами)."""
    from gpurunner.backends.vast import image_for

    return image_for(dict(getattr(plan, "params", None) or {}))


def plan_min_cuda(plan: Any) -> float:
    """Найстаріша CUDA драйвера хоста, на якій підніметься образ цього плану."""
    from gpurunner.backends.vast import min_cuda_for

    return min_cuda_for(dict(getattr(plan, "params", None) or {}))


def net_probe_url(plan: Any) -> str:
    """Посилання, яким проба на машині міряє її канал до сховища.

    Проба качає до 32 МБ одного об'єкта, і швидкість чесна лише тоді, коли
    об'єкт не крихітний. У рукописі це ассети (ваги — сотні МБ). 🖨 Друк ваг
    не везе, ассети в нього — сотні КБ, і 12.10.2026 проба міряла саме
    рукостискання: «канал 2–3 Мбіт/с» на датацентрових машинах із 7 700 у
    картці, усі кандидати в `slow_for_data`. Тому друк міряється найбільшим
    архівом кадрів черги — тим, що машина справді качатиме.
    """
    params = getattr(plan, "params", None) or {}
    if str(params.get("engine") or "") != ENGINE_PRINT:
        return str(getattr(plan, "assets_url", "") or "")
    cases = [c for c in (getattr(plan, "cases", None) or [])
             if str(getattr(c, "pages_url", "") or "")]
    if not cases:
        return str(getattr(plan, "assets_url", "") or "")
    biggest = max(cases, key=lambda c: int(getattr(c, "pages_bytes", 0) or 0))
    return str(biggest.pages_url)


def interruptible_refusal(plan: Any) -> str:
    """Чому план НЕ можна везти на переривній оренді; порожньо — можна.

    🔴 Переривну машину Vast забирає без попередження. Тоді рятує лише те, що
    вже лягло в чекпоінти R2: наступна машина підхоплює їх і дочитує решту. План
    без `ckpt_urls` (сховища R2 немає — так у більшості людей, що орендують
    Нишпоркою) втратив би все прочитане на перебитій машині й платив би за нього
    вдруге, тож ручка без чекпоінтів — відмова на старті, а не тиха надія.
    """
    if not plan_flag(plan, "interruptible"):
        return ""
    bare = [c.case for c in plan.cases if not list(getattr(c, "ckpt_urls", None) or [])]
    if bare:
        return (f"переривна оренда (`-p interruptible=true`) без чекпоінтів у R2: "
                f"{', '.join(bare[:5])}{' …' if len(bare) > 5 else ''} — перебита машина "
                f"забрала б прочитане з собою")
    return ""


def plan_datacenter_only(plan: Any) -> bool:
    """Лише датацентри? Ручка плану; для друку без ручки — так (`print_engine`)."""
    params = getattr(plan, "params", None) or {}
    if print_engine.is_print(params) and "datacenter_only" not in params:
        return print_engine.DATACENTER_DEFAULT
    return plan_flag(plan, "datacenter_only")


def need_from_plan(plan: Any, *, pages: int, max_hours: float | None = None,
                   budget_usd: float | None = None) -> Need:
    """Потреба заходу — ОДНА на всі входи.

    🔴 `--dry-run` будував свій `Need` окремо й без ручок: показував 8 шардів
    там, де прогін брав 4, і не бачив стелі ціни взагалі. Тобто безкоштовна
    перевірка ринку відповідала не на те питання, заради якого її роблять.
    """
    # 🔴 Матеріал заходу — ТИПОВИЙ по черзі, зважений сторінками, а не
    # найважчий. 23.09.2026 одна справа на 36 Мпікс із 194 поставила 6 ГБ на
    # шард усім (1 шард на 8-ГБ карту), а густина найгустішої справи (251 рядок
    # проти середніх 39) завищувала час заходу в 3.7 раза. Важку справу черги
    # раннер дочитує тим самим флотом: OOM сторінки він повторює, а не валить.
    mpx_vram, mpx_typ, lines = plan_material(plan)
    knob_gb = plan_knob(plan, "vram_gb_per_shard")
    aspect = plan_aspect(plan)
    # Пам'ять — за пропорцією кадру (`seg_peak_gb`), коли її відомо і ручки
    # немає: тоді `gb` — зайнятість карти на шард, а пік сегментатора один на
    # карту. Явна ручка й старі плани без пропорції — «за площею», як доти.
    peak = 0.0 if knob_gb else seg_peak_gb(aspect)
    gb = knob_gb or (CARD_GB_PER_SHARD if peak else gb_per_shard_for(mpx_vram))
    engine = str((getattr(plan, "params", None) or {}).get("engine") or "")
    if engine == ENGINE_PRINT:
        # 🖨 Друк: один vLLM на карту, сегментатора немає — пам'ять заходу це
        # сервер із моделлю, а не шарди за площею кадру.
        peak, gb = 0.0, PRINT_MIN_VRAM_GB
    lines_assumed = not lines
    return Need(
        pages=pages,
        # Скільки справ у черзі: кожна має фіксовану ціну, і без цього числа
        # черга з 237 мікросправ важила для воріт як одна.
        cases=max(1, len(list(getattr(plan, "cases", None) or []))),
        max_hours=plan.max_hours if max_hours is None else max_hours,
        budget_usd=plan.budget_usd if budget_usd is None else budget_usd,
        disk_gb=plan.disk_gb,
        min_net_mbps=plan.min_net_mbps,
        max_cost_per_case=plan_knob(plan, "max_cost_per_case"),
        max_usd_per_1000_pages=plan_knob(plan, "max_usd_per_1000_pages"),
        # 🔴🔴 Ціль темпу: машина, що обережно її не дає, не береться НІКОЛИ.
        target_pph=need_target_pph(plan),
        # Підлога старого режиму (без цілі).
        min_pages_per_hour=float(plan_knob(plan, "min_pages_per_hour") or 0.0),
        # Стеля ціни ядро-години: ручка перекриває дефолт, нуль знімає ворота.
        max_usd_per_core_h=plan_knob(plan, "max_usd_per_core_h"),
        gb_per_shard=gb,
        seg_peak=peak,
        frame_mpx=mpx_typ,
        lines_per_page=lines or LINES_PER_PAGE_ASSUMED,
        lines_assumed=lines_assumed,
        voice_w=plan_voice_weight(plan),
        voices=plan_voice_names(plan),
        data_mb_per_page=plan_mb_per_page(plan),
        max_archive_mb=plan_max_archive_mb(plan),
        max_part_mb=plan_max_part_mb(plan),
        cores_per_shard=plan_knob(plan, "cores_per_shard") or 0.0,
        # Підйом машини — лише з її запусків цього образу (кеш образу на хості).
        image=plan_image(plan),
        datacenter_only=plan_datacenter_only(plan),
        home_fallback=(engine == ENGINE_PRINT and print_engine.HOME_FALLBACK
                       and "datacenter_only" not in (getattr(plan, "params", None) or {})),
        min_cuda=plan_min_cuda(plan),
        engine=engine,
        interruptible=plan_flag(plan, "interruptible"),
    )


def plan_voice_weight(plan: Any) -> float:
    """Вага голосів плану (`voice_weight`): основний — 1, плюс ціна кожного додаткового."""
    return voice_weight(str((getattr(plan, "params", None) or {}).get("voices") or ""))


def plan_voice_names(plan: Any) -> tuple[str, ...]:
    """Голоси плану за іменами ваг: основна модель і додаткові, відсортовано.

    Лежить у замірі реєстру поруч із темпом, щоб історію машини можна було
    зіставити із ЗАХОДОМ (одноголосна легка модель і три голоси на одній машині
    дають різний темп), а не лише з вагою голосів.
    """
    params = getattr(plan, "params", None) or {}
    names = [plan_knob_str(plan, "model")]
    names += str(params.get("voices") or "").split(",")
    return tuple(sorted({Path(n.strip().replace("\\", "/")).name for n in names if n.strip()}))


def plan_mb_per_page(plan: Any) -> float:
    """Скільки МБ кадрів на сторінку качає бокс — по справах, що знають свій обсяг."""
    cases = [c for c in (getattr(plan, "cases", None) or [])
             if int(getattr(c, "pages_bytes", 0) or 0) > 0
             and int(getattr(c, "n_pages", 0) or 0) > 0]
    pages = sum(int(c.n_pages) for c in cases)
    return sum(int(c.pages_bytes) for c in cases) / 1e6 / pages if pages else 0.0


#: Статті рахунку Vast за трафік (`bwd` — звантаження, `bwu` — вивантаження).
TRAFFIC_CHARGE_ITEMS = frozenset({"bwd", "bwu"})


def hourly_charge(row: dict[str, Any]) -> float:
    """Погодинна частина списання за інстанс: усе, крім трафіку, $.

    Запис без розкладу `items` віддає всю суму — розділяти нема чого.
    """
    items = row.get("items") or {}
    if not items:
        return float(row.get("amount") or 0)
    return sum(float(v or 0) for k, v in items.items() if k not in TRAFFIC_CHARGE_ITEMS)


def case_archives(case: Any) -> list[tuple[str, str]]:
    """(файл удома, ім'я на складі машини) кожного архіву кадрів справи."""
    from gpurunner.htr import box_transport as bt

    parts = list(getattr(case, "pages_parts", None) or [])
    rels = bt.pages_rels(case.case, [str(p.get("name") or "") for p in parts])
    if not parts:
        return [(str(getattr(case, "pages_path", "") or ""), rels[0])]
    return [(str(p.get("path") or ""), rel) for p, rel in zip(parts, rels, strict=True)]


def plan_delivery_forecast(plan: Any, best: Any) -> delivery_mod.Forecast | None:
    """Прогноз доставки для кошторису: усі справи плану на найкращу машину.

    `None` — кадри не їдуть з дому на машину (бакет: машина бере їх сама) або
    машини немає. Обсяг — із плану (`pages_bytes`), бо план для кошторису
    архівів ще не пакує; канал — із попередніх доставок цього комп'ютера.
    """
    if str(getattr(plan, "transport", "r2") or "r2") != "box" or best is None:
        return None
    nbytes = 0
    with contextlib.suppress(OSError, TypeError, ValueError):
        nbytes += Path(plan.assets_path).stat().st_size
    for case in plan.cases:
        known = int(getattr(case, "pages_bytes", 0) or 0)
        if known > 0:
            nbytes += known
            continue
        for local, _ in case_archives(case):
            with contextlib.suppress(OSError, TypeError, ValueError):
                nbytes += Path(local).stat().st_size
    pph = float(best.sizing.pages_per_hour) if best.sizing.usable else 0.0
    mbs = uplink.typical() or 0.0
    return delivery_mod.Forecast(
        nbytes=nbytes, mbs=mbs, read_h=plan.total_pages / pph if pph > 0 else 0.0,
        dph=offer_dph(best.offer),
        source="попередні доставки з цього комп'ютера" if mbs > 0 else "")


def read_here(out_dir: Path, model: str = "") -> set[str]:
    """Сторінки, які вдома вже прочитані МОДЕЛЛЮ ПЛАНУ (імена без розширення).

    🔴 Тексти іншої моделі не рахуються: раннер на боксі відкладає їх у
    `_prev_<модель>/` і читає справу наново. Доти тут рахувався кожен `.txt` —
    і повторне читання ДАВіО 474-103 Писарем поверх Скриби (01.10.2026) бачило
    «прочитано 322 з 322», тобто ділило весь архів (364 МБ) на ОДНУ сторінку:
    трафік $0.93 за тисячу сторінок у кошторисі й `slow_for_data` на кожній
    машині — канал «мусив» тягнути 364 МБ на сторінку.
    """
    try:
        have = {p.stem for p in out_dir.glob("*.txt")}
    except OSError:
        return set()
    if not have or not model:
        return have
    try:
        meta = json.loads((out_dir / "_htr_meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return have
    done_by = Path(str(meta.get("model") or "")).name
    return have if not done_by or done_by == Path(model).name else set()


def case_bytes_to_pull(case: Any, have: set[str]) -> int:
    """Скільки байтів кадрів бокс качатиме, якщо сторінки `have` вже прочитані.

    Справа частинами: лише частини, де є непрочитаний кадр. Справа одним
    архівом — увесь архів, доки бракує хоч однієї сторінки.
    """
    parts = list(getattr(case, "pages_parts", None) or [])
    if parts:
        return sum(int(p.get("bytes") or 0) for p in parts
                   if any(Path(str(f)).stem not in have for f in p.get("frames") or []))
    return int(getattr(case, "pages_bytes", 0) or 0)


def case_largest_part(case: Any, have: set[str]) -> int:
    """Найбільше ОДНЕ качання справи, байтів: непрочитана частина або весь архів.

    Ворота міряють ним ризик обриву (`gate.FIRST_PULL_HARD_MAX_MIN`): частини
    качаються й дочитуються після обриву кожна сама.
    """
    parts = list(getattr(case, "pages_parts", None) or [])
    if parts:
        return max((int(p.get("bytes") or 0) for p in parts
                    if any(Path(str(f)).stem not in have for f in p.get("frames") or [])),
                   default=0)
    return int(getattr(case, "pages_bytes", 0) or 0)


def plan_max_part_mb(plan: Any) -> float:
    """Найбільша частина кадрів у черзі, МБ (справа без частин — увесь архів)."""
    sizes = [case_largest_part(c, set()) for c in (getattr(plan, "cases", None) or [])]
    return max(sizes) / 1e6 if sizes else 0.0


def plan_max_archive_mb(plan: Any) -> float:
    """Найбільший архів кадрів у черзі, МБ — фіксована ціна входу на бокс.

    Береться МАКСИМУМ, а не середнє: черга читається по одному тому, і бокс
    мусить витримати найважчий із них. Нуль — жодна справа не знає свого обсягу.
    """
    sizes = [int(getattr(c, "pages_bytes", 0) or 0)
             for c in (getattr(plan, "cases", None) or [])]
    return max(sizes) / 1e6 if sizes else 0.0


def plan_aspect(plan: Any) -> float:
    """Пропорція кадру (ш/в) для пам'яті: p90 сторінок черги за медіанами справ.

    Пам'ять сегментатора росте з пропорцією, тож важить не типова справа, а та,
    на якій карта повинна втримати пік. Не максимум — з тієї ж причини, що й
    у `plan_material`: окремий кадр понад p90 регулятор раннера бачить сам і
    тримає під нього запас лише поки той не прочитаний. 0 — не міряли.
    """
    pairs = sorted((float(getattr(c, "frame_aspect_median", 0) or 0),
                    float(max(1, int(getattr(c, "n_pages", 0) or 0))))
                   for c in list(getattr(plan, "cases", None) or []))
    pairs = [(a, w) for a, w in pairs if a > 0]
    total = sum(w for _, w in pairs)
    acc = 0.0
    for a, w in pairs:
        acc += w
        if acc >= 0.9 * total:
            return a
    return 0.0


def plan_material(plan: Any) -> tuple[float, float, float]:
    """(Мпікс для VRAM, типові Мпікс, типові рядки на сторінку); 0 = не міряли.

    🔴 Усі три — зважені СТОРІНКАМИ, бо флот читає сторінки, а не справи:
    справа на 20 сторінок не має права вирішувати долю черги на 5 000.

    - **VRAM** — p90 сторінок черги за `frame_mpx_p95` справи (старі плани без
      p95 — медіана). Не максимум: 23.09.2026 одна справа на 36 Мпікс із 194
      дала 6 ГБ на шард усім. Сторінки понад p90 раннер дочитує тим самим
      флотом, повторюючи сторінку при OOM.
    - **Темп** — середні зважені Мпікс і рядки. Не максимум: густина двох
      справ зі 237 (251 рядок) завищувала час усієї черги в 3.7 раза.

    Ручка `lines_per_page` перекриває мету: дослідник, що назвав число, знає
    матеріал краще.
    """
    cases = list(getattr(plan, "cases", None) or [])

    def weight(c: Any) -> float:
        return float(max(1, int(getattr(c, "n_pages", 0) or 0)))

    peaks = sorted(
        (float(getattr(c, "frame_mpx_p95", 0) or 0)
         or float(getattr(c, "frame_mpx_median", 0) or 0), weight(c)) for c in cases)
    peaks = [(m, w) for m, w in peaks if m > 0]
    mpx_vram = 0.0
    if peaks:
        total = sum(w for _, w in peaks)
        acc = 0.0
        for m, w in peaks:
            acc += w
            mpx_vram = m
            if acc >= 0.9 * total:
                break

    def weighted(attr: str) -> float:
        pairs = [(float(getattr(c, attr, 0) or 0), weight(c)) for c in cases]
        pairs = [(v, w) for v, w in pairs if v > 0]
        total = sum(w for _, w in pairs)
        return sum(v * w for v, w in pairs) / total if total else 0.0

    knob = plan_knob(plan, "lines_per_page") if hasattr(plan, "params") else 0
    lines = float(knob or 0) or weighted("lines_per_page_median")
    return mpx_vram, weighted("frame_mpx_median"), lines


def _absorb_rate(cs: Any, progress: dict[str, Any]) -> None:
    """Зберегти те, ЧИМ заміряний темп: сторінки цього прогону й стінний час.

    🔴 `pages_done` і `pages_per_hour` — про різні речі: перше включає підняте
    з чекпоінтів, друге рахується лише від зробленого зараз. Доки ці два числа
    лишались єдиними, калібровка не могла відрізнити захід, що прочитав 400
    сторінок, від догону, що підняв 380 і прочитав 20 (`htr.calibrate`).

    Обидва числа монотонні в межах прогону, тож беремо максимум: пізній тік із
    порожнім прогресом не сміє стерти замір.
    """
    if progress.get("pipeline"):
        # Конвеєр звітує за всю чергу, а не за справу: лік дасть мета на заборі
        # (`absorb_meta_rate`).
        return
    resumed = int(progress.get("pages_resumed") or 0)
    done = int(progress.get("pages_done") or 0)
    cs.pages_this_run = max(int(getattr(cs, "pages_this_run", 0) or 0), max(0, done - resumed))
    cs.wall_sec = max(float(getattr(cs, "wall_sec", 0.0) or 0.0),
                      float(progress.get("wall_sec") or 0.0))


#: Допуск на розбіжність годинників бокса (час сторінки `at`) і дому, с.
META_CLOCK_SLACK_SEC = 120.0


def absorb_meta_rate(cs: Any, out_dir: Path, since_wall: float | None) -> None:
    """Сторінки й стінний час справи ЦЬОГО заходу — з мети забраної теки.

    🔴 У конвеєрі прогрес раннера один на всю чергу, і `_absorb_rate` клав його
    на одну справу: 196-1-1289 (26.10.2026) — `pages_this_run` 616 на 53
    справи при 4 977 прочитаних, у решти нуль. Звіт ціни на цьому полі
    показав $0.20 за 1000 замість $0.09, а калібровка за ним відсіює заміри
    (`rated_pages`).
    Мета справи знає час кожної сторінки (`at`), тож лік іде за нею: сторінки,
    прочитані від першої оренди заходу. Без `at` — лишається те, що було.
    """
    if since_wall is None:
        return
    since_wall -= META_CLOCK_SLACK_SEC
    try:
        meta = json.loads((Path(out_dir) / "_htr_meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    pages = meta.get("pages") if isinstance(meta, dict) else None
    if not isinstance(pages, dict):
        return
    ats = sorted(float(p["at"]) for p in pages.values()
                 if isinstance(p, dict) and isinstance(p.get("at"), (int, float))
                 and float(p["at"]) >= since_wall)
    if not ats:
        return
    cs.pages_this_run = len(ats)
    cs.wall_sec = ats[-1] - ats[0]


#: Ядер на шард, нижче яких регулятор не росте (дубль `REG_CORES_PER_SHARD`
#: раннера, заміряно 04.09: 8 шардів — 11.7 ядра, 16 — 17.0).
FLEET_CORES_PER_SHARD = 1.25
#: Найменша пам'ять шарда, яку дозволяємо як СТЕЛЮ (не старт): нижче заміряного
#: зайняття карти не бувало (spr-43: 0.4 ГБ на шард на 5.5 Мпікс).
FLEET_MIN_GB_PER_SHARD = 1.0


def fleet_ceiling(measured: dict[str, Any], start: int) -> int:
    """Стеля флоту для регулятора: скільки шардів ЦЯ машина потягне фізично.

    Ядра — `квота / 1.25`, пам'ять — покартково по 1 ГБ на шард. Не нижче
    старту: стеля, менша за старт, — це не стеля, а наказ стиснутись.
    """
    from gpurunner.core.htr_sizing import MAX_SHARDS, VRAM_HEADROOM

    # Ядра — ті самі, що бачать ворота (`cores_eff`: min(nproc, квота cgroup)),
    # а не `nproc` хоста: той на Q8000 115469 показує 80 при квоті 19.2.
    cores = float(measured.get("cores_eff") or measured.get("cores_seen")
                  or measured.get("cores") or 0)
    n_gpus = max(1, int(measured.get("n_gpus") or 1))
    per_card = float(measured.get("vram_free_min_gb") or 0) or (
        float(measured.get("vram_free_gb") or 0) / n_gpus)
    by_cores = int(cores // FLEET_CORES_PER_SHARD) if cores > 0 else start
    by_vram = (int(per_card * VRAM_HEADROOM // FLEET_MIN_GB_PER_SHARD) * n_gpus
               if per_card > 0 else start)
    return max(int(start), min(MAX_SHARDS, by_cores, by_vram))


def underdelivering(box_pages: int, box_sec: float, steady_pph: float,
                    target_here: float) -> bool:
    """Чи не дає бокс обіцяного (один тік серії `underdelivers`).

    Середнє від першої сторінки несе розгони флоту й старти справ; сталий
    замір регулятора — те, що машина дає. Вирок машині — за більшим із двох:
    простій нашого конвеєра заміною машини не лікується.
    """
    if target_here <= 0 or box_sec < UNDERDELIVER_WARMUP_SEC             or box_pages < UNDERDELIVER_WARMUP_PAGES:
        return False
    rate = max(box_pages / box_sec * 3600.0, steady_pph)
    return rate < UNDERDELIVER_SHARE * target_here


def queue_pace(pph: float, queue: list[Any]) -> float:
    """Темп БОКСА на цій черзі при темпі читання `pph`: з накладними справ.

    🔴🔴 Звірка обіцянки міряє сторінки бокса за годину від першої сторінки,
    тобто разом із фіксованою ціною кожної справи (розпакування, моделі,
    чекпоінт — `PER_CASE_SEC`). Порівнювати це з чистим темпом читання означало
    б гасити КОЖНУ машину на черзі дрібних справ: 194 справи по 24 сторінки при
    5 000 стор/год — це 55 хв читання й 87 хв накладних, і найкраща машина
    ринку «не дала б» обіцяного. Обіцянка переводиться в ті самі одиниці.
    """
    from gpurunner.core.htr_sizing import PER_CASE_SEC

    pages = sum(int(getattr(c, "n_pages", 0) or 0) for c in queue)
    if pph <= 0 or pages <= 0:
        return max(0.0, pph)
    hours = pages / pph + len(queue) * PER_CASE_SEC / 3600.0
    return pages / hours


def _sizing_view(sizing: Any) -> dict[str, Any]:
    """Розкладка у вигляді, придатному для JSON стану."""
    return {
        "shards": sizing.shards,
        "threads_per_shard": sizing.threads_per_shard,
        "limited_by": sizing.limited_by,
        "wasted_cores": sizing.wasted_cores,
        "pages_per_hour": round(sizing.pages_per_hour),
    }


class Supervisor:
    """Один захід: черга справ, один бокс за раз, спільний бюджет."""

    # Типові значення броні — для екземплярів, зібраних без `__init__` (тести
    # окремих гілок): `__init__` ставить кожному власні.
    _claim_mid: int | None = None
    _claim_lock = threading.Lock()

    def __init__(
        self,
        plan: Plan,
        *,
        session: str | None = None,
        backend: VastBackend | None = None,
        tick_sec: int = TICK_SEC,
    ) -> None:
        self.plan = plan
        self.backend = backend or VastBackend()
        self.job = HTRCaseJob()
        self.tick_sec = tick_sec
        self.state = SupervisorState(session=session or new_session())
        # 🔴 Власник виводиться з ФАКТИЧНОГО імені сесії, а не з аргументу.
        #
        # Було: `setdefault("GPURUNNER_OWNER", f"htr-{session or 'sup'}")` —
        # тобто без `--session` ОБИДВІ паралельні сесії діставали однакового
        # власника `htr-sup`, і owner-фільтр, заради якого все й робилось,
        # переставав їх розрізняти. Причому стан брав уже інше, унікальне ім'я
        # (`new_session()`), тож власник і сесія розходились.
        #
        # `state.session` унікальний за побудовою (мітка часу до секунди), тож
        # два наглядачі ніколи не збігаються навіть без явного імені.
        os.environ.setdefault("GPURUNNER_OWNER", f"htr-{self.state.session}")
        from gpurunner.supervise.detach import ENV_DETACHED_HOW

        self.state.detached_how = os.environ.get(ENV_DETACHED_HOW, "")
        self.state.cases = [
            CaseState(case=c.case, n_pages_expected=c.n_pages, out_dir=c.out_dir or None,
                      case_key=getattr(c, "case_key", "") or "")
            for c in plan.cases
        ]
        #: Імена справ, які наглядач уже знає. Черга довіска ідемпотентна саме
        #: за цим набором: справу з плану дописати ще раз не вийде, а повторний
        #: запис у чергу не додасть її вдруге — на боксі це прямі гроші за вже
        #: зроблене.
        self._appended_seen: set[str] = {c.case for c in plan.cases}
        #: Надбавки бюджету (`htr budget`), уже додані до межі заходу, за `id`.
        self._budget_seen: set[str] = set()
        #: Скільки $ надбавок довіска (`htr append --add-budget`) уже додано до
        #: `plan.budget_usd`. Ключ `appended_usd` у `state.budget` заодно каже
        #: команді `htr append`, що цей наглядач надбавку розуміє.
        self._appended_usd = 0.0
        #: Довіски, які наглядач уже вніс у план і облік, але бокс їх не взяв
        #: (SSH, склад). Ім'я → (бокс, справа, кадри вже на складі). Черга
        #: довіска віддає справу один раз, тож без цього переліку невдалий
        #: дозапис не повторювався ніколи: справа висіла `pending`, повторний
        #: `htr append` відмовляв «уже в заході», і захід згортався з нею
        #: недочитаною (відгук 21.11.2026, пачка на 8 403 сторінки). Повтор —
        #: лише на ТОМУ САМОМУ боксі: нова оренда бере справу з плану сама.
        self._append_retry: dict[str, tuple[Any, CasePlan, bool]] = {}
        #: Секрет складу на цій машині — один на ВЕСЬ захід.
        #:
        #: 🔴 Народжується тут, а не під час доставки, бо посилання зі секретом
        #: лягають у параметри роботи ще при сабміті — тобто ДО того, як бокс
        #: узагалі підняли. Переоренда бере той самий секрет: склад на новій
        #: машині піднімається заново, а параметри роботи вже поїхали.
        #:
        #: 🔴 Він же й вирішує, чи склад відкривається назовні: `origin.serve`
        #: слухає світ ЛИШЕ разом із секретом, тож забути одне з двох нема як.
        self._origin_token = secrets.token_urlsafe(24)
        #: Зовнішня адреса складу, коли її вдалось намацати; порожньо — доставка
        #: пішла запасним плечем.
        self._origin_outside = ""
        #: Пофайловий SFTP-забір уже раз упорався в стелю фази на ПОТОЧНІЙ
        #: машині — вдруге на тому самому каналі його не пробуємо.
        self._sftp_timed_out = False
        #: Канал ДО ЦІЄЇ машини, МБ/с, і чим саме зміряний. Заповнює
        #: `_gate_delivery_speed` фактом заливки ассетів.
        #:
        #: 🔴 Доти це число жило нотаткою сесії й помирало з нею: наступний
        #: захід про аплінк до тієї самої машини не знав нічого, хоч канал —
        #: єдиний вхід, що гуляє на два з половиною порядки (282 машини
        #: реєстру, медіана факт/обіцянка 0.266, мінімум 0.004). Тепер воно
        #: їде в реєстр разом із темпом, і стелі часу рахуються з нього, а не
        #: зі сталих.
        self._uplink_mbs = 0.0
        self._uplink_via = ""
        #: Текст збою раннера з `_status.json` бокса; порожньо — раннер не падав.
        self._runner_error = ""
        #: Що про доставку вже сказано в цьому заході (прогноз, згода), щоб
        #: переоренда не повторювала тих самих записів.
        self._delivery_told: set[str] = set()
        #: Чому доставку визнано задорогою і що порадити людині — для вердикту.
        self._delivery_refusal: tuple[str, str] | None = None
        # 🔴 `plan.max_usd_per_1000_pages` за замовчуванням None — «стелю не
        # задавали». Передати це просто так означало затерти дефолт `Cfg`
        # і зробити `float > None` у перевірці ціни: наглядач падав
        # TypeError'ом рівно тоді, коли вимір дозрів і треба було
        # ухвалювати рішення. Порожнє значення = беремо дефолт.
        cfg_kwargs: dict[str, Any] = {}
        ceiling = plan_knob(plan, "max_usd_per_1000_pages")
        if ceiling is not None:
            cfg_kwargs["max_usd_per_1000"] = float(ceiling)
        elif print_engine.is_print(getattr(plan, "params", None)):
            # 🔴 Друк має свою стелю тисячі сторінок: добір машини її вже знав
            # (`Need.usd_per_1000_ceiling`), а запобіжник ціни на живому темпі —
            # ні, і гасив захід газети за рукописні $0.20 (16.10.2026).
            cfg_kwargs["max_usd_per_1000"] = print_engine.USD_PER_1000
        self.cfg = Cfg(budget_usd=plan.budget_usd, max_hours=plan.max_hours,
                       **cfg_kwargs)
        self.spent_usd = 0.0
        #: Рахунок Vast за машини сесії (`charges`): None — ще не читали або
        #: порожній. Множник — у скільки ПОГОДИННІ статті рахунку (карта, диск)
        #: більші за «ціна × час»; ним прогноз множить ціну за годину. Трафік
        #: у множник не входить: він за байт, і прогноз додає його окремо.
        self._billed_usd: float | None = None
        self._bill_factor = 1.0
        # Мінус нескінченність, а не 0: `monotonic()` на Linux — час від старту
        # машини, і на щойно піднятій (раннер CI, свіжий сервер) перший запит
        # рахунку інакше чекав би до 15 хв від завантаження системи.
        self._bill_read_at = float("-inf")
        #: Гроші ЗАКРИТИХ оренд. Поточна додається зверху в `_accrue`; без
        #: цього поділу гасіння обнуляло облік (див. `_accrue`).
        self.settled_usd = 0.0
        #: Скільки разів цей захід уже брав бокс. Стеля — `plan.max_rents`.
        self.rents = 0
        #: 🔴 Стеля `max_rents` рахує лише ЗМАРНОВАНІ оренди — бокси, що не
        #: дали жодної готової сторінки. 06.09.2026 (P2, ф.230): другий бокс
        #: дочитав справу з чекпоінтів і завис на качанні наступної; стеля
        #: порахувала його як битий і вибила захід із сімома справами в черзі.
        #: Жорстка межа грошей лишається: не більше `2 × max_rents` оренд.
        self.rents_wasted = 0
        self._box_pages_done = 0
        #: Останній прогрес, прочитаний із ПОТОЧНОЇ оренди. Є — бокс уже працював,
        #: і збій читання не може бути вердиктом «робота не почалась».
        self._box_progress: dict[str, Any] | None = None
        self._box_best_usd_per_1000 = 0.0
        #: Справи хвоста, що за виміряним темпом не вміщаються в бюджет, і скільки
        #: сторінок понад нього (`decide.ne_vmistytsia`). Лише для людини: бокс за
        #: прогнозом не гаситься (відгук №23).
        self._ne_vmistytsia: tuple[list[str], int] = ([], 0)
        #: База правила 3-тер: гроші оренди, сторінки черги на боксі й мить,
        #: коли темп цього боксу ДОЗРІВ. None — ще не дозрів. Див. `_rent_money`.
        self._rent_base: tuple[float, int, float] | None = None
        #: (сторінки оренди, мить, коли вони востаннє зросли) — для правила ціни
        #: оренди: живе читання від завислого. Скидається разом із `_rent_base`.
        self._rent_pages_grew: tuple[int, float] | None = None
        self._destroy_failed = False
        self._ckpt_warned = False
        self._ckpt_seen_ok = False
        self._measured_pph = 0.0
        #: Коли востаннє везли чекпоінти зі складу на машині додому і чи
        #: приїхав хоч один: доти питаємо частіше (див. `BOX_CKPT_FIRST_SEC`).
        self._last_ckpt_sync = 0.0
        self._ckpt_home_seen = False
        self._price_warned = False
        self._fetched_idle = False
        #: Менша стеля фази забору (с); ставить лише `_wrap_up`.
        self._fetch_cap_sec: float | None = None
        self._pending: dict[str, Any] | None = None
        self.started = time.monotonic()
        # 🔴 Окремий відлік ВІД ОРЕНДИ. Вік прогресу міряти від старту
        # наглядача не можна: після переоренди свіжий бокс одразу «мовчить
        # 107 хвилин» (стільки живе сам захід), оголошується мертвим за три
        # хвилини після підйому — і цикл «взяв → убив → взяв» палить гроші,
        # не рахуючи жодної сторінки. Скидається на КОЖНІЙ успішній оренді.
        #: None — лише між гасінням (`_destroy`) і наступною орендою. Цикл
        #: нагляду в цьому проміжку не крутиться: після гасіння він або
        #: виходить, або спершу бере новий бокс, і той ставить відлік знову.
        self._rented_at: float | None = time.monotonic()
        #: Настінний час (епоха) створення першого інстансу сесії й останнього
        #: гасіння — для обліку тих, хто читає стан (Нишпорка пише їх у свій
        #: запис справи). Монотонний `_rented_at` для цього не годиться.
        self._first_rent_wall: float | None = None
        self._released_wall: float | None = None
        #: Настінний час створення ПОТОЧНОГО інстансу (`state.box.rented_at`):
        #: за ним гасіння ззовні (`htr recover/stop --cancel-box`) знає вік
        #: бокса й не вірить 404 на свіжий.
        self._box_rented_wall: float | None = None
        self._handle: JobHandle | None = None
        self._offer: dict[str, Any] | None = None
        self._probe: dict[str, Any] = {}
        #: Розкладка, яку порахували ВОРОТА на живому залізі. Саме вона поїхала
        #: раннеру; план з картки оффера лишається поруч лише для порівняння.
        self._gate_sizing: Any = None
        self._boot_sec: float | None = None
        #: Скільки їхали НАШІ дані після готовності хоста (не провина машини).
        self._upload_sec: float | None = None
        self._host_ready_at: float | None = None
        self._owner = manifest.current_owner()
        #: Замки, які тримає цей захід, — щоб віддати їх у `finally`.
        self._locked: list[str] = []
        #: Машини, що вже підвели в цьому заході — другого шансу не даємо.
        self._failed_machines: set[int] = set()
        #: Яку частку цілі дали машини, погашені за `underdelivers` у цьому
        #: заході. Найкраща з них — те, що чесно чекати від заміни.
        self._delivered_shares: list[float] = []
        #: Чи є зараз відкрита (успішно здана) оренда — лише її закриває `_close_rent`.
        self._rent_open = False
        #: Машини, яким уже дали другу спробу після `ssh_auth_denied` у цьому заході.
        self._auth_retry_used: set[int] = set()
        #: Провали томів на боксі, про які вже сказано інцидентом: (справа, спроба).
        self._box_failures_seen: set[tuple[str, int]] = set()
        #: Чим саме закінчилась кожна спроба оренди в ЦЬОМУ пошуку. Вирок
        #: «жоден не пройшов ворота» без цього переліку не діагноз, а констатація.
        self._gate_rejects: list[str] = []
        #: Скільки `offer_taken` поспіль. Ринок не буває зайнятий підряд.
        self._taken_streak = 0
        #: Машина, яку цей захід бронює між сесіями (`core.claims`): ту, що саме
        #: орендується, або ту, на якій живе наш бокс. Серцебиття її продовжує.
        self._claim_mid: int | None = None
        self._claim_lock = threading.Lock()
        #: Наша поправка до VRAM/шард, здобута ЦІНОЮ OOM у цьому заході.
        self._gb_bump = 0.0
        #: Розмір лога раннера й мить, коли він востаннє РІС. Приймач руху у
        #: фазі сетапу, де `_progress.json` ще не існує за побудовою.
        self._setup_log_size = -1
        self._setup_moved_at = time.monotonic()
        #: Останній прогрес флоту — з нього фінальний рядок калібрування бере
        #: справжні OOM і збої.
        self._last_progress: dict[str, Any] | None = None
        self._hb_stop = threading.Event()
        #: Потреба останньої оренди — те, що вибір ОБІЦЯВ (ціль на цій черзі).
        self._rent_need: Need | None = None
        #: Стеля флоту, передана раннеру на цій оренді (0 — не передавали).
        self._fleet_ceiling = 0
        #: Черга ЦІЄЇ оренди в порядку раннера (на догоні — підмножина плану).
        self._rent_queue: list[CasePlan] = list(plan.cases)
        #: (сторінки черги, мить) першої сторінки ЦЬОГО боксу — база темпу бокса.
        self._box_base: tuple[int, float] | None = None

    # ---- вхідна точка -----------------------------------------------------

    def _echo_knobs(self) -> str:
        """Надрукувати ЧИННІ ручки заходу — ті, з якими цей процес реально працює.

        🔴 Живий наглядач виконує код, завантажений на СТАРТІ: правка в
        `supervise/*.py` посеред заходу нічого в ньому не міняє, і ручка, яку
        фікс мав увімкнути, лишається мовчазно проігнорованою до перезапуску.
        Ознака зовні неочевидна — у `plan.json` параметр є, а в лозі дефолт.
        Тому чинні числа друкуються один раз на початку: розбіжність із планом
        стає видно відразу, без читання коду.
        """
        need = need_from_plan(self.plan, pages=self.plan.total_pages)
        ceiling = need.usd_per_1000_ceiling
        gb = self._gb_per_shard()
        # 🔴 Щільність друкується поруч зі стелею ціни, бо саме їх пара вирішує
        # вибір машини: стелю дивляться на прогноз темпу, а прогноз — на
        # щільність. 23.09.2026 її брак купив бокс, удвічі дорожчий за сторінку,
        # і дізнатись це можна було лише арифметикою по факту.
        lines = need.lines_per_page
        target = (f"ціль {need.target_pph:.0f} стор/год еталонного матеріалу = "
                  f"{need.target_here:.0f} на цій черзі (гарантовано) · "
                  if need.target_pph > 0 else "БЕЗ ЦІЛІ темпу · ")
        line = (
            f"[supervise] чинні ручки: {target}стеля ${ceiling:.2f}/1000 · "
            f"щільність {lines:.0f} рядків/стор"
            f"{' — ПРИПУЩЕНА (справи ще не читались), звірка на ходу' if need.lines_assumed else ''} · "
            f"VRAM/шард {gb:.1f} ГБ"
            f"{'' if plan_knob(self.plan, 'vram_gb_per_shard') else ' на старті боксу (обережно)'}"
            # вибір машини рахує інакше: зайнятість карти на шард + ОДИН пік
            # сегментатора за пропорцією кадру (`seg_peak_gb`)
            f"{f', вибір: {need.gb_per_shard:.2f} ГБ/шард + пік {need.seg_peak:.1f} ГБ на карту' if need.seg_peak else ''} · "
            f"шардів {self._requested_shards() or 'авто'} · "
            f"бюджет ${self.plan.budget_usd:.2f} · стеля {self.plan.max_hours:.1f} год · "
            f"оренд {self.plan.max_rents}"
        )
        # 🔴 Підлога темпу мусить бути ВИДНА в рядку ручок. Ручка, яка мовчки
        # діє, невідрізнима від ручки, яка мовчки НЕ діє: саме так
        # `-p max_usd_per_1000_pages` два тижні не працював і не сказав ні слова.
        floor_pph = float(plan_knob(self.plan, "min_pages_per_hour") or 0)
        if floor_pph and need.target_pph <= 0:
            line += f" · не повільніше за {floor_pph:.0f} стор/год"
        if need.datacenter_only:
            line += " · лише датацентри"
        self._say(line)
        for warn in getattr(self.plan, "warnings", []) or []:
            self._say(f"[supervise] ⚠ план: {warn}")
        return line

    def _preflight_credit(self) -> bool:
        """Чи є чим платити — ПЕРЕД пошуком офферів. Один дешевий запит.

        🔴 Пропуск цієї перевірки коштував 04.09.2026 вісімнадцяти запусків
        наглядача поспіль: кожен ранжував ринок, брав кандидата, діставав 400
        і виходив у `market_empty` з порадою дивитись реєстр банів. Причина
        весь час стояла в одному числі — `vast · 0.00 $`.
        """
        credit = self._credit_left()
        if credit is None:
            self._say("[supervise] баланс Vast: невідомо (запит не вдався)")
            return True
        need = min(0.5, self.plan.budget_usd / 4.0)
        self._say(f"[supervise] баланс Vast: ${credit:.2f}")
        if credit < need:
            why = (f"на акаунті Vast ${credit:.2f} при потребі щонайменше "
                   f"${need:.2f} — оренда не почнеться")
            self.state.finish(
                "no_credit", why,
                human_action="поповнити баланс Vast (https://cloud.vast.ai/billing/)",
            )
            return False
        return True

    def _open_log(self) -> None:
        """Наглядач веде ВЛАСНИЙ лог-файл, хоч би як його запустили.

        🔴 Досі все йшло тільки в stdout. Агент, який пустив наглядача фоном
        через пайп (`| tail`), при перериванні втрачав УВЕСЬ вивід: `tail`
        друкує в кінці, а кінця не було. Заміряно 2026-08-11: від обірваного
        заходу лишилось 706 байтів на чотири рядки, і причину двох знищених
        інстансів не було де прочитати. Лог мусить бути на диску завжди —
        інакше «дивись інциденти» перетворюється на «дивись нікуди».
        """
        try:
            path = state_dir() / f"{self.state.session}.log"
            path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh: IO[str] | None = path.open("a", encoding="utf-8", buffering=1)
            self.state.log_path = str(path)
        except OSError:
            self._log_fh = None
        # 🔴 Чорна скринька — ОДРАЗУ за логом. Два наглядачі 22.09.2026 зникли
        # без жодного сліду, і розтин не мав із чим працювати: лог обривався на
        # штатному рядку. Скринька пише причину смерті там, де Python її взагалі
        # може дізнатись, а там, де не може (`taskkill /F`), доказом стає її
        # власна тиша при живих крихтах. Див. `blackbox.postmortem`.
        from gpurunner.supervise import blackbox

        self._blackbox = blackbox.install(self.state.session, self._log_fh)

    def _finished_before(self) -> int | None:
        """Код виходу, якщо ця сесія вже має вердикт на диску; інакше `None`."""
        from gpurunner.supervise import state as state_mod

        try:
            old = state_mod.load(self.state.session) or {}
        except Exception:
            return None
        verdict = str(old.get("verdict") or "")
        if not verdict:
            return None
        owner = os.environ.get("GPURUNNER_OWNER", "")
        print(f"[supervise] ⛔ сесія {self.state.session} уже завершена "
              f"(вердикт {verdict}, {old.get('updated') or '—'}) — стан не чіпаю, "
              f"нічого не орендую.\n[supervise] ⛔ новий захід — нова сесія: "
              f"`--session <нова>`; щоб підхопити живий бокс цієї, лиши той самий "
              f"власник: GPURUNNER_OWNER={owner}", flush=True)
        code = old.get("exit_code")
        return int(code) if isinstance(code, int) else EXIT_BY_VERDICT.get(verdict, EXIT_FAILED)

    def _carry_orphans(self) -> None:
        """Перезапуск тієї ж сесії: сироти з попереднього стану — в облік.

        🔴 Без цього сирота (невдала оренда, чиє знищення ще не підтверджено,
        чи неоднозначна оренда без номера) губилась разом зі смертю наглядача:
        новий `SupervisorState` починав з порожнього списку, і перевіряти її
        не лишалось кому.
        """
        from gpurunner.supervise import state as state_mod

        try:
            old = state_mod.load(self.state.session) or {}
        except Exception:
            return
        carried = [o for o in (old.get("orphans") or []) if isinstance(o, dict)]
        if not carried:
            return
        have = {str(o.get("instance_id")) for o in self.state.orphans if o.get("instance_id")}
        for o in carried:
            iid = str(o.get("instance_id") or "")
            if iid and iid in have:
                continue
            o = dict(o)
            o["checked"] = 0.0        # перевірити на першому ж тіку
            self.state.orphans.append(o)
            if iid and iid not in self.state.instances:
                self.state.instances.append(iid)
        self._say(f"[supervise] сироти попереднього запуску сесії: {len(carried)} — "
                  f"перевіряю далі")

    def _say(self, line: str) -> None:
        """Надрукувати І записати. Друк без запису вже коштував розслідування."""
        print(line, flush=True)
        if getattr(self, "_log_fh", None):
            try:
                stamp = f"{datetime.now(tz=UTC):%H:%M:%S}"
                print(stamp, line, file=self._log_fh, flush=True)
            except (OSError, ValueError):
                pass

    def run(self) -> int:
        """Прогнати весь план. Повертає код виходу (див. `state.EXIT_*`)."""
        # 🔴🔴 ОДИН наглядач на сесію — ПЕРЕД першим записом стану. Другий
        # (подвійний старт задачі планувальника, повторний запуск агентом) інакше
        # переписав би стан живого своїм `failed` і взявся б за ту саму справу.
        try:
            self._locked.append(locks.acquire(
                f"session:{self.state.session}", owner=self._owner,
                session=self.state.session,
                ttl_sec=int(self.plan.max_hours * 3600) + 1800,
                note="наглядач сесії",
            ).resource)
        except locks.LockBusy as e:
            print(f"[supervise] ⛔ {e}\n[supervise] ⛔ другий наглядач тієї ж сесії "
                  f"не стартує; стан живого не чіпаю", flush=True)
            return EXIT_FAILED
        # 🔴🔴 Завершену сесію не переписувати. Наглядач досі не читав старого
        # стану: повторний запуск із тією ж `--session` (агент після збою, а в
        # майбутньому — systemd `Restart=`) стирав вердикт, інциденти й перелік
        # інстансів, обнуляв бюджет, години й ліміт оренд — і на сесії, що вже
        # дала `ok`, орендував нову машину під увесь план. Перевірено 14.10.2026
        # разом зі звітом про systemd. Сесія без вердикту (наглядача вбили) —
        # не завершена: її перезапуск, як і раніше, підхоплює живий бокс.
        done = self._finished_before()
        if done is not None:
            self._release_locks()
            return done
        self._carry_orphans()
        self.state.budget = self._budget_view()
        self.state.save()
        self._open_log()
        refusal = interruptible_refusal(self.plan)
        if refusal:
            self.state.finish(
                "failed", refusal,
                human_action=("налаштувати сховище R2 (чекпоінти справ) або прибрати "
                              "`-p interruptible=true` — звичайна оренда працює без R2"))
            self._release_locks()
            return EXIT_FAILED
        # `sink` свідомо НЕ поле датакласу: `SupervisorState.to_dict` робить
        # `asdict`, а той глибоко копіює кожне поле — файлову ручку скопіювати
        # не можна. Атрибут живе лише на екземплярі; `note` читає його через
        # `getattr(self, "sink", None)`.
        self.state.sink = self._log_fh  # type: ignore[attr-defined]
        self._echo_knobs()
        if not self._preflight_credit():
            self._say(f"[supervise] {self.state.why}")
            self._release_locks()
            with contextlib.suppress(Exception):
                self._orphans_left_flag()
            self.state.save()
            return self.state.exit_code
        self._start_heartbeat()
        self._reconcile_past_bills()
        try:
            # 🔴 ОДНА оренда на всю чергу. Холодний старт коштує ~8 хв (pip,
            # 105 МБ моделей, ваги), і на семи дрібних справах це майже година
            # оренди без жодної прочитаної сторінки. Раннер бере справи
            # чергою сам; ми лише стежимо й забираємо.
            self._run_queue()
            self._settle()
            self._run_post_fetch()
        except KeyboardInterrupt:
            self.state.note("interrupt", "перервано з клавіатури", action="гашу оренду")
            self._destroy("перервано вручну")
            self.state.finish("failed", "перервано вручну")
        except Exception as e:
            # 🔴 Спершу РЯТУЄМО, потім гасимо. Виміряно 2026-08-11: збій одного
            # файла в SFTP пройшов крізь `fetch`, цей обробник вважав його крахом
            # і знищив бокс, на якому лежали всі 391 готові сторінки. Результат
            # уцілів лише завдяки чекпоінтам у R2 — тобто випадково.
            self.state.note("crash", f"{type(e).__name__}: {e}",
                            action="рятую результат, ПОТІМ гашу")
            self._rescue_before_destroy()
            self._destroy(f"наглядач упав: {e}")
            self.state.finish("failed", f"наглядач упав: {type(e).__name__}: {e}")
        finally:
            # 🔴 Задачу планувальника прибираємо ЗАВЖДИ. Забута `/sc once`
            # одного разу підняла НОВУ оренду о 23:59 без жодного нагляду —
            # тобто прибирання тут запобіжник від витрат, а не охайність.
            with contextlib.suppress(Exception):
                from gpurunner.supervise import detach

                detach.cleanup(self.state.session)
            self._hb_stop.set()
            self._release_locks()
            self._release_claims()
            self.state.budget = self._budget_view()
            with contextlib.suppress(Exception):
                self._orphans_left_flag()
            self.state.save()
            self._run_on_exit()
        return self.state.exit_code

    def _run_on_exit(self) -> None:
        """Команди замовника на виході (`plan.on_exit`) — після ОСТАННЬОГО запису стану.

        🔴 Саме після: замовник питає наш стан (`htr state --session`) і переносить
        підсумок у свій запис — вердикт, сторінки й витрати мусять бути вже
        остаточні. Збій команди лише друкується в лог: стан сесії не чіпається,
        бо будь-яка нова нотатка з «дією для людини» читалась би як жива машина.
        """
        hooks = list(getattr(self.plan, "on_exit", []) or [])
        for hook in hooks:
            cmd = [str(a).replace("{session}", self.state.session)
                   for a in (hook.get("cmd") or [])]
            if not cmd:
                continue
            shown = " ".join(Path(cmd[0]).name if i == 0 else a for i, a in enumerate(cmd))
            try:
                done = subprocess.run(
                    cmd, cwd=hook.get("cwd") or None, capture_output=True,
                    text=True, encoding="utf-8", errors="replace",
                    timeout=int(hook.get("timeout_sec") or 300), check=False)
            except (OSError, subprocess.TimeoutExpired) as e:
                with contextlib.suppress(Exception):
                    self._say(f"[supervise] ⚠ на виході: {shown}: {e}")
                continue
            with contextlib.suppress(Exception):
                if done.returncode:
                    tail = (done.stderr or done.stdout or "").strip().splitlines()[-1:]
                    self._say(f"[supervise] ⚠ на виході: {shown}: rc={done.returncode} "
                              f"{' '.join(tail)}".rstrip())
                else:
                    self._say(f"[supervise] ✓ на виході: {shown}")

    def _run_post_fetch(self) -> None:
        """Облік замовника після ПОВНОГО забору (`plan.post_fetch`).

        Лише коли вердикт `ok`: неповна справа в реєстрі — це саме той
        застарілий зріз, що виглядає як відповідь. Збій команди — інцидент із
        дією для людини, а не зміна вердикту: декод уже на диску, а бокс погашено.
        """
        hooks = list(getattr(self.plan, "post_fetch", []) or [])
        if not hooks or self.state.verdict != "ok":
            return
        for hook in hooks:
            cmd = [str(a) for a in (hook.get("cmd") or [])]
            if not cmd:
                continue
            shown = " ".join(Path(cmd[0]).name if i == 0 else a for i, a in enumerate(cmd))
            try:
                done = subprocess.run(
                    cmd, cwd=hook.get("cwd") or None, capture_output=True,
                    text=True, encoding="utf-8", errors="replace",
                    timeout=int(hook.get("timeout_sec") or 1800), check=False)
            except (OSError, subprocess.TimeoutExpired) as e:
                self.state.note("post_fetch_failed", f"{shown}: {e}",
                                action="облік доробити руками цією ж командою")
                continue
            if done.returncode:
                tail = (done.stderr or done.stdout or "").strip().splitlines()[-1:]
                self.state.note("post_fetch_failed",
                                f"{shown}: rc={done.returncode} {' '.join(tail)}".strip(),
                                action="облік доробити руками цією ж командою")
            else:
                self._say(f"[supervise] ✓ облік: {shown}")
        self.state.save()

    def _release_locks(self) -> None:
        for resource in self._locked:
            locks.release(resource, owner=self._owner)
        self._locked.clear()

    def _release_claims(self) -> None:
        """Кінець заходу: зняти всі броні машин цієї сесії."""
        with self._claim_lock:
            self._claim_mid = None
            with contextlib.suppress(Exception):
                claims.release_session(self.state.session)

    def _claim_machine(self, candidate: Any, case: CasePlan) -> bool:
        """Забронювати машину кандидата перед орендою. False — її тримає інша сесія.

        🔴 Обхід пускає до восьми наглядачів разом, і всі ранжують ринок
        однаково: без броні двоє-троє тягнулись до тієї самої пропозиції, і
        програвші ловили `400 offer_taken`, гублячи місце в шортлисті. Бронь
        ставиться ДО черги на замок ринку — тож сусід, що вже бере цю машину,
        не змушує нас чекати замка заради неї ж.

        Чужа бронь — не вирок машині: рядок у лозі, у реєстр нічого. Для
        закріпленої машини (`--machine`) це той самий `offer_taken`.
        """
        mid = int(getattr(candidate, "machine_id", 0) or 0)
        with self._claim_lock:
            self._drop_claim_locked()
            if not mid:
                return True
            try:
                ok = claims.claim(
                    mid, session=self.state.session, owner=self._owner,
                    offer_id=(candidate.offer or {}).get("id"),
                    note=f"оренда під {case.case}")
            except OSError as e:
                # Бронь — запобіжник від гонки, а не умова оренди.
                self._say(f"[supervise] ⚠ бронь машини {mid} не поставити ({e}) — "
                          f"орендую без неї")
                return True
            if ok:
                self._claim_mid = mid
                return True
        rec = claims.holder(mid) or {}
        line = f"машину {mid} бронює {claims.describe(rec)}"
        self._say(f"[supervise] {line} — беру наступного кандидата")
        self._gate_rejects.append("offer_claimed")
        if self._pinned():
            self.state.note("offer_taken", f"закріплену {line}",
                            action="це ринок, не залізо; машину не звинувачую")
        return False

    def _drop_claim_locked(self) -> None:
        """Зняти бронь, якщо під нею немає нашого боксу (кличе власник `_claim_lock`)."""
        if self._claim_mid is not None and self._handle is None:
            with contextlib.suppress(Exception):
                claims.release(self._claim_mid, session=self.state.session)
            self._claim_mid = None

    def _drop_claim(self) -> None:
        with self._claim_lock:
            self._drop_claim_locked()

    def _renew_claim(self) -> None:
        """Продовжити бронь машини, поки на ній живе наш бокс (або йде оренда)."""
        with self._claim_lock:
            mid = self._claim_mid
            if mid is None and self._handle is not None:
                mid = self._machine_id()      # підхоплений бокс
            if not mid:
                return
            if claims.claim(mid, session=self.state.session, owner=self._owner,
                            note="бокс сесії живий"):
                self._claim_mid = mid

    def _beat(self) -> None:
        """Одне серцебиття: гроші, бюджет, мітка часу — і на диск."""
        with contextlib.suppress(Exception):
            self._renew_claim()
        self._accrue()
        self.state.budget = self._budget_view()
        self.state.heartbeat = datetime.now(tz=UTC).isoformat(timespec="seconds")
        self.state.save()

    def _start_heartbeat(self) -> None:
        """Окремий потік, що оновлює стан у тихих фазах.

        🔴 Основний цикл пише стан лише між тіками, а підйом боксу (459 с на
        8591) і забір — це одна довга операція без тіків. Увесь цей час стан
        показував `$0.00` і старів, тобто виглядав однаково для «качає образ»
        і «наглядача вбито». Потік — daemon: він не має права тримати процес
        живим після кінця заходу.
        """
        def loop() -> None:
            while not self._hb_stop.wait(HEARTBEAT_SEC):
                with contextlib.suppress(Exception):
                    self._beat()

        threading.Thread(target=loop, name="supervise-heartbeat", daemon=True).start()

    def _run_queue(self) -> None:
        """Прогнати всю чергу на одному боксі."""
        # 🔴 Замок на КОЖНУ справу черги. Дві сесії, що взялись за ту саму
        # справу, пишуть в одну теку результатів і псують одна одній знаменник
        # повноти — а виявляється це вже на звірці, коли гроші витрачені.
        try:
            for case in self.plan.cases:
                self._locked.append(
                    locks.acquire(
                        f"case:{case.case}", owner=self._owner,
                        session=self.state.session,
                        ttl_sec=int(self.plan.max_hours * 3600) + 1800,
                        note=f"черга з {len(self.plan.cases)} справ",
                    ).resource
                )
        except locks.LockBusy as e:
            self.state.note("locked", str(e), action="не беруся за чужу роботу")
            self.state.finish(
                "failed", str(e),
                human_action="дочекатись іншої сесії або прибрати справу з плану",
            )
            return

        first = self.plan.cases[0]
        need = self._need_for(sum(c.n_pages for c in self.plan.cases))
        # 🔴 ПЕРЕД орендою — перевірити, чи не працює вже наш бокс. Наглядач
        # може померти не своєю смертю (закрито термінал, вимкнено ноутбук,
        # SIGKILL), і тоді на Vast лишається ЖИВИЙ інстанс, який рахує далі й
        # тарифікується. Без цієї перевірки наступний запуск орендував би
        # ДРУГУ машину: платили б за дві, а перша доробила б у порожнечу до
        # свого дедлайн-сторожа. Робота при цьому не гине (чекпоінти в R2),
        # але гроші подвоюються, і саме це найлегше не помітити.
        if not self._adopt_live_box():
            self.state.phase = "renting"
            self.state.why = f"черга з {len(self.plan.cases)} справ: шукаю бокс"
            self.state.save()
            if not self._rent_for(first, need=need, queue=self.plan.cases):
                return

        ssh_fail_streak = 0
        progress_miss_streak = 0
        last_phase = ""
        catchup_rounds = 0
        # 🔴 Витримка перевищень. Обидві термінальні гілки — «дорого» і «флот
        # сиплеться» — вимагають, щоб ознака ТРИМАЛАСЬ: одиничну просадку темпу
        # дає важкий аркуш або качання наступної справи, і гасити по ній
        # означає викинути вже оплачену роботу.
        price_breach_streak = 0
        price_breach_since = 0.0
        fail_streak = 0
        dead_streak = 0
        underdeliver_streak = 0
        dead_state_streak = 0
        offline_since = 0.0
        while True:
            time.sleep(self.tick_sec)
            now_wall = time.time()
            with contextlib.suppress(Exception):
                self._sweep_orphans()   # сироти невдалих оренд — неблокуючий крок
            asked = wrapup_mod.requested(self.state.session)
            if asked is not None:
                self._wrap_up(str(asked.get("why") or "попросили згорнути захід"))
                return
            progress, ssh_ok = self._read_progress()
            # 🔴 SSH мовчить і тоді, коли лежить НАША мережа. Рахувати це
            # тиком мертвого боксу означало б погасити (без мережі — навіть не
            # погасити) живу машину з оплаченою роботою й піти орендувати
            # іншу. Тому без мережі тік лише чекає: лічильники не ростуть,
            # рішень не приймаємо, бюджет рахується далі.
            if not ssh_ok and not net.reachable():
                self._net_outage_seen = True
                if not offline_since:
                    offline_since = now_wall
                    self.state.note(
                        "network_down",
                        "немає мережі в наглядача — бокс не чіпаю, чекаю",
                    )
                if now_wall - offline_since >= self.NETWORK_WAIT_MAX_SEC:
                    # Стеля та сама, що в гасінні: вічно наглядач не висить.
                    # Погасити бокс без мережі нічим — кличемо людину.
                    hid = self._handle.id[:8] if self._handle is not None else "?"
                    # Фінальне гасіння (`_settle`) — одна спроба, без ще 12 год.
                    self._destroy_failed = True
                    self.state.finish(
                        "incomplete",
                        f"мережі немає {self.NETWORK_WAIT_MAX_SEC / 3600:.0f} год — бокс, "
                        f"імовірно, ще тарифікується",
                        sticky=True,
                        human_action=f"коли буде мережа: `gpurunner cancel {hid}` або "
                                     f"`gpurunner htr recover --session {self.state.session} "
                                     f"--cancel-box`",
                    )
                    return
                self.state.why = (
                    f"немає мережі {int((now_wall - offline_since) / 60)} хв — "
                    f"бокс не чіпаю, чекаю"
                )
                self._accrue()
                self.state.save()
                continue
            if offline_since:
                offline_since = 0.0
                self.state.note("network_back", "мережа повернулась")
            ssh_fail_streak = 0 if ssh_ok else ssh_fail_streak + 1
            progress_miss_streak = 0 if progress else progress_miss_streak + 1
            if progress:
                self._box_progress = progress
            # Остання ВІДОМА фаза переживає обрив SSH: без неї наглядач гасив
            # би бокс із уже готовим результатом, бо `progress` при мертвому
            # каналі стає None і «done» забувається.
            if progress and progress.get("phase"):
                last_phase = str(progress["phase"])
            # Надбавку бюджету (`htr budget`) — на кожному тіку: вона лише
            # піднімає межу й нічого не штовхає на бокс.
            self._absorb_budget()
            # 🔴 Довісок беремо ЛИШЕ поки бокс справді працює. На `done`/`failed`
            # раннер уже вийшов із циклу справ і нову справу не побачить — а
            # наглядач вніс би її в план, і звірка повноти потім чесно назвала б
            # захід неповним через роботу, якої ніхто не починав.
            if ssh_ok and last_phase not in ("done", "failed"):
                self._absorb_appended()
            # 🔴 Темп для РЕЄСТРУ беремо лише дозрілий (ті самі ворота, що для
            # бюджетного прогнозу): у перші хвилини бокс качає архів кадрів, і
            # число там близьке до нуля. Записати його означало б назавжди
            # оббрехати справну машину — а реєстр саме за цим числом і ранжує.
            if progress and float(progress.get("wall_sec") or 0) >= 900                     and int(progress.get("pages_done") or 0) >= 60:
                self._measured_pph = max(
                    self._measured_pph, float(progress.get("pages_per_hour") or 0)
                )
            self._refresh_bill()
            self._accrue()
            # 🔴 Чекпоінти зі складу на машині забираємо ПІД ЧАС роботи, а не
            # в кінці: вони лежать на тій самій машині, яка може вмерти, і доти
            # захід не має де відновитись. Рідше за тік — сам забір коштує
            # хвилини каналу, а частота тут не потрібна.
            period = (BOX_CKPT_SYNC_SEC if self._ckpt_home_seen
                      else BOX_CKPT_FIRST_SEC)
            if (self._box_transport and last_phase not in ("done", "failed")
                    and now_wall - self._last_ckpt_sync >= period):
                self._last_ckpt_sync = now_wall
                if self.sync_box_checkpoints():
                    self._ckpt_home_seen = True
            # 🔴 Зв'язність мусить бути ВИДНА зовні. Доти `ssh_fail_streak` жив
            # лише в пам'яті процесу: наглядач мовчки втрачав бокс, а стан
            # показував фазу «робота» й `human_action_required: false` — тобто
            # агент бачив здоровий захід рівно тоді, коли зв'язку вже не було.
            self.state.box = dict(self.state.box or {})
            self.state.box["ssh_ok"] = bool(ssh_ok)
            self.state.box["silent_min"] = round(self._progress_age(progress) / 60, 1)
            if not ssh_ok and ssh_fail_streak >= 2:
                self.state.why = (
                    f"SSH не відповідає {ssh_fail_streak} тіки поспіль "
                    f"({ssh_fail_streak * self.tick_sec} с) — бокс може бути втрачений"
                )
            # Лічильники витримки рахуються ТУТ, а не в `decide`: та функція
            # чиста й не має пам'яті між тіками — саме тому її можна ганяти
            # таблицею сценаріїв.
            now = time.monotonic()
            probe_obs = Obs(progress=progress, dph=self._dph() * self._bill_factor)
            if probe_obs.throughput_settled and probe_obs.usd_per_1000 > self.cfg.max_usd_per_1000:
                price_breach_streak += 1
                price_breach_since = price_breach_since or now
            else:
                price_breach_streak = 0
                price_breach_since = 0.0
            # 🔴 Стрік нарощуємо ЛИШЕ на значущій вибірці: на відновленій справі
            # `fresh` дорівнює нулю, і одна невдала сторінка дає рівно 100% —
            # інакше лічильник дозріває на порожньому місці й `decide` бачить
            # «частка тримається» там, де спроб було півтори.
            if (probe_obs.fail_ratio > self.cfg.fail_ratio_max
                    and probe_obs.fail_attempts >= self.cfg.fail_min_attempts):
                fail_streak += 1
            else:
                fail_streak = 0
            if probe_obs.shards_total and probe_obs.shards_dead * 2 >= probe_obs.shards_total:
                dead_streak += 1
            else:
                dead_streak = 0
            rent_usd, rent_pages, rent_settled_sec = self._rent_money(
                progress, settled=probe_obs.throughput_settled, now=now)
            rent_pages_stall_sec = self._rent_pages_stall(rent_pages, now)
            box_pages, box_sec = self._box_pace(progress, now=now)
            target_here = (self._rent_need.target_here
                           if self._rent_need is not None else 0.0)
            if underdelivering(box_pages, box_sec, probe_obs.steady_pages_per_hour,
                               target_here):
                underdeliver_streak += 1
            else:
                underdeliver_streak = 0
            instance_state = self._instance_state()
            if str(instance_state).lower() in SOFT_DEAD_STATES:
                dead_state_streak += 1
            else:
                dead_state_streak = 0
            obs = Obs(
                progress=progress,
                price_breach_streak=price_breach_streak,
                price_breach_sec=(now - price_breach_since) if price_breach_since else 0.0,
                fail_streak=fail_streak,
                dead_streak=dead_streak,
                progress_age_sec=self._progress_age(progress),
                box_progress_seen=self._box_progress is not None,
                ssh_ok=ssh_ok,
                ssh_fail_streak=ssh_fail_streak,
                progress_miss_streak=progress_miss_streak,
                last_phase=last_phase,
                queue_pages_total=self._rent_queue_pages(),
                queue_pages_before=self._queue_pages_passed(progress),
                instance_state=instance_state,
                box_pages=box_pages,
                box_sec=box_sec,
                reseat_sec=self._reseat_sec(progress),
                underdeliver_streak=underdeliver_streak,
                dead_state_streak=dead_state_streak,
                spent_usd=self.spent_usd,
                dph=self._dph() * self._bill_factor,
                traffic_left_usd=self._traffic_left_usd(progress),
                replacement_share=min(1.0, max(self._delivered_shares, default=1.0)),
                elapsed_h=(time.monotonic() - self.started) / 3600.0,
                queue_left=0,          # чергою керує раннер, не наглядач
                catchup_rounds_done=catchup_rounds,
                catchup_passes=self.plan.catchup_passes,
                rent_age_sec=time.monotonic() - cast(float, self._rented_at),
                setup_stall_sec_seen=self._setup_stall_sec(),
                rent_usd=rent_usd,
                rent_pages=rent_pages,
                rent_settled_sec=rent_settled_sec,
                rent_pages_stall_sec=rent_pages_stall_sec,
                box_best_usd_per_1000=self._box_best_usd_per_1000,
                runner_error=self._runner_error,
            )
            # 🔴 Продуктивність оренди — сторінки БОКСА через межі справ, а не
            # максимум однієї справи: на черзі по 20 сторінок кожна оренда
            # інакше рахувалась би змарнованою й з'їдала `max_rents`.
            self._box_pages_done = max(self._box_pages_done, obs.pages_done, box_pages)
            if obs.throughput_settled and obs.usd_per_1000 > 0:
                # найкраща ціна, яку цей бокс показав сам — еталон правила 3-тер
                self._box_best_usd_per_1000 = min(
                    self._box_best_usd_per_1000 or obs.usd_per_1000, obs.usd_per_1000)
            action, why = decide(obs, self.cfg)
            self._note_tail(obs)
            self._absorb_queue(progress, why)

            if action == "wait":
                # 🔥 Теплий бокс: результат черги вже готовий — забираємо ОДИН
                # раз зараз, не чекаючи гасіння, але в реєстр не пишемо: запис
                # робить фінальний забір після `done`, інакше один захід дав би
                # два рядки `ok` і роздвоїв замір темпу.
                if last_phase == "idle" and not self._fetched_idle:
                    self._fetched_idle = True
                    self._fetch_queue(record=False)
                    # `_fetch_queue` ставить `fetching`, а `_absorb_queue` цю
                    # фазу не перезаписує — і стан до кінця заходу казав
                    # «забираю», поки бокс простоював (16.10.2026).
                    if self.state.phase == "fetching":
                        self.state.phase = "idle"
                        self.state.save()
                continue
            if action in ("fetch_and_finish", "next_case"):
                self._fetch_queue()
                self._destroy("черга завершена")
                return
            if action == "drain_stalled":
                # Усе прочитано, але раннер застряг у фінальній заливці. Спершу
                # спиняємо його (інакше `curl` PUT з'їдає той самий вузький
                # канал, що потрібен забору), потім ТОЙ САМИЙ забір, що й після
                # `done`: R2, а чого там немає — дельта з машини. Паралельних
                # забірів немає: цикл однопотоковий, раннер уже мертвий.
                self.state.note(
                    "drain_stalled", why,
                    action="зупиняю раннер, забираю (R2, потім дельта з машини), гашу")
                with contextlib.suppress(Exception):
                    self._quiesce_runner()
                self._fetch_queue(flush=False)
                self._destroy("усе прочитано; фінальна заливка не йшла")
                return
            if action == "price_alert":
                # Не гасимо: робота вже йде, а знищити її дорожче за переплату.
                # Але кажемо ОДИН раз і з числами — далі рішення за людиною.
                if not self._price_warned:
                    self._price_warned = True
                    self.state.note("over_price_per_page", why,
                                    action="прогін НЕ спиняю; якщо ціна не влаштовує "
                                           "— спинити руками й узяти іншу машину")
                continue
            if action == "catchup":
                # Догін виконує САМ раннер, ще до публікації `done`. Наглядач
                # тут лише чекає — і має так і казати, а не рапортувати роботу,
                # якої не робить.
                catchup_rounds += 1
                continue
            if action == "startup_failed":
                self.state.note("startup_failed", why,
                                action="гашу; причина в даних, не в боксі",
                                machine_id=self._machine_id())
                self._destroy("робота так і не почалась")
                self.state.finish("failed", why,
                                  human_action="перевірити assets_url / pages_url у плані")
                return
            if action == "runner_failed":
                # Бокс живий, раннер — ні. Провина машини не доведена (дані могли
                # не доїхати, раннер міг упасти на нашому коді), тож у реєстр —
                # `setup_failed`: три дні й бан лише за повторюваністю.
                mid = self._machine_id()
                self.state.note("runner_failed", why,
                                action="забираю, що є, гашу і беру іншу машину",
                                machine_id=mid)
                self._record_box("setup_failed", why)
                self._fetch_queue(best_effort=True)
                self._destroy("раннер на боксі впав")
                if self._destroy_failed:
                    return
                if mid:
                    self._failed_machines.add(mid)
                if not self._rent_the_rest(progress):
                    return
                ssh_fail_streak = underdeliver_streak = dead_state_streak = 0
                continue
            if action == "destroy_overpriced":
                # Ціна тримається вище стелі — і це вже не переплата, а інша
                # арифметика заходу: за ті самі гроші деінде пройде вдесятеро
                # більше справ. Чекпоінти забираємо, машину називаємо в реєстрі,
                # щоб добір не приніс її наступного разу першою ж зіркою.
                self.state.note("over_price_per_page", why,
                                action="гашу оренду; чекпоінти забрано",
                                machine_id=self._machine_id(),
                                fleet=self._fleet_snapshot(obs))
                self._record_box(self._price_outcome(), why)
                self._fetch_queue(best_effort=True)
                self._destroy(why)
                self.state.finish(
                    "budget_stop", why,
                    human_action="узяти іншу машину (`gpurunner htr run` наново) "
                                 "або підняти --max-usd-per-1000, якщо ця ціна влаштовує",
                )
                return
            if action == "underdelivers":
                pace = box_pages / max(box_sec, 1.0) * 3600.0
                if self.cfg.target_pph > 0:
                    self._delivered_shares.append(pace / self.cfg.target_pph)
                mid = self._machine_id()
                self.state.note("underdelivers", why,
                                action="забираю прочитане, гашу, беру іншу машину",
                                machine_id=mid)
                # У реєстр — ЗАМІР, а не вирок «помер»: машина жива, просто на
                # цьому матеріалі не дає обіцяного; `slow_run` забувається за
                # тиждень і банить лише повтором. Її виміряний темп іде у вибір
                # наступних заходів («замір б'є модель»).
                self._measured_pph = pace
                # Забір — ПЕРЕД записом: густина рядків заміру читається з мети
                # забраного, і на першій оренді нової справи запис ішов із
                # `pages_per_hour_lines: 0`, тобто замір не масштабувався.
                self._fetch_queue(best_effort=True)
                self._record_box("slow_run", why)
                # Замір належить ЦІЙ машині: без скидання наступні кандидати, що
                # впали на воротах, лягали в реєстр із її темпом (28.09.2026:
                # 1561 стор/год RTX 3090 записано на GTX 1080 Ti з `slow_for_data`).
                self._measured_pph = 0.0
                if mid:
                    self._failed_machines.add(mid)
                self._destroy("не дає обіцяного темпу")
                if self._destroy_failed:
                    return
                if not self._rent_the_rest(progress):
                    return
                ssh_fail_streak = underdeliver_streak = dead_state_streak = 0
                continue
            if action in ("rerent", "rerent_price", "destroy_dead_box"):
                # Мертвий бокс і живий бокс із обсипаним флотом — це різні
                # діагнози, і в інциденті вони мусять читатись по-різному.
                fleet_only = bool(action == "rerent" and ssh_ok and obs.shards_total)
                # 🔴 Діагноз — у вирок, а не в логи боксу, що зараз згорять:
                # 11.09.2026 (904-24-198) флот упав на 34 збоях, і причину не
                # знав ніхто. Найчастіший текст збою сторінки (без імені кадру).
                errs = [str(sh["last_error"]).split(": ", 1)[-1]
                        for sh in (obs.progress or {}).get("shards") or []
                        if sh.get("last_error")]
                if errs:
                    why = f"{why}; збій сторінки: {max(set(errs), key=errs.count)}"
                if (fleet_only and not obs.oom_events
                        and self._page_error_follows_the_case(obs, errs)):
                    # 🔴 Збій іде за СПРАВОЮ, а не за машиною: нова оренда почне
                    # з тієї самої справи й упаде так само. 21–22.11.2026 кадри
                    # з іменами понад 255 байт (`Errno 36`) дали 1437 спроб і
                    # коло переоренд; кожна машина діставала удар ні за що.
                    self.state.note("page_error_follows_case", why,
                                    action="зупиняю захід: інша машина не поможе",
                                    machine_id=self._machine_id(),
                                    fleet=self._fleet_snapshot(obs))
                    self._record_box("our_bug", why)
                    self._fetch_queue(best_effort=True)
                    self._destroy("збій сторінки йде за справою")
                    if self._destroy_failed:
                        return
                    sprava = str((obs.progress or {}).get("case") or "")
                    self.state.finish(
                        "incomplete", why,
                        human_action=f"справа {sprava or '(на якій сиплються сторінки)'}: "
                                     "імена кадрів задовгі для машини — перейменувати "
                                     "коротше або прибрати справу з черги, і запустити "
                                     "решту наново; прочитане забрано, решта в "
                                     "чекпоінтах R2")
                    return
                self.state.note("over_price_per_page" if action == "rerent_price"
                                else "fleet_dying" if fleet_only else "box_dead", why,
                                action="гашу і беру інший",
                                machine_id=self._machine_id(),
                                fleet=self._fleet_snapshot(obs))
                # 🔴 OOM — це НАШ прорахунок розміру проти щільності матеріалу, а
                # не поломка хоста: `oom_pages` калібрує константи й нікого не
                # банить. Інакше кожен кадр-розворот, що не вліз у 2.5 ГБ на
                # шард, вивозив би з ринку справну машину на 21 день.
                oom_driven = bool(fleet_only and obs.oom_events)
                self._record_box(self._rerent_outcome(action, oom_driven, obs.instance_state), why)
                self._measured_pph = 0.0
                if oom_driven:
                    self._bump_gb_per_shard(obs)
                self._fetch_queue(best_effort=True)
                self._destroy("бокс втрачено")
                if self._destroy_failed:
                    # 🔴 Другу машину при непогашеній першій брати НЕ можна:
                    # горіли б дві одночасно, а ручку від першої ми вже
                    # втратили. Вердикт уже стоїть і не перезаписується.
                    return
                # Потреба перераховується НА ЗАЛИШОК. Старий `need` ніс бюджет
                # і години, зафіксовані на старті заходу, тож ворота пускали
                # машину під «8 год і $3», коли насправді лишалось 2 год і
                # $0.50 — оренда оплачувалась, дані заливались, і перший же
                # тік гасив її за бюджетом.
                # Машина, що впала в ЦЬОМУ заході, не береться в ньому знову:
                # 23.09.2026 ту саму 42769 орендували повторно через п'ять хвилин.
                if (mid := self._machine_id()):
                    self._failed_machines.add(mid)
                if not self._rent_the_rest(progress):
                    return
                ssh_fail_streak = underdeliver_streak = dead_state_streak = 0
                continue
            if action in ("destroy_budget", "destroy_deadline"):
                self._fetch_queue(best_effort=True)
                self._destroy(why)
                self.state.finish(
                    "budget_stop" if action == "destroy_budget" else "deadline", why,
                    # Це стеля ЗАХОДУ (`--budget`), а не баланс Vast: «поповнити
                    # баланс» слали людині з $22 на рахунку (16.10.2026).
                    human_action=self._budget_stop_action()
                    if action == "destroy_budget" else "підняти --max-hours",
                )
                return

    def _wrap_up(self, why: str) -> None:
        """Згорнути захід на прохання: спинити роботу, забрати, погасити.

        🔴 Той самий шлях, яким захід завершується на стелі грошей, — інакше
        з'явився б ще один вихід, на якому щось забувається. Прочитане
        забирається ДО гасіння, машина гаситься завжди, вердикт окремий
        (`cancelled`): текст на диску справжній, і повторний захід дочитає
        решту, а не почне заново.
        """
        self._say(f"[supervise] згортаюсь на прохання: {why}")
        self.state.note("wrapup", why, action="забираю прочитане й гашу оренду")
        wrapup_mod.clear(self.state.session)
        # 🔴 Теплий бокс, чергу якого вже забрано й звірено: нового не довішено,
        # тож забирати нічого. 28.10.2026 `wrap-up` на такому боксі все одно
        # вбив раннер, пішов у другий забір і висів на SFTP 30 хв.
        if self._queue_already_home():
            n = len(self.state.cases)
            self.state.note("wrapup_already_home", why,
                            action="чергу забрано раніше, нового не довішено — гашу без забору")
            self._destroy(why)
            self._record_box("ok", f"черга з {len(self.plan.cases)} справ повна")
            # `ok`, а не `cancelled`: усе прочитано, забрано й звірено по диску;
            # згортання лише скоротило простій теплого бокса. `cancelled` велить
            # людині дочитувати решту, якої немає.
            self.state.finish(
                "ok", f"{n} справ прочитано й забрано; бокс згорнуто в теплому "
                      f"очікуванні на прохання: {why}")
            return
        # Є що дочитувати. Порядок важить: спершу раннер сам доливає поточний
        # чекпоінт у R2 (`_quiesce_runner` вбиває `curl -X PUT`, тож після нього
        # заливка тайм-аутилась би — 28.10.2026), потім зупинка, потім той самий
        # забір, що й у штатному завершенні (R2 перш за SFTP), але з короткою
        # стелею: решту добере `htr fetch-ckpt`.
        with contextlib.suppress(Exception):
            self._flush_checkpoints()
        with contextlib.suppress(Exception):
            self._quiesce_runner()
        self._fetch_cap_sec = WRAPUP_FETCH_MAX_SEC
        self._fetch_queue(best_effort=True, flush=False)
        self._destroy(why)
        self.state.finish(
            "cancelled", f"згорнуто на прохання: {why}",
            human_action="прочитане на диску; щоб дочитати решту — той самий "
                         "захід ще раз, він відновиться з точок відновлення",
        )

    def _fetch_ceiling(self, default: float) -> float:
        cap = self._fetch_cap_sec
        return default if cap is None else min(default, cap)

    def _queue_home_since_idle(self) -> bool:
        """Чергу забрано теплим забором, усі справи звірено по диску, нового не довішено.

        Довісок додає справу в план і стан неповною, тож він цю умову знімає сам.
        """
        cases = self.state.cases
        return (self._fetched_idle and bool(cases)
                and len(cases) == len(self.plan.cases)
                and all(c.complete for c in cases))

    def _queue_already_home(self) -> bool:
        """Бокс у теплому очікуванні, а черга вже забрана й звірена по диску."""
        if self._handle is None or not self._fetched_idle or not self.state.cases:
            return False
        phase = str((self._last_progress or {}).get("phase") or "")
        try:
            fresh, ssh_ok = self._read_progress()
        except Exception:
            fresh, ssh_ok = None, False
        if ssh_ok and fresh and fresh.get("phase"):
            phase = str(fresh["phase"])
        return phase == "idle" and all(c.complete for c in self.state.cases)

    def _quiesce_runner(self) -> None:
        """Спинити раннер на боксі, щоб він не писав під час забору."""
        if self._handle is None:
            return
        client = self.backend._ssh(self._handle, timeout=20)
        try:
            self._exec_on(
                client,
                "pkill -f '[h]tr_case_run.py' >/dev/null 2>&1; "
                # 🖨 робітник друку — окремий процес; без цього рядка на заході
                # газети «зупинений» раннер читав далі
                "pkill -f '[p]rint_vl_worker.py' >/dev/null 2>&1; "
                # завислі заливки чекпоінтів осиротіли б і далі їли канал
                "pkill -f '[c]url .*-X PUT' >/dev/null 2>&1; sleep 1; true")
        finally:
            client.close()

    @staticmethod
    def _fleet_snapshot(obs: Obs) -> dict[str, Any]:
        """Числа, за якими біду можна буде розібрати ПІСЛЯ смерті боксу.

        `state.shards` живе лише поки бокс живий: останній прогрес приходить
        без шардів і затирає список порожнім. Тому знімок кладеться в інцидент.
        """
        return {
            "shards_alive": obs.shards_alive,
            "shards_total": obs.shards_total,
            "pages_done": obs.pages_done,
            "pages_failed": obs.pages_failed,
            "fail_ratio": round(obs.fail_ratio, 3),
            "oom_events": obs.oom_events,
            "pages_per_hour": round(obs.pages_per_hour),
            "usd_per_1000": round(obs.usd_per_1000, 3),
            "shards": list((obs.progress or {}).get("shards") or []),
        }

    #: Збої сторінки, що не залежать від машини: та сама сторінка впаде так само
    #: на будь-якій. Ім'я кадру понад межу файлової системи — головний такий.
    _CASE_BOUND_ERRORS = ("file name too long", "errno 36", "enametoolong")

    def _page_error_follows_the_case(self, obs: Obs, errs: list[str]) -> bool:
        """Чи збій сторінок іде за справою (переоренда не поможе).

        Лише коли переоренду викликала саме частка збоїв сторінок і НАЙЧАСТІШИЙ
        збій флоту — відомо незалежний від машини (задовге ім'я кадру). 🔴 Не
        «будь-який шард колись бачив такий збій»: `last_error` шарда раннер не
        скидає після вдалих сторінок, тож одне давнє задовге ім'я інакше
        зупинило б захід через зовсім іншу смерть флоту.
        """
        if not errs:
            return False
        if not (obs.fail_ratio > self.cfg.fail_ratio_max
                and obs.fail_attempts >= self.cfg.fail_min_attempts):
            return False
        norm = [re.sub(r"'[^']*'|\"[^\"]*\"", "…", e).strip().lower() for e in errs]
        top = max(set(norm), key=norm.count)
        return any(m in top for m in self._CASE_BOUND_ERRORS)

    def _rerent_outcome(self, action: str, oom_driven: bool,
                        instance_state: str = "") -> str:
        """Що записати машині, яку гасимо з переорендою.

        🔴 `rerent_price` — рішення наглядача про ціну заходу, а не смерть
        машини: `overpriced` нейтральний. Доти воно йшло через `_death_outcome`
        і писалось `died_under_load`. 21.11.2026 здоровий V100×2 155545 так
        дістав удар за дрібні справи в черзі (тисяча сторінок подорожчала з
        $0.024 до $0.053), разом із попереднім пішов у чорний список, і захід
        скінчився `market_empty`, хоча машина стояла вільна. Не `_price_outcome`:
        його `card_busy` — теж удар, а береться з останньої проби, не з цієї миті.
        З цього заходу машина однаково виключена (`_failed_machines`): інакше
        її ж орендували б знову, з холодним стартом і тим самим правилом.
        """
        if action == "rerent_price":
            return "overpriced"
        if oom_driven:
            return "oom_pages"
        return self._death_outcome(instance_state)

    def _price_outcome(self) -> str:
        """Хто винен у ціні: сусід на карті чи сама машина.

        Проба це вже бачила — і саме її число, а не здогад, вирішує, на скільки
        машину пам'ятати.
        """
        m = self._probe or {}
        try:
            per_card = float(m.get("vram_total_mb") or 0) / 1024.0 / max(1, int(float(m.get("n_gpus") or 1)))
            free = float(m.get("vram_free_min_mb") or 0) / 1024.0
        except (TypeError, ValueError):
            return "overpriced"
        return "card_busy" if per_card > 0 and free < per_card * 0.6 else "overpriced"

    def _pages_left_in_queue(self, progress: dict[str, Any] | None = None) -> int:
        """Скільки сторінок черги ще не зроблено — для переоцінки потреби.

        🔴 Рахується за `case_index`, а НЕ за статусом `done`: той виставляється
        лише у `_fetch_queue`, тобто після всієї черги. Та сама вада, що вже
        полагоджена в `_queue_pages_before` — тут вона лишалась, і ціна інша:
        на смерті боксу під час 5-ї справи з 5 переоцінка давала 5000 сторінок
        замість тисячі, ворота міряли кандидатів по роботі, якої вже не треба,
        і відкидали здорові машини → «жоден не пройшов ворота заліза» при
        80% готовності й живих чекпоінтах.
        """
        p = progress or {}
        passed = self._queue_pages_passed(progress) + int(p.get("pages_done") or 0)
        return max(1, self._rent_queue_pages() - passed)

    def _need_for(self, pages: int) -> Need:
        # Години й бюджет — НА ЗАЛИШОК, решта ручок спільною читалкою.
        need = need_from_plan(
            self.plan, pages=pages,
            max_hours=self.plan.max_hours - (time.monotonic() - self.started) / 3600.0,
            budget_usd=self.plan.budget_usd - self.spent_usd,
        )
        pull, largest, unread = self._bytes_to_pull()
        if pull > 0 and unread > 0:
            # 🔴 Обсяг, який машина справді качатиме, а не «байтів на сторінку
            # × залишок». Справу одним архівом нова машина тягне цілком, хоч би
            # лишилось дочитати п'яту частину, — і прогноз догону про це не
            # знав: трафік і час до першої сторінки виходили заниженими.
            need = dataclasses.replace(need, data_mb_per_page=pull / 1e6 / unread,
                                       max_archive_mb=largest / 1e6,
                                       max_part_mb=self._largest_part_to_pull() / 1e6)
        if need.lines_assumed and (lines := self._lines_per_page_fetched()) > 0:
            # 🔴 Нова справа береться з припущеною густиною (60 рядків), а на
            # пересадці вже лежить мета забраного: 30.09.2026 друга машина
            # партії ф.315 бралась під 60 рядків при заміряних 113.
            need = dataclasses.replace(need, lines_per_page=lines, lines_assumed=False)
        return need

    def _largest_part_to_pull(self) -> int:
        """Найбільше одне качання серед недочитаних справ, байтів."""
        states = {cs.case: cs.status for cs in self.state.cases}
        model = plan_knob_str(self.plan, "model")
        largest = 0
        for case in self.plan.cases:
            if states.get(case.case) == "done":
                continue
            out_dir = getattr(case, "out_dir", "") or ""
            have = read_here(Path(out_dir), model) if out_dir else set()
            largest = max(largest, case_largest_part(case, have))
        return largest

    def _bytes_to_pull(self) -> tuple[int, int, int]:
        """(байтів кадрів ще качати; найбільше на справу; непрочитаних сторінок).

        Рахується за тим, що вже лежить удома. Нулі — план не знає обсягів
        (старий) або качати вже нічого.
        """
        total = largest = unread = 0
        states = {cs.case: cs.status for cs in self.state.cases}
        model = plan_knob_str(self.plan, "model")
        for case in self.plan.cases:
            if states.get(case.case) == "done":
                continue
            out_dir = getattr(case, "out_dir", "") or ""
            have = read_here(Path(out_dir), model) if out_dir else set()
            left = int(case.n_pages or 0) - len(have)
            if left <= 0:
                # усе вже прочитано ЦІЄЮ моделлю — качати й читати нічого
                continue
            need = case_bytes_to_pull(case, have)
            total, largest = total + need, max(largest, need)
            unread += left
        return total, largest, unread

    def _reseat_sec(self, progress: dict[str, Any] | None) -> float:
        """Скільки коштує пересадка ЗАРАЗ: підйом нової машини й кадри поточної справи.

        Кадри наступних справ черги сюди не входять: їх качати й на цій машині.
        Нуль — порахувати нема з чого, і діє стала `RESEAT_SEC`.
        """
        p = progress or {}
        queue = self._rent_queue or self.plan.cases
        if p.get("pipeline") or not queue:
            return 0.0
        try:
            index = int(p.get("case_index") or 1)
            done = int(p.get("pages_done") or 0)
        except (TypeError, ValueError):
            return 0.0
        case = queue[min(max(index, 1), len(queue)) - 1]
        total = int(getattr(case, "pages_bytes", 0) or 0)
        pages = max(1, int(case.n_pages or 0))
        if total <= 0:
            return 0.0
        parts = len(getattr(case, "pages_parts", None) or [])
        if parts:
            # Частини з недочитаним: залишок справи плюс одна розпочата.
            share = min(1.0, max(0, pages - done) / pages + 1.0 / parts)
            total = int(total * share)
        probe = self._probe or {}
        mbps = float(probe.get("net_par_mbps") or probe.get("net_mbps") or 0) or RESEAT_NET_MBPS
        return RESEAT_BASE_SEC + total * 8 / 1e6 / mbps

    def _lines_per_page_fetched(self) -> float:
        """Рядки на сторінку з мети вже забраного, зважені сторінками справ."""
        from gpurunner.htr.plan_build import lines_per_page_from_meta

        total = weight = 0.0
        for case in self.plan.cases:
            out_dir = getattr(case, "out_dir", "") or ""
            lines = lines_per_page_from_meta(Path(out_dir)) if out_dir else 0.0
            if lines > 0:
                pages = float(max(1, int(case.n_pages or 0)))
                total, weight = total + lines * pages, weight + pages
        return total / weight if weight else 0.0

    def _gb_per_shard(self) -> float:
        """Скільки VRAM просити на шард — З УСІХ місць, де це можна задати.

        🔴🔴 Ланцюг рвався посередині. `vram_gb_per_shard` доходив до
        раннера, але той його НЕ ЧИТАВ: число шардів приходило вже готовим
        (`_auto_shards` викликається лише при `shards < 1`), а рахували його
        ворота — зі СВОГО `need.gb_per_shard`, куди параметр не потрапляв.
        Тобто ручка міняла те, чим раннер рахував би шарди САМ, а сам він
        ніколи не рахує.

        Ціна виміряна на сповідках 2026-08-12: попросили 2.8 ГБ на шард,
        дістали 8 шардів (порахованих із дефолтних 2.5), реальне споживання
        1.5-4.3 ГБ, сумарно 23.3 з 24.6 ГБ — карта забита, **2045 збоїв проти
        549 готових сторінок**.
        """
        # Без ручки — від площі кадру (`gb_per_shard_for`): саме це число
        # бачили ворота й скоринг, і саме його мусить побачити раннер, інакше
        # він порахує флот від свого дефолту невідомого матеріалу.
        # 🔴 Раннеру йде СТАРТОВА пам'ять (обережна), а не та, якою вибір
        # рахує потенціал машини: див. `gb_per_shard_start_for`.
        base = (plan_knob(self.plan, "vram_gb_per_shard")
                or gb_per_shard_start_for(plan_material(self.plan)[0]))
        if not self._gb_bump:
            return base
        # Поправка діє й тоді, коли в плані «авто»: там дефолт знає лише
        # `htr_sizing`, а ми вже знаємо, що на ЦЬОМУ матеріалі його замало.
        return max(base, self._gb_bump)

    def _bump_gb_per_shard(self, obs: Obs) -> None:
        """Підняти VRAM/шард після OOM — і не брати наступний бокс із тим числом.

        🔴🔴 Доти наглядач на `fleet_dying` з OOM гасив бокс і брав наступний
        З ТИМ САМИМ `gb_per_shard`, тобто ходив по колу, поки не вичерпає стелю
        оренд. Виміряно 31.08.2026: пакет 1900 (8 томів, 2900 стор.) пройшов за
        ніч ЧОТИРИ бокси з однаковим наслідком, і поріг довелось піднімати
        руками 3.5 → 2.5 → 4.0 → 6.0; цикл спинився лише на 6.0. Три оренди й
        кілька годин — ціна того, що машина не робила очевидного кроку сама.

        🔴 Крок 0.7 ГБ, а не 1.5. Це підйом ЗА ФАКТОМ OOM, тобто вже дорогий, і
        стрибати через нього не можна: завищений поріг ріже флот на КОЖНІЙ
        наступній оренді й міняє вибір машини (скоринг ділить на нього ще при
        ранжуванні ринку — 4.5 замість 3.3 колись відправило захід на RTX 4060 Ti
        з трьома шардами замість RTX 3090 із сімома). З 3.3 сходинки виходять
        4.0 → 4.7 → 5.4: щоразу мінус один-два шарди, а не половина флоту.
        """
        current = self._gb_per_shard() or GB_PER_SHARD_DEFAULT
        ceiling = self._card_vram_gb() or 0.0
        bumped = current + 0.7
        if ceiling and bumped > ceiling / 2:
            # Більше половини карти на шард — це вже не розкладка, а один шард
            # на бокс; далі підіймати нема куди, справа просто важка.
            bumped = min(bumped, ceiling / 2)
        if bumped <= current:
            return
        self._gb_bump = bumped
        self.state.note(
            "gb_per_shard_up",
            f"OOM {obs.oom_events} подій на {obs.pages_failed} збоїв: "
            f"VRAM/шард {current:.1f} → {bumped:.1f} ГБ",
            action="наступний бокс беру з піднятим порогом, а не з тим самим",
        )
        self._say(f"[supervise] ⬆ VRAM/шард {current:.1f} → {bumped:.1f} ГБ (OOM)")
        self._log_calibration(current, ok=False, oom=obs.oom_events,
                              attempts=obs.pages_failed)

    def _log_calibration(self, gb: float, *, ok: bool, oom: int = 0,
                         attempts: int = 0) -> None:
        """Дописати замір «геометрія × поріг × наслідок» у реєстр.

        🔴 Таблиця в `htr_sizing` стоїть на чотирьох точках, дві з яких
        суперечать одна одній, — і кожна з них здобута падінням прогону, а
        записана в чиюсь пам'ять сесії. Реєстр робить наступне уточнення
        питанням до ДАНИХ, а не до спогадів: він у git, тобто його видно в
        дифі й можна прочитати через рік.
        """
        case = self.plan.cases[0] if self.plan.cases else None
        row = {
            "at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
            "case": getattr(case, "case", ""),
            "frame_mpx": float(getattr(case, "frame_mpx_median", 0) or 0),
            # VRAM/шард рахується від p95 — тож і в реєстрі мусить бути саме він,
            # інакше калібрувати формулу нема з чим.
            "frame_mpx_p95": float(getattr(case, "frame_mpx_p95", 0) or 0),
            "frame_aspect": float(getattr(case, "frame_aspect_median", 0) or 0),
            "gb_per_shard": round(gb, 2),
            "shards": getattr(self._gate_sizing, "shards", 0),
            "card_vram_gb": round(self._card_vram_gb(), 1),
            "ok": ok,
            "oom_events": oom,
            "pages_failed": attempts,
            # 🔴 Режим препроцесингу: 04.09.2026 саме він, а не площа кадру,
            # вирішив OOM (сірі на 2.5 ГБ — 141 збій зі 191, сирі RGB на 4.5 —
            # нуль). Без цього поля калібровка пам'яті шарда не відрізняє двох
            # режимів і не може сказати, яке зниження порога безпечне.
            "enhance": str(plan_knob_str(self.plan, "enhance") or "auto"),
            # Скільки флот справді тримав і скільки йому дозволили — щоб
            # наступна калібровка бачила, чи регулятор ріс до стелі.
            "shards_max": int(getattr(self, "_fleet_ceiling", 0) or 0),
        }
        # 🎛 Замір регулятора — те, чим калібрувати наступні плани замість
        # формули з площі кадру: де коліно і скільки пам'яті шард узяв насправді.
        fleet = (self._last_progress or {}).get("regulator") or {}
        if fleet:
            row.update({
                "knee_shards": fleet.get("knee"),
                "rates_by_shards": fleet.get("rates"),
                "vram_per_shard_mb": fleet.get("vram_per_shard_mb"),
                "rss_per_shard_mb": fleet.get("rss_per_shard_mb"),
                "card_total_mb": fleet.get("card_total_mb"),
                "gpu": str((self._probe or {}).get("gpu") or ""),
            })
        # Умови заміру — у тому самому рядку: розріз за картою
        # (`htr calibrate --by-card`) доти зшивав їх із реєстру боксів за
        # справою й часом.
        probe = self._probe or {}
        row.update({
            "machine_id": self._machine_id(),
            "gpu_name": str((self._offer or {}).get("gpu_name") or ""),
            "n_gpus": int(float(probe.get("n_gpus") or 1) or 1),
            "cores_quota": float(probe.get("cores_quota") or probe.get("cores") or 0),
            "lines_per_page": self._lines_per_page_done(),
        })
        try:
            path = registry_dir() / "shard_calibration.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _note_setup_movement(self, sftp: Any) -> None:
        """Запам'ятати, чи виріс лог раннера. Дешево: один `stat` по вже
        відкритому SFTP.

        🔴 Без цього фаза сетапу не має приймача взагалі. 17.08.2026 бокс завис
        на качанні 412-МБ архіву й простояв 50 хвилин при `ssh_ok: true` і
        `human_action_required: false`; годинна стеля його не спіймала б, бо
        50 менше за 60.
        """
        try:
            size = int(sftp.stat("/workspace/gpurunner/_runner.log").st_size or 0)
        except Exception:
            return
        if size > self._setup_log_size:
            self._setup_log_size = size
            self._setup_moved_at = time.monotonic()

    def _reset_setup_watch(self) -> None:
        """Нова машина — новий лог раннера: мірка руху сетапу починається заново.

        Без цього лог нової машини (з нуля) не перевищував розміру логу
        попередньої, «останній рух» лишався від першої оренди, і кожну
        наступну машину гасили як завислу за хвилину після підйому (B1,
        24.09.2026: «сетап не посувається 34/37/39/43 хв», чотири машини).
        """
        self._setup_log_size = -1
        self._setup_moved_at = time.monotonic()

    def _setup_stall_sec(self) -> float:
        """Скільки лог раннера не росте. Нуль, поки нічого не бачили."""
        if self._setup_log_size < 0:
            return 0.0
        return time.monotonic() - self._setup_moved_at

    #: Стани, у які Vast переводить переривний інстанс, коли ринок його витісняє.
    _PREEMPT_STATES = frozenset({"exited", "stopped"})

    def _is_interruptible_rent(self) -> bool:
        """Чи поточна оренда переривна (bid): за планом або за оффером."""
        offer = self._offer or {}
        return bool(offer.get("_interruptible")) or plan_flag(self.plan, "interruptible")

    def _death_outcome(self, instance_state: str = "") -> str:
        """Хто винен у смерті боксу: хост, ми самі чи ринок.

        🔴 Переривна оренда, інстанс якої зупинено (`exited`/`stopped`/
        `offline`/`gone`), — це витіснення ставкою, а не провина хоста:
        `preempted` не рахується ударом (`boxes.NEUTRAL`). Звичайна оренда в
        тому ж стані лишається `died_under_load`. Наше власне гасіння має
        пріоритет над обома.

        🔴 Інстанс у стані «gone» виглядає однаково, хто б його не прибрав —
        і доти це БЕЗУМОВНО писалось у провину машині. Але бокс гасять і ззовні:
        людина через `gpurunner cancel`, сам Vast при відкликанні пропозиції,
        сусідня сесія. Виміряно 04.09.2026 навмисним експериментом: справний
        V100, що читав 1714 стор/год, дістав `died_under_load` за те, що його
        вбили ми. Ще один такий випадок — і машина йде з ринку на 21 день ні за
        що, а це найдешевша швидка карта, яку ми знаходили.

        Розрізнити можна: наше власне гасіння лишає слід у реєстрі прогонів.
        """
        died = ("preempted" if self._is_interruptible_rent()
                and str(instance_state).lower() in self._PREEMPT_STATES
                else "died_under_load")
        handle = self._handle
        if handle is None:
            return died
        try:
            fresh = manifest.get(handle.id)
        except Exception:
            return died
        if fresh is not None and fresh.status == JobStatus.CANCELLED:
            return "user_stop"
        return died

    def _card_vram_gb(self) -> float:
        """Скільки пам'яті має ОДНА карта останньої проби (не сума боксу)."""
        m = self._probe or {}
        try:
            total = float(m.get("vram_total_gb") or 0) or (
                float(m.get("vram_total_mb") or 0) / 1024.0)
            return total / max(1, int(float(m.get("n_gpus") or 1)))
        except (TypeError, ValueError):
            return 0.0

    def _adopt_live_box(self) -> bool:
        """Підхопити СВІЙ бокс, який пережив смерть наглядача.

        Шукається в реєстрі прогонів (він переживає перезапуск) серед
        нетермінальних хендлів ЦЬОГО власника; беремо лише той, що досі живий
        на боці Vast. Чужі не чіпаємо взагалі — це те саме правило, що з
        гасінням: мітка інстансу не є доказом власності, доказ лежить у реєстрі.

        🔴🔴 Спільного власника НЕ ДОСИТЬ. Дві половини одної кампанії часто
        йдуть під одним `GPURUNNER_OWNER` — і тоді наглядач A бачив ЖИВИЙ бокс
        наглядача B, вважав його осиротілим і «підхоплював»: забрав би
        результат і погасив машину, поки B на ній ще рахує. Ледь не сталось
        2026-08-12 (кампанія `htr-olhopil`), спинили руками за півхвилини.

        Тому підхоплення вимагає ДВОХ доказів, що бокс справді нічий:

        1. він рахує САМЕ МОЇ справи — перетин із планом; чужий план означає
           чужу роботу, хоч би який власник стояв у реєстрі;
        2. на ці справи немає ЖИВОГО замка іншої сесії — замок протухає за
           мертвим процесом і TTL, тож живий замок = живий наглядач.
        """
        try:
            from gpurunner.core.models import JobStatus

            alive = [
                h for h in manifest.load()
                if h.backend == "vast" and h.job_name == "htr_case"
                and (h.owner or "") == self._owner
                and h.status in (JobStatus.QUEUED, JobStatus.RUNNING, JobStatus.UNKNOWN)
            ]
        except Exception:
            return False
        for handle in alive:
            try:
                inst = self.backend._instance(handle)
            except Exception:
                continue
            if not inst or str(inst.get("actual_status") or "").lower() in ("exited", "gone"):
                continue
            if not self._is_adoptable(handle):
                continue
            self._handle = handle
            self._offer = inst
            self._rented_at = time.monotonic()
            # Вік підхопленого: з `start_date` Vast, інакше — час подання хендла
            # (раніше за створення, але бокс уже видимий у API, тож 404 про
            # нього не «свіжий»).
            created = handle.created_at.timestamp() if handle.created_at else None
            try:
                started = float(inst.get("start_date") or 0) or None
            except (TypeError, ValueError):
                started = None
            self._box_rented_wall = started or created or time.time()
            self._reset_setup_watch()
            if str(handle.remote_id) not in self.state.instances:
                self.state.instances.append(str(handle.remote_id))
            cores = float(inst.get("cpu_cores_effective") or 0)
            dph = offer_dph(inst)
            self.state.note(
                "adopted",
                f"підхопив живий інстанс {handle.remote_id} від перерваного заходу"
                + (f" ({cores:.0f} ядер, ${dph:.3f}/год)" if cores else ""),
                action="не орендую другий бокс — стежу за цим",
            )
            # 🔴 Підхопити — не означає схвалити. Раніше наглядач брав БУДЬ-ЯКИЙ
            # живий бокс і більше не питав, чи він вартий роботи: перезапуск на
            # повільній машині мовчки продовжував платити за повільність.
            # Знищувати чужу вже зроблену роботу не можна, але СКАЗАТИ треба —
            # з числами, щоб рішення ухвалювала людина, а не тиша.
            # Звірка обіцянки з фактом (`underdelivers`) діє й на підхопленому
            # боксі: якщо він не дає цілі, наглядач сам забере зроблене й
            # переорендує, а не лише скаже.
            # 🔴 Бокс — у `state.box`, як при оренді. Без цього `htr stop`,
            # `htr recover` і Нишпорка читали порожній `box` і казали «бокса
            # немає» про машину, що тарифікується.
            self.state.box = dict(self.state.box or {})
            self.state.box.update({
                "instance_id": str(handle.remote_id),
                "machine_id": inst.get("machine_id"),
                "gpu": inst.get("gpu_name"),
                "dph_total": dph,
                "geolocation": inst.get("geolocation"),
                "billing": True,
                "adopted": True,
                "rented_at": self._box_rented_wall,
            })
            self.state.phase = "running"
            self.state.save()
            return True
        return False

    def _machines_held_elsewhere(self) -> set[int]:
        """Машини, на яких зараз рахує ІНШИЙ наш захід (будь-якого власника).

        🔴 30.09.2026 три партії ф.315 за вісім хвилин узяли три оффери однієї
        машини 150784 (хост на 72 ядра, по 24 на оффер), і всі три вийшли
        `slow_run`. Вибір кожної сесії бачив лише свої оренди. Джерело — реєстр
        прогонів, живість звіряється на боці Vast; чужі інстанси акаунта сюди
        не потрапляють, бо їх у реєстрі немає.
        """
        from gpurunner.core.models import JobStatus

        fresh = datetime.now(tz=UTC) - timedelta(hours=HELD_HANDLE_MAX_AGE_H)
        mine = self._handle.id if self._handle else None
        held: set[int] = set()
        try:
            handles = [
                h for h in manifest.load()
                if h.backend == "vast" and h.job_name == "htr_case" and h.id != mine
                and h.status in (JobStatus.QUEUED, JobStatus.RUNNING, JobStatus.UNKNOWN)
                and h.updated_at >= fresh
            ]
        except Exception:
            return held
        for handle in handles:
            try:
                inst = self.backend._instance(handle)
            except Exception:
                continue
            if not inst or str(inst.get("actual_status") or "").lower() in ("exited", "gone"):
                continue
            if (mid := machine_id_of(inst)):
                held.add(mid)
        return held

    def _is_adoptable(self, handle: JobHandle) -> bool:
        """Чи цей живий бокс справді НІЧИЙ (див. `_adopt_live_box`)."""
        params = handle.params or {}
        on_box = {str(params.get("case") or "")}
        on_box |= {str(c.get("case") or "") for c in (params.get("cases") or [])}
        on_box.discard("")
        mine = {c.case for c in self.plan.cases}
        if on_box and not (on_box & mine):
            self.state.note(
                "not_adopting",
                f"інстанс {handle.remote_id} рахує ЧУЖІ справи "
                f"({', '.join(sorted(on_box))[:60]}) — це не осиротілий бокс, "
                f"а робота сусідньої сесії під тим самим власником",
                action="не чіпаю; шукаю власну машину",
            )
            return False
        for case in sorted(on_box & mine) or sorted(mine):
            holder = locks.read(f"case:{case}")
            if not holder or holder.get("session") == self.state.session:
                continue
            if not locks.stale_reason(holder):
                self.state.note(
                    "not_adopting",
                    f"справу {case} тримає ЖИВА сесія {holder.get('session')} — "
                    f"бокс не осиротілий",
                    action="не чіпаю; шукаю власну машину",
                )
                return False
        return True

    def _box_pages_total(self, progress: dict[str, Any] | None, *,
                         count_resumed: bool = False) -> int:
        """Сторінки, прочитані на цьому боксі за захід, — монотонно.

        Раннер публікує `box_pages_done`: лічильник усіх прочитаних сторінок,
        що не скидається між справами й фазами. Сума «справи позаду за
        `case_index` + поточна» на переході з конвеєра до великих справ падала
        до нуля (індекс і черга розходились), і правило «гроші проти сторінок»
        гасило машину, що читала (spr-80, 24.09.2026). Для старого раннера
        лишається колишня сума.
        """
        p = progress or {}
        if p.get("box_pages_done") is not None:
            # 🔴 `count_resumed` діяв лише в старій гілці: сторінки, підняті з
            # чекпоінтів (довісок справ із чужим прочитаним, 16.10.2026), сюди
            # не входили, і правило «гроші проти сторінок» бачило нуль.
            done = int(p.get("box_pages_done") or 0)
            if count_resumed:
                done += int(p.get("box_pages_resumed") or 0)
            return done
        pages = self._queue_pages_before(progress) + int(p.get("pages_done") or 0)
        if not count_resumed:
            pages -= int(p.get("pages_resumed") or 0)
        return pages

    def _rent_queue_pages(self) -> int:
        """Сторінки черги ЦІЄЇ оренди (на догоні — лише недочитані справи)."""
        queue = self._rent_queue or self.plan.cases
        return sum(int(c.n_pages or 0) for c in queue)

    def _queue_pages_passed(self, progress: dict[str, Any] | None) -> int:
        """Скільки сторінок черги пройдено ПОЗА поточним `pages_done`.

        З `box_pages_done` — монотонно: прочитане й підняте на боксі за захід
        мінус поточний `pages_done` (його `Obs` додає сам). Без нього — стара
        сума за `case_index`.
        """
        p = progress or {}
        if p.get("box_pages_done") is not None:
            passed = (int(p.get("box_pages_done") or 0)
                      + int(p.get("box_pages_resumed") or 0))
            return max(0, passed - int(p.get("pages_done") or 0))
        return self._queue_pages_before(progress)

    def _queue_pages_before(self, progress: dict[str, Any] | None) -> int:
        """Скільки сторінок черги вже позаду — за `case_index`, а не за статусом.

        🔴 Статус `done` виставляється лише у `_fetch_queue`, тобто ПІСЛЯ всієї
        черги. Рахуючи «пройдене» по ньому, наглядач весь захід вважав його
        нулем — і до залишку додавались усі вже прочитані справи. На черзі з
        п'яти справ це давало вчетверо завищений прогноз витрат і `destroy_budget`
        за хвилини до кінця роботи, за яку вже заплачено.
        """
        idx = max(1, int((progress or {}).get("case_index") or 1))
        # Черга, яку реально отримав БОКС: на догоні це лише недочитані
        # справи, і індекс раннера показує в неї, а не в повний план.
        return sum(int(c.n_pages or 0) for c in self._rent_queue[: idx - 1])

    def _case_state_for(self, progress: dict[str, Any] | None) -> CaseState | None:
        """Стан справи, про яку зараз звітує раннер — за ІМЕНЕМ, а не індексом.

        🔴 Індекс раннера — позиція в черзі ЦІЄЇ оренди. На догоні черга —
        підмножина плану, і за індексом прогрес лягав би на чужу справу.
        """
        name = str((progress or {}).get("case") or "")
        if not name:
            idx = max(1, int((progress or {}).get("case_index") or 1)) - 1
            if idx < len(self._rent_queue):
                name = self._rent_queue[idx].case
        for cs in self.state.cases:
            if cs.case == name:
                return cs
        return None

    def _absorb_budget(self) -> None:
        """Надбавки бюджету живому заходу (`htr budget`): межа росте, бокс не гаситься."""
        seen = getattr(self, "_budget_seen", None)
        if seen is None:
            seen = self._budget_seen = set()
        for row in append_mod.drain_budget(self.state.session, seen):
            add = float(row["add_usd"])
            _raise_budget(self, add)
            self.state.note(
                "budget_raised",
                f"бюджет заходу піднято на ${add:.2f} — тепер ${self.plan.budget_usd:.2f}"
                + (f" ({row['why']})" if row.get("why") else ""))
            self.state.budget = self._budget_view()
            self.state.save()

    def _absorb_appended(self) -> None:
        """Забрати справи з черги довіска й довісити їх ЖИВОМУ боксу (ДОРОБКА 48).

        Порядок кроків тут не косметичний, і кожен стоїть перед наступним не
        випадково:

        1. **Бюджет і строк — ПЕРШІ.** Довісок мовчки виносив би захід за межу,
           яку задала людина, і це рівно той клас перевитрат, проти якого
           писалась решта запобіжників. Перевіряє саме наглядач, а не команда:
           між дописуванням і цим тіком минає час, за який захід міг з'їсти
           решту бюджету.
        2. **Замок на справу.** Початкова черга бере замок на кожну справу; без
           того самого тут дві сесії взялися б за одну справу, писали б в одну
           теку й зіпсували знаменник повноти — а видно це вже після витрат.
        3. **План і облік ПЕРЕД боксом.** Забір іде `zip(plan.cases,
           state.cases)`: справа, про яку знає бокс, але не знає наглядач,
           порахується, приїде в стейджинг і нікуди не розкладеться. Тому
           спершу вносимо, і лише потім штовхаємо.
        """
        if self._handle is None:
            return
        self._retry_appended()
        fresh = append_mod.drain(self.state.session, self._appended_seen)
        for raw in fresh:
            name = str(raw.get("case") or "").strip()
            pages = int(raw.get("n_pages") or raw.get("estimated_n_pages") or 0)
            add_usd = _append_add_usd(raw)

            self._accrue()
            # Надбавка довіска (`htr append --add-budget`) рахується в межу ВЖЕ
            # тут, але в план лягає лише разом зі справою: відмовлена справа
            # грошей заходу не піднімає.
            budget_after = self.plan.budget_usd + add_usd
            left_usd = budget_after - self.spent_usd
            left_h = self.plan.max_hours - (time.monotonic() - self.started) / 3600.0
            need_h = (pages / max(1.0, self.state.cases[0].pages_per_hour or 0)
                      if self.state.cases and self.state.cases[0].pages_per_hour
                      else 0.0)
            if left_usd <= 0 or left_h <= 0:
                self.state.note(
                    "append_refused",
                    f"{name}: лишилось ${left_usd:.2f} і {left_h:.2f} год — не беру",
                    action="підняти --budget/--max-hours і довісити знову")
                continue
            if need_h and need_h > left_h:
                self.state.note(
                    "append_refused",
                    f"{name}: {pages} стор. ≈ {need_h:.2f} год, а лишилось {left_h:.2f}",
                    action="підняти --max-hours і довісити знову")
                continue
            # 🔴 Гроші під СТОРІНКИ довіска, а не «будь-який залишок». 14.11.2026
            # (htr-spr-6714-q6-1114-1303-198b) довісок без грошей прийнято при
            # залишку в кілька центів: бюджетний запобіжник за виміряним темпом
            # побачив «вийде $0.47 при бюджеті $0.50» і зупинив захід — машина
            # дочитала власні 6 справ, а 15 довішених (≈3,9 тис. стор.) лишились
            # непрочитаними. Тому той самий прогноз, яким `decide` гасить бокс,
            # робиться ТУТ, наперед: не влазить — не беремо.
            # Прогноз грошей довіска — лише попередження. Доти справу, що за темпом
            # не влазила, відкидали: правило 3 гасило бокс за прогнозом, і довісок
            # без грошей зупиняв увесь захід (14.11.2026). Тепер бокс гаситься лише
            # фактом витрат, тож справа стає в кінець черги й читається, доки є
            # гроші; недочитане бере наступний захід (відгук №23).
            forecast = _append_forecast_usd(self, pages)
            reserve = float(getattr(getattr(self, "cfg", None), "reserve_usd", Cfg.reserve_usd))
            if forecast is not None and forecast[0] > budget_after - reserve:
                projected, pph = forecast
                short = projected - (budget_after - reserve)
                self.state.note(
                    "append_tail",
                    f"{name}: {pages} стор. за виміряним темпом ({pph:.0f} стор/год) виведуть "
                    f"захід на ${projected:.2f} при бюджеті ${budget_after:.2f} — беру в кінець "
                    f"черги; що не вміститься (бракує ${short:.2f}), дочитає наступний захід",
                    action=f"підняти бюджет живого заходу: `gpurunner htr budget --session "
                           f"{self.state.session} --usd {short + 0.01:.2f}`")
            # 🔴 Транспорт справи мусить збігатися з транспортом заходу. Справа з
            # плану `box` не має посилання — її кадри лежать у нас на диску, і в
            # заході через бакет їх нікому везти. Справа з бакета в заході `box`
            # дочиталась би, але на пересадці наглядач повіз би на нову машину
            # її `pages_path`, якого немає, і зірвав би доставку всієї черги.
            box_case = str(raw.get("transport") or "r2") == "box"
            if box_case != self._box_transport:
                self.state.note(
                    "append_refused",
                    f"{name}: справа з плану `{'box' if box_case else 'r2'}`, а захід "
                    f"іде {'складом на машині' if self._box_transport else 'через бакет'}",
                    action="скласти план справи з тим самим --transport, що й у заходу")
                continue

            try:
                self._locked.append(
                    locks.acquire(
                        f"case:{name}", owner=self._owner, session=self.state.session,
                        ttl_sec=int(max(0.1, left_h) * 3600) + 1800,
                        note="довісок на живий бокс",
                    ).resource
                )
            except locks.LockBusy as e:
                self.state.note("append_refused", f"{name}: {e}",
                                action="дочекатись іншої сесії")
                continue

            case = _appended_case(raw, name, pages)
            self.plan.cases.append(case)
            if add_usd:
                # Межа заходу росте разом зі справою — і в плані (гейт переоренди
                # рахує залишок із нього), і в `cfg` (з нього `decide` гасить).
                # 🔴 Plan-файл на диску НЕ переписується: перезапуск тієї ж сесії
                # бере початковий бюджет і перечитує журнал довіска (`drain` не
                # чистить файл), тож надбавка повертається разом зі справою —
                # рівно один раз, без подвійного рахунку.
                _raise_budget(self, add_usd)
            # Черга оренди — знаменник прогнозу грошей (`_rent_queue_pages`).
            # Без довіску в ній прогноз бюджету не бачив довішених сторінок.
            rent_queue = getattr(self, "_rent_queue", None)
            if rent_queue is not None and rent_queue is not self.plan.cases:
                rent_queue.append(case)
            self.state.cases.append(CaseState(
                case=case.case, n_pages_expected=case.n_pages,
                out_dir=case.out_dir or None,
                case_key=getattr(case, "case_key", "") or ""))

            self._send_appended(case, box_case, delivered=False, add_usd=add_usd)
            self.state.save()

    def _send_appended(self, case: CasePlan, box_case: bool, *, delivered: bool,
                       add_usd: float = 0.0) -> bool:
        """Привезти (для `box`) і дописати справу на бокс; невдача — у повтор."""
        if box_case and not delivered:
            # Кадри — на склад машини ПЕРЕД рядком довіска: раннер бере
            # справу між справами, і рядок без архіву на складі він прочитав
            # би як 404 на першому ж `curl`.
            if not self._deliver_appended(case):
                self._append_retry[case.case] = (self._handle, case, False)
                return False
            self._append_retry.pop(case.case, None)
            delivered = True
        if box_case:
            payload = {"case": case.case, "estimated_n_pages": case.n_pages,
                       **self._case_urls(case), **case.params}
        else:
            payload = {
                "case": case.case,
                "pages_url": case.pages_url,
                "estimated_n_pages": case.n_pages,
                "ckpt_urls": case.ckpt_urls,
                "resume_urls": case.resume_urls,
                **({"pages_parts": [{"url": p.get("url"),
                                     "frames": list(p.get("frames") or [])}
                                    for p in case.pages_parts]}
                   if case.pages_parts else {}),
                **case.params,
            }
        if self._push_append(payload):
            self._append_retry.pop(case.case, None)
            # Нова робота — нова мірка ціни оренди: простій до довіску й
            # підйом справи не є «машина подешевшала/подорожчала».
            self._rent_base = None
            self.state.note("append", f"{case.case}: {case.n_pages} стор. довісено на бокс"
                            + (f", бюджет +${add_usd:.2f} → ${self.plan.budget_usd:.2f}"
                               if add_usd else ""),
                            action="")
            self._say(f"[supervise] 🧊 довісок: {case.case} → бокс")
            return True
        # Справа лишається в плані: бокс її не взяв, але наглядач про неї
        # знає, і забір/звірка не пропустять її мовчки. Повтор — наступним тіком;
        # нотатка — лише на першу невдачу, а не на кожен тік.
        first = case.case not in self._append_retry
        self._append_retry[case.case] = (self._handle, case, delivered)
        if first:
            why = getattr(self, "_append_error", "")
            self.state.note("append_push_failed",
                            f"{case.case}: не дописав на бокс" + (f" — {why}" if why else ""),
                            action="повторю наступним тіком; справу видно в стані")
        return False

    def _retry_appended(self) -> None:
        """Повторити довіски, які цей самий бокс не взяв.

        Бокс змінився (переоренда) — повтор знімається: нова машина бере
        чергу з плану, а туди справу внесено ще до першої спроби. Транспорт
        довіска завжди збігається з транспортом заходу — інакше його не взяли б.
        """
        for name, (box, case, delivered) in list(self._append_retry.items()):
            if box is not self._handle:
                self._append_retry.pop(name, None)
                continue
            ok = self._send_appended(case, self._box_transport, delivered=delivered)
            self.state.save()
            if not ok:
                # У кінець переліку: справа, що падає зі своєї причини (архіву
                # вже немає на диску), інакше стояла б першою щотіку й не
                # пускала решту.
                entry = self._append_retry.pop(name, None)
                if entry is not None:
                    self._append_retry[name] = entry
                # 🔴 Бокс не відповідає — решту не пробувати в цьому ж тіку: кожна
                # спроба це SSH на 30 с (а для `box` ще й архів), і 21 справа
                # тримала б тік ~10 хв, поки правила смерті боксу мовчать.
                break

    def _deliver_appended(self, case: CasePlan) -> bool:
        """Привезти кадри довішеної справи на склад машини (транспорт `box`).

        Тим самим доставником, що й початкову чергу (`_deliverer`): HTTP у склад
        вісьмома потоками, якщо склад відповідає знадвору, інакше `scp`. Поки
        архів їде, тік наглядача стоїть — так само, як на першій доставці;
        раннер тим часом дочитує поточну справу, тож машина не простоює.

        Невдача лишає справу в плані й обліку без рядка на боксі: забір покаже
        її недочитаною, а не загубить.
        """
        from gpurunner.htr import box_transport as bt

        if self._handle is None:
            return False
        # Повтор (`_retry_appended`) не пише нотатку вдруге: перша вже в стані.
        quiet = case.case in self._append_retry
        try:
            client = self.backend._ssh(self._handle, timeout=30)
        except Exception as exc:
            if not quiet:
                self.state.note("append_push_failed", f"{case.case}: SSH — {exc!r}",
                                action="повторю наступним тіком; справу видно в стані")
            return False
        try:
            archives = case_archives(case)
            folders = sorted({posixpath.dirname(posixpath.join(bt.REMOTE_ROOT, rel))
                              for _, rel in archives})
            self._exec_on(client, "mkdir -p " + " ".join(shlex.quote(f) for f in folders))
            deliver = self._deliverer(getattr(self, "_origin_outside", ""),
                                      bt.endpoint_of(self.backend, self._handle),
                                      _staging_root() / "_known_hosts", client)
            t0, sent = time.time(), 0
            for local, rel in archives:
                sent += deliver(Path(local), rel, posixpath.join(bt.REMOTE_ROOT, rel))
            took = max(0.001, time.time() - t0)
            self.state.note("delivered",
                            f"довісок {case.case}: привезено {sent / 1e6:.0f} МБ "
                            f"за {took:.0f} с ({sent / 1e6 / took:.1f} МБ/с)")
            return True
        except Exception as exc:
            if not quiet:
                self.state.note("append_push_failed",
                                f"{case.case}: кадри не доїхали на склад машини — {exc}",
                                action="повторю наступним тіком; справа в стані "
                                       "недочитаною, доки не доїде")
            return False
        finally:
            with contextlib.suppress(Exception):
                client.close()

    def _push_append(self, payload: dict[str, Any]) -> bool:
        """Дописати один рядок у файл-довісок на боксі.

        `>>` з одного короткого рядка — атомарний дозапис; саме тому формат
        JSONL, а не спільний масив, який довелося б перечитувати-переписувати.
        """
        if self._handle is None:
            return False
        # 🔴 Рядок іде через stdin, а не аргументом команди. Аргументом
        # (`printf '%s\\n' '<JSON>'`) справа-пачка на 8 403 сторінки з
        # переліками кадрів у `pages_parts` не влізла в командний рядок, і
        # дозапис упав з `EOFError()` (відгук 21.11.2026). Команда тепер стала,
        # тож і ім'я справи з лапкою (`230-1-50'`) не стає частиною оболонки.
        # Спершу у тимчасовий файл, потім одним `cat >>`: обірваний stdin не
        # лишить у черзі боксу половини рядка.
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        script = (
            "mkdir -p /tmp/htrcase && t=$(mktemp /tmp/htrcase/.append.XXXXXX) && "
            "cat > \"$t\" && [ -s \"$t\" ] && cat \"$t\" >> /tmp/htrcase/_append.jsonl && "
            "rm -f \"$t\" && wc -l < /tmp/htrcase/_append.jsonl"
        )
        # Причину невдачі пише той, хто кличе (`_send_appended`), одним рядком
        # на справу: повтор на кожному тіку інакше сипав би `EOFError()` у стан.
        self._append_error = ""
        try:
            client = self.backend._ssh(self._handle, timeout=30)
        except Exception as exc:
            self._append_error = repr(exc)
            return False
        try:
            stdin, out, _ = client.exec_command(script, timeout=60)
            stdin.write(line.encode("utf-8"))
            stdin.flush()
            stdin.channel.shutdown_write()
            return bool(out.read().decode("utf-8", "replace").strip())
        except Exception as exc:
            self._append_error = repr(exc)
            return False
        finally:
            with contextlib.suppress(Exception):
                client.close()

    def _absorb_queue(self, progress: dict[str, Any] | None, why: str) -> None:
        self.state.why = why
        if progress:
            self._last_progress = progress
            # Фаза БОКСУ (`running` / `catchup` / `done` / `idle`) — те, що
            # агент хоче бачити; власні фази наглядача (`fetching`, `finished`)
            # вона не перебиває.
            box_phase = str(progress.get("phase") or "")
            if box_phase and self.state.phase not in ("fetching", "finished"):
                self.state.phase = box_phase
            # 🔴 Маніфест прогонів знав лише `queued` (оренда) і `cancelled`
            # (гасіння): `gpurunner status` показував «queued» живому боксу, що
            # пів години читав, а історія роботи не мала жодного `running`
            # (15.10.2026, 8a133851). Стан наглядача — своє; маніфест — для
            # людини й масових операцій, тож переходи дзеркалимо туди.
            h = self._handle
            if (box_phase in ("running", "catchup") and h is not None
                    and h.status == JobStatus.QUEUED):
                h.status = JobStatus.RUNNING
                with contextlib.suppress(Exception):
                    manifest.update(h)
            # 🎛 Що флот виміряв сам: коліно, темп на кожному рівні, пам'ять
            # шарда. Видно в `htr state --json` без читання логів боксу.
            if progress.get("regulator"):
                self.state.box = dict(self.state.box or {})
                self.state.box["fleet"] = progress["regulator"]
            # Спершу закриті томи, потім поточний: повтор проваленого тому
            # мусить повернути йому `running`, а не бути перебитим старим провалом.
            self._absorb_box_results(progress)
            cs_live = self._case_state_for(progress)
            if cs_live is not None:
                cs = cs_live
                cs.status = "running"
                cs.pages_done = int(progress.get("pages_done") or 0)
                cs.pages_failed = int(progress.get("pages_failed") or 0)
                cs.pages_per_hour = float(progress.get("pages_per_hour") or 0)
                cs.eta_sec = progress.get("eta_sec")
                _absorb_rate(cs, progress)
            self.state.shards = list(progress.get("shards") or [])
            self._watch_checkpoints(progress)
        self.state.budget = self._budget_view()
        self.state.save()

    def _absorb_box_results(self, progress: dict[str, Any]) -> None:
        """Томи, які бокс уже закрив: скільки текстів дав кожен і хто впав.

        🔴 irnbuv1 q23, 14.09.2026: 8 томів із 23 впали на боксі без жодного
        чекпоінта, а стан до самого забору показував їх `running` з нулем
        сторінок (або з «11 збоями», успадкованими від попереднього тому) —
        жоден приймач цього не бачив, доки бокс не згас.
        """
        for r in progress.get("results") or []:
            try:
                idx = int(r.get("index") or 0) - 1
            except (TypeError, ValueError):
                continue
            # Індекс — позиція в черзі ОРЕНДИ; ім'я справи — у тій самій черзі.
            name = str(r.get("case") or "") or (
                self._rent_queue[idx].case if 0 <= idx < len(self._rent_queue) else "")
            cs_found = next((c for c in self.state.cases if c.case == name), None)
            if cs_found is None:
                continue
            cs = cs_found
            if cs.status in ("done", "incomplete"):
                continue   # уже звірено забором — правда диска сильніша
            n_txt = int(r.get("n_pages_txt") or 0)
            if r.get("complete"):
                cs.status = "running"
                cs.pages_done = max(cs.pages_done, n_txt)
                cs.pages_failed = 0
                cs.detail = f"на боксі повна: {n_txt} текстів, чекає забору"
                continue
            attempt = int(r.get("attempt") or 1)
            err = short_error(str(r.get("error") or "неповна").splitlines()[0])
            cs.status = "failed"
            cs.pages_done = max(cs.pages_done, n_txt)
            cs.detail = f"на боксі впала (спроба {attempt}): {err}"
            key = (cs.case, attempt)
            if key in self._box_failures_seen:
                continue
            self._box_failures_seen.add(key)
            self.state.note(
                "case_failed", f"{cs.case}: {err}",
                action=("бокс повторить том у кінці черги" if r.get("retry_pending")
                        else "том лишиться непрочитаним — причина в `_runner.log` "
                             "першої справи черги"),
            )

    def _registry_consequence(self, machine_id: int | None,
                              outcome: str) -> tuple[str, Any]:
        """Що реєстр НАСПРАВДІ зробив із машиною — словами для інциденту.

        🔴 Текст мусить збігатися з тим, що сталося: `ssh_auth_denied` на машині
        з успіхами реєстр судить як транзієнт (попередження), а інцидент писав
        «у чорний список» (V100 33283, 14.09.2026).
        """
        if outcome in boxes.NEUTRAL:
            return "НЕ винна, у реєстр іде без бану", None
        try:
            verdict = boxes.verdicts().get(int(machine_id)) if machine_id is not None else None
        except Exception:
            verdict = None
        if verdict is None:
            return "у реєстр (вердикт не прочитався)", None
        if verdict.state == "banned":
            return f"у чорний список ({verdict.reason})", verdict
        return f"попередження, не бан ({verdict.reason})", verdict

    def _box_ckpt_dir(self) -> Path:
        """Куди вдома складаються чекпоінти, привезені з машини.

        🔴 Ключ — СПРАВА, а не сесія. Точка відновлення потрібна саме тоді,
        коли попередній захід не дожив: наглядача вбили, комп'ютер
        перезавантажили, процес упав. Сесія щоразу нова, тож тека, названа по
        ній, робила б привезені чекпоінти невидимими рівно для того заходу,
        який мав би ними скористатись, — і справа читалась би з нуля за повні
        гроші, хоч усе прочитане лежить на диску.
        """
        slug = _slug(self.plan.cases[0].case) if self.plan.cases else "case"
        return _staging_root() / "_boxckpt" / slug

    def sync_box_checkpoints(self) -> int:
        """Привезти з машини чекпоінти, яких удома ще немає. Скільки привезли.

        🔴 Це не оптимізація забору, а єдиний захист роботи при складі на самій
        машині: чекпоінт, який лежить на боксі, гине разом із боксом — на
        відміну від чекпоінта в бакеті. Тому кличеться періодично ПІД ЧАС
        роботи, а не в кінці, і будь-який збій тут — нотатка, а не зупинка:
        робота на машині від цього не постраждала.
        """
        if not self._box_transport or self._handle is None:
            return 0
        from gpurunner.htr import box_transport as bt

        dest = self._box_ckpt_dir()
        dest.mkdir(parents=True, exist_ok=True)
        # 🔴🔴 Склад знадвору відповідає — чекпоінти їдуть ним, а не `scp`.
        # 01.10.2026 на Windows-машині дослідника `scp.exe` падав на КОЖНОМУ
        # тіку всіх 13 боксів партії (`rc=255 Connection closed`), хоч доставка
        # тим самим складом ішла 6 МБ/с. Чекпоінтів удома не було, забір падав
        # у пофайловий SFTP, той висів до стелі фази 30 хв — і так на кожній
        # машині: $2.05 із $5.89 партії пішло на оренду ПІСЛЯ прочитаного.
        if getattr(self, "_origin_outside", ""):
            got = self._sync_box_checkpoints_http(self._origin_outside, dest)
            if got is not None:
                return got
        remote_tar = "/tmp/_ckpt_pull.tgz"
        local_tar = dest / "_pull.tgz"
        # 🔴 Везти лише НОВЕ. Чекпоінти накопичуються, і тар усієї теки щоп'ять
        # хвилин означає, що під кінець великої справи ті самі десятки
        # мегабайтів переїжджають додому знову й знову — а пакує їх машина, за
        # яку платять погодинно.
        home = {p.relative_to(dest).as_posix()
                for p in dest.rglob("ckpt_*.tgz")}
        try:
            ep = bt.endpoint_of(self.backend, self._handle)
            client = self.backend._ssh(self._handle, timeout=30)
            try:
                listing = self._exec_on(
                    client,
                    f"cd {bt.REMOTE_ROOT}/ckpt 2>/dev/null "
                    f"&& find . -name 'ckpt_*.tgz' -printf '%P\n' || true")
                fresh = sorted(set(listing.split()) - home)
                if not fresh:
                    return 0
                # Порожня тека чекпоінтів — штатний стан перших хвилин.
                quoted = " ".join(shlex.quote(name) for name in fresh)
                have = self._exec_on(
                    client,
                    f"cd {bt.REMOTE_ROOT}/ckpt && tar czf {remote_tar} {quoted} "
                    f"&& stat -c %s {remote_tar} || echo no")
            finally:
                client.close()
            said = str(have).strip().splitlines()[-1:] or [""]
            if not said[0].isdigit():
                return 0
            bt.pull(ep, remote_tar, local_tar,
                    timeout=self._transfer_ceiling(int(said[0])))
        except Exception as exc:
            self.state.note("box_ckpt_sync_failed", f"{type(exc).__name__}: {exc}",
                            action="робота на машині триває; повторимо наступним тіком")
            return 0
        import tarfile

        before = len(list(dest.rglob("ckpt_*.tgz")))
        try:
            with tarfile.open(local_tar) as tf:
                tf.extractall(dest, filter="data")
        except Exception as exc:
            self.state.note("box_ckpt_bad", f"{type(exc).__name__}: {exc}")
            return 0
        finally:
            local_tar.unlink(missing_ok=True)
        now = len(list(dest.rglob("ckpt_*.tgz")))
        if now > before:
            self._say(f"[supervise] чекпоінтів удома: {now} (+{now - before})")
        return max(0, now - before)

    def _sync_box_checkpoints_http(self, base: str, dest: Path) -> int | None:
        """Чекпоінти зі складу на машині — HTTP знадвору. Скільки привезли.

        `None` — склад цим шляхом не віддав (обрив, не той секрет, мовчить):
        викликач пробує `scp`. Кінець ряду (404) — штатний: чекпоінти
        нумеруються підряд, і перший відсутній означає, що далі їх немає.

        Файл стає на місце лише цілим і читабельним: склад кладе чекпоінт
        `.part` → `replace`, але обрив на НАШОМУ боці лишив би половину, і
        наступний тік вважав би її привезеною.
        """
        import tarfile
        import urllib.error

        from gpurunner.htr import box_transport as bt
        from gpurunner.htr.fetch_ckpt import fetch_url

        got = 0
        for case in self.plan.cases:
            prefix = case.ckpt_prefix or f"ckpt/{case.case}"
            for name in bt.ckpt_names(prefix, case.ckpt_slots or 60):
                # Удома розкладка та сама, що дає `scp` (відносно `<склад>/ckpt`):
                # її читає `_fetch_via_box` і рятунок.
                rel = name[len("ckpt/"):] if name.startswith("ckpt/") else name
                target = dest / rel
                if target.is_file():
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                part = target.with_name(target.name + ".part")
                try:
                    fetch_url(f"{base.rstrip('/')}/{name}", part, tries=2)
                    with tarfile.open(part) as tf:
                        tf.getmembers()
                except urllib.error.HTTPError as exc:
                    part.unlink(missing_ok=True)
                    if exc.code == 404:
                        break
                    self.state.note("box_ckpt_http_failed", f"{name}: HTTP {exc.code}",
                                    action="пробую scp")
                    return None
                except Exception as exc:
                    part.unlink(missing_ok=True)
                    self.state.note("box_ckpt_http_failed",
                                    f"{name}: {type(exc).__name__}: {exc}",
                                    action="пробую scp")
                    return None
                part.replace(target)
                got += 1
        if got:
            now = len(list(dest.rglob("ckpt_*.tgz")))
            self._say(f"[supervise] чекпоінтів удома: {now} (+{got}, склад HTTP)")
        return got

    def _fetch_from_store(self, staging: Path) -> bool:
        """Зібрати вивід із чекпоінтів — звідки б вони не лежали. True — щось є.

        Бакет і склад на машині відрізняються лише способом дістати той самий
        тарбол: presigned-посиланням чи `scp`. До петлі машини локальний `curl`
        не достукається, тому вибір робиться тут, а не в самому заборі.
        """
        return (self._fetch_via_box(staging) if self._box_transport
                else self._fetch_via_r2(staging))

    def _fetch_via_box(self, staging: Path) -> bool:
        """Зібрати вивід із чекпоінтів, привезених з машини. True — щось є.

        Та сама процедура, що й для бакета: чекпоінти інкрементальні, тож
        розпаковуються ПО ПОРЯДКУ з перезаписом — кожен наступний несе нові й
        дорослі файли.
        """
        import tarfile

        self.sync_box_checkpoints()
        home = self._box_ckpt_dir()
        if not home.is_dir():
            return False
        pulled = 0
        for case in self.plan.cases:
            slug = _slug(case.case)
            balls = sorted(home.rglob(f"{slug}/**/ckpt_*.tgz"))
            if not balls:
                continue
            dest = staging / slug
            dest.mkdir(parents=True, exist_ok=True)
            for ball in balls:
                try:
                    with tarfile.open(ball) as tf:
                        tf.extractall(dest, filter="data")
                    pulled += 1
                except Exception as exc:
                    self.state.note("box_ckpt_bad", f"{ball.name}: {exc!r}")
        if pulled:
            self.state.note("fetched_via_box",
                            f"результат зібрано з {pulled} чекпоінт-архівів, "
                            f"привезених із машини")
        return bool(pulled)

    def _fetch_via_r2(self, staging: Path) -> bool:
        """Зібрати вивід із чекпоінтів у R2. True — щось таки забрали.

        Чекпоінти інкрементальні, тож розпаковувати треба ПО ПОРЯДКУ з
        перезаписом: кожен наступний несе нові й дорослі файли. Це та сама
        процедура, якою 2026-08-12 вручну відновили дві справи (788+788 і
        351+351 файлів) після того, як бокс уже було знищено.

        Помилка тут не фатальна: не вийшло — лишається штатний SFTP.
        """
        import subprocess
        import tarfile
        from concurrent.futures import ThreadPoolExecutor

        def one(k: int, case: Any) -> tuple[int, list[str]]:
            # Чекпоінти справи — ПО ПОРЯДКУ (кожен наступний дописує попередній);
            # самі справи незалежні: кожна у свою теку, свій тимчасовий файл.
            urls = list(case.resume_urls or [])
            if not urls:
                return 0, []
            dest = staging / _slug(case.case)
            dest.mkdir(parents=True, exist_ok=True)
            tmp = staging / f"_r2_{k}_{_slug(case.case)}.tgz"
            got, bad = 0, []
            for i, url in enumerate(urls, 1):
                rc = subprocess.call(
                    ["curl", "-fsSL", "--max-time", "300", "-o", str(tmp), url],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                if rc != 0:
                    # 404 = такого чекпоінта ще немає; далі їх теж не буде.
                    break
                try:
                    with tarfile.open(tmp) as tf:
                        tf.extractall(dest, filter="data")
                    got += 1
                except Exception as exc:
                    bad.append(f"{case.case} №{i}: {exc!r}")
                finally:
                    tmp.unlink(missing_ok=True)
            return got, bad

        # 🔴 Справи — паралельно. Послідовний забір платив два обороти до R2 на
        # справу: на черзі з 1 789 газетних номерів це година, а не хвилини.
        cases = list(self.plan.cases)
        with ThreadPoolExecutor(max_workers=max(1, min(FETCH_PARALLEL, len(cases)))) as pool:
            results = list(pool.map(one, range(len(cases)), cases))
        pulled = 0
        for got, bad in results:
            pulled += got
            for line in bad:
                self.state.note("r2_ckpt_bad", line, action="цей архів пропущено")
        if pulled:
            self.state.note(
                "fetched_via_r2",
                f"результат зібрано з {pulled} чекпоінт-архівів у R2 замість "
                f"пофайлового SFTP",
                action="службові файли теж їдуть архівом, SFTP не задіяний",
            )
        return pulled > 0

    #: Три файли боксу, спільні для всієї черги: лог раннера, стан, прогрес.
    #: Лежать у КОРЕНІ стейджингу — саме звідти їх бере розкладка.
    _SERVICE_ROOT_FILES = ("_runner.log", "_status.json", "_progress.json", "_telemetry.jsonl")

    def _fetch_service_bundles(self, staging: Path) -> list[Path]:
        """Службові файли — одним архівом на справу, тим самим шляхом, що й текст.

        🔴🔴 Чому не SFTP. Тіло результату приїжджає зі сховища одним об'єктом,
        і доти лишався «дотяг службового»: `listdir` на КОЖНУ справу черги плюс
        `get` на КОЖЕН лог шарда. На 236 справах це ~2600 обертів через океан —
        забір висів понад 30 хвилин, з'їв усю стелю фази й лишив 237 справ без
        вердикту, хоч текст уже лежав удома. Заміри одного плеча на
        орендованому боксі (`box_transport.py`): SFTP paramiko 0.48 МБ/с проти
        20.07 у HTTP, тобто в 42 рази. За 99 заходів SFTP не дав повноти НІ
        РАЗУ самостійно і п'ять разів зіпсував вердикт уже привезеному тексту.

        Best-effort за побудовою: це діагностика. Чого немає — того немає, і
        жодна справа через це не міняє вердикту.
        """
        import subprocess
        from concurrent.futures import ThreadPoolExecutor

        if self._box_transport:
            return self._pull_box_service(staging)
        got: list[Path] = []
        staging.mkdir(parents=True, exist_ok=True)

        def pull(k: int, case: Any) -> Path | None:
            url = case.service_url
            if not url:
                return None
            tmp = staging / f"_svc_{k}_{_slug(case.case)}.tgz"
            rc = subprocess.call(
                ["curl", "-fsSL", "--max-time", "120", "-o", str(tmp), url],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if rc != 0:
                # 404 = раннер до цієї справи не дійшов або нічого не записав.
                tmp.unlink(missing_ok=True)
                return None
            return tmp

        # Качається паралельно, а розпаковується ПО ПОРЯДКУ плану: спільні файли
        # боксу переносяться в корінь із перезаписом, і найповніший знімок лога
        # — той, що від найпізнішої справи (`_unpack_service`).
        cases = list(self.plan.cases)
        with ThreadPoolExecutor(max_workers=max(1, min(FETCH_PARALLEL, len(cases)))) as pool:
            balls = list(pool.map(pull, range(len(cases)), cases))
        for case, ball in zip(cases, balls, strict=True):
            if ball is not None:
                got += self._unpack_service(ball, staging, _slug(case.case))
        if got:
            self.state.note("service_fetched",
                            f"службові файли: {len(got)} з архівів сховища "
                            f"(без пофайлового SFTP)")
        return got

    def _unpack_service(self, ball: Path, staging: Path, slug: str) -> list[Path]:
        """Розпакувати службовий архів справи. Порожній список — не вийшло."""
        import tarfile

        dest = staging / slug
        dest.mkdir(parents=True, exist_ok=True)
        try:
            with tarfile.open(ball) as tf:
                tf.extractall(dest, filter="data")
        except Exception as exc:
            self.state.note("service_bundle_bad", f"{slug}: {exc!r}",
                            action="діагностика цієї справи лишиться на боксі")
            return []
        finally:
            ball.unlink(missing_ok=True)
        got: list[Path] = []
        # 🔴 Три файли боксу СПІЛЬНІ для всієї черги, і чим пізніша справа, тим
        # повніший її знімок лога. Тому переносимо в корінь із перезаписом:
        # останній привезений і є найповніший.
        for name in self._SERVICE_ROOT_FILES:
            src = dest / name
            if src.is_file():
                shutil.move(str(src), str(staging / name))
                got.append(staging / name)
        logs = dest / "logs"
        if logs.is_dir():
            got += sorted(logs.glob("*.log"))
        return got

    def _pull_box_service(self, staging: Path) -> list[Path]:
        """Те саме зі складу на машині: ОДИН tar і ОДНЕ з'єднання.

        Склад відповідає знадвору — архіви їдуть HTTP, як і чекпоінти. Ні —
        везе `scp`, двома викликами на всю чергу замість двох на кожну справу.
        """
        if self._handle is None:
            return []
        from gpurunner.htr import box_transport as bt

        staging.mkdir(parents=True, exist_ok=True)
        if getattr(self, "_origin_outside", ""):
            got_http = self._pull_box_service_http(self._origin_outside, staging)
            if got_http is not None:
                return got_http
        ball = staging / "_service_pull.tgz"
        try:
            client = self.backend._ssh(self._handle, timeout=30)
            try:
                said = self._exec_on(
                    client,
                    f"cd {bt.REMOTE_ROOT}/{bt.SERVICE_DIR} 2>/dev/null "
                    f"&& tar czf /tmp/_svc_pull.tgz . && echo yes || echo no")
            finally:
                client.close()
            if "yes" not in str(said):
                return []
            bt.pull(bt.endpoint_of(self.backend, self._handle),
                    "/tmp/_svc_pull.tgz", ball,
                    known_hosts=_staging_root() / "_known_hosts")
        except Exception as exc:
            self.state.note("service_pull_failed", f"{type(exc).__name__}: {exc}",
                            action="діагностика лишиться на боксі")
            return []
        # У складі архіви лежать пласко (`<справа>.tgz`), тож розкладаємо їх
        # кожен у свою теку — так само, як приїхали б із бакета.
        import tarfile

        tray = staging / "_service"
        try:
            with tarfile.open(ball) as tf:
                tf.extractall(tray, filter="data")
        except Exception as exc:
            self.state.note("service_bundle_bad", f"склад: {exc!r}")
            return []
        finally:
            ball.unlink(missing_ok=True)
        got: list[Path] = []
        for item in sorted(tray.glob("*.tgz")):
            got += self._unpack_service(item, staging, _slug(item.stem))
        shutil.rmtree(tray, ignore_errors=True)
        if got:
            self.state.note("service_fetched",
                            f"службові файли: {len(got)} одним архівом зі складу")
        return got

    def _pull_box_service_http(self, base: str, staging: Path) -> list[Path] | None:
        """Службові архіви зі складу знадвору. `None` — цим шляхом не вийшло."""
        import urllib.error

        from gpurunner.htr import box_transport as bt
        from gpurunner.htr.fetch_ckpt import fetch_url

        tray = staging / "_service"
        tray.mkdir(parents=True, exist_ok=True)
        got: list[Path] = []
        try:
            for case in self.plan.cases:
                slug = _slug(case.case)
                ball = tray / f"{slug}.tgz"
                try:
                    fetch_url(f"{base.rstrip('/')}/{bt.SERVICE_DIR}/{slug}.tgz",
                              ball, tries=2)
                except urllib.error.HTTPError as exc:
                    ball.unlink(missing_ok=True)
                    if exc.code == 404:
                        continue   # справа не дійшла до службового архіву
                    raise
                got += self._unpack_service(ball, staging, slug)
        except Exception as exc:
            self.state.note("service_http_failed", f"{type(exc).__name__}: {exc}",
                            action="пробую scp")
            return None
        finally:
            shutil.rmtree(tray, ignore_errors=True)
        if got:
            self.state.note("service_fetched",
                            f"службові файли: {len(got)} зі складу HTTP")
        return got

    def _watch_checkpoints(self, progress: dict[str, Any]) -> None:
        """Помітити, що точок відновлення НЕМАЄ, поки це ще можна виправити.

        🔴 Вичерпані або протерміновані presigned-посилання лишали слід лише в
        лозі на боксі — у який агент за контрактом не дивиться. Захід міг
        годинами їхати без жодної точки відновлення й дізнатись про це аж тоді,
        коли бокс помер і рятувати виявилось нічого.
        """
        ck = progress.get("ckpt") or {}
        if not ck or self._ckpt_warned:
            return
        # 🔴 Лічильник `ok` живе ПОСПРАВНО: раннер створює його заново на кожну
        # справу черги. Міряти від ОРЕНДИ означало гарантовану хибну тривогу
        # на другій же справі: до її початку від оренди вже минуло більш як
        # пів години, а свіжий лічильник — нуль. Виміряно 2026-08-12: тривога
        # спрацювала при цілком робочих чекпоінтах (п'ять справ уже закрито,
        # 236 resume-посилань на кожну справу в плані). Тому пам'ятаємо, що
        # хоч ОДИН чекпоінт у цьому заході вдався, і на другій справі мовчимо.
        if ck.get("ok"):
            self._ckpt_seen_ok = True
        if ck.get("last_ok"):
            self._ckpt_seen_ok = True
        stuck = bool(ck.get("exhausted"))
        dry = (not self._ckpt_seen_ok
               and (time.monotonic() - cast(float, self._rented_at)) > 1800)
        if stuck or dry:
            self._ckpt_warned = True
            self.state.note(
                "no_recovery_point",
                "чекпоінти не пишуться (посилання вичерпані або протухли)"
                if stuck else "за 30+ хв від оренди не залито ЖОДНОГО чекпоінта",
                action="робота НЕ переживе смерті боксу — при обриві все з нуля",
            )

    def _fetch_queue(self, *, best_effort: bool = False, record: bool = True,
                     flush: bool = True) -> None:
        """Забрати ВСЕ одним заходом і розкласти по справах.

        `record=False` — проміжний забір із теплого бокса: результат на диску,
        а рядок реєстру лишається фінальному забору.

        Раннер кладе кожну справу у власну підтеку `/kaggle/working/<slug>/`,
        тож забір один, а звірка — окрема на кожну.
        """
        if best_effort:
            # 🔴 Аварійний забір іде ПІСЛЯ смерті, повільності чи ціни боксу — і
            # записати тут `ok` означало б погасити в реєстрі щойно зафіксований
            # вирок: 23.09.2026 «помер під навантаженням» машини 42769 закрився
            # «успіхом» цього ж забору, і її взяли знову за п'ять хвилин.
            record = False
        if self._handle is None:
            return
        staging = _staging_root() / f"_queue_{self.state.session}"
        self.state.phase = "fetching"
        self.state.save()
        #: Причина падіння забору, якщо воно було. Вирок справам ставить звірка
        #: по диску, а це — лише пояснення для тих, кого вона не підтвердила.
        fetch_error = ""
        # 🔴🔴 СПЕРШУ R2, і лише потім SFTP. Вузьке місце забору — не смуга,
        # а КРУГОВІ ОБЕРТИ: `_download_tree` тягне пофайлово, а одна справа це
        # 2379 файлів на 30 МБ (тексти + рамки рядків + голос). На черзі з
        # восьми це ~13 тисяч файлів: при 50-100 мс на обмін через океан лише
        # оберти дають 11-22 хвилини, скільки б не було мегабайтів. Ті самі
        # 150 МБ одним об'єктом із R2 їдуть секунди — CDN, egress безкоштовний.
        # Заміряно 2026-08-12: «на диску нуль за 15 хвилин фази fetching»,
        # тоді як ручний забір через R2 дав 62 МБ за секунди.
        # `flush=False` — коли відомо, що заливка з машини не йде (`drain_stalled`):
        # прохання «залий зараз» тоді лише чекає свого тайм-ауту (15.10.2026:
        # 2 хв 10 с), а нестачу однаково добирає `_top_up_from_box`.
        if self._queue_home_since_idle():
            # 🔴 Теплий бокс: чергу вже забрано в `idle` і звірено по диску, а
            # `r2_cleanup` після тієї звірки зніс чекпоінти з бакета. Повторний
            # забір із R2 не знаходив нічого й ішов пофайловим SFTP до стелі
            # фази: 26–27.11.2026 44 партії обходів із 108 так простояли по 30 хв
            # оплаченої оренди (≈$6,5 з $32). Текст удома — лишається діагностика
            # архівами; справу, яку звірка нижче не підтвердить, добере
            # `_top_up_from_box` з живої ще машини.
            self.state.note("fetch_already_home",
                            "черга забрана в теплому очікуванні, нового не довішено",
                            action="беру лише службові архіви, без повторного забору")
            got_r2 = True
        else:
            if flush:
                self._flush_checkpoints()
            got_r2 = self._fetch_from_store(staging)
            done = sum(1 for c in self.state.cases if c.complete)
            if not got_r2 and self._fetched_idle and done:
                # 🔴 Те саме, але частково: теплий забір звірив не всі справи (або
                # після нього довісили), а сховище для решти не дало нічого. Повний
                # обхід теки по SFTP тягнув би й удома звірені справи — ті самі
                # 30 хв стелі. Неповні беруться прицільно: ключі R2
                # (`_fill_from_store_keys`), далі дельтою з машини лише ці справи
                # (`_top_up_from_box`).
                lacking = len(self.state.cases) - done
                self.state.note("fetch_partly_home",
                                f"{done} справ уже вдома з теплого забору, {lacking} неповних, "
                                f"у сховищі для них нічого",
                                action="без повного SFTP: неповні — прицільно з машини")
                got_r2 = True
        try:
            # 🔴 Стеля на фазу цілком. Таймаут сокета ловить мертвий обмін, але
            # не ловить «живий, проте нескінченний» забір: 13 тисяч дрібних
            # файлів через океан можуть тягтися годинами, а лічильник оренди
            # цокає. Понад стелею вважаємо, що дотягувати нічого: те, що вже
            # приїхало (а головне — R2), лишається, решту добере `fetch-ckpt`.
            handle = self._handle   # звужений тип: вище вже перевірено на None
            if got_r2:
                # 🔴 Текст уже вдома, лишилась діагностика — і вона їде тим
                # самим шляхом, одним архівом на справу. SFTP тут більше немає
                # взагалі: саме «дотяг службового» пофайлово вішав забір на
                # 30+ хвилин при цілому результаті (23.09.2026).
                what = "забір службових архівів"

                def fetch() -> Any:
                    return self._fetch_service_bundles(staging)
            elif self._sftp_timed_out:
                # 🔴 Обхід уже раз упорався в стелю фази на ЦІЙ машині. Другий
                # (рятунок після збою) — ще 30 хв оренди на тому самому каналі:
                # 01.10.2026 так п'ять заходів партії платили 61 хв замість 30.
                raise BackendError("забір по SFTP уже раз не вклався в стелю на "
                                   "цій машині — вдруге не пробую")
            else:
                # Сховище не дало нічого — лишається повний обхід теки по SFTP.
                # Це шлях аварії, а не робочий: за 99 заходів сюди доходило 8.
                what = "забір по SFTP"

                def fetch() -> Any:
                    return self.backend.fetch_outputs(handle, staging)
            self._with_deadline(fetch, seconds=self._fetch_ceiling(FETCH_PHASE_MAX_SEC), what=what)
        except BackendError as e:
            first = str(e).splitlines()[0]
            self.state.note("fetch_failed", first)
            if not net.reachable():
                self._net_outage_seen = True
            # 🔴 Тут стояв голий `return` — і це був найгірший баг усього
            # наглядача. Справи лишались у статусі `running`, `_settle`
            # рахує лише `done/incomplete/failed`, порожні списки падали в
            # гілку `else` → вердикт **ok**, код виходу 0,
            # `human_action_required: false`. А бокс уже знищено. Тобто при
            # НУЛІ забраних сторінок агент, який за контрактом читає лише
            # цей JSON, звітував людині успіх.
            #
            # 🔴🔴 Лікування було надмірне: усі справи ставились `failed` і
            # виконання поверталось ДО розкладання. А коли текст уже приїхав
            # із R2, на диску лежать ПОВНІ справи — і вердикт однаково казав
            # «результат не забрано з боксу». Заміряно 23.09.2026 на черзі з
            # 237 справ: 5115/5115 сторінок на диску (перевірено вибіркою по
            # всій черзі), усі 237 позначені `failed`. Ціна: реєстр вважає їх
            # непрочитаними, і наступний захід платить за ту саму роботу
            # вдруге — при $0.233 за тисячу це $1.19 на рівному місці.
            #
            # Тому рішення ухвалює ЗВІРКА ПО ДИСКУ, як і в успішному заборі:
            # розкладаємо те, що вже є, і `failed` дістають лише ті справи,
            # які диск НЕ підтвердив. Порожній забір так само дає `failed` —
            # бо `verify_case` на порожній теці повного не покаже.
            fetch_error = first
            if best_effort:
                # 🔴 Тут стояв `return` ДО розкладання: на зупинці за грошима чи
                # ціною збій службового архіву лишав у стейджингу все, що вже
                # приїхало з R2, і на диск не лягала жодна справа — 284 номери
                # газети довелось добирати `fetch-ckpt` руками (16.10.2026).
                # Розкладаємо прочитане; вирок і хвіст — справа викликача.
                for case, cs in zip(self.plan.cases, self.state.cases, strict=False):
                    self._place_case(case, cs, staging)
                self._fill_from_store_keys()
                return
        for case, cs in zip(self.plan.cases, self.state.cases, strict=False):
            self._place_case(case, cs, staging)
        self._fill_from_store_keys()
        if got_r2 and not fetch_error:
            self._top_up_from_box(staging)
        if fetch_error:
            # Забір упав — але вирок уже поставила звірка. Неповним дописуємо
            # ПРИЧИНУ (щоб було видно, чому бракує), повним не чіпаємо нічого.
            for cs in self.state.cases:
                if not cs.complete:
                    cs.status = "failed"
                    cs.detail = (f"результат не забрано з боксу: {fetch_error}"
                                 + (f"; {cs.detail}" if cs.detail else ""))
            self.state.save()
        self._fetch_queue_tail(staging, record=record, fetch_error=fetch_error)

    def _flush_checkpoints(self) -> None:
        """Перед забором — попросити раннер залити чекпоінт ЗАРАЗ.

        Тоді в сховищі є все прочитане, і забір бере його HTTP, а не тримає
        машину, що тарифікується, на пофайловому SFTP. Не вийшло — лишається
        добір дельтою з машини (`_top_up_from_box`).
        """
        ask = getattr(self.backend, "request_checkpoint", None)
        if ask is None or self._handle is None or self._box_transport:
            return
        try:
            got = ask(self._handle)
        except Exception as exc:
            got = f"error: {type(exc).__name__}: {exc}"
        if got == "done":
            self._say("[supervise] раннер залив останній чекпоінт на прохання — забираю зі сховища")
        elif got != "no_runner":
            self.state.note("ckpt_flush_failed", str(got)[:200],
                            action="чого бракуватиме в сховищі, доберу з машини")

    def _fill_from_store_keys(self) -> None:
        """Неповні після розкладки справи — добрати з чекпоінтів R2 за КЛЮЧАМИ.

        `_fetch_via_r2` бере лише presigned `resume_urls` плану: протухлі
        посилання (захід довший за їхній строк) чи довісок без них дають 403 —
        і справа, прочитана на боксі, лишається поза диском. 16.10.2026 так
        лягли 284 номери газети, і їх довелось забирати `fetch-ckpt` руками.
        Тут те саме, що робить `fetch-ckpt`: ключі зі сховища (`r2.ls`),
        свіжі посилання, звірка по диску. Під стелею фази забору.
        """
        if self._box_transport:
            return
        todo = [(c, cs) for c, cs in zip(self.plan.cases, self.state.cases, strict=False)
                if not cs.complete and bool(c.ckpt_prefix)]
        if not todo:
            return
        try:
            from gpurunner.htr import fetch_ckpt
            from gpurunner.htr import r2 as r2_mod
            if not r2_mod.configured():
                return
            s3 = r2_mod.client(pool=16)
        except Exception as exc:
            self.state.note("store_fill_failed", f"{type(exc).__name__}: {exc}"[:200])
            return

        def one(pair: tuple[Any, Any]) -> tuple[Any, Any, dict[str, Any]]:
            case, cs = pair
            rec = {"case": case.case, "out_dir": str(self._out_dir_for(case)),
                   "n_pages": case.n_pages, "ckpt_prefix": case.ckpt_prefix,
                   "case_key": case.case_key,
                   "case_dir": getattr(case, "local_dir", "") or ""}
            try:
                return case, cs, fetch_ckpt.fetch_case(rec, s3=s3, log=lambda _l: None)
            except Exception as exc:
                return case, cs, {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        def run() -> int:
            # 🔴 Демонські потоки, а не ThreadPoolExecutor: його робітники не
            # демонські, і забір, що не вклався в дедлайн, тримав би
            # інтерпретатор при виході (той самий клас зависань, що aiosqlite).
            import queue as queue_mod
            import threading

            jobs: queue_mod.Queue[tuple[Any, Any]] = queue_mod.Queue()
            for pair in todo:
                jobs.put(pair)
            results: list[tuple[Any, Any, dict[str, Any]]] = []
            lock = threading.Lock()

            def worker() -> None:
                while True:
                    try:
                        pair = jobs.get_nowait()
                    except queue_mod.Empty:
                        return
                    got = one(pair)
                    with lock:
                        results.append(got)

            threads = [threading.Thread(target=worker, daemon=True)
                       for _ in range(min(8, len(todo)))]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            filled = 0
            for case, cs, res in results:
                if not res.get("ckpt"):
                    continue
                out_dir = self._out_dir_for(case)
                completeness = verify_case(out_dir, expected_hint=case.n_pages,
                                           model=plan_knob_str(self.plan, "model"))
                cs.out_dir = str(out_dir)
                cs.complete = completeness.complete
                cs.missing = completeness.missing[:20]
                cs.missing_count = completeness.missing_count
                cs.detail = completeness.detail
                cs.status = "done" if completeness.complete else "incomplete"
                absorb_meta_rate(cs, out_dir, self._first_rent_wall)
                filled += int(completeness.complete)
            return filled

        try:
            filled = self._with_deadline(run, seconds=self._fetch_ceiling(FETCH_PHASE_MAX_SEC),
                                         what="добір із чекпоінтів сховища")
        except BackendError as exc:
            self.state.note("store_fill_failed", str(exc).splitlines()[0][:200],
                            action="решту добере `gpurunner htr fetch-ckpt --plan`")
            return
        if filled:
            self.state.note("store_filled",
                            f"{filled} справ добрано з чекпоінтів сховища за ключами",
                            action="")
        self.state.save()

    def _top_up_from_box(self, staging: Path) -> None:
        """Дотягнути з машини справи, яких сховище не дало повністю.

        🔴🔴 Доти «сховище дало хоч щось» означало «текст удома», і SFTP не
        торкався машини взагалі. 23.09.2026 книга ЦДІАК spr-68: у сховищі 16
        чекпоінтів на 719 сторінок із 1 308 (слоти вичерпались), решта лежала
        на диску живої машини — її знищили за шість секунд після забору, і 589
        прочитаних сторінок пропали. Машина ще жива саме тут, тож неповне
        добирається з неї: лише названі справи, не вся тека.
        """
        lacking = [(case, cs) for case, cs in zip(self.plan.cases, self.state.cases,
                                                  strict=False) if not cs.complete]
        if not lacking or self._handle is None:
            return
        # 🔴 Лише справи, до яких бокс ДІЙШОВ. Після зупинки за грошима чи ціною
        # неповні — це переважно ще не почата черга: 16.10.2026 «бракує 926
        # сторінок» дало по SSH-обміну на кожен із сотень непрочитаних номерів,
        # і фаза `fetching` стояла, поки бокс тарифікувався. Бокс тримає
        # відкритими не більше `PIPELINE_OPEN_MAX` (32) справ, тож за
        # «закрито + 40» у черзі цієї оренди на машині нічого немає.
        results = (self._last_progress or {}).get("results")
        if isinstance(results, list) and len(self.plan.cases) > 1:
            order = {c.case: i for i, c in enumerate(self._rent_queue or self.plan.cases)}
            horizon = len(results) + 40
            begun = [(c, cs) for c, cs in lacking if order.get(c.case, horizon) < horizon]
            if len(begun) < len(lacking):
                self._say(f"[supervise] дотяг із машини: {len(begun)} розпочатих справ, "
                          f"{len(lacking) - len(begun)} бокс не починав — їх не тягну")
            lacking = begun
            if not lacking:
                return
        short = sum(int(cs.missing_count or 0) for _, cs in lacking)
        self.state.note(
            "store_short",
            f"у сховищі неповно: {len(lacking)} справ, бракує {short} сторінок",
            action="дотягую ці справи з машини, перш ніж її гасити")
        handle = self._handle
        top = staging / "_top_up"
        import inspect

        # Однокейсовий раннер кладе справу просто в корінь робочої теки, а
        # бекенд без вибіркового забору вміє лише всю теку.
        selective = (len(self.plan.cases) > 1 and "only" in
                     inspect.signature(self.backend.fetch_outputs).parameters)
        slugs = [_slug(case.case) for case, _ in lacking] if selective else []

        # Дельтою, коли бекенд уміє: список файлів справи на машині — один
        # обмін, забір відсутнього вдома — один архів. Пофайловий SFTP через
        # океан тягнув тисячі файлів, більшість яких уже приїхала зі сховища.
        # 🔴 І для заходу з ОДНІЄЇ справи, якщо її тека на машині є: наглядач
        # віддає справи чергою, тож тека `<working>/<справа>` існує й тоді.
        # Доти одна справа йшла повним обходом теки — 30.09.2026 spr-8676
        # тягнула пофайлово 563 клейми шардів по ~2.5 с за 35 бракуючих
        # сторінок, поки наглядач не впав.
        can_delta = (hasattr(self.backend, "case_files")
                     and hasattr(self.backend, "fetch_case_files"))
        # Архів догону HTTP — лише бекенду, що вміє його так везти.
        delta_http = can_delta and "get_url" in inspect.signature(
            self.backend.fetch_case_files).parameters

        def fetch() -> Any:
            if can_delta:
                listed = {_slug(case.case): self.backend.case_files(handle, _slug(case.case))
                          for case, _ in lacking}
                # 🔴 Справи, якої на машині немає, машина ще не читала — тягти
                # нічого. Доти одна така справа скидала весь дотяг на повний
                # пофайловий обхід теки: 01.10.2026 обидва згортання партій
                # ЦДІАК на прохання висіли на ньому, поки машина тарифікувалась
                # (16 справ черги, з них читались дві).
                # Повний обхід лишається лише однокейсовому заходу без теки
                # справи — старий раннер кладе справу в корінь.
                if any(listed.values()) or len(self.plan.cases) > 1:
                    got = 0
                    for case, _ in lacking:
                        if not listed[_slug(case.case)]:
                            continue
                        slug = _slug(case.case)
                        out_dir = self._out_dir_for(case)
                        need = [rel for rel, size in listed[slug].items()
                                if not _have_file(out_dir, rel, size,
                                                  flatten=case.flatten_out)]
                        http, key = (self._delta_http(slug) if delta_http
                                     else ({}, ""))
                        try:
                            got += self.backend.fetch_case_files(
                                handle, slug, need, top / slug, **http)
                        finally:
                            self._drop_delta(key)
                        via = getattr(self.backend, "last_delta_via", "")
                        if via:
                            self._say(f"[supervise] {slug}: дотяг {len(need)} файлів "
                                      f"архівом — {via.upper()}")
                    return got
            if slugs:
                return self.backend.fetch_outputs(handle, top, only=slugs)
            return self.backend.fetch_outputs(handle, top)
        try:
            self._with_deadline(fetch, seconds=self._fetch_ceiling(FETCH_PHASE_MAX_SEC),
                                what="дотяг неповних справ з машини")
        except (BackendError, OSError) as e:
            self.state.note("top_up_failed", str(e).splitlines()[0],
                            action="неповне лишається неповним — догін дочитає")
            return
        for name in self._SERVICE_ROOT_FILES:
            if (top / name).is_file() and not (staging / name).is_file():
                shutil.move(str(top / name), str(staging / name))
        for case, cs in lacking:
            self._place_case(case, cs, top)
        still = sum(1 for _, cs in lacking if not cs.complete)
        self._say(f"[supervise] дотяг з машини: {len(lacking) - still}/{len(lacking)} "
                  f"справ тепер повні")
        self.state.save()

    def _delta_http(self, slug: str) -> tuple[dict[str, str], str]:
        """Куди машині класти архів догону і звідки його брати додому — HTTP.

        Склад на машині (`--transport box`) віддає файли під своїм коренем, тож
        архів кладеться туди. Інакше — бакет: машина кладе за presigned PUT
        (ключів сховища на ній немає), дім бере за presigned GET. Порожньо —
        HTTP-точки немає, бекенд везе архів SFTP, як доти. Другий елемент —
        ключ у бакеті, який треба прибрати після забору ("" — нічого).
        """
        from gpurunner.htr import box_transport as bt

        rel = f"delta/{self.state.session}/{slug}.tgz"
        if self._box_transport:
            base = getattr(self, "_origin_outside", "")
            if not base:
                return {}, ""
            return {"serve_at": posixpath.join(bt.REMOTE_ROOT, rel),
                    "get_url": f"{base.rstrip('/')}/{rel}"}, ""
        from gpurunner.htr import r2

        if not r2.configured():
            return {}, ""
        try:
            return ({"put_url": r2.put_url(rel, hours=2),
                     "get_url": r2.get_url(rel, hours=2)}, rel)
        except Exception:
            return {}, ""

    def _drop_delta(self, key: str) -> None:
        """Прибрати архів догону з бакета: він потрібен рівно на один забір."""
        if not key:
            return
        from gpurunner.htr import r2

        with contextlib.suppress(Exception):
            r2.client().delete_object(Bucket=r2.bucket_name(), Key=key)

    def _place_case(self, case: Any, cs: Any, staging: Path) -> None:
        """Розкласти справу зі стейджингу в її теку й поставити вирок звіркою."""
        src = staging / _slug(case.case)
        if not src.is_dir() and len(self.plan.cases) == 1:
            # Однокейсовий раннер (старіший або ручний запуск) кладе все
            # просто в /kaggle/working, без підтеки на справу.
            src = staging
        out_dir = self._out_dir_for(case)
        self._say(f"[supervise] {case.case} → {out_dir}")
        if src.is_dir():
            out_dir.mkdir(parents=True, exist_ok=True)
            _retire_foreign_model(out_dir, src, self._say)
            # 🔴 Було `for item in src.iterdir()` — тобто звірка на рівні
            # ТЕК. Аварійний забір (`best_effort`) уже створив `out/`, і
            # після переоренди фінальний забір бачив наявну теку й мовчки
            # пропускав УСІ дороблені сторінки разом зі свіжим підсумком:
            # друга оренда оплачена, робота зроблена, результат втрачено, а
            # звіт цитував старий підсумок і звинувачував аркуші.
            for item in sorted(src.rglob("*")):
                if item.is_dir():
                    continue
                if "_claims" in item.relative_to(src).parts:
                    # Замки шардів раннера: на машині вони координують роботу,
                    # удома — лише сміття, яке ще й тримає покинутий потік SFTP.
                    continue
                target = Path(os.path.normpath(
                    out_dir / _remap(item.relative_to(src), out_dir,
                                     flatten=case.flatten_out)))
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and not _is_refreshable(target):
                    continue
                # 🔴 Файл може тримати потік забору, покинутий на стелі фази
                # (`_with_deadline` не вміє його перервати). `WinError 32` на
                # одному такому файлі валив наглядача, а обробник збою йшов у
                # той самий SFTP ще на 30 хв (01.10.2026, п'ять заходів). Вирок
                # справі однаково ставить звірка по диску нижче.
                try:
                    if target.exists():
                        target.unlink()
                    # 🔴 `Path.replace` (os.replace) не працює МІЖ ДИСКАМИ:
                    # на Windows це `WinError 17`, і забраний результат
                    # лишився б у стейджингу, а справа виглядала б неповною.
                    # Стейджинг живе біля gpurunner, вивід — у просторі
                    # дослідження, тобто це нормальний випадок, а не екзотика.
                    shutil.move(str(item), str(target))
                except PermissionError as exc:
                    self.state.note("place_locked", f"{item.name}: {exc}",
                                    action="файл пропущено; повноту рахує звірка")
        _stamp_case_key(out_dir, case.case_key,
                        local_dir=getattr(case, "local_dir", "") or "")
        completeness = verify_case(out_dir, expected_hint=case.n_pages,
                                   model=plan_knob_str(self.plan, "model"))
        cs.out_dir = str(out_dir)
        cs.complete = completeness.complete
        cs.missing = completeness.missing[:20]
        cs.missing_count = completeness.missing_count
        cs.detail = completeness.detail
        cs.status = "done" if completeness.complete else "incomplete"
        absorb_meta_rate(cs, out_dir, self._first_rent_wall)
        if cs.complete and plan_flag(self.plan, "r2_cleanup"):
            self._drop_case_r2(case)

    def _drop_case_r2(self, case: Any) -> None:
        """Прибрати з бакета архів кадрів і чекпоінти справи, чий текст уже вдома повністю.

        Лише за явною ручкою `-p r2_cleanup=true`: без неї бакет лишається як є,
        і архів можна перевикористати для перечитування іншою моделлю. Вирок
        `complete` ставить звірка ДИСКА вище, тож прибирається тільки те, що
        вже не знадобиться ні догону, ні забору.
        """
        if self._box_transport:
            return
        from gpurunner.htr import r2

        try:
            keys, prefixes = r2.case_objects(case)
            s3 = r2.client()
            bucket = r2.bucket_name()
            dropped = r2.prune(prefixes, yes=True, s3=s3) if prefixes else []
            for key in keys:
                s3.delete_object(Bucket=bucket, Key=key)
        except Exception as exc:
            self.state.note("r2_cleanup_failed", f"{case.case}: {exc}",
                            action="прибрати руками: `gpurunner`/`r2_put.py prune`")
            return
        size = sum(sz for _, sz in dropped)
        self._say(f"[supervise] {case.case}: з R2 прибрано архів ({len(keys)} об.) "
                  f"і чекпоінти ({len(dropped)} об., {size / 1e6:.0f} МБ)")

    def _fetch_queue_tail(self, staging: Path, *, record: bool, fetch_error: str) -> None:
        """Реєстр, калібровка й службові файли після розкладки черги."""
        # 🔴 Вирок боксу `ok` не пишеться, коли забір падав: повнота на диску
        # каже про РОБОТУ, а таймаут обміну — про саму машину (тонкий канал,
        # бокс, що зникає). Змішавши їх, ми поставили б зірку машині, з якої
        # результат довелось витягати обхідним шляхом.
        if record and not fetch_error and all(c.complete for c in self.state.cases):
            self._record_box("ok", f"черга з {len(self.plan.cases)} справ повна")
            # 🔴 OOM і збої — з останнього прогресу флоту. Доти рядок `ok` завжди
            # писав нулі, тож «прогін пройшов, але флот двічі звужувався через
            # OOM» у реєстрі не відрізнявся від чистого проходу.
            last = self._last_progress or {}
            self._log_calibration(
                self._gb_per_shard() or GB_PER_SHARD_DEFAULT, ok=True,
                oom=int(last.get("oom_events_total") or last.get("oom_events") or 0),
                attempts=int(last.get("pages_failed") or 0))
        # 🔴 Спершу врятувати лог раннера — він лежить у КОРЕНІ стейджингу
        # (`_runner.log`, `_status.json`), а розкладка бере лише підтеки справ.
        # Без цього єдиний документ, де написано, ЩО саме впало на боксі,
        # завантажувався на диск і одразу стирався разом зі стейджингом, а
        # бокс уже знищено: у агента лишались інциденти без причини й нуль
        # способів її дізнатись, крім нової оренди.
        first_out = Path(self.plan.cases[0].out_dir
                         or (_fallback_out_root() / self.plan.cases[0].case))
        for name in ("_runner.log", "_status.json", "_progress.json", "_telemetry.jsonl"):
            src_file = staging / name
            if src_file.is_file():
                first_out.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src_file), str(first_out / name))
                if name == "_runner.log":
                    self.state.runner_log_path = str(first_out / name)
        # Решта стейджингу не потрібна: усе, що вдалось розкласти, перенесено.
        # Без прибирання кожен захід лишав по копії результату біля gpurunner —
        # гігабайти, про які ніхто не знає.
        shutil.rmtree(staging, ignore_errors=True)
        self.state.save()

    # ---- одна справа ------------------------------------------------------

    # ---- оренда -----------------------------------------------------------

    def _find_with_patience(self, need: Need):
        """Пошук машини, що дає ЦІЛЬ, — з чеканням ринку, але без поступок.

        🔴🔴 Доти тут чекали на «машину від N ядер», а по дедлайну брали лідера
        скору з приміткою `settled_for_less`. Планка ядер при цьому не міняла
        ПОРЯДКУ машин — лише момент ринку, — тож захід щоразу закінчувався
        тим самим: слабка машина, бо ринок «не дав кращої».

        Тепер: придатна машина (обережний прогноз ≥ цілі) — береться одразу;
        немає — ринок перепитується щохвилини до `max_wait_min`, і в стані
        видно найкраще, що ринок має, і чому воно не годиться. Дедлайн вийшов —
        повертається порожній вибір, тобто `market_empty`. Чекання безкоштовне
        (оренди ще немає), слабка оренда — ні.

        🔴 Ринок перепитується раз на `MARKET_POLL_SEC`, а не щохвилини: кожен
        добір — ~230 рядків денної квоти пошуку акаунта (20 000), і кілька
        наглядачів, що чекали ринку щохвилини, вичерпали її за вечір
        (06.10.2026). Квота вичерпана, а скидання настає до кінця чекання —
        наглядач спить до скидання, не питаючи ринку; інакше
        `SearchQuotaExceeded` іде нагору й закінчується вердиктом
        `search_quota`.
        """
        wait_min = float(getattr(self.plan, "max_wait_min", 0.0) or 0.0)
        if need.target_pph <= 0:
            wait_min = 0.0
        deadline = time.monotonic() + wait_min * 60
        announced = False
        self._quick_at = 0.0
        while True:
            self._check_stop()
            try:
                with vast_market.purpose("pick"):
                    selection = self.backend.find_candidates(
                        gpu=plan_gpu(self.plan), need=need, num_gpus=self.plan.num_gpus,
                        max_price=self.plan.max_price, min_cuda=self._min_cuda(),
                        min_compute_cap=self._min_compute_cap(),
                        machine_ids=self._pinned(),
                        claim_session=self.state.session,
                    )
                if not selection.empty or time.monotonic() >= deadline:
                    return selection
                quick = self._done_before_the_wait_ends(need, deadline)
            except SearchQuotaExceeded as e:
                self._wait_out_quota(e, deadline)
                continue
            if quick is not None:
                return quick
            left_min = max(0.0, (deadline - time.monotonic()) / 60.0)
            self.state.phase = "waiting_market"
            self.state.why = (
                f"{selection.reason or 'придатних машин немає'} — чекаю ринку ще "
                f"{left_min:.0f} хв (оренди немає, чекання безкоштовне)"
            )
            self.state.save()
            if not announced:
                announced = True
                self._say(f"[supervise] ⏳ {self.state.why}")
            time.sleep(min(MARKET_POLL_SEC, max(5.0, deadline - time.monotonic())))

    def _wait_out_quota(self, err: SearchQuotaExceeded, deadline: float) -> None:
        """Проспати до скидання квоти пошуку — якщо воно настає до кінця чекання.

        Не настає — виняток іде нагору: чекати години, яких план не дозволяє,
        наглядач не має права, а людина має знати час скидання.
        """
        left = err.reset_at - time.time()
        if left > deadline - time.monotonic():
            raise err
        self.state.quota = err.as_dict()
        self.state.phase = "waiting_quota"
        self.state.why = (
            f"квота пошуку Vast вичерпана (ліміт {err.limit} рядків на добу) — сплю до "
            f"{vast_market.reset_label(err.reset_at)}, ринок не питаю; оренди немає"
        )
        self.state.save()
        self._say(f"[supervise] ⏳ {self.state.why}")
        while time.time() < err.reset_at:
            self._check_stop()
            time.sleep(min(60.0, max(1.0, err.reset_at - time.time())))
        self.state.quota = None

    def _min_compute_cap(self) -> float:
        """Найстаріша архітектура карти, яку тягне середовище плану (0 — без відсіву).

        🔴 Без неї наглядач брав GTX 1080 (6.1) при мінімумі Нишпорки 7.0: два
        інстанси 06.10.2026 висіли в loading, OCR не почався.
        """
        knob = float(plan_knob(self.plan, "min_compute_cap") or 0.0)
        if print_engine.is_print(getattr(self.plan, "params", None)):
            # 🖨 Вшитий мінімум друку: план може лише посилити його.
            return max(knob, print_engine.MIN_COMPUTE_CAP)
        return knob

    def _pinned(self) -> list[int] | None:
        """Закріплена машина плану (`--machine`) — або None, якщо вибирає ринок."""
        mid = int(getattr(self.plan, "machine_id", 0) or 0)
        return [mid] if mid else None

    def _done_before_the_wait_ends(self, need: Need, deadline: float):
        """Машина без цілі темпу, що закінчить УСЮ роботу раніше, ніж скінчиться
        чекання ринку, — вибір; інакше None.

        Ціль темпу існує, щоб закінчити швидше, а не заради самої цілі. Коли
        жодна машина її не дає в межах стелі ціни, наглядач чекав ринку до
        `max_wait_min` — і на малій справі це безглуздо: ДАВіО 474-103 (322
        стор., 01.10.2026) годину чекав «швидкої» машини при стелі $0.10 за
        тисячу сторінок, хоча GTX 1080 Ti за $0.067/год у межах стелі прочитала
        б усе за 18 хвилин. (Сама стеля тоді спрацювала через ваду обсягу —
        див. `read_here`, — але правило від неї не залежить: мала справа з
        ціллю темпу однаково може не знайти швидкої машини в межах стелі.) Машина, яка закінчить до кінця чекання, строго краща
        за чекання: навіть якщо «швидка» з'явиться наприкінці, вона почне
        пізніше, ніж ця закінчить. Велика справа під правило не підпадає —
        там дешева машина читала б довше, ніж триває чекання, і ціль лишається.
        Стелі ціни, бюджету й годин діють як завжди (це вибір без цілі,
        `--pace cheap`).
        """
        left_h = (deadline - time.monotonic()) / 3600.0
        if need.target_pph <= 0 or left_h <= 0:
            return None
        # Обхідний добір — ще ~230 рядків квоти; ринок дешевих машин міняється
        # повільно, тож не частіше ніж раз на `QUICK_POLL_SEC`.
        last = float(getattr(self, "_quick_at", 0.0) or 0.0)
        if last and time.monotonic() - last < QUICK_POLL_SEC:
            return None
        self._quick_at = time.monotonic()
        relaxed = dataclasses.replace(need, target_pph=0.0)
        with vast_market.purpose("quick"):
            sel = self.backend.find_candidates(
                gpu=plan_gpu(self.plan), need=relaxed, num_gpus=self.plan.num_gpus,
                max_price=self.plan.max_price, min_cuda=self._min_cuda(),
                min_compute_cap=self._min_compute_cap(),
                machine_ids=self._pinned(),
                claim_session=self.state.session,
            )
        best = sel.best
        hours = float(getattr(best, "hours", 0.0) or 0.0) if best is not None else 0.0
        if best is None or not hours or hours > left_h:
            return None
        gpu = best.offer.get("gpu_name") or "машина"
        self.state.note(
            "quicker_than_waiting",
            f"ціль темпу в межах стелі не дає жодна машина; {gpu} без цілі закінчить "
            f"усю роботу за ~{hours * 60:.0f} хв — раніше, ніж скінчилось би чекання "
            f"ринку ({left_h * 60:.0f} хв)", action="беру її, а не чекаю")
        return sel

    def _submit(self, candidate, case, need, resume, queue):
        """Оренда під замком ринку.

        Замок існує тому, що дві сесії ранжують ринок ОДНАКОВО і тягнуться до
        тієї самої найкращої пропозиції — звідси частина `400 Bad Request`
        (оффер зайняли, поки ми його ранжували). TTL мусить покривати ВЕСЬ
        сабміт разом із очікуванням SSH: коротший давав сусідній сесії право
        законно перейняти замок посеред чужої оренди, тобто відтворював саме
        ту гонку, від якої захищає.
        """
        with locks.hold("market:rent", owner=self._owner,
                        session=self.state.session, ttl_sec=self._rent_lock_ttl(),
                        note=f"оренда offer {candidate.offer.get('id')}"):
            return self.backend.submit_to_offer(
                self.job,
                self._params_for(case, need, resume=resume, queue=queue),
                gpu=self.plan.gpu,
                offer=candidate.offer,
                verify=lambda h, c, o=candidate, n=need: self._gate(h, c, o, n),
                on_created=lambda iid, off: self._note_billing_started(iid, off),
                # Бокс, що не може погасити себе сам, наглядачеві не годиться:
                # помре наглядач — і гасити його не буде кому (14.10.2026).
                require_self_destruct=True,
            )

    def _min_cuda(self) -> float:
        """Драйвер хоста мусить тягнути образ заходу: cu12.6 на драйвері 12.1
        не підніметься, а оренда вже тарифікується."""
        return plan_min_cuda(self.plan)

    def _rent_lock_ttl(self) -> int:
        """Скільки жити замку ринку цього заходу.

        🔴 Типового TTL вистачає, поки під замком лише оренда й підйом SSH. Зі
        складом на машині туди ж потрапляє ДОСТАВКА гігабайтів, і на великій
        справі вона переживає замок: сусідня сесія законно перейме його посеред
        чужої оренди — рівно та гонка, від якої замок і стоїть. Тому при
        транспорті `box` термін рахується з обсягу, який треба привезти.
        """
        if not self._box_transport:
            return _RENT_LOCK_TTL_SEC
        total = 0
        for path in (self.plan.assets_path,
                     *(local for c in self.plan.cases for local, _ in case_archives(c))):
            with contextlib.suppress(OSError, TypeError, ValueError):
                total += Path(str(path)).stat().st_size
        # 0.5 МБ/с — свідомо песимістично (заміряно 2-7.5 МБ/с), плюс типовий
        # TTL згори на саму оренду й ворота.
        return int(_RENT_LOCK_TTL_SEC + total / 1e6 / 0.5)

    def _note_billing_started(self, instance_id: str, offer: dict[str, Any]) -> None:
        """Інстанс створено — з цієї секунди йдуть гроші, і це має бути видно.

        🔴 Найпідступніший стан заходу: фаза `renting`, `оренд: 0`, `$0.00` — а
        на Vast уже висить машина й тарифікується. Агент читає стан, бачить
        `human_action_required: false` і чекає. Тепер тарифікація починається
        для обліку саме тут, а не після успішного сабміту.
        """
        self._pending = {"instance_id": str(instance_id),
                         "dph": offer_dph(offer),
                         "since": time.monotonic()}
        self._box_rented_wall = time.time()
        self.state.box = dict(self.state.box or {})
        self.state.box.update({
            "instance_id": str(instance_id),
            "dph_total": offer_dph(offer),
            "billing": True,
            # unix-час оренди: за ним гасіння ззовні (`htr recover/stop
            # --cancel-box`) знає вік бокса й не вірить 404 на свіжий.
            "rented_at": self._box_rented_wall,
        })
        self.state.why = (
            f"інстанс {instance_id} створено (${offer_dph(offer):.3f}/год) — "
            f"ТАРИФІКАЦІЯ ЙДЕ; чекаю образ, контейнер і SSH"
        )
        # 🔴 Нарахувати ЗАРАЗ: без цього стан показував $0.00 увесь підйом
        # боксу (459 с на 8591), хоч інстанс уже тарифікувався.
        self._accrue()
        self.state.budget = self._budget_view()
        if str(instance_id) not in self.state.instances:
            self.state.instances.append(str(instance_id))
        self.state.save()
        self._say(f"[supervise] 💵 інстанс {instance_id} створено — гроші пішли "
                  f"(${offer_dph(offer):.3f}/год)")
        # 🔴🔴 ЗАМОК ВІДДАЄМО ТУТ, а не в кінці сабміту. Гонка, від якої він
        # захищає, — дві сесії тягнуться до ТОГО САМОГО оффера — вирішена рівно
        # в цю мить: `PUT /asks/` уже повернув наш інстанс. Усе подальше (хост
        # тягне образ, піднімається контейнер, чекаємо SSH, ворота заліза) — це
        # наша власна справа й нікому не заважає.
        #
        # Ціна старої поведінки виміряна 2026-08-19: три сесії на машині, замок
        # тримався ВЕСЬ цикл разом із 360-секундним очікуванням SSH, і сесія,
        # що не встигла, стояла 7.5 хв у сліпому очікуванні. Пропускна здатність
        # оренди на акаунт дорівнювала одній сесії за цикл.
        with contextlib.suppress(Exception):
            locks.release("market:rent", owner=self._owner)

    def _pending_usd(self) -> float:
        """Вартість інстансу, який ще не став робочим, але вже тарифікується."""
        p = getattr(self, "_pending", None)
        if not p:
            return 0.0
        return (time.monotonic() - p["since"]) / 3600.0 * p["dph"]

    def _wait_for_market(self, candidate) -> bool:
        """Дочекатись, поки сусідня сесія відпустить ринок. True — можна пробувати."""
        deadline = time.monotonic() + _RENT_LOCK_WAIT_SEC
        while time.monotonic() < deadline:
            time.sleep(10)
            self._check_stop()
            # 🔴 Кожен тік — у СТАН, інакше зовні це не відрізнити від смерті:
            # `updated` старіє, і читач бачить «ЗАХІД ОБІРВАНО» на живому
            # наглядачі. 2026-08-19 таких хибних тривог було п'ять за захід,
            # і кожна — привід орендувати вдруге за ту саму роботу.
            holder = locks.read("market:rent")
            if holder is None:
                return True
            left = max(0, deadline - time.monotonic())
            self.state.phase = "waiting_market"
            self.state.why = (
                f"ринок тримає сусідня сесія ({holder.get('owner') or '?'}) — "
                f"чекаю ще {left / 60:.0f} хв, потім беру наступного кандидата"
            )
            self.state.save()
        self.state.note(
            "rent_locked",
            f"ринок зайнятий сусідньою сесією понад {_RENT_LOCK_WAIT_SEC // 60} хв",
            action="беру наступного кандидата",
        )
        return False

    #: Скільки готових сторінок роблять оренду «не змарнованою».
    PRODUCTIVE_PAGES = 30

    def _rent_cap_hit(self) -> bool:
        """Стеля оренд: змарновані ≥ `max_rents` або всіх ≥ 2 × `max_rents`."""
        return (self.rents_wasted >= self.plan.max_rents
                or self.rents >= 2 * self.plan.max_rents)

    def _close_rent(self) -> None:
        """Закрити облік поточної оренди: без готових сторінок — змарнована.

        🔴 Рахується лише ВІДКРИТА оренда (успішний сабміт). Невдала спроба
        рахує себе сама в `_after_failed_submit`, і доти наступний успішний
        сабміт закривав її ВДРУГЕ: «невдала + робоча» давало `rents_wasted 2`
        при `max_rents 3` (заходи spr-11652, spr-2, spr-2461, spr-1460,
        12–14.09.2026) — ще одна невдача, і захід упав би на стелі оренд.
        """
        if self._rent_open and self._box_pages_done < self.PRODUCTIVE_PAGES:
            self.rents_wasted += 1
        self._rent_open = False
        self._box_pages_done = 0
        self._box_progress = None
        self._box_best_usd_per_1000 = 0.0
        self._rent_base = None
        self._box_base = None
        self._reset_setup_watch()

    def _box_pace(self, progress: dict[str, Any] | None, *, now: float) -> tuple[int, float]:
        """(сторінки, секунди) ЦЬОГО боксу від його першої прочитаної сторінки.

        Рахується по черзі (справи позаду + поточна), тож перехід між справами
        не обнуляє темп. Час — від першої сторінки, а не від оренди: підйом і
        качання вже враховані вибором (`boot_sec`, накладні справи), а тут
        міряється те, що обіцяно, — темп читання черги.
        """
        pages = self._box_pages_total(progress)
        if self._box_base is None:
            if pages <= 0:
                return 0, 0.0
            self._box_base = (pages, now)
            return 0, 0.0
        base_pages, base_t = self._box_base
        return max(0, pages - base_pages), max(0.0, now - base_t)

    def _rent_the_rest(self, progress: dict[str, Any] | None) -> bool:
        """Взяти машину на недочитане. False — більше не орендувати.

        Догін — лише справи, які звірка по диску НЕ підтвердила. Коли таких
        немає (забір після загибелі машини вже все довіз), нова машина не
        потрібна: доти порожній список підмінявся ВСІМ планом, наглядач ішов
        орендувати на прочитане, упирався в стелю оренд і ставив `failed` при
        повному диску (B1, 24.09.2026).
        """
        left = self._unfinished_cases()
        if not left:
            self._say("[supervise] усі справи вже повні на диску — нова машина не потрібна")
            return False
        need = self._need_for(self._pages_left_in_queue(progress))
        return self._rent_for(left[0], need=need, queue=left, resume=True)

    def _unfinished_cases(self) -> list[CasePlan]:
        """Справи плану, які звірка по диску ще НЕ підтвердила."""
        return [c for c, cs in zip(self.plan.cases, self.state.cases, strict=False)
                if cs.status != "done"]

    def _rent_pages_stall(self, rent_pages: int, now: float) -> float | None:
        """Скільки секунд сторінки оренди не росли; `None` — бази ще немає."""
        if self._rent_base is None:
            self._rent_pages_grew = None
            return None
        last = self._rent_pages_grew
        # `!=`, а не `>`: після скидання бази лічильник починається знову з нуля.
        if last is None or rent_pages != last[0]:
            self._rent_pages_grew = (rent_pages, now)
            return 0.0
        return max(0.0, now - last[1])

    def _rent_money(self, progress: dict[str, Any] | None, *, settled: bool,
                    now: float) -> tuple[float, int, float]:
        """Гроші, сторінки й секунди ЦІЄЇ оренди від миті, коли її темп дозрів.

        До дозрівання — нулі: сетап і розгін флоту не рахуються в ціну, а
        правило 3-тер без бази мовчить. Сторінки рахуються по ЧЕРЗІ (справи
        позаду за `case_index` + `pages_done` поточної), а не по справі:
        `pages_done` посправний і на кожній новій справі падає до нуля, тож
        лічильник завмирав би саме на переході — і правило читало б перехід
        як зависання.
        """
        pages = self._box_pages_total(progress, count_resumed=True)
        usd = self._current_rent_usd()
        if self._rent_base is not None and pages < self._rent_base[1]:
            # Лічильник боксу пішов НАЗАД — раннер почав його наново (новий
            # процес, довісок після простою). `pages - base` тоді від'ємне й
            # обрізається в нуль: «0 стор. за 51 хв» на боксі, що прочитав 300
            # (16.10.2026). Базу ставимо заново, а не звинувачуємо машину.
            self._rent_base = None
        if self._rent_base is None:
            if not settled:
                return 0.0, 0, 0.0
            self._rent_base = (usd, pages, now)
        base_usd, base_pages, base_t = self._rent_base
        return max(0.0, usd - base_usd), max(0, pages - base_pages), max(0.0, now - base_t)

    def _check_stop(self) -> None:
        """Прохання згорнутись — перервати пошук чи оренду (`_StopAsked`)."""
        asked = wrapup_mod.requested(self.state.session)
        if asked is not None:
            raise _StopAsked(str(asked.get("why") or "попросили згорнути захід"))

    def _rent_for(
        self,
        case: CasePlan,
        *,
        resume: bool = False,
        need: Need | None = None,
        queue: list[CasePlan] | None = None,
    ) -> bool:
        """Знайти бокс і зайняти його — або згорнутись, якщо про це попросили.

        🔴 Інцидент 29.09.2026: `cloud-stop` на фазі `starting` не скасував
        оренду — обидва пакети взяли машину, пройшли setup і лише тоді
        згорнулись. Прохання читалось тільки в циклі нагляду, а пошук ринку
        (до `max_wait_min`), замок ринку й оренда його не бачили. Тепер воно
        перевіряється на кожному кроці; машину, взяту поки йшла оренда
        (сабміт не перервати посеред підйому), гасимо одразу після неї — тим
        самим `_wrap_up`, що й у нагляді.
        """
        try:
            self._check_stop()
            got = self._rent_once(case, resume=resume, need=need, queue=queue)
            if got:
                self._check_stop()
            return got
        except _StopAsked as e:
            self._wrap_up(e.why)
            return False

    def _rent_once(
        self,
        case: CasePlan,
        *,
        resume: bool = False,
        need: Need | None = None,
        queue: list[CasePlan] | None = None,
    ) -> bool:
        """Знайти бокс і зайняти його. Кандидати перебираються по черзі."""
        # 🔴 Стеля на ЗАХІД, а не на пошук. `max_attempts` обмежує перебір
        # кандидатів усередині одного виклику; цей лічильник — скільки разів
        # захід узагалі брав машину. Без нього 2026-08-11 вийшло чотири оренди
        # за п'ять хвилин: кожна невдача вела до нового пошуку, і жодне
        # обмеження цього не бачило.
        if self._rent_cap_hit():
            self.state.finish(
                "failed",
                f"вичерпано стелю оренд ({self.rents_wasted} змарнованих із "
                f"{self.plan.max_rents}, усього {self.rents}) — далі не беру "
                f"машин самостійно",
                human_action=(
                    "подивитись `htr state --json` → `incidents`: якщо це серія "
                    "мертвих хостів, підняти `max_rents` у плані; якщо та сама "
                    "помилка щоразу — вона не в машині"
                ),
            )
            return False

        need = need or self._need_for(case.n_pages)
        # Потреба, під яку орендуємо: проти її цілі наглядач звірятиме факт.
        self._rent_need = need
        self._rent_queue = list(queue or [case])
        self.cfg = dataclasses.replace(
            self.cfg, target_pph=queue_pace(need.target_here, self._rent_queue),
            select_usd_per_1000=need.usd_per_1000_ceiling,
            min_pph=need.min_pages_per_hour)
        self._gate_rejects = []
        try:
            selection = self._find_with_patience(need)
        except SearchQuotaExceeded as e:
            self.state.quota = e.as_dict()
            self.state.finish(
                "search_quota",
                f"квота пошуку Vast вичерпана ({e.limit} рядків на добу) — ринок не "
                f"дивився; скидання о {vast_market.reset_label(e.reset_at)}",
                human_action=(f"повторити після {vast_market.reset_label(e.reset_at)}; "
                              "стелі ціни, годин і `--max-rents` тут не допоможуть"),
            )
            return False
        if selection.empty:
            # 🔴 «Ринок порожній» і «мої стелі відсікли всіх» — різні діагнози,
            # і доти вони приходили одним рядком. Шість заходів поспіль
            # (31.08.2026, ніч) закрились як `market_empty`, тоді як машини
            # були: їх відсікала `--max-hours 3` («GTX 1080 Ti · $0.074/год —
            # ✗ 4.4 год > 3.0»). Після підняття стелі до 8 год той самий бокс
            # дав $0.117 за 1000 сторінок — дешевше за всі денні RTX 3090.
            why, action = self._explain_empty_market(selection)
            if need.datacenter_only and need.home_fallback:
                why += (" · шукав серед датацентрів, потім серед домашніх хостів з "
                        "воротами друку")
                action = ("підняти стелю ціни картки (`nysh cloud go --max-price 0.6`) "
                          "або чекати ринку; " + action)
            elif need.datacenter_only:
                # Фільтр стоїть у запиті до ринку, тож відкинутих ним машин у
                # `rejected` немає — без цього рядка причину не видно ніде.
                why += " · шукав лише серед датацентрів (їх на ринку одиниці)"
                action = ("зняти `-p datacenter_only` або чекати ринку; " + action)
            self.state.finish("market_empty", why, human_action=action)
            for rejected in selection.rejected[:3]:
                self.state.note("market", rejected.explain)
            return False

        self._warn_pph_floor(selection, need)
        if not self._delivery_fits_before_rent(selection.best):
            return False

        # 🔴 Дедуп по МАШИНІ, а не по офферу. 2026-08-11 дві спроби поспіль
        # пішли на ту саму machine 95392: `ssh_unreachable` має два удари до
        # бану, тож перша невдача її не відсіювала, а вердикти в межах циклу
        # не перечитуються. Плюс пропускаємо все, що вже впало в ЦЬОМУ заході.
        for line in market_digest(selection):
            self._say(f"[supervise] ринок: {line}")
        seen_machines: set[int] = set()
        shortlist: list[ScoredOffer] = []
        held = self._machines_held_elsewhere()
        for candidate in selection.candidates:
            with contextlib.suppress(Exception):
                self._sweep_orphans()  # сироти попередніх кандидатів — крок перевірки
            mid = candidate.machine_id
            if mid in seen_machines or mid in self._failed_machines:
                continue
            if mid in held:
                self._say(f"[supervise] машину {mid} вже тримає наш інший захід — "
                          f"пропускаю")
                continue
            seen_machines.add(mid)
            shortlist.append(candidate)
            if len(shortlist) >= self.plan.max_attempts:
                break

        for attempt, candidate in enumerate(shortlist, 1):
            self._check_stop()
            if self._rent_cap_hit():
                # Стеля мусить діяти і всередині перебору: кожен кандидат, що
                # впав після `PUT`, — це створений і оплачений інстанс.
                self.state.note(
                    "rent_cap", f"стеля {self.plan.max_rents} оренд вичерпана "
                                f"на {attempt - 1}-му кандидаті",
                    action="перебір спинено",
                )
                break
            if not self._claim_machine(candidate, case):
                continue
            self.state.phase = "renting"
            self.state.why = f"{case.case}: {candidate.explain}"
            self.state.box = self._box_view(candidate, selection)
            self.state.save()
            self._say(f"[supervise] спроба {attempt}: {candidate.explain}")

            t0 = time.monotonic()
            self._host_ready_at = None
            try:
                handle = self._submit(candidate, case, need, resume, queue)
            except locks.LockBusy as e:
                # 🔴 `locks.hold` кидає LockBusy(RuntimeError), а тут ловився
                # лише BackendError — тож замок, зроблений ЗАРАДИ паралельних
                # сесій, сам валив захід із `verdict: failed`. Це нормальна
                # ситуація: сусідня сесія саме зараз орендує.
                self.state.note("rent_locked", str(e).splitlines()[0],
                                action="чекаю й пробую цього ж кандидата ще раз")
                if not self._wait_for_market(candidate):
                    continue
                try:
                    handle = self._submit(candidate, case, need, resume, queue)
                except locks.LockBusy as e2:
                    # Замок перехопила третя сесія — це ринок, не машина.
                    self.state.note("rent_locked", str(e2).splitlines()[0],
                                    action="беру наступного кандидата")
                    continue
                except BackendError as e2:
                    # 🔴 Той самий обробник, що й на першій спробі. Власний
                    # `except` тут лишав створений інстанс горіти (див.
                    # `_after_failed_submit`).
                    verdict = self._after_failed_submit(e2, candidate, t0)
                    if verdict == "stop":
                        return False
                    if verdict == "retry":
                        shortlist.insert(attempt, candidate)
                    continue
            except BackendError as e:
                verdict = self._after_failed_submit(e, candidate, t0)
                if verdict == "stop":
                    return False
                if verdict == "retry":
                    shortlist.insert(attempt, candidate)
                continue
            self._handle = handle
            self._offer = candidate.offer
            self._rented_at = time.monotonic()
            self._reset_setup_watch()
            self._runner_error = ""       # збій раннера попередньої машини — не її
            self._taken_streak = 0
            # 🔴🔴 Замір належить КОНКРЕТНІЙ машині. Лічильник заводився раз на
            # захід і лише зростав, тож після переоренди темп швидкого боксу
            # (2548 стор/год) записувався в реєстр ПОВІЛЬНОМУ, що доробляв
            # чергу (700-980). Далі `score_offer` бере цей «замір» замість
            # моделі, а `starred()` шукає таку машину адресно й першою — тобто
            # вада липка: вона в git-versioned реєстрі й діє на всі наступні
            # заходи. Скидаємо разом з орендою.
            self._measured_pph = 0.0
            # Час підйому вже оплачений: переносимо його в закриті витрати, бо
            # `_current_rent_usd()` рахує від ЦІЄЇ миті. Інакше хвилини, за які
            # хост тягнув образ, зникли б з обліку.
            self.settled_usd += self._pending_usd()
            self._pending = None
            self._close_rent()
            self.rents += 1
            self._rent_open = True
            if self._first_rent_wall is None:
                self._first_rent_wall = time.time() - (time.monotonic() - t0)
            # Скільки хост піднімався. 🔴 Єдиний доступний нам сигнал про
            # закешованість образу: Vast у картці оффера про це не каже нічого
            # (перевірено — 100 полів, жодного про образи). Машина, що
            # піднялась за 40 с, майже напевно має наш образ у кеші; та, що
            # тягла його 3 хвилини, наступного разу тягтиме знову.
            # 🔴🔴 Підйом ХОСТА окремо від НАШОЇ доставки. Доти `boot_sec`
            # міряв усю здачу, і 23.09.2026 25 хвилин заливки 48-МБ `job.py`
            # лягли в реєстр як «хост піднімається 27 хвилин» — а вибір потім
            # штрафував за це машину (`predict_hours(boot_sec=…)`).
            total = time.monotonic() - t0
            ready = self._host_ready_at
            self._boot_sec = round((ready - t0) if ready else total, 1)
            self._upload_sec = round(max(0.0, total - self._boot_sec), 1)
            self._book_spend(handle, candidate.cost)
            self._say(f"[supervise] бокс піднявся за {self._boot_sec:.0f} с"
                      + (f", доставка наших даних {self._upload_sec:.0f} с"
                         if self._upload_sec >= 1 else ""))
            self.state.box = self._box_view(candidate, selection, probe=self._probe)
            # 🔴 Оренда позаду — фаза мусить це сказати. Доти `running` ставило
            # лише підхоплення чужого живого боксу, і весь звичайний захід
            # (8591: 28 хв роботи) стан показував «renting».
            self.state.phase = "setup"
            self.state.save()
            return True

        # 🔴 Порада «подивитись boxes ls» стояла тут БЕЗУМОВНО і вела хибним
        # слідом щоразу, коли причина зовнішня. 04.09.2026 вона відправила
        # перевіряти реєстр банів при `vast · 0.00 $`. Тепер порада йде від
        # того, що насправді відсіяло, а на серії `offer_taken` перевіряються
        # гроші — ринок не буває зайнятий чотири рази поспіль.
        self._drop_claim()
        tried = min(len(shortlist), self.plan.max_attempts)
        kinds = Counter(self._gate_rejects)
        if kinds.get("offer_taken", 0) >= 2 and self._stop_if_broke():
            return False
        detail = ", ".join(f"{k}×{n}" for k, n in kinds.most_common(4))
        self.state.finish(
            "market_empty",
            f"жоден із {tried} кандидатів не пройшов ворота заліза"
            + (f" ({detail})" if detail else ""),
            human_action=self._action_for_rejects(kinds),
        )
        return False

    def _gate(
        self, handle: JobHandle, client: Any, candidate: ScoredOffer, need: Need
    ) -> dict[str, Any]:
        """Проба заліза + ворота. Викликається ПЕРЕД заливкою даних.

        Повертає перекриття параметрів: число шардів рахується з ВИМІРЯНОЇ
        вільної VRAM, а не з картки оффера.
        """
        # 🔴 При складі на самій машині канал хоста до інтернету не важить
        # узагалі: дані везе наглядач по SSH, а не машина по HTTP. Міряти його
        # посиланням, якого ще не існує, означало б забракувати здорову машину
        # за те, чим ми не користуємось.
        # Мить, коли ХОСТ готовий (SSH є, проба йде) — межа між його підйомом
        # і нашою доставкою. Реєстр пам'ятає лише перше: друге — наша провина.
        self._host_ready_at = time.monotonic()
        probe = self.backend.probe_box(
            handle, net_probe_url="" if self._box_transport else net_probe_url(self.plan))
        self._probe = probe
        result = gate_mod.evaluate(probe, candidate.offer, need)
        self._gate_sizing = result.sizing
        self._say(f"[supervise] проба: {result.detail}")
        if not result.ok:
            raise GateRejected(result)
        # Як качати кадри саме ЦЯ машина вирішує її проба (`gate.evaluate`);
        # явно заданого людиною `-p download_parallel` не перекриваємо.
        par = ({} if self._user_set("download_parallel")
               else {"download_parallel": bool(getattr(result, "download_parallel", False))})
        if par.get("download_parallel"):
            self._say("[supervise] кадри качатимуться діапазонами з першого байта: "
                      "паралельна проба обігнала однопотокову")
        if result.sizing is None:
            return par
        shards = result.sizing.shards
        # 🔴🔴 ЯВНО ЗАДАНЕ КОРИСТУВАЧЕМ НЕ ПЕРЕКРИВАЄМО. Ворота
        # повертали своє число БЕЗУМОВНО, тож `-p shards=5` доходив до раннера
        # й там-таки затирався пробою боксу: на сповідках просили 5, дістали 8,
        # VRAM 23.0 з 24.6 — і 84% сторінок у збоях. Проба знає про залізо, але
        # НЕ знає про щільність справи; дослідник, який уже бачив пік 4.3 ГБ на
        # шард, знає більше. Ми лишаємо за собою тільки СТЕЛЮ: більше, ніж
        # фізично влазить, не дамо.
        wanted = self._requested_shards()
        if wanted:
            if wanted > shards:
                self.state.note(
                    "shards_capped",
                    f"просили {wanted} шардів, залізо тримає {shards} — беру {shards}",
                    action="це стеля VRAM, а не наша думка",
                )
            else:
                shards = wanted
        overrides: dict[str, Any] = {
            "shards": shards,
            "threads_per_shard": result.sizing.threads_per_shard,
            **par,
        }
        if print_engine.is_print(getattr(self.plan, "params", None)):
            # 🖨 Друк — один робітник на карту, регулятора флоту немає (раннер
            # сам ставить shards = shards_max = 1). Стеля флоту рукопису тут
            # лише ділила ядра на ~20 уявних шардів і писала в job «1 потік»
            # (16.10.2026), хоча добір дав min(ядер, 8).
            overrides["shards_max"] = 1
        elif not wanted:
            # 🔴🔴 СТЕЛЯ регулятора — від ЯДЕР і фізичної пам'яті, а не від
            # стартового числа. Доти раннер діставав `shards_max = shards`, тож
            # `active == ceiling` з першої секунди, і регулятор, який уміє рости
            # за ВИМІРЯНИМ зайняттям карти, не ріс ніколи: spr-66 (23.09, RTX
            # 3090, 61 ядро) простояв на 7 шардах при 6.2 з 24 ГБ карти.
            # Вгору флот іде лише за заміром темпу й пам'яті; на OOM і тиску
            # карти раннер стискає його сам.
            ceiling = fleet_ceiling(result.measured, shards)
            self._fleet_ceiling = ceiling
            overrides["shards_max"] = ceiling
            overrides["threads_per_shard"] = max(
                1, min(result.sizing.threads_per_shard,
                       int(float(result.measured.get("cores_eff") or 0)
                           // max(1, ceiling)) or 1))
            if overrides["threads_per_shard"] != result.sizing.threads_per_shard:
                # Рядок добору друкував потоки з картки оффера, а в job ішло
                # це число: 06.10.2026 лог показав «16 шардів × 2 потоки» при
                # поданих `threads_per_shard=1`, і різниця виглядала вадою.
                self._say(
                    f"[supervise] потоків на шард {overrides['threads_per_shard']}, "
                    f"а не {result.sizing.threads_per_shard} з добору: квота "
                    f"{float(result.measured.get('cores_eff') or 0):g} ядер на стелю "
                    f"флоту {ceiling} шардів")
        if self._box_transport:
            # Ворота пройдено — машина наша, і тільки тепер є сенс везти на неї
            # гігабайти. Порядок саме такий: доставка до воріт означала б
            # платити заливкою за кожну забраковану машину. Посилання при цьому
            # НЕ чіпаємо: вони відомі наперед (порт і шляхи складу фіксовані) і
            # вже пройшли перевірку параметрів роботи — а вона робиться до
            # оренди, тобто задовго до цієї хвилини.
            self._deliver_to_box(handle, client, candidate)
        return overrides

    def _user_set(self, key: str) -> bool:
        """Чи задала ручку людина (`-p` плану чи справи) — тоді її не чіпаємо."""
        return key in (self.plan.params or {}) or any(
            key in (getattr(c, "params", None) or {}) for c in self.plan.cases)

    @property
    def _box_transport(self) -> bool:
        return str(getattr(self.plan, "transport", "r2") or "r2") == "box"

    def _deliver_to_box(self, handle: JobHandle, client: Any,
                        candidate: ScoredOffer | None = None) -> None:
        """Привезти дані на машину й підняти на ній склад.

        Після цього посилання, які вже лежать у параметрах роботи, починають
        працювати: вони дивляться на петлю самої машини, тож раннер не
        змінюється жодним рядком — для нього це такий самий `curl`, як і по
        presigned-посиланню.

        🔴 Порядок обернуто: склад піднімається ПЕРШИМ, і дані їдуть у нього
        `PUT`. Доти першим ішов `scp`, а склад — після; заміряно на боксі
        20.09.2026 (150 МБ): `scp` 7.56 МБ/с проти 20.07 у HTTP. На архіві
        2.25 ГБ це різниця між п'ятьма хвилинами й чвертю години оплаченого
        простою, і та чверть години йде ДО першої прочитаної сторінки.
        """
        from gpurunner.htr import box_transport as bt

        ep = bt.endpoint_of(self.backend, handle)
        known = _staging_root() / "_known_hosts"
        paths = bt.remote_paths(self.plan.cases[0].case)
        self._exec_on(client, f"mkdir -p {posixpath.dirname(paths['pages'])}")
        inside = bt.start_origin(
            lambda cmd: self._exec_on(client, cmd),
            lambda path, text: self.backend._upload_text(client, path, text),
            token=self._origin_token)
        self._say(f"[supervise] склад на машині: {inside}")
        outside = self._origin_outside_url(handle)
        # Строк, до якого бокс чекає дані, — ДО першого байта: доставка може
        # тривати довше за його пів години, і раннер не має здатись посеред неї.
        self._promise_delivery(client, self._delivery_bytes(),
                               self._uplink_mbs or uplink.typical() or _SLOW_CHANNEL_MBS)
        t0 = time.time()
        # 🔴 Архів ассетів їде ПЕРШИМ і служить мірилом каналу. Проба каналу
        # воріт при цьому транспорті не працює — вона міряє шлях ХОСТА до
        # бакета, а веземо ми, — тож єдине число про НАШ аплінк до цієї машини
        # ми дістаємо саме тут. Без нього повільний канал обертається годинами
        # оплаченого простою: 8 ГБ на 0.5 МБ/с — це 4.5 год, за які машина не
        # прочитає жодної сторінки.
        deliver = self._deliverer(outside, ep, known, client)
        sent = deliver(Path(self.plan.assets_path), "assets.tgz", paths["assets"])
        left = self._pages_bytes_left()
        self._gate_delivery_speed(sent, time.time() - t0, left_bytes=left,
                                  candidate=candidate)
        # Канал заміряно — строк звужується до чесного: мертвий наглядач
        # тримає раннер у чеканні не до кінця стелі, а до кінця цієї доставки.
        self._promise_delivery(client, left, self._uplink_mbs)
        pending = self._cases_to_deliver()
        folders = sorted({posixpath.dirname(posixpath.join(bt.REMOTE_ROOT, rel))
                          for case in pending for _, rel in case_archives(case)})
        if folders:
            self._exec_on(client, "mkdir -p " + " ".join(folders))
        for case in pending:
            for local, rel in case_archives(case):
                sent += deliver(Path(local), rel, posixpath.join(bt.REMOTE_ROOT, rel))
        took = max(0.001, time.time() - t0)
        self.state.note(
            "delivered",
            f"привезено {sent / 1e6:.0f} МБ за {took:.0f} с "
            f"({sent / 1e6 / took:.1f} МБ/с) — "
            f"{'HTTP у склад' if outside else 'scp (склад знадвору не відповів)'}")
        self._restore_checkpoints(ep, known)

    def _origin_outside_url(self, handle: JobHandle) -> str:
        """Зовнішня адреса складу — і ЛИШЕ якщо вона справді відповідає.

        🔴 Два окремі питання, і жодне не можна вгадати. Чи Vast прокинув порт
        назовні — читається з інстансу (зовнішній порт випадковий, він не
        дорівнює внутрішньому). Чи він досяжний ЗВІДСИ — перевіряється
        запитом: між нами й боксом бувають і фаєрвол хоста, і NAT, і просто
        інший дата-центр. Здогад тут коштував би найдорожчого: доставка
        «почалась» і зависла на оплачуваній машині.
        """
        from gpurunner.htr import box_transport as bt

        self._origin_outside = ""
        self._sftp_timed_out = False   # нова машина — новий канал
        fn = getattr(self.backend, "http_endpoint", None)
        if not callable(fn):
            return ""
        try:
            raw = fn(handle, bt.ORIGIN_PORT) or {}
        except Exception as exc:
            self.state.note("origin_port_unknown", f"{type(exc).__name__}: {exc}")
            return ""
        host, port = str(raw.get("host") or ""), int(raw.get("port") or 0)
        if not host or not port:
            self.state.note(
                "origin_port_missing",
                "машина не прокинула порт складу назовні",
                action="дані поїдуть `scp` — це 7.56 МБ/с проти 20.07 у HTTP")
            return ""
        base = bt.base_url(port, host=host, token=self._origin_token)
        if not bt.reachable(base):
            self.state.note(
                "origin_unreachable",
                f"порт складу {host}:{port} прокинуто, але звідси він мовчить",
                action="дані поїдуть `scp`; склад лишається робочим ДЛЯ РАННЕРА "
                       "(він ходить на петлю машини)")
            return ""
        self._origin_outside = base
        # 🔴 У стан, а не лише в нотатку: саме звідси рятунок дістане адресу,
        # якщо наглядач помре після читання й до забору. Нотатка — для людини,
        # поле — для машини.
        self.state.origin_base = base
        self.state.save()
        self.state.note("origin_outside",
                        f"склад доступний знадвору: {host}:{port}")
        return base

    def _deliverer(self, outside: str, ep: Any, known: Path, client: Any) -> Any:
        """Одна функція доставки, вибрана ОДИН раз і на всі файли.

        🔴 Вибір плеча посеред черги був би найгіршим із можливих: половина
        архівів приїхала б одним темпом, половина іншим, а `delivery_rate` —
        число, за яким наглядач бракує машину, — міряв би середнє двох різних
        каналів і брехав би в обидві сторони.
        """
        from gpurunner.htr import box_transport as bt

        if outside:
            # 🔴 ВІСІМ потоків, а не один. Заміряно 23.09.2026: домашній канал
            # одним потоком 3.83 МБ/с, вісьмома 8.94; а перша жива доставка
            # 135 МБ у Корею одним потоком дала 1.2 МБ/с — усемеро менше за
            # можливе. Одне вікно TCP на великому колі просто мовчить, поки
            # летить підтвердження.
            def assemble(rel: str, names: list[str]) -> None:
                """Склеїти шматки НА МАШИНІ: одна команда на файл."""
                root = bt.REMOTE_ROOT
                target = shlex.quote(f"{root}/{rel}")
                pieces = " ".join(shlex.quote(f"{root}/{n}") for n in names)
                self._exec_on(
                    client,
                    f"cat {pieces} > {target} && rm -f {pieces}")

            # Канал — заміряний на попередніх файлах заходу (на першому його
            # ще немає, і стелю дає песимістична стала).
            return lambda local, rel, _remote: bt.push_http_parallel(
                outside, local, rel, assemble=assemble,
                mb_per_sec=self._uplink_mbs or None)

        check = lambda cmd: self._exec_on(client, cmd)  # noqa: E731 — один вираз
        return lambda local, _rel, remote: bt.push(
            ep, local, remote, known_hosts=known, verify_with=check)

    def _restore_checkpoints(self, ep: Any, known: Path) -> None:
        """Повернути на машину чекпоінти, які ми забрали додому.

        🔴 Без цього переоренда читає справу З НУЛЯ. Раннер бере точки
        відновлення тим самим `curl` зі складу — а склад на НОВІЙ машині
        порожній, хоч удома лежить усе прочитане до її смерті. Саме заради
        таких хвилин чекпоінти й возяться додому.
        """
        from gpurunner.htr import box_transport as bt

        home = self._box_ckpt_dir()
        balls = sorted(home.rglob("ckpt_*.tgz")) if home.is_dir() else []
        if not balls:
            return
        sent = 0
        for ball in balls:
            rel = ball.relative_to(home).as_posix()
            remote = posixpath.join(bt.REMOTE_ROOT, "ckpt", rel)
            try:
                if self._origin_outside:
                    # Склад сам заведе теку під об'єкт — SSH тут не потрібен
                    # узагалі, а рукостискання на кожен чекпоінт коштувало
                    # більше за сам чекпоінт.
                    sent += bt.push_http(
                        self._origin_outside, ball,
                        posixpath.join("ckpt", rel),
                        mb_per_sec=self._uplink_mbs or None)
                else:
                    self._exec_on_box(ep, f"mkdir -p {posixpath.dirname(remote)}")
                    sent += bt.push(ep, ball, remote, known_hosts=known)
            except Exception as exc:
                self.state.note("ckpt_restore_failed", f"{ball.name}: {exc}",
                                action="справа читатиметься з місця, до якого "
                                       "чекпоінти таки доїхали")
                break
        if sent:
            self.state.note("ckpt_restored",
                            f"повернуто на машину {len(balls)} чекпоінтів "
                            f"({sent / 1e6:.0f} МБ) — читання піде з місця, "
                            f"а не з нуля")

    def _transfer_ceiling(self, nbytes: int, *, slack: float = 3.0) -> int:
        """Скільки секунд давати переносу такого обсягу ЦИМ каналом.

        🔴 Стала тут працювала проти нас в обидві сторони. `timeout=1800` на
        швидкому каналі означав пів години на мертвому сокеті — тобто пів
        години оплаченої оренди після того, як усе вже зрозуміло; на повільному
        вона різала живий перенос посередині. Канал — єдиний вхід, що гуляє на
        два з половиною порядки, тож стеля, однакова для 0.004 і 20 МБ/с, не
        може бути правильною для обох.

        Тепер це обсяг, поділений на ЗАМІРЯНИЙ канал, із запасом. Заміру ще
        немає (перший перенос заходу) — беремо песимістичну підлогу, як і
        раніше; інакше ми б вимагали виміру від того, чим його й міряють.
        """
        rate = self._uplink_mbs if self._uplink_mbs > 0 else _SLOW_CHANNEL_MBS
        need = (nbytes / 1e6) / max(0.01, rate) * max(1.0, slack)
        return int(min(TRANSFER_CEILING_MAX_SEC,
                       max(TRANSFER_CEILING_MIN_SEC, need)))

    def _cases_to_deliver(self) -> list[CasePlan]:
        """Справи, чиї кадри їдуть на склад машини: усі, крім уже закритих.

        🔴 Доти на кожну пересадку везлись кадри ВСІХ справ плану, зокрема
        прочитаних і звірених, — а це плече «дім → машина», найвужче з усіх.
        Недочитана справа їде цілком: бокс сам вирішує, які частини йому
        потрібні, і за своїм станом, а не за нашим.
        """
        states = {cs.case: cs.status for cs in self.state.cases}
        return [c for c in self.plan.cases if states.get(c.case) != "done"]

    def _pages_bytes_left(self) -> int:
        """Скільки байтів кадрів ще треба привезти на машину."""
        total = 0
        for case in self._cases_to_deliver():
            for local, _ in case_archives(case):
                with contextlib.suppress(OSError, TypeError, ValueError):
                    total += Path(local).stat().st_size
        return total

    def _delivery_bytes(self) -> int:
        """Скільки байтів повезе на машину одна оренда: ассети й недочитані справи."""
        assets = 0
        with contextlib.suppress(OSError, TypeError, ValueError):
            assets = Path(self.plan.assets_path).stat().st_size
        return assets + self._pages_bytes_left()

    def _read_hours(self, pph: float) -> float:
        """Скільки годин машина з таким темпом читатиме недочитане."""
        pages = sum(c.n_pages for c in self._cases_to_deliver())
        return pages / pph if pph > 0 else 0.0

    def _delivery_pph(self, candidate: ScoredOffer | None) -> float:
        """Темп машини для прогнозу: заміряний воротами, інакше з картки."""
        for sizing in (self._gate_sizing, getattr(candidate, "sizing", None)):
            if sizing is not None and getattr(sizing, "usable", False):
                return float(sizing.pages_per_hour)
        return 0.0

    def _slow_delivery_accepted(self) -> bool:
        return plan_flag(self.plan, delivery_mod.ACCEPT_FLAG)

    def _tell_once(self, kind: str, detail: str) -> None:
        if kind not in self._delivery_told:
            self._delivery_told.add(kind)
            self.state.note(kind, detail)

    def _delivery_fits_before_rent(self, best: ScoredOffer | None) -> bool:
        """Чи брати машину, якщо кадри поїдуть на неї з дому.

        🔴 Рішення — ДО оренди, поки воно безкоштовне. Канал дому береться із
        замірів цього заходу або попередніх доставок з цього комп'ютера; без
        жодного заміру прогнозу немає, і перша машина заміряє його сама
        (`_gate_delivery_speed`) — уже за гроші, але одна, а не серія.
        """
        if not self._box_transport or best is None:
            return True
        mbs, source = self._uplink_mbs, "замір цього заходу"
        if mbs <= 0:
            mbs = uplink.typical() or 0.0
            source = "попередні доставки з цього комп'ютера" if mbs > 0 else ""
        fc = delivery_mod.Forecast(
            nbytes=self._delivery_bytes(), mbs=mbs,
            read_h=self._read_hours(float(best.sizing.pages_per_hour)
                                    if best.sizing.usable else 0.0),
            dph=offer_dph(best.offer), source=source)
        self._tell_once("delivery_forecast",
                        fc.human() + (f" ({fc.source})" if fc.source else ""))
        verdict = self._judge_delivery(fc)
        if verdict is None:
            return True
        why, advice = verdict
        self.state.finish("slow_uplink",
                          f"{why} ({fc.source}); машину не беру, оренди не було",
                          human_action=advice)
        return False

    def _judge_delivery(self, fc: delivery_mod.Forecast) -> tuple[str, str] | None:
        """Чи везти: `None` — так; інакше (чому ні, що робити людині).

        🔴 Згода людини знімає межу частки, але не стелю годин: доставка теж
        іде в строк заходу, і захід, що свідомо платить за перевезення, інакше
        спинився б на дедлайні посеред читання — тобто заплатив би за
        перевезення й не дістав сторінок.
        """
        if not fc.known:
            return None
        if fc.too_costly:
            if not self._slow_delivery_accepted():
                return (f"{fc.human()} — понад {DELIVERY_MAX_SHARE:.0%} оренди",
                        fc.advice())
            self._tell_once("delivery_accepted",
                            f"{fc.human()} — людина погодилась платити за "
                            f"перевезення (`{delivery_mod.ACCEPT_FLAG}`)")
        ceiling = float(self.plan.max_hours or 0)
        total = fc.hours + fc.read_h
        if ceiling > 0 and total > ceiling:
            return (f"доставка ~{delivery_mod.hm(fc.hours)} і читання "
                    f"~{delivery_mod.hm(fc.read_h)} разом довші за стелю заходу "
                    f"{ceiling:g} год — захід спинився б посеред читання",
                    f"підняти `--max-hours` до {math.ceil(total * 1.15 + 0.5)} або "
                    f"везти меншою порцією; {fc.advice()}")
        return None

    def _promise_delivery(self, client: Any, nbytes: int, mbs: float) -> None:
        """Сказати боксу, до котрої години чекати дані (`GO_UNTIL`, його годинник).

        Запас утричі й десять хвилин зверху: строк ловить мертвого наглядача, а
        не повільний живий канал. Довше за стелю заходу бокс однаково не живе.
        """
        need = nbytes / 1e6 / max(0.01, mbs) * 3.0 + 600.0
        cap = max(float(GO_WAIT_FLOOR_SEC), float(self.plan.max_hours or 0) * 3600.0)
        sec = int(min(max(need, float(GO_WAIT_FLOOR_SEC)), cap))
        self._exec_on(client, f"echo $(( $(date +%s) + {sec} )) > "
                              f"{BOX_ROOT}/{GO_UNTIL_NAME}")

    def _gate_delivery_speed(self, sent_bytes: int, took_sec: float,
                             left_bytes: int | None = None,
                             candidate: ScoredOffer | None = None) -> None:
        """Чи варто везти решту — за щойно заміряним каналом до цієї машини.

        🔴 Мірило — частка ОРЕНДИ, яку з'їсть доставка (`supervise/delivery.py`).
        Понад межу без згоди людини є два різні діагнози, і доти їх плутали:

        - канал помітно гірший за звичний із цього дому — вада вхідного каналу
          ЦІЄЇ машини: бракуємо її (без бану) і беремо іншу;
        - канал такий, як завжди, — вузьке місце наш аплінк. Наступна машина
          отримала б те саме, тож захід спиняється з порадою, а не перебирає
          оренди. 10.10.2026 саме цей випадок звучав як «беру іншу машину» — і
          кожна наступна коштувала підйому й заливки ассетів даремно.
        """
        rate = sent_bytes / 1e6 / max(0.001, took_sec)
        usual = uplink.typical()            # ДО цього заміру: з ним порівнюємо
        self._uplink_mbs = rate
        self._uplink_via = "http" if self._origin_outside else "scp"
        uplink.record(rate, sent_bytes, via=self._uplink_via,
                      machine_id=machine_id_of(candidate.offer) if candidate else None)
        left = self._pages_bytes_left() if left_bytes is None else left_bytes
        fc = delivery_mod.Forecast(
            nbytes=left, mbs=rate, read_h=self._read_hours(self._delivery_pph(candidate)),
            dph=offer_dph(candidate.offer) if candidate else 0.0,
            source="замір на цій машині")
        self.state.note(
            "delivery_rate",
            f"канал до машини {rate:.1f} МБ/с ({self._uplink_via}); решта "
            f"{left / 1e6:.0f} МБ — це ~{fc.hours * 60:.0f} хв, "
            f"{fc.share:.0%} оренди")
        if fc.too_costly and usual and rate < delivery_mod.MACHINE_SIDE_RATIO * usual:
            err = BackendError(
                f"канал до цієї машини {rate:.1f} МБ/с проти звичних {usual:.1f} з "
                f"цього комп'ютера — вада її вхідного каналу, не нашого: "
                f"{fc.human()}. Беру іншу машину.")
            err.outcome = "slow_for_data"
            raise err
        verdict = self._judge_delivery(fc)
        if verdict is None:
            return
        why, advice = verdict
        why += (". Вузьке місце — канал дому, а не машина: наступна дала б те саме, "
                "тож інших не беру")
        self._delivery_refusal = (why, advice)
        err = BackendError(why)
        err.outcome = "slow_uplink"
        raise err

    def _exec_on_box(self, ep: Any, cmd: str) -> None:
        """Команда на машині окремою сесією.

        ⚠ Дорожче, ніж здається: з'єднання, яким щойно везли файли, ще живе, і
        кожен виклик тут — зайве рукостискання на оплачуваній машині. Лишено
        навмисно вузьким (створення тек під чекпоінти при поверненні), щоб не
        тягнути `client` крізь half a dozen викликів; якщо чекпоінтів стане
        багато, правильний хід — передати сюди відкритий `client`.
        """
        if self._handle is None:      # pragma: no cover — сюди не дійти
            return
        client = self.backend._ssh(self._handle, timeout=30)
        try:
            self._exec_on(client, cmd)
        finally:
            client.close()

    @staticmethod
    def _exec_on(client: Any, cmd: str) -> str:
        """Команда на машині тим самим з'єднанням, яким її перевіряли ворота."""
        _, stdout, stderr = client.exec_command(cmd, timeout=180)
        rc = stdout.channel.recv_exit_status()
        out = stdout.read().decode("utf-8", errors="replace")
        if rc != 0:
            err = stderr.read().decode("utf-8", errors="replace")
            raise BackendError(f"команда на машині впала ({rc}): {cmd}\n{err}")
        return out

    def _requested_shards(self) -> int:
        """Скільки шардів попросив дослідник (0 — не просив).

        Береться з тих самих місць, що й `vram_gb_per_shard`: параметри плану
        або конкретної справи.
        """
        for src in (self.plan.params, *(c.params for c in self.plan.cases)):
            value = (src or {}).get("shards")
            if isinstance(value, str) and value.strip().lower() in ("auto", ""):
                continue
            if value:
                try:
                    return max(1, int(value))
                except (TypeError, ValueError):
                    continue
        # 🔴 Верхній рівень плану. Читався ЛИШЕ `params`, тож `"shards": 6` у
        # плані не діяв і про це не казав — та сама вада, що з `gb_per_shard`.
        return max(0, int(getattr(self.plan, "shards", 0) or 0))

    def _case_urls(self, case: CasePlan) -> dict[str, Any]:
        """Посилання справи: з плану (бакет) або складу на машині.

        🔴 При складі вони відомі НАПЕРЕД — порт і шляхи фіксовані, — і саме
        тому підставляються тут, а не після підйому машини: параметри роботи
        перевіряються до оренди, і порожній `pages_url` там законно вважається
        обірваною змінною й валить захід (що й сталось на першій пробі).
        """
        if not self._box_transport:
            # 🔴🔴 Слоти — від РОЗМІРУ справи, і тут, а не лише в складачі плану.
            # c25ad1f виправив формулу для НОВИХ планів, а догін на старому
            # плані (23.09.2026, plan_seed.json) однаково віз 314 слотів на
            # справу × 194 справи = 121 832 посилання, `job.py` на 48 МБ і
            # 25 хвилин оплаченої заливки до першої сторінки.
            from gpurunner.htr.plan_build import ckpt_urls_for

            keep = ckpt_urls_for(self.plan.max_hours, pages=int(case.n_pages or 0))
            urls: dict[str, Any] = {
                "pages_url": case.pages_url,
                "ckpt_urls": list(case.ckpt_urls or [])[:keep],
                "resume_urls": list(case.resume_urls or [])[:keep],
                "service_put_url": case.service_put_url}
            if case.pages_parts:
                # Склад кожної частини їде на бокс разом із посиланням: за ним
                # раннер вирішує, яку частину після пересадки не качати.
                urls["pages_parts"] = [{"url": p["url"], "frames": list(p["frames"])}
                                       for p in case.pages_parts]
            return urls
        from gpurunner.htr import box_transport as bt

        urls = bt.urls_for(case.case, case.ckpt_prefix or f"ckpt/{case.case}",
                           case.ckpt_slots or 60, token=self._origin_token,
                           part_names=[str(p["name"]) for p in case.pages_parts])
        part_urls = urls.pop("pages_part_urls", [])
        if part_urls:
            urls["pages_parts"] = [
                {"url": url, "frames": list(p["frames"])}
                for url, p in zip(part_urls, case.pages_parts, strict=True)]
        return urls

    def _assets_url(self) -> str:
        if not self._box_transport:
            return self.plan.assets_url
        from gpurunner.htr import box_transport as bt

        return f"{bt.base_url(token=self._origin_token)}/assets.tgz"

    def _params_for(self, case: CasePlan, need: Need, *, resume: bool,
                    queue: list[CasePlan] | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {
            "assets_url": self._assets_url(),
            # Посилання справи на верхньому рівні — для однокейсового раннера;
            # частин тут немає: у черзі кожна справа несе свої (`cases` нижче),
            # і верхній рівень не має звідки їх підмішати.
            **{k: v for k, v in self._case_urls(case).items()
               if not (queue and k == "pages_parts")},
            "case": case.case,
            "estimated_n_pages": case.n_pages,
            "min_net_mbps": 0,   # канал уже заміряно воротами, удруге не платимо
            "disk": self.plan.disk_gb,
            # 🔴 `int()` ЗРІЗАЄ: при `--max-hours 1.9` контейнерна стеля ставала
            # годиною, і job убивали за 54 хвилини до того, як наглядач узагалі
            # збереться щось робити. Стеля на боксі мусить бути НЕ МЕНШОЮ за
            # нашу власну, інакше вона працює проти нас.
            "max_hours": max(1, math.ceil(self.plan.max_hours)),
            "catchup_passes": self.plan.catchup_passes,
            # 🔴 Сторож «робота скінчилась, а по результат ніхто не прийшов».
            # Наглядач не передавав цього НІКОЛИ, тож блок самознищення просто
            # не встановлювався, і після завершення job'а бокс горів до
            # жорсткого дедлайну: 2026-08-12 це коштувало 4.44 год і $0.93.
            "autodestroy_hours": self.plan.autodestroy_hours,
            "heartbeat_put_url": self.plan.heartbeat_put_url,
            "shards": "auto",
            "keep_warm_sec": int(self.plan.keep_warm_min * 60),
            "scripts_sha256": dict(self.plan.scripts_sha256 or {}),
            # ключ верхнього рівня плану мусить доходити до бекенда (він читає
            # `params`), інакше `num_gpus: 2` у плані не діяв узагалі
            "num_gpus": int(self.plan.num_gpus or 1),
        }
        if self._gb_per_shard():
            params["vram_gb_per_shard"] = self._gb_per_shard()
        if queue:
            # Черга їде В ОДНОМУ job'і: бокс піднімається раз, а справи
            # змінюються всередині раннера.
            params["cases"] = [
                {
                    "case": c.case,
                    "estimated_n_pages": c.n_pages,
                    **self._case_urls(c),
                    # 🔴🔴 Посилання на відновлення передаються ЗАВЖДИ, коли
                    # вони є. Тут стояло `if resume else []`, а `resume=True`
                    # ставиться лише при переоренді ВСЕРЕДИНІ того самого
                    # заходу — тож новий захід ігнорував чекпоінти повністю. А
                    # `htr_cloud_plan.py` завжди робить чергу, тобто відновлення
                    # не працювало на практиці НІКОЛИ. Ціна одного такого
                    # перезапуску (ДАВО, ольгопільська кампанія 2026-08-12):
                    # 769 сторінок наново, ~45 хв і ~$0.13 — при тому, що
                    # передполітна перевірка чесно казала «точки відновлення на
                    # місці». Вони й були на місці; їх просто не брали.
                    # Зайвим це не буває: якщо чекпоінта ще немає, раннер
                    # дістає 404 (rc=22) і мовчки йде далі. Самі посилання —
                    # у `_case_urls` вище: при складі на машині вони інші.
                    # 🎛 Ключ матеріалу для пам'яті флоту між томами: бокс
                    # переносить виміряне на наступний том, лише коли кадри
                    # схожі за площею (VRAM шарда росте з неї).
                    "frame_mpx_p95": float(getattr(c, "frame_mpx_p95", 0) or 0),
                    **c.params,
                }
                for c in queue
            ]
        params.update(self.plan.params)
        params.update(case.params)
        return params


    # ---- забір і звірка ---------------------------------------------------

    # ⚠ Тут був `_fetch_and_verify` — забір ОДНІЄЇ справи з наступною
    # звіркою. З переходом на чергу його місце зайняв `_fetch_queue`
    # (забір усього одним заходом), і метод лишився без жодного
    # викликача: мертвий код у наглядачі читається як запасний шлях,
    # якого насправді немає.

    # ---- бокс -------------------------------------------------------------

    def _rescue_before_destroy(self) -> None:
        """Остання спроба забрати те, що є, перш ніж машина зникне назавжди.

        Свідомо best-effort і свідомо мовчазна на помилках: ми вже в аварійній
        гілці, і другий виняток тут лише завадив би гасінню — тобто лишив би
        бокс горіти.
        """
        if self._handle is None:
            return
        try:
            # 🔴 Було `_fetch_and_verify` ПЕРШОЇ незавершеної справи: воно тягне
            # все `/kaggle/working` — тобто тексти ВСІХ справ черги — у теку
            # однієї, а `verify_case` рахує `rglob("*.txt")` по всьому дереву.
            # Знаменник першої справи перемішувався з чужими текстами. Черговий
            # забір розкладає по справах правильно й так само best-effort.
            self._fetch_queue(best_effort=True)
        except Exception as e:
            self.state.note("rescue_failed", f"{type(e).__name__}: {e}",
                            action="результат лишається лише в чекпоінтах R2")

    #: Скільки чекати мережу, щоб погасити бокс, с. Бокс увесь цей час
    #: тарифікується, але кинути його й піти — гірше: тоді він горить, доки
    #: людина не прочитає лог. Стеля потрібна лише для того, щоб наглядач не
    #: висів вічно, коли мережу вимкнули назавжди.
    NETWORK_WAIT_MAX_SEC = 12 * 3600.0

    def _cancel_waiting_network(self) -> None:
        """`backend.cancel`, що переживає обрив НАШОЇ мережі.

        Мережева помилка (`NetworkError`) — не відмова Vast: чекаємо, доки
        розв'яжеться ім'я API, і гасимо знову. Будь-яка інша помилка, як і
        вичерпана стеля, летить нагору як була.
        """
        handle = self._handle
        assert handle is not None
        waited: list[BaseException] = []

        def on_wait(e: BaseException) -> None:
            waited.append(e)
            self.state.note(
                "destroy_waiting_network", f"{e}",
                action=(f"бокс ще тарифікується; наглядач чекає мережу й "
                        f"погасить сам (або `gpurunner cancel {handle.id[:8]}`)"),
            )
            self.state.why = "немає мережі — чекаю, щоб погасити бокс"
            self.state.save()

        # Стеля одна на захід: коли гасіння вже провалилось (вичерпало
        # очікування), повторне гасіння на фініші пробує раз і не чекає ще 12 год.
        patient = not self._destroy_failed
        net.retry_through_outage(lambda: self.backend.cancel(handle),
                                 max_wait_sec=self.NETWORK_WAIT_MAX_SEC if patient else 0.0,
                                 on_wait=on_wait if patient else None)
        if waited:
            self.state.note("network_back", "мережа повернулась — бокс погашено")

    def _destroy(self, why: str) -> None:
        """Погасити оренду. Це єдине, що спиняє лічильник."""
        if self._handle is None:
            return
        try:
            self._cancel_waiting_network()
        except BackendError as e:
            # 🔴 Тут ручка від інстансу занулювалась БЕЗУМОВНО — тобто після
            # невдалого гасіння повторити його було вже нічим, а бокс далі
            # тарифікувався. Вердикт при цьому міг лишитись `ok`. Тепер ручка
            # зберігається, а захід стає термінальним і кличе людину: єдиний
            # обмежувач, що лишився, — дедлайн-сторож у самому контейнері.
            # Поточна оренда лишається відкритою: бокс живий, і лічильник іде.
            self.state.note(
                "destroy_failed", f"{e}",
                action=f"ГАСИТИ РУКАМИ: gpurunner cancel {self._handle.id[:8]}",
            )
            self._destroy_failed = True
            self.state.finish(
                "incomplete",
                f"бокс НЕ погашено і далі тарифікується: {str(e).splitlines()[0]}",
                sticky=True,
                human_action=(
                    f"негайно: `gpurunner cancel {self._handle.id[:8]}` (або "
                    f"інстанс {self._handle.remote_id} у веб-консолі Vast). "
                    f"Автоматика вичерпала способи гасіння."
                ),
            )
            self._offer = None
            return
        self._say(f"[supervise] 🔥 оренду знищено ({why})")
        # 🔴 Облік закривається ПІСЛЯ гасіння і до того, як нижче занулиться
        # `self._offer` (з ним зникла б ціна цієї оренди). Доки бокс не
        # погашено — зокрема всі години очікування мережі — він тарифікується,
        # і лічильник мусить це бачити.
        # 🔴🔴 Поточну оренду обнулити В ТУ Ж МИТЬ, що й додати її до закритих.
        # Потік серцебиття (`_beat`) кличе `_accrue()` незалежно, і коли
        # `settled` уже містив цю оренду, а `_rented_at` ще стояв, він рахував
        # її вдруге. Фініш читав саме це число: «9 справ прогнано повністю за
        # $0.58» при $0.29 у бюджеті (spr-2461, 13.09.2026), $0.54 при $0.285
        # (cdiak1040-1-2, 14.09.2026).
        rent_usd = self._current_rent_usd()
        rented_at, self._rented_at = self._rented_at, None
        self.settled_usd += rent_usd
        self.spent_usd = self.settled_usd
        if rented_at is not None:
            self._last_rent_sec = int(time.monotonic() - rented_at)
        self._released_wall = time.time()
        self._settle_spend(self._handle, rent_usd)
        try:
            self._handle.status = JobStatus.CANCELLED
            manifest.update(self._handle)
        except Exception:
            pass
        gone_mid = self._machine_id()
        with self._claim_lock:
            self._handle = None
            self._offer = None
            # Бокс погашено — машина знову ринкова для сусідніх сесій.
            for mid in {self._claim_mid or 0, gone_mid or 0} - {0}:
                with contextlib.suppress(Exception):
                    claims.release(mid, session=self.state.session)
            self._claim_mid = None

    #: Порада на кожну причину відсіву. 🔴 Ключове тут — чого в таблиці НЕМАЄ:
    #: поради «подивитись boxes ls». Вона доречна рівно тоді, коли кандидатів
    #: справді зняв реєстр, а не завжди, як було доти.
    _ACTION_BY_REJECT: ClassVar[dict[str, str]] = {
        "slow_net": "канал хостів повільний — спробувати пізніше або взяти "
                    "машину ближче до бакета",
        "card_busy": "карти зайняті чужими процесами — спробувати пізніше",
        "disk_short": "опустити `disk_gb` у плані: вимога відсікає більшість "
                      "машин, а реально треба ~кадри×2+5 ГБ",
        "overpriced": "підняти `--max-usd-per-1000` або `max_price`, якщо ця "
                      "ціна влаштовує",
        "our_bug": "це НАШ бік: перевірити посилання плану "
                   "(`gpurunner htr preflight`) — інші машини не допоможуть",
        "ssh_auth_denied": "перевірити SSH-ключ (`gpurunner auth vast --verify`)",
        "offer_taken": "ринок розібрав кандидатів; якщо це повторюється — "
                       "спершу `gpurunner balance`, а не реєстр банів",
        "offer_claimed": "кандидатів забронювали сусідні сесії цієї машини — "
                         "повторити пізніше; машини справні, реєстр банів ні до чого",
        "market_busy": "Vast не приймає оренду (429/5xx) — спробувати пізніше",
    }

    def _action_for_rejects(self, kinds: Counter) -> str:
        """Порада від ТОГО, що насправді відсіяло більшість кандидатів."""
        if not kinds:
            return ("подивитись `htr state --json` → `incidents`: причина не "
                    "класифікована")
        top, _ = kinds.most_common(1)[0]
        if top == "banned":
            return "подивитись `gpurunner boxes ls` — забанено надто багато"
        return self._ACTION_BY_REJECT.get(
            top, f"подивитись `htr state --json` → `incidents` (переважає {top})")

    @staticmethod
    def _explain_empty_market(selection: Any) -> tuple[str, str]:
        """Чому ринок «порожній»: немає машин чи наші стелі відсікли всіх.

        Читається з `rejects` відкинутих кандидатів — там уже лежить причина
        по кожному, і доти вона просто не доходила до вироку.
        """
        reasons: Counter = Counter()
        for rejected in getattr(selection, "rejected", []) or []:
            for why in getattr(rejected, "rejects", []) or []:
                # 🔴 Підлога темпу перевіряється ПЕРШОЮ: її причина звучить
                # «… стор/год < підлоги 1000», тобто містить «год» і без цього
                # рядка класифікувалась як стеля ГОДИН — а порада «підніміть
                # --max-hours» на ній не робить нічого взагалі.
                key = ("ціль темпу" if "цілі" in why else
                       "підлога темпу" if "підлоги" in why else
                       "стеля годин" if "год" in why else
                       "ціна" if "$" in why else
                       "диск" if "ГБ" in why and "диск" in why.lower() else
                       why.split(":")[0][:24])
                reasons[key] += 1
        if not reasons:
            # Відкинутих немає — порожньою була сама видача, і `--max-hours` /
            # `--budget` тоді нічого не дають. Порада вибору (стеля години з
            # цілі) точніша за загальну.
            return (selection.reason or "ринок не дав жодної машини",
                    getattr(selection, "action", "")
                    or "послабити вимоги (--max-hours / --budget) або прогнати локально")
        detail = ", ".join(f"{k} — {n}" for k, n in reasons.most_common(3))
        top, _ = reasons.most_common(1)[0]
        action = {
            "стеля годин": "ПІДНЯТИ `--max-hours` (8-12): це стеля ДОПУСТИМОГО "
                           "часу, а не очікуваного. Уночі на ринку лишаються "
                           "дешеві повільні картки, яким треба вчетверо більше "
                           "годин — і саме вони найдешевші за тисячу сторінок",
            "ціна": "підняти `max_price` або `--max-usd-per-1000`",
            "диск": "опустити `disk_gb` у плані",
        }.get(top, "послабити вимоги (--max-hours / --budget) або прогнати локально")
        if top == "ціль темпу":
            # Ціль не послаблюється: слабкий захід — рівно те, чого ціль не
            # допускає. Людина бачить найкраще, що ринок дає (`reason`), і
            # вирішує сама: чекати чи свідомо знизити ціль.
            return (f"{selection.reason or 'жодна машина не дає цілі'} · {detail}",
                    "чекати ринку й перезапустити пізніше (ціль НЕ послаблюється "
                    "автоматично); свідомо погодитись на нижчий темп — "
                    "`-p target_pph=<число>`, але нижча ціль знижує й стелю "
                    "ціни години; мала справа (до ~2–3 тис. стор.) — одразу "
                    "`--pace cheap`")
        if top == "підлога темпу":
            # 🔴 Порада з ЧИСЛОМ: найшвидше, що ринок сьогодні дає на ЦЬОМУ
            # матеріалі. Без нього людина знижує підлогу навмання, а тут вона
            # одразу бачить, чи вона поставила недосяжне (на щільному
            # матеріалі 2000 стор/год не дає жодна машина ринку), чи просто
            # не пощастило з годиною.
            best = max((float(getattr(r.sizing, "pages_per_hour", 0) or 0)
                        for r in (getattr(selection, "rejected", []) or [])),
                       default=0.0)
            action = (
                f"найшвидша машина ринку дає {best:.0f} стор/год на цьому "
                f"матеріалі — опустити `--min-pph` під це число або чекати "
                f"ринку; підлога тірами НЕ послаблюється, і це навмисно"
                if best > 0 else
                "опустити `--min-pph` або чекати ринку")
        return (f"{selection.reason or 'ринок не дав придатної машини'}; "
                f"відсіяли ВЛАСНІ стелі: {detail}", action)

    def _warn_pph_floor(self, selection: Any, need: Need) -> None:
        """Сказати ВГОЛОС, скільки машин з'їла підлога темпу — поки вибір є.

        🔴 Мовчазна ручка невідрізнима від зламаної. Підлога ріже тим сильніше,
        чим щільніший матеріал: на метриках 1000 стор/год відсікає 4 машини з
        78, на протоколах консисторії — 18 із 20 (заміряно на живому ринку
        21.09.2026). Перше — запас, друге — лезо, і людина має бачити, на
        якому вона боці, ДО того, як ринок просяде і захід стане.
        """
        floor = float(getattr(need, "min_pages_per_hour", 0) or 0)
        if floor <= 0:
            return
        cut = sum(1 for r in (getattr(selection, "rejected", []) or [])
                  if any("підлоги" in w for w in (getattr(r, "rejects", []) or [])))
        if not cut:
            return
        left = len(getattr(selection, "candidates", []) or [])
        хвіст = cut % 10
        слово = ("машину" if хвіст == 1 and cut % 100 != 11 else
                 "машини" if хвіст in (2, 3, 4) and cut % 100 not in (12, 13, 14)
                 else "машин")
        detail = f"підлога {floor:.0f} стор/год відсікла {cut} {слово}, лишилось {left}"
        action = ("запас є" if left > 3 else
                  "запасу майже немає: ще одна просадка ринку, і захід стане "
                  "з `market_empty`. Тримати `--min-pph` нижче або чекати")
        self.state.note("pph_floor", detail, action=action)
        self._say(f"[supervise] ⚠ {detail} — {action}")

    def _with_deadline(self, call: Any, *, seconds: float, what: str) -> Any:
        """Виконати виклик зі стелею часу. Понад неї — `BackendError`.

        🔴 Потік ДЕМОНСЬКИЙ і навмисно: перервати заблокований у C-коді сокет
        ми не можемо, тож дочекатись його не пробуємо взагалі. Демон не тримає
        інтерпретатор при виході, а результат такого виклику нам уже не
        потрібен — важливо лише не стояти самим, поки цокає оренда.
        """
        import threading

        box: dict[str, Any] = {}

        def _run() -> None:
            try:
                box["value"] = call()
            except BaseException as exc:   # віддаємо виклику як є
                box["error"] = exc

        worker = threading.Thread(target=_run, daemon=True,
                                  name=f"gpurunner-deadline-{what}")
        worker.start()
        worker.join(seconds)
        if worker.is_alive():
            if what == "забір по SFTP":
                self._sftp_timed_out = True
            self.state.note(
                "fetch_timeout",
                f"{what}: понад {seconds / 60:.0f} хв без завершення — кидаю",
                action="лишаю те, що вже приїхало; решту добере htr fetch-ckpt")
            raise BackendError(
                f"{what} не вклався у {seconds / 60:.0f} хв — бокс міг зникнути "
                f"посеред обміну")
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def _out_dir_for(self, case: CasePlan) -> Path:
        """Куди РОЗКЛАДЕТЬСЯ ця справа. Абсолютний шлях і нічого крім нього.

        🔴🔴 Пастка спрацювала ПЯТЬ разів за одну кампанію. Наглядач живе в
        своєму репозиторії, а справи належать простору дослідження; відносний
        шлях розкладався від теки ЗАПУСКУ, тобто в чужий проєкт. Двічі це
        виглядало як «прогін нічого не дав»: у теці справи нулі, у лозі
        «вичерпано стелю оренд», а на диску лежало 1101 і 441 готова сторінка.
        У першому випадку вже складався план перезапуску на 1388 сторінок.

        Тому шлях не вгадується: або він у плані й абсолютний, або ми голосно
        кажемо, куди саме поклали, — і кажемо ЗАВЖДИ, бо мовчазний успіх тут
        нічим не відрізняється від мовчазної втрати.
        """
        if case.out_dir:
            out_dir = Path(case.out_dir)
            if not out_dir.is_absolute():
                out_dir = out_dir.resolve()
                self._say(f"[supervise] ⚠ {case.case}: `out_dir` у плані ВІДНОСНИЙ — "
                          f"розклав від теки запуску в {out_dir}")
        else:
            out_dir = (_fallback_out_root() / case.case).resolve()
            self.state.note(
                "no_out_dir",
                f"{case.case}: у плані немає `out_dir` — кладу в {out_dir}",
                action="це тека ЗАПУСКУ наглядача, а не простору справи")
            self._say(f"[supervise] ⚠ {case.case}: у плані немає `out_dir` → {out_dir}")
        return out_dir

    def _credit_left(self) -> float | None:
        """Скільки грошей на акаунті Vast. `None` — дізнатись не вдалось.

        Ніколи не вигадуємо число: невідомий баланс і нульовий баланс — різні
        стани, і плутати їх означає або спиняти справний захід, або пускати
        його в стіну.
        """
        try:
            report = self.backend.balance()
        except Exception:
            return None
        value = getattr(report, "available", None)
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    def _stop_if_broke(self) -> bool:
        """Спитати баланс і спинити захід, якщо платити нічим.

        Повертає True, якщо вердикт уже виставлено.
        """
        credit = self._credit_left()
        if credit is None or credit >= 0.05:
            return False
        why = (f"на акаунті Vast ${credit:.2f} — оренда неможлива; "
               f"HTTP 400 на створення інстансу означав КОШТИ, а не зайнятий оффер")
        self.state.note("no_credit", why, action="спиняю захід")
        self.state.finish(
            "no_credit", why,
            human_action="поповнити баланс Vast (https://cloud.vast.ai/billing/) "
                         "і перезапустити — чекпоінти в R2 лишились",
        )
        return True

    def _after_failed_submit(self, e: BackendError, candidate: Any, t0: float) -> str:
        """Прибрати за невдалою орендою. Повертає «next» або «stop».

        🔴🔴 ЦЕЙ КОД БУВ ПРОДУБЛЬОВАНИЙ НАПОЛОВИНУ, І ПОЛОВИНА КОШТУВАЛА ГРОШЕЙ.
        Повторна спроба після очікування замка ринку мала ВЛАСНИЙ `except`, який
        лише писав інцидент `rent_failed` і брав наступного кандидата — без
        `_destroy_orphan`, без обліку витрат, без лічильника оренд і без запису
        в реєстр. Тобто інстанс, створений на другій спробі, лишався горіти до
        дедлайн-сторожа в контейнері.

        Відтворено 2026-08-19 (захід `htr-f337-volost`, три сесії на машині):
        `rent_locked` → чекання 7.5 хв → повторна спроба → `rent_failed:
        instance 48121450 is RUNNING AND BILLING but setup failed` — і бокс
        горів паралельно з новим, доки його не погасив дослідник руками.
        Верхня межа збитку однієї такої сироти — `max_hours` + 30 хв × ціну
        години.

        Гілка рідкісна за побудовою (потрібна конкуренція за замок), тому й
        прожила довго. Тепер обидва шляхи ведуть СЮДИ, і розійтись знову не
        можуть.
        """
        cost = (time.monotonic() - t0) / 3600.0 * offer_dph(candidate.offer)
        outcome = getattr(e, "outcome", "") or ""
        first_line = str(e).split("\n")[0]
        self._destroy_orphan(e)
        # Оренда не вдалась (зайнято, ворота, сетап — інстанс уже погашено):
        # бронь машини віддаємо одразу, сусідам вона може згодитись.
        self._drop_claim()
        self._pending = None   # вартість цієї спроби йде як `cost` нижче
        # 🔴 Було `self.spent_usd += cost`, а наступний же `_accrue()`
        # робить ПРИСВОЄННЯ `settled_usd + поточна оренда` — тобто
        # гроші невдалих оренд стирались на першому ж тіку. Та сама
        # вада, що лагодилась комітом 1ac316a, тільки в сусідній гілці.
        self.settled_usd += cost
        self._accrue()
        if getattr(e, "instance_id", ""):
            # 🔴 Стеля «дві оренди на захід» рахувала тільки УСПІШНІ
            # сабміти. Інстанс, створений і знищений на пробі чи SSH,
            # лічильника не торкався — а всередині одного пошуку
            # перебирається до `max_attempts` кандидатів. 2 × 4 = вісім
            # створених інстансів при `max_rents: 2`, кожен до 900 с
            # тарифікації. Рівно та картина, яку стеля мала закрити.
            self._close_rent()
            self.rents += 1
            self.rents_wasted += 1          # інстанс помер на пробі — нуль сторінок

        if outcome == "no_credit":
            # Гроші скінчились: наступний кандидат дістане той самий 400.
            self.state.note("no_credit", first_line, action="спиняю захід")
            self.state.finish(
                "no_credit", first_line,
                human_action="поповнити баланс Vast (https://cloud.vast.ai/billing/) "
                             "і перезапустити — чекпоінти в R2 лишились",
            )
            return "stop"

        if outcome == "slow_uplink":
            # Вузьке місце — канал дому, а не машина: у реєстр не пишемо (бан
            # справної машини за наш аплінк), наступну не беремо (та сама
            # доставка коштувала б ще однієї оренди).
            why, advice = self._delivery_refusal or (first_line, "")
            self.state.note(
                "slow_uplink", why,
                action=f"інстанс знищено за {time.monotonic() - t0:.0f} с; машину НЕ "
                       f"звинувачую; інших не беру — рішення за людиною",
                machine_id=machine_id_of(candidate.offer), cost_usd=cost)
            self.state.finish("slow_uplink", why, human_action=advice)
            return "stop"

        if outcome in ("offer_taken", "market_busy"):
            # Ринок, а не машина й не наш конфіг. У реєстр не пишемо
            # (інакше банили б справні хости за чужу розторопність),
            # просто беремо наступного кандидата.
            self.state.note(
                outcome, first_line,
                action="беру наступного кандидата — це ринок, не залізо",
            )
            # 🔴🔴 Ринок так не поводиться. Чотири різні оффери, включно з
            # найдешевшим, не можуть бути зайняті поспіль — а от порожній
            # баланс віддає 400 на кожен. Тіло відповіді розрізняє це не
            # завжди, тож на другому поспіль питаємо баланс прямо: один
            # дешевий запит проти вісімнадцяти запусків у нікуди (04.09.2026).
            self._gate_rejects.append(outcome)
            self._taken_streak += 1
            if (outcome == "offer_taken" and self._taken_streak >= 2
                    and self._stop_if_broke()):
                return "stop"
            time.sleep(5 if outcome == "offer_taken" else RETRY_SLEEP_SEC)
            return "next"

        if outcome == "network":
            # Запит оренди не дійшов, бо лежить НАША мережа: машина тут ні до
            # чого (у реєстр не пишемо, не баним), і конфіг теж — тож не
            # `our_bug`. Чекаємо мережу й беремо наступного кандидата.
            self._net_outage_seen = True
            self.state.note(
                "network_down", first_line,
                action="машину НЕ звинувачую — немає нашої мережі; чекаю її",
                machine_id=machine_id_of(candidate.offer), cost_usd=cost)
            self.state.save()
            if net.wait_for_network(net.clock() + self.NETWORK_WAIT_MAX_SEC):
                return "next"
            self.state.finish(
                "incomplete", f"мережі немає {self.NETWORK_WAIT_MAX_SEC / 3600:.0f} год",
                human_action="перевірити інтернет і перезапустити захід — "
                             "чекпоінти в R2 лишились")
            return "stop"

        # 🔴 `our_bug` приходить і ЯВНО — з воріт заліза, коли проба
        # каналу дістала не 200/206 (протухле presigned-посилання).
        # Умова нижче вимагала ПОРОЖНЬОГО outcome, тож явний вирок
        # провалювався в загальну гілку: справні машини йшли в чорний
        # список одна за одною, `BoxObservation` давився невідомим
        # outcome під `except`, і захід закінчувався діагнозом
        # «ринок порожній» — при єдиній причині в одному посиланні.
        if outcome == "our_bug" or (
            not outcome and getattr(e, "status_code", None) is None
            and not getattr(e, "instance_id", "")
        ):
            # 🔴 Помилка без класифікації — це НАША помилка, а не машини:
            # битий план, забутий параметр, зламаний архів. Записати її в
            # реєстр означало б забанити справну машину назавжди й тихо
            # звузити ринок собі ж. Замір 2026-08-11: один пропущений
            # `input_root` оббрехав три здорові бокси поспіль, серед них
            # RTX 6000Ada 48 ГБ — найшвидшу пропозицію дня.
            self.state.note(
                "our_bug", first_line,
                action="машину НЕ звинувачую — це наш конфіг; спроби на "
                       "інших боксах не допоможуть, спиняюсь",
                machine_id=machine_id_of(candidate.offer),
                cost_usd=cost,
            )
            self.state.finish(
                "failed", f"помилка конфігурації, а не заліза: {first_line}",
            )
            return "stop"

        # 🔴 Некласифікована провина з живим `instance_id` (напр. збій
        # заливки входів) давала `outcome=""` → `BoxObservation` кидав
        # `ValueError: невідомий outcome ''`, його ковтав загальний
        # `except`, і машина не потрапляла в реєстр ЗОВСІМ. Перебирались
        # усі кандидати з оплаченим інстансом кожен, а захід закінчувався
        # оманливим «жоден не пройшов ворота заліза».
        outcome = outcome or "setup_failed"
        mid = machine_id_of(candidate.offer)
        self._gate_rejects.append(outcome)
        # Спершу запис, потім текст: наслідок береться з вердикту реєстру, який
        # уже бачить цей рядок.
        self._record_offer(candidate.offer, outcome, first_line, cost_usd=cost,
                           billed_sec=int(time.monotonic() - t0))
        consequence, verdict = self._registry_consequence(mid, outcome)
        # 🔴 Відхилений ключ на машині, де він уже приймався, — збій прив'язки
        # ключа на боці Vast, а не хост. V100 33283 (3 успіхи) 14.09.2026 дістав
        # `ssh_auth_denied`, був викинутий на весь захід, і справу дочитала
        # GTX 1080 за $0.29 за 1000 сторінок проти $0.10 на V100. Одна повторна
        # спроба — одразу, наступною в черзі.
        retry = (outcome == "ssh_auth_denied" and mid is not None
                 and verdict is not None and verdict.state != "banned"
                 and verdict.runs_ok > 0 and mid not in self._auth_retry_used)
        self.state.note(
            outcome, first_line,
            # 🔴 Текст мусить збігатися з тим, що реально станеться: не всі
            # вироки банять (`overpriced`, `oom_pages`, `our_bug` — нейтральні).
            # Інцидент, який обіцяє чорний список там, де його не буде, змушує
            # людину шукати неіснуючу причину звуження ринку.
            action=f"інстанс знищено за {time.monotonic() - t0:.0f} с; машина "
                   f"{mid} — {consequence}"
                   + ("; ключ тут уже приймався — ще одна спроба на ній" if retry else ""),
            machine_id=mid,
            cost_usd=cost,
        )
        if retry:
            self._auth_retry_used.add(mid)
        else:
            self._failed_machines.add(mid)
        time.sleep(RETRY_SLEEP_SEC)
        return "retry" if retry else "next"

    def _destroy_orphan(self, exc: Exception) -> None:
        """Погасити інстанс, який орендувався, але не доїхав до роботи.

        🔴 Найнебезпечніша функція в файлі, і вона вже підвела: `JobHandle`
        вимагає `gpu`, тут його не передавали, і замість гасіння сироти
        вилітав `ValidationError` — тобто рівно там, де треба було спинити
        лічильник, наглядач падав, а бокс лишався горіти (виміряно 2026-08-11,
        інстанс 47458730 у стані `created`).

        Тому тут ловиться `Exception`, а не лише `BackendError`: будь-яка
        помилка мусить лишити по собі гучний слід із номером інстансу, а не
        тишу й рахунок.
        """
        instance_id = getattr(exc, "instance_id", "")
        if not instance_id:
            # 🔴 Неоднозначна відмова `PUT /asks` (обрив, 5xx): інстанс міг
            # створитись, а номера ми не знаємо — шукати його за міткою,
            # машиною й часом на наступних тіках (`_sweep_orphans`).
            amb = getattr(exc, "ambiguous", None)
            if amb:
                with contextlib.suppress(Exception):
                    self._track_ambiguous(dict(amb))
            return
        try:
            stub = JobHandle(
                backend="vast", remote_id=str(instance_id),
                job_name="htr_case", gpu=self.plan.gpu or "any",
            )
            # `force`: провенанс доведений інакше — цей `instance_id` щойно
            # прилетів із винятку НАШОЇ ж оренди, у реєстрі його ще немає.
            self.backend.cancel(stub, force=True)
            self._say(f"[supervise] 🔥 невдалий інстанс {instance_id}: DELETE відіслано — "
                      f"перевіряю на наступних тіках, що зник")
        except Exception as e:
            self.state.note(
                "destroy_failed", f"інстанс {instance_id}: {type(e).__name__}: {e}",
                action=f"ГАСИТИ РУКАМИ: DELETE /instances/{instance_id}/",
            )
        # 🔴 `DELETE` без помилки — ще не знищення: 404 на свіжий інстанс
        # `cancel` читає як «немає», а інстанс з'являється згодом і лишається
        # (07.12.2026, 63929407 — 88 год за диск). Перевірка ВІДКЛАДЕНА, а не
        # тут: блокувати наглядача хвилинами на кожну невдалу оренду не можна.
        with contextlib.suppress(Exception):
            self._track_orphan(str(instance_id), born=getattr(exc, "born", None))

    #: Як часто перепитувати одну сироту (не частіше, ніж тік наглядача).
    ORPHAN_CHECK_SEC = 10.0
    #: Повторний `DELETE` сироти — не частіше.
    ORPHAN_REDELETE_SEC = 30.0
    #: Скільки «немає» поспіль (доказових) знімає сироту з обліку.
    ORPHAN_ABSENT_STREAK = 2
    #: Сирота, що висить довше, — гучний інцидент із командою знищення (раз).
    ORPHAN_ALARM_SEC = 900.0

    def _track_orphan(self, instance_id: str, *, born: float | None) -> None:
        """Поставити сироту на відкладену перевірку знищення (`_sweep_orphans`)."""
        if any(o.get("instance_id") == instance_id for o in self.state.orphans):
            return
        now = time.time()
        self.state.orphans.append({
            "instance_id": instance_id, "born": born if born else now, "since": now,
            "checked": 0.0, "last_delete": now, "absent": 0, "seen": False,
            "deleted_after_seen": False, "alarmed": False,
        })
        with contextlib.suppress(Exception):
            self.state.save()

    def _track_ambiguous(self, amb: dict[str, Any]) -> None:
        """Поставити на пошук інстанс, який МІГ створити неоднозначний `PUT`."""
        now = time.time()
        self.state.orphans.append({"ambiguous": amb, "since": float(amb.get("since") or now),
                                   "checked": 0.0})
        with contextlib.suppress(Exception):
            self.state.save()

    #: Після вікна видимості (від провалу `PUT`) стільки ще чекати хоч одного
    #: успішного списку, перш ніж оголосити неоднозначну оренду «не перевірено».
    ORPHAN_LIST_GRACE_SEC = 60.0

    def _ambiguous_unverified(self, o: dict[str, Any], detail: str) -> None:
        """Неоднозначна оренда, яку автоматично не довести: гучно, раз, і лишити
        в `orphans` — наприкінці вона вимагає людини (`_orphans_left_flag`)."""
        o["unverified"] = True
        o["detail"] = detail
        self.state.note(
            "orphan_ambiguous", detail,
            action="перевірити: gpurunner burn; свій — gpurunner burn --destroy <id>",
        )

    def _sweep_ambiguous(self, o: dict[str, Any], now: float, grace: float) -> None:
        """Крок пошуку інстансу неоднозначної оренди (див. `VastBackend.find_ambiguous`).

        Гасимо лише єдиний збіг РАЗОВОЇ мітки спроби (`amb["unique"]`): стала
        мітка збігається й з паралельною орендою іншої сесії. «Не створився» —
        лише за успішним списком після вікна видимості; невдалий список — не
        «нічого». Кілька збігів, стала мітка, список, що так і не прочитався, —
        інцидент `orphan_ambiguous`, нічого не гаситься, людина — наприкінці.
        """
        if o.get("unverified"):
            return
        amb = o["ambiguous"]
        where = f"машина {amb.get('machine_id')}, мітка «{amb.get('label')}»"
        if not amb.get("unique"):
            self._ambiguous_unverified(
                o, f"неоднозначна відмова оренди ({where}): мітка не разова — інстанс, якщо "
                   f"створився, автоматично не шукаю й не гашу (можна зачепити чужу оренду)")
            return
        finder = getattr(self.backend, "find_ambiguous", None)
        delete = getattr(self.backend, "_delete_instance", None)
        if not callable(finder) or not callable(delete):
            return
        base = float(amb.get("failed_at") or amb.get("since") or o.get("since") or now)
        visible_by = base + grace + 2 * self.ORPHAN_CHECK_SEC
        try:
            rows = finder(amb)
        except Exception as e:
            o["last_error"] = str(e)[:160]
            if not o.get("list_alarmed") and now >= visible_by + self.ORPHAN_LIST_GRACE_SEC:
                # Гучно раз, але шукати далі: список може ожити на наступних тіках.
                o["list_alarmed"] = True
                o["detail"] = (f"неоднозначна відмова оренди ({where}): список інстансів "
                               f"не читається ({o['last_error']}) — чи створився інстанс, "
                               f"НЕ ПЕРЕВІРЕНО, він може ТАРИФІКУВАТИСЬ")
                self.state.note(
                    "orphan_ambiguous", o["detail"],
                    action="перевірити: gpurunner burn; свій — gpurunner burn --destroy <id>")
            return
        if len(rows) > 1:
            ids = ", ".join(str(r.get("id")) for r in rows)
            self._ambiguous_unverified(
                o, f"після неоднозначної відмови оренди ({where}) видно кілька інстансів "
                   f"({ids}) — котрий наш, не доведено, не гашу")
            return
        if rows:
            iid = str(rows[0].get("id"))
            ok = False
            with contextlib.suppress(Exception):
                ok = bool(delete(iid))
            self._say(f"[supervise] 🔴 неоднозначна відмова оренди таки створила інстанс "
                      f"{iid} — гашу й перевіряю")
            # Він тарифікувався з миті створення — у рахунок сесії (`instance_charges`).
            if iid not in self.state.instances:
                self.state.instances.append(iid)
            start = rows[0].get("start_date")
            o.clear()
            o.update({"instance_id": iid, "born": float(start or now), "since": now,
                      "checked": now, "last_delete": now, "absent": 0, "seen": True,
                      "deleted_after_seen": ok, "alarmed": False})
            return
        if now >= visible_by:
            self.state.orphans.remove(o)     # успішний список після вікна — нічого не створилось

    def _sweep_orphans(self) -> None:
        """Один НЕБЛОКУЮЧИЙ крок перевірки сиріт: по запиту-два на кожну.

        Видно — `DELETE` ще раз (не частіше `ORPHAN_REDELETE_SEC`); «немає» —
        доказ, лише коли інстанс старший за вікно видимості свіжого
        (`Cfg.fresh_rent_grace_sec`) або його вже бачили й `DELETE` після того
        дістав 2xx; `ORPHAN_ABSENT_STREAK` таких поспіль знімають сироту.
        «Невідомо» нічого не міняє. Наглядача ніщо тут не валить.
        """
        if not self.state.orphans:
            return
        presence = getattr(self.backend, "_presence", None)
        delete = getattr(self.backend, "_delete_instance", None)
        now = time.time()
        grace = float(self.cfg.fresh_rent_grace_sec)
        changed = False
        for o in list(self.state.orphans):
            if now - float(o.get("checked") or 0) < self.ORPHAN_CHECK_SEC:
                continue
            o["checked"] = now
            if o.get("ambiguous"):
                self._sweep_ambiguous(o, now, grace)
                changed = True
                continue
            if not callable(presence) or not callable(delete):
                continue   # не Vast (тестові бекенди) — перевіряти нічим
            iid = str(o["instance_id"])
            try:
                seen, row, _net = presence(iid)
            except Exception:
                continue
            if seen == "present":
                o["absent"], o["seen"] = 0, True
                if now - float(o.get("last_delete") or 0) >= self.ORPHAN_REDELETE_SEC:
                    o["last_delete"] = now
                    try:
                        if delete(iid):
                            o["deleted_after_seen"] = True
                        self._say(f"[supervise] сирота {iid} досі у видачі "
                                  f"({(row or {}).get('actual_status') or '?'}) — гашу ще раз")
                    except Exception as e:
                        self._say(f"[supervise] ⚠ повторний DELETE сироти {iid}: {e}")
                if (not o.get("alarmed")
                        and now - float(o.get("since") or now) >= self.ORPHAN_ALARM_SEC):
                    o["alarmed"] = True
                    self.state.note(
                        "orphan_alive",
                        f"інстанс {iid} невдалої оренди {int((now - o['since']) / 60)} хв "
                        f"після DELETE досі у видачі — він ТАРИФІКУЄТЬСЯ",
                        action=f"ГАСИТИ РУКАМИ: gpurunner burn --destroy {iid}",
                    )
                changed = True
            elif seen == "absent":
                proof = (now - float(o.get("born") or now) >= grace
                         or (o.get("seen") and o.get("deleted_after_seen")))
                if proof:
                    o["absent"] = int(o.get("absent") or 0) + 1
                else:
                    o["absent"] = 0
                    if now - float(o.get("last_delete") or 0) >= self.ORPHAN_REDELETE_SEC:
                        o["last_delete"] = now
                        with contextlib.suppress(Exception):
                            delete(iid)      # свіжий невидимий: дешевий повтор
                if o["absent"] >= self.ORPHAN_ABSENT_STREAK:
                    self.state.orphans.remove(o)
                    self._say(f"[supervise] 🔥 невдалий інстанс {iid} знищено (перевірено)")
                changed = True
        if changed:
            with contextlib.suppress(Exception):
                self.state.save()

    #: Скільки наприкінці заходу чекати підтвердження знищення сиріт: вікно
    #: видимості свіжого інстансу + запас. Захід, що закінчився за хвилину
    #: після невдалої оренди, інакше завжди кликав би людину даремно.
    ORPHAN_SETTLE_MAX_SEC = 420.0

    def _await_orphans(self) -> None:
        """Кінець заходу: дочекатись (обмежено) вирішення сиріт, що ще вирішуються.

        Лише на штатному кінці (`_settle`) і лише коли бекенд уміє перевіряти
        (`_presence`); Ctrl+C і крах не чекають — там одразу `_orphans_left_flag`.
        """
        if not self.state.orphans or not callable(getattr(self.backend, "_presence", None)):
            return

        def open_() -> list[dict[str, Any]]:
            return [o for o in self.state.orphans if not o.get("unverified")]

        if not open_():
            return
        deadline = time.time() + self.ORPHAN_SETTLE_MAX_SEC
        self._say(f"[supervise] перед кінцем чекаю підтвердження знищення сиріт "
                  f"({len(open_())}), до ~{self.ORPHAN_SETTLE_MAX_SEC / 60:.0f} хв")
        while open_() and time.time() < deadline:
            time.sleep(self.ORPHAN_CHECK_SEC)
            with contextlib.suppress(Exception):
                self._sweep_orphans()

    def _orphans_left_flag(self) -> None:
        """Наприкінці: сироти без підтвердження — гучно, з командою, і ЛЮДИНІ.

        🔴 Інцидент у списку — не досить: вердикт `ok` при живій сироті давав
        `human_action_required: false`, і агент, що розгалужується саме на ньому,
        доповідав «усе гаразд». Вердикт не міняємо (робота справді могла дійти
        до кінця — Нишпорка читає `failed` як «перечитати»), але прапор і
        команда знищення стоять, і `why` каже про сироту першим. Нишпорка
        (`absorb`) за прапором лишає запис непогашеним.
        """
        if getattr(self, "_orphans_flagged", False):
            return
        with contextlib.suppress(Exception):
            self._sweep_orphans()
        if not self.state.orphans:
            return
        self._orphans_flagged = True
        actions: list[str] = []
        for o in self.state.orphans:
            if o.get("ambiguous"):
                amb = o["ambiguous"]
                where = f"машина {amb.get('machine_id')}, мітка «{amb.get('label')}»"
                self.state.note(
                    "orphan_unconfirmed",
                    o.get("detail") or (f"неоднозначна відмова оренди ({where}): чи "
                                        f"створився інстанс, не перевірено"),
                    action="перевірити: gpurunner burn; свій — gpurunner burn --destroy <id>",
                )
                actions.append(f"перевірити, чи не лишився інстанс ({where}): gpurunner burn")
                continue
            iid = o.get("instance_id")
            self.state.note(
                "orphan_unconfirmed",
                f"знищення інстансу {iid} невдалої оренди НЕ підтверджено — він може "
                f"ТАРИФІКУВАТИСЬ",
                action=f"перевірити й знищити: gpurunner burn --destroy {iid}",
            )
            actions.append(f"gpurunner burn --destroy {iid}")
        n = len(self.state.orphans)
        self.state.orphans_unconfirmed = True       # код виходу ≠ 0 і при `ok`
        self.state.human_action_required = True
        self.state.human_action = "; ".join(
            [f"🔴 сироти невдалих оренд ({n}) можуть ТАРИФІКУВАТИСЬ: " + "; ".join(actions)]
            + ([self.state.human_action] if self.state.human_action else []))
        self.state.why = (f"🔴 {n} сирот невдалих оренд без підтвердження знищення · "
                          + (self.state.why or ""))

    def _read_progress(self) -> tuple[dict[str, Any] | None, bool]:
        """`_progress.json` із боксу. Другий елемент — чи живий SSH.

        🔴 Ловиться `Exception`, а не лише `BackendError`. `paramiko.SSHException`
        і `AuthError` (він НЕ підклас `BackendError`) проходили повз лічильник
        SSH-збоїв просто в аварійний обробник `run()` — тобто транзієнтний
        мережевий чих валив увесь захід із `verdict: failed` при живому боксі.
        """
        if self._handle is None:
            return None, False
        try:
            client = self.backend._ssh(self._handle, timeout=20)
        except Exception:
            return None, False
        try:
            sftp = client.open_sftp()
            try:
                self._runner_error = self._read_runner_error(sftp)
                with sftp.open("/workspace/gpurunner/_progress.json") as fh:
                    import json

                    data = json.loads(fh.read().decode("utf-8"))
                # 🔴 Ріст логу міряємо й ТУТ, а не лише до першого прогресу:
                # між справами черги прогрес уже є (від попередньої), а бокс
                # так само може зависнути на качанні кадрів — 06.09.2026 (P2,
                # ф.230) саме так простояв годину при живому SSH.
                self._note_setup_movement(sftp)
                return (data if isinstance(data, dict) else None), True
            except Exception:
                # SSH живий, `_progress.json` ще немає — це нормально: триває
                # сетап. Але саме тут бокс і зависає непоміченим, тож міряємо
                # ПОСУВАННЯ логу раннера.
                self._note_setup_movement(sftp)
                return None, True
            finally:
                sftp.close()
        except Exception:
            return None, False
        finally:
            client.close()

    @staticmethod
    def _read_runner_error(sftp: Any) -> str:
        """Текст збою з `_status.json` бокса; порожньо — раннер не падав.

        🔴 Доти наглядач цього файла не читав узагалі. 9.10.2026 раннер записав
        туди `inputs never arrived` і вийшов, а наглядач ще 13 хвилин чекав
        першої сторінки й лише тоді, за мовчанням логу, взяв нову машину.
        """
        try:
            with sftp.open("/workspace/gpurunner/_status.json") as fh:
                data = json.loads(fh.read().decode("utf-8"))
        except Exception:
            return ""
        if not isinstance(data, dict) or str(data.get("status") or "") != "failed":
            return ""
        return short_error(str(data.get("error") or "раннер записав failed без тексту"))

    def _progress_age(self, progress: dict[str, Any] | None) -> float:
        """Скільки прогрес не оновлювався. Відлік — від ОРЕНДИ, не від заходу.

        🔴 Вік ОБМЕЖЕНИЙ життям поточної оренди, і це не косметика.
        Після переоренди `progress` підхоплюється з чекпоінтів, а `ts` у ньому —
        від СТАРОГО, уже мертвого боксу. Без стелі свіжа машина успадковувала
        чужий вік і за секунди після підйому оголошувалась мертвою:
        `rerent` → нова оренда → знову «прогресу немає 107 хв» → нова оренда.
        Замір 2026-08-11 (Царевка): цикл крутився з інтервалом ~3 хв, справа
        стояла на 2578/4066 півтори години, а рахунок ішов далі.
        """
        rented_age = time.monotonic() - cast(float, self._rented_at)
        # 🔴 Збій читання не обнуляє вік до оренди: міряємо від останнього
        # прочитаного з ЦЬОГО боксу. Інакше годинна робота виглядала б як
        # «за 102 хв нічого не почалось» (27.10.2026).
        progress = progress or self._box_progress
        if not progress:
            return rented_age
        # 🔴 Міряємо вік РОБОТИ, а не життя процесу. Серцебиття раннера
        # освіжає `ts` кожні 10 с доти, доки живий процес — і цим вимикало
        # обидва детектори застрягання: завислий `curl` чи pip у мертве
        # дзеркало тарифікувались до самої стелі годин під написом «прогрес
        # свіжий». `work_ts` оновлюється лише на РЕАЛЬНІЙ публікації поступу.
        stamp = progress.get("work_ts") or progress.get("ts")
        if not stamp:
            return rented_age
        try:
            ts = datetime.fromisoformat(str(stamp))
        except ValueError:
            return 0.0
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        age = max(0.0, (datetime.now(tz=UTC) - ts).total_seconds())
        return min(age, rented_age)

    def _instance_state(self) -> str:
        if self._handle is None:
            return "gone"
        try:
            inst = self.backend._instance(self._handle)
        except BackendError:
            return "unknown"
        if inst is None:
            # 🔴 Порожня відповідь ≠ «інстанс зник». Свіжий інстанс кілька
            # хвилин просто не з'являється у видачі, і читати це як `gone`
            # означає вбити бокс, який ще не встиг народитись. Перепитуємо
            # один раз, і лише тоді визнаємо зникнення.
            try:
                inst = self.backend._instance(self._handle)
            except BackendError:
                return "unknown"
            if inst is None:
                return "gone" if self._rented_at and (
                    time.monotonic() - self._rented_at
                ) > self.cfg.fresh_rent_grace_sec else "unknown"
        return str(inst.get("actual_status") or inst.get("cur_state") or "unknown").lower()

    # ---- дрібне -----------------------------------------------------------

    def _dph(self) -> float:
        return offer_dph(self._offer or {})

    def _current_rent_usd(self) -> float:
        """Скільки вже коштує ПОТОЧНА оренда."""
        if self._handle is None or self._rented_at is None:
            return 0.0
        return (time.monotonic() - self._rented_at) / 3600.0 * self._dph()

    def _accrue(self) -> None:
        """Витрачене = закриті оренди + поточна.

        🔴 Тут була найдорожча вада дня. Стояло присвоєння
        `spent_usd = (зараз - старт заходу) × dph(поточного оффера)`, а `_destroy`
        занулював `self._offer` — тож `_dph()` віддавав 0, і після кожного
        гасіння витрачене ставало **нулем**. Гроші, спалені на невдалих орендах,
        не потрапляли в бюджет ніколи, і `destroy_budget` не міг спинити серію
        переоренд **за побудовою**: 2026-08-11 чотири оренди за п'ять хвилин
        пройшли повз єдиний запобіжник, який мав їх спинити.
        """
        by_time = self.settled_usd + self._current_rent_usd() + self._pending_usd()
        # Рахунок Vast — правда (у ньому трафік і диск), але приходить із
        # запізненням; «ціна × час» — нижня межа, що рахується щомиті.
        self.spent_usd = max(by_time, self._billed_usd or 0.0)

    #: Як часто питати рахунок Vast на ходу, с. Рахунок приходить із запізненням
    #: і спільний для всіх сесій акаунта; остаточну цифру дає звірка після
    #: заходу (`htr bill`, і сам наглядач на старті — за попередні сесії).
    BILL_REFRESH_SEC = 900.0
    #: Нижче цих сум відношення «рахунок / ціна × час» — шум, множник не ставимо.
    BILL_FACTOR_MIN_USD = 0.03

    def _reconcile_past_bills(self) -> None:
        """Пост фактум: дописати рахунок Vast у стани сесій, завершених за 3 дні.

        Рахунок приходить із запізненням, тож цифра на фініші часто неповна;
        наступний наглядач виправляє її одним запитом. Помилка тут нічого не ламає.
        """
        charges = getattr(self.backend, "instance_charges", None)
        if charges is None:
            return
        try:
            from gpurunner.htr.recover import reconcile_sessions
            from gpurunner.supervise.state import state_dir

            rows = charges(time.time() - 4 * 86400, time.time())
            changed = reconcile_sessions(state_dir(), rows, days=3.0)
        except Exception:
            return
        for session, old, new in changed:
            self._say(f"[supervise] рахунок Vast: {session} ${old:.3f} → ${new:.3f}")

    def _refresh_bill(self, *, force: bool = False) -> None:
        """Підтягнути списання Vast за машини сесії — не частіше за раз на 15 хв.

        Наглядач рахував гроші як «ціна за годину × час», а рахунок Vast містить
        ще трафік і диск: на нічному spr-80 $0.582 проти $0.283, які бачив
        наглядач, з них $0.098 — завантаження кадрів. Бюджетна стеля тоді
        спрацьовує запізно.
        """
        charges = getattr(self.backend, "instance_charges", None)
        ids = set(self.state.instances)
        if charges is None or not ids:
            return
        now = time.monotonic()
        if not force and now - self._bill_read_at < self.BILL_REFRESH_SEC:
            return
        self._bill_read_at = now
        try:
            rows = charges(time.time() - 3 * 86400, time.time())
        except Exception:
            return
        mine = [r for r in rows if str(r.get("instance")) in ids]
        if not mine:
            return
        billed = sum(float(r.get("amount") or 0) for r in mine)
        self._billed_usd = billed
        hourly = sum(hourly_charge(r) for r in mine)
        by_time = self.settled_usd + self._current_rent_usd()
        if hourly >= self.BILL_FACTOR_MIN_USD and by_time >= self.BILL_FACTOR_MIN_USD:
            self._bill_factor = max(1.0, hourly / by_time)

    def _traffic_left_usd(self, progress: dict[str, Any] | None) -> float:
        """Скільки хост ще візьме за кадри недочитаного залишку черги, $.

        Залишок береться повністю, хоч частину бокс уже звантажив наперед:
        завищений трафік робить прогноз обережнішим, а не сліпим.
        """
        cost = offer_down_cost(self._offer or {})
        mb = plan_mb_per_page(self.plan)
        if cost <= 0 or mb <= 0:
            return 0.0
        return self._pages_left_in_queue(progress) * mb / 1024.0 * cost

    def _out_of_budget(self) -> bool:
        return self.spent_usd >= self.plan.budget_usd

    def _book_spend(self, handle: JobHandle, worst_case: float) -> None:
        """Записати оренду у СПІЛЬНИЙ журнал витрат.

        🔴 Бюджет наглядача жив у пам'яті процесу, тож дві паралельні сесії з
        `--budget 3.00` спокійно спалювали $6 — і жодна не бачила чужих витрат.
        Журнал уже існував (`core/budget.py`, атомарний `reserve_within_cap`),
        ним просто ніхто не користувався.

        Стеля тут навмисно велика: наш власний бюджет уже стереже `decide`, а
        це запис заради ВИДИМОСТІ між сесіями.
        """
        try:
            from gpurunner.core import budget as budget_mod

            budget_mod.reserve_within_cap(
                "vast", handle.id, round(float(worst_case), 4),
                cap=1e9, session=self.state.session, owner=self._owner,
            )
        except Exception as e:
            self._say(f"[supervise] ⚠ витрату не записано у спільний журнал: {e}")

    def _settle_spend(self, handle: JobHandle, actual: float) -> None:
        try:
            from gpurunner.core import budget as budget_mod

            budget_mod.settle("vast", handle.id, round(float(actual), 4))
        except Exception:
            pass

    def machine_wide_spend(self) -> float:
        """Скільки цього місяця вже заброньовано на Vast УСІМА сесіями."""
        try:
            from gpurunner.core import budget as budget_mod

            return float(budget_mod.month_committed("vast"))
        except Exception:
            return 0.0

    def _out_of_time(self) -> bool:
        return (time.monotonic() - self.started) / 3600.0 >= self.plan.max_hours

    def _machine_id(self) -> int | None:
        return machine_id_of(self._offer) if self._offer else None

    def _absorb(self, cs: CaseState, progress: dict[str, Any] | None, why: str) -> None:
        self.state.why = why
        if progress:
            cs.pages_done = int(progress.get("pages_done") or 0)
            cs.pages_failed = int(progress.get("pages_failed") or 0)
            cs.pages_per_hour = float(progress.get("pages_per_hour") or 0)
            cs.eta_sec = progress.get("eta_sec")
            _absorb_rate(cs, progress)
            self.state.shards = list(progress.get("shards") or [])
            if oom := int(progress.get("oom_events") or 0):
                cs.detail = f"OOM-подій {oom}"
        self.state.budget = self._budget_view()
        self.state.save()

    def _tail_left(self) -> list[tuple[str, int]]:
        """Незакінчені справи черги оренди по порядку: (ім'я, сторінок лишилось)."""
        by_name = {c.case: c for c in self.state.cases}
        out: list[tuple[str, int]] = []
        for c in (getattr(self, "_rent_queue", None) or self.plan.cases):
            cs = by_name.get(c.case)
            if cs is not None and (cs.status in ("done", "incomplete", "failed") or cs.complete):
                continue
            want = int((cs.n_pages_expected if cs is not None else 0) or c.n_pages or 0)
            done = int(cs.pages_done if cs is not None else 0)
            out.append((c.case, max(0, want - done)))
        return out

    def _note_tail(self, obs: Obs) -> None:
        """Що з хвоста не вміститься в бюджет — у стан і, коли змінилось, у журнал."""
        got = ne_vmistytsia(obs, self.cfg, self._tail_left())
        if got[0] and got[0] != getattr(self, "_ne_vmistytsia", ([], 0))[0]:
            names, over = got
            self.state.note(
                "budget_tail",
                f"за виміряним темпом ({obs.pages_per_hour:.0f} стор/год) не вміщаються "
                f"{len(names)} справ хвоста (≈{over} стор.) у бюджет ${self.cfg.budget_usd:.2f}: "
                f"бокс читає далі, доки є гроші, а недочитане візьме наступний захід",
                action="більше грошей на живий захід — `gpurunner htr budget --session "
                       f"{self.state.session} --usd N`")
        self._ne_vmistytsia = got

    def _budget_stop_action(self) -> str:
        names, _ = getattr(self, "_ne_vmistytsia", ([], 0))
        tail = [n for n, left in self._tail_left() if left > 0] or names
        rest = (f"; недочитано справ: {len(tail)} ({', '.join(tail[:8])}"
                + (" …" if len(tail) > 8 else "") + ")") if tail else ""
        # Це стеля ЗАХОДУ (`--budget`), а не баланс Vast: «поповнити
        # баланс» слали людині з $22 на рахунку (16.10.2026).
        return ("підняти --budget і перезапустити тим самим планом — прочитане забрано, "
                "решта в чекпоінтах R2" + rest)

    def _budget_view(self) -> dict[str, Any]:
        elapsed = (time.monotonic() - self.started) / 3600.0
        return {
            "cap_usd": round(self.plan.budget_usd, 4),
            # Частина `cap_usd`, що прийшла надбавками довісків. 🔴 Ключ є завжди
            # (і нулем): за ним `htr append --add-budget` відрізняє наглядача, що
            # надбавку додасть, від старшого, який мовчки її загубив би.
            "appended_usd": round(float(getattr(self, "_appended_usd", 0.0) or 0.0), 4),
            "spent_usd": round(self.spent_usd, 4),
            # Рахунок Vast за машини сесії (з трафіком і диском) і множник до
            # «ціна × час», яким прогноз множить ціну за годину.
            "billed_usd": None if self._billed_usd is None else round(self._billed_usd, 4),
            "bill_factor": round(self._bill_factor, 3),
            "max_hours": self.plan.max_hours,
            "elapsed_h": round(elapsed, 3),
            "will_fit": self.spent_usd < self.plan.budget_usd and elapsed < self.plan.max_hours,
            # Хвіст, що за виміряним темпом не вміщається в бюджет (відгук №23).
            "ne_vmistytsia": {"cases": len(self._ne_vmistytsia[0]),
                              "pages": self._ne_vmistytsia[1],
                              "names": self._ne_vmistytsia[0][:20]}
            if getattr(self, "_ne_vmistytsia", ([], 0))[0] else None,
            # Скільки на Vast цього місяця заброньовано ВСІМА сесіями — щоб
            # видно було чужі витрати, а не лише свої.
            "machine_wide_month_usd": round(self.machine_wide_spend(), 2),
            "rents": self.rents,
            "rents_wasted": self.rents_wasted,
            "max_rents": self.plan.max_rents,
            # Настінні часи оренди (UTC): перший інстанс і останнє гасіння.
            # Наш годинник, а не тарифікація Vast; гроші — `billed_usd`.
            "rent_started": _iso(self._first_rent_wall),
            # Між гасінням і наступною орендою `_rented_at` порожній — тобто
            # машини зараз немає, і час гасіння остаточний.
            "rent_ended": _iso(self._released_wall) if self._rented_at is None else None,
        }

    def _box_view(
        self,
        candidate: ScoredOffer,
        selection: Any,
        probe: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        offer = candidate.offer
        view = {
            "instance_id": self._handle.remote_id if self._handle else None,
            # Перебудова `box` після оренди не мусить губити вік бокса.
            "rented_at": self._box_rented_wall if self._handle else None,
            "machine_id": candidate.machine_id,
            "host_id": offer.get("host_id"),
            "gpu": offer.get("gpu_name"),
            "num_gpus": offer.get("num_gpus"),
            "geolocation": offer.get("geolocation"),
            "dph_total": offer_dph(offer),
            # Плата хосту за вхідний трафік: її немає в ціні за годину, а в
            # рахунку Vast вона буває більшою за саму карту.
            "inet_down_cost": offer_down_cost(offer),
            "traffic_usd": round(candidate.traffic_usd, 4),
            "claimed": boxes.claimed_from_offer(offer),
            # 🔴🔴 У `sizing` — розкладка, що РЕАЛЬНО ПОЇХАЛА на бокс, тобто
            # порахована воротами на живому залізі. Доти сюди клалась розкладка
            # з КАРТКИ ОФФЕРА, і стан систематично казав не те: «8 шардів ×
            # 5 потоків» на машині, де ворота дали 1 шард (139040, 2026-08-19),
            # і «16 × 3» там, де працювало 16 × 8. Агент, що читав стан замість
            # рядка `проба:` в лозі, діагностував по числу, якого не існувало.
            # План із картки лишається поруч: їхня різниця і є діагноз.
            "sizing": _sizing_view(self._gate_sizing or candidate.sizing),
            "sizing_planned": _sizing_view(candidate.sizing),
            # Що вибір ОБІЦЯВ: ціль, гарантований і модельний темп. Проти цього
            # числа наглядач звіряє факт (`underdelivers`).
            "target_pph": need_target_pph(self.plan),
            "target_here": (round(self._rent_need.target_here)
                            if self._rent_need is not None else None),
            "pph_sure": round(candidate.pph_sure),
            "pph_model": round(candidate.sizing.pages_per_hour),
            # Вага голосів заходу: калібровка (`htr.calibrate`) прогнозує темп
            # тією самою ціною рядка, якою його планували. Без неї три голоси
            # виглядали як дрейф моделі (22.10.2026: медіана 1.32 на свіжих).
            "voice_w": plan_voice_weight(self.plan),
            # Образ заходу вже стояв на цій машині — старт за її заміром.
            "image_cached": candidate.image_cached,
            "registry": (
                {"state": candidate.verdict.state, "reason": candidate.verdict.reason}
                if candidate.verdict else {"state": "unknown", "reason": "перша зустріч"}
            ),
        }
        if probe:
            view["measured"] = probe
        return view

    def _record_offer(
        self, offer: dict[str, Any], outcome: str, detail: str, *, cost_usd: float = 0.0,
        billed_sec: int | None = None,
    ) -> None:
        try:
            measured = dict(self._probe)
            if self._boot_sec is not None:
                measured["boot_sec"] = self._boot_sec
                # Підйом — про конкретний образ: він каже, що образ тепер у
                # кеші цього хоста (`boxes._boot_by_image`).
                measured["image"] = plan_image(self.plan)
            if self._upload_sec is not None:
                measured["upload_sec"] = self._upload_sec
            # Головне число реєстру: скільки ця машина ДАЛА НАСПРАВДІ. Без нього
            # запис про успіх не має ціни сторінки, і наступного разу ми знову
            # обираємо наосліп за карткою оффера.
            if self._measured_pph > 0:
                measured["pages_per_hour"] = round(self._measured_pph)
                # 🔴 З ЯКОГО МАТЕРІАЛУ це число. Темп залежить від жанру:
                # сповідка з її графами йде вдвічі повільніше за метрику на
                # тій самій машині (1562 проти 882 на Q RTX 6000). Без цієї
                # позначки замір виглядає універсальним, хоч він не такий.
                measured["pages_per_hour_case"] = self.plan.cases[0].case                     if self.plan.cases else ""
                # 🔴 Поруч із темпом кладемо ПЛОЩУ кадру, на якій він виміряний.
                # Саме цього бракувало, щоб перевірити питання «чи залежить темп
                # від розміру кадру» чесно: 04.09.2026 я вивів такий закон з
                # ОДНОГО раннього заміру (986 стор/год на 420-й секунді) і
                # помилився — сталий темп на тому самому боксі виявився 1764,
                # тобто вищий за прогноз моделі. Тепер число накопичується разом
                # із геометрією, і наступна спроба спиратиметься на вибірку.
                # Площа ТІЄЇ справи, чиє ім'я й рядки стоять поруч: максимум по
                # черзі приписував першій справі кадри найважчої (spr-6713:
                # 11.81 Мпікс у записі при своїх 7.21).
                measured["pages_per_hour_mpx"] = float(
                    getattr(self.plan.cases[0], "frame_mpx_median", 0) or 0
                ) if self.plan.cases else 0.0
                # 🔴 І РЯДКИ НА СТОРІНКУ — саме та величина, від якої темп
                # залежить на 80% (`A/(29+рядки)`). Читаються з мети, що вже
                # лежить на диску після забору; без забору — з плану.
                measured["pages_per_hour_lines"] = self._lines_per_page_done()
                # 🔴 І ГОЛОСИ: три голоси читають кожен рядок тричі, тож замір
                # без цього числа перенісся б на заходи з одним голосом утричі
                # заниженим (і навпаки).
                measured["pages_per_hour_voice_w"] = plan_voice_weight(self.plan)
                voices = plan_voice_names(self.plan)
                if voices:
                    measured["pages_per_hour_voices"] = list(voices)
            if self._uplink_mbs > 0:
                # 🔴 Канал до машини — окреме число від `net_mbps` проби: та
                # міряє шлях ХОСТА до бакета, а це НАШ аплінк до цієї машини.
                # Різниця між ними й є причина, з якої повільна доставка
                # виглядала як швидка машина.
                measured["uplink_mbs"] = round(self._uplink_mbs, 2)
                measured["uplink_via"] = self._uplink_via
            # ЯКИМ раннером зняте число: sha копії в ассетах, звірена на боксі.
            runner_sha = (self.plan.scripts_sha256 or {}).get("htr_case_run.py")
            if runner_sha:
                measured["runner_sha"] = runner_sha[:12]
            # Тривалість оренди за НАШИМ годинником: від миті, коли машина
            # стала нашою, до гасіння (жива — до цієї миті). Доти для керованих
            # боксів поле лишалось 0, і тривалість оренди з реєстру не
            # читалась ніяк.
            if billed_sec is None:
                if self._rent_open and self._rented_at is not None:
                    billed_sec = int(time.monotonic() - self._rented_at)
                else:
                    billed_sec = int(getattr(self, "_last_rent_sec", 0) or 0)
            boxes.record(
                boxes.observation_from_offer(
                    offer, outcome=outcome, measured=measured, detail=detail,
                    run_id=self._handle.id if self._handle else None,
                    case=self.plan.cases[0].case if self.plan.cases else None,
                    cost_usd=cost_usd, billed_sec=billed_sec,
                )
            )
        except Exception as e:
            self._say(f"[supervise] ⚠ реєстр не записав {outcome}: {e}")

    def _lines_per_page_done(self) -> float:
        """Медіана рядків на сторінку першої справи: з мети на диску, а коли її
        ще немає — з плану (мета попереднього прогону або ручка)."""
        from gpurunner.htr.plan_build import lines_per_page_from_meta

        if not self.plan.cases:
            return 0.0
        first = self.plan.cases[0]
        out_dir = getattr(first, "out_dir", "") or ""
        measured = lines_per_page_from_meta(Path(out_dir)) if out_dir else 0.0
        return measured or float(getattr(first, "lines_per_page_median", 0) or 0)

    def _record_box(self, outcome: str, detail: str) -> None:
        if self._offer:
            self._record_offer(self._offer, outcome, detail, cost_usd=self.spent_usd)

    def _settle(self) -> None:
        """Підбити захід, якщо його не завершило термінальне рішення."""
        self._destroy("захід завершено")
        with contextlib.suppress(Exception):
            self._await_orphans()     # що лишилось — `_orphans_left_flag` (людині)
        # Підсумок — з рахунку Vast (трафік і диск), якщо він уже є.
        self._refresh_bill(force=True)
        self.spent_usd = max(self.spent_usd, self._billed_usd or 0.0)
        self.state.budget = self._budget_view()
        if self.state.verdict:
            return
        incomplete = [c for c in self.state.cases if c.status == "incomplete"]
        failed = [c for c in self.state.cases if c.status == "failed"]
        done = [c for c in self.state.cases if c.status == "done"]
        if incomplete:
            why = (f"{len(done)} справ повні, {len(incomplete)} — ні: "
                   + "; ".join(f"{c.case} (бракує {c.missing_count})" for c in incomplete))
            if getattr(self, "_net_outage_seen", False):
                # 🔴 Лист 20.10.2026: ноутбук вийшов з мережі, і черга закрилась
                # «переглянути пропущені кадри», хоча більшість справ мала 0
                # сторінок не через аркуші, а через незабраний результат. Повтор
                # тієї самої команди все дочитав. Без мережі наглядача нестача —
                # питання забору, а не кадрів.
                self.state.finish(
                    "incomplete", why + " · за захід зникала мережа наглядача",
                    human_action="коли буде мережа — повторити ту саму команду: "
                                 "недочитане й незабране добереться; кадри "
                                 "переглядати не треба",
                )
            else:
                self.state.finish(
                    "incomplete", why,
                    human_action="переглянути пропущені кадри — догони їх не взяли, "
                                 "тобто це не OOM, а самі аркуші",
                )
        elif failed:
            self.state.finish("failed", f"{len(failed)} справ провалились")
        elif not done:
            # 🔴 Остання затичка проти вердикту «ok» без роботи. Раніше сюди
            # падала будь-яка справа, що не потрапила в жоден кошик (напр.
            # лишилась `running` після провалу забору) — і захід оголошував
            # успіх при нулі забраних сторінок. «Нічого не зроблено» ніколи не
            # є успіхом, навіть коли жодна гілка не поскаржилась.
            stuck = ", ".join(f"{c.case} ({c.status})" for c in self.state.cases) or "—"
            self.state.finish(
                "incomplete",
                f"жодної справи не доведено до кінця; стан справ: {stuck}",
                human_action="подивитись `incidents` у стані: захід завершився, "
                             "не давши результату — це не успіх",
            )
        else:
            self.state.finish(
                "ok",
                f"{len(done)} справ прогнано повністю за ${self.spent_usd:.2f}",
            )


def run_plan(plan: Plan, *, session: str | None = None, tick_sec: int = TICK_SEC) -> int:
    return Supervisor(plan, session=session, tick_sec=tick_sec).run()


#: Файли, які раннер ПЕРЕПИСУЄ по ходу справи. Їх фінальний забір мусить
#: оновити, решту (тексти сторінок) — ні: вони незмінні, і зайве копіювання
#: коштувало б часу на десятках тисяч файлів.
_REFRESHABLE = ("htr_case_summary.json", "_progress.json", "_status.json")


def _stamp_case_key(out_dir: Path, case_key: str, *, local_dir: str = "") -> int:
    """Проставити шифру справи в мету забраного прогону (і в теки голосів).

    🔴 Це остання точка, де шифра ще відома. На боксі `case_dir` — шлях
    орендованого контейнера (`/tmp/htrcase/pages_dl_NN`), і після зачистки від
    справи лишається саме ІМʼЯ ТЕКИ. Доки ключ не ставився, зв'язок декоду з
    книгою тримався на розборі цього імені — а нерозібране ім'я дає не помилку,
    а ТИШУ: справа виглядає непрочитаною. Замір 2026-08-19: 909 прогонів,
    `case_key` мали 7.

    Тека голосу (`<справа>-diak_v4`) — окремий прогін для реєстру, тож ключ їй
    потрібен так само. Наявний непорожній ключ не чіпаємо: рішення людини й
    ремонт сильніші за автомат.

    `local_dir` — тека, з якої план пакував кадри. Вона заміняє `case_dir`,
    лише якщо той мертвий (шлях боксу): 8591 після забору лишився з
    `/tmp/htrcase/pages_dl_01`, і полагодити його довелось руками.
    """
    local = local_dir.replace("\\", "/") if local_dir and Path(local_dir).is_dir() else ""
    if not case_key and not local:
        return 0
    targets = [out_dir, *sorted(out_dir.parent.glob(f"{out_dir.name}-*"))]
    n = 0
    for d in targets:
        mp = d / "_htr_meta.json"
        if not mp.is_file():
            continue
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        changed = False
        if case_key and not str(meta.get("case_key") or "").strip():
            meta["case_key"] = case_key
            changed = True
        cur = str(meta.get("case_dir") or "")
        if local and (not cur or not Path(cur).is_dir()):
            meta["case_dir"] = local
            meta["case_dir_note"] = "тека, з якої план пакував кадри (забір наглядача)"
            changed = True
        if not changed:
            continue
        tmp = mp.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + chr(10),
                       encoding="utf-8")
        tmp.replace(mp)
        n += 1
    return n


def _have_file(out_dir: Path, rel: str, size: int, *, flatten: bool) -> bool:
    """Чи лежить файл виводу машини вдома тим самим розміром."""
    target = Path(os.path.normpath(out_dir / _remap(Path(rel), out_dir, flatten=flatten)))
    try:
        return target.stat().st_size == size
    except OSError:
        return False


def _append_add_usd(raw: dict[str, Any]) -> float:
    """Надбавка бюджету, яку несе рядок довіска (`htr append --add-budget`), $.

    Порожньо, нуль, від'ємне чи сміття — нуль: рядок старшої команди грошей не
    несе, і тоді діє лише перевірка, чи сторінки влазять у наявний залишок.
    """
    try:
        add = float(raw.get("add_budget_usd") or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return add if math.isfinite(add) and add > 0 else 0.0


def _raise_budget(sup: Any, add_usd: float) -> None:
    """Підняти межу живого заходу на надбавку довіска: план, `cfg` і облік надбавок."""
    # План заморожений — заміна, а не присвоєння. Список `cases` той самий
    # об'єкт (на нього дивиться `_rent_queue`), тож довісок у ньому лишається.
    sup.plan = dataclasses.replace(sup.plan, budget_usd=float(sup.plan.budget_usd) + add_usd)
    cfg = getattr(sup, "cfg", None)
    if cfg is not None:
        sup.cfg = dataclasses.replace(cfg, budget_usd=sup.plan.budget_usd)
    sup._appended_usd = float(getattr(sup, "_appended_usd", 0.0) or 0.0) + add_usd


def _append_forecast_usd(sup: Any, pages: int) -> tuple[float, float] | None:
    """(підсумок заходу $, темп стор/год), якщо довісити ще `pages` сторінок.

    Рахується ТИМ САМИМ прогнозом, яким `decide` гасить бокс
    (`Obs.projected_total_usd`): витрачене + решта черги разом із довіском за
    сталим темпом + розгін на кожну справу попереду + трафік кадрів. Інша
    формула тут означала б, що довісок, прийнятий «за нашим рахунком», за
    хвилину гаситься «за їхнім» — саме цей розрив і зупинив захід 14.11.2026.

    None — прогнозувати нема з чого (машини ще немає, ціна чи темп невідомі).
    Тоді перевірка мовчить, а гроші стереже `decide`, щойно темп дозріє.
    """
    dph_fn = getattr(sup, "_dph", None)
    dph = (dph_fn() if callable(dph_fn) else 0.0) * float(getattr(sup, "_bill_factor", 1.0) or 1.0)
    if dph <= 0 or pages <= 0:
        return None
    progress = dict(getattr(sup, "_box_progress", None) or {})
    queue = getattr(sup, "_rent_queue", None) or sup.plan.cases
    queue_total = sum(int(getattr(c, "n_pages", 0) or 0) for c in queue) + pages
    passed_fn = getattr(sup, "_queue_pages_passed", None)
    passed = passed_fn(progress) if callable(passed_fn) and progress else 0
    traffic = 0.0
    with contextlib.suppress(Exception):
        traffic = sup._traffic_left_usd(progress)
        mb = plan_mb_per_page(sup.plan)
        traffic += pages * mb / 1024.0 * offer_down_cost(getattr(sup, "_offer", None) or {})
    if progress and "cases_total" in progress:
        # довішена справа — ще один розгін попереду
        with contextlib.suppress(TypeError, ValueError):
            progress["cases_total"] = int(progress["cases_total"]) + 1
    obs = Obs(progress=progress or None, spent_usd=float(sup.spent_usd), dph=dph,
              traffic_left_usd=traffic, queue_pages_total=queue_total,
              queue_pages_before=passed)
    if obs.throughput_settled:
        pph = obs.steady_pages_per_hour or obs.pages_per_hour
        return obs.projected_total_usd(), pph
    # Дозрілого заміру ПОТОЧНОЇ справи немає (бокс щойно взяв нову) — беремо
    # найкращий дозрілий темп цієї оренди, без розгону: прогноз оптимістичний,
    # тож відмова за ним — уже напевно нестача.
    pph = float(getattr(sup, "_measured_pph", 0.0) or 0.0)
    if pph <= 0:
        return None
    done = int(progress.get("pages_done") or 0)
    left = max(0, queue_total - passed - done)
    return float(sup.spent_usd) + left / pph * dph + traffic, pph


def _appended_case(raw: dict[str, Any], name: str, pages: int) -> CasePlan:
    """Справа довіска — з усіма полями, які мала в СВОЄМУ плані.

    🔴 Доти довісок переносив поля вибірково й губив решту. 08.10.2026 (живий
    захід ф.224) так загубився `flatten_out`: довішені справи прочитано
    повністю, але вони лягли сирою розкладкою раннера (`out/`, `out-diak_v6/`)
    замість пласкої теки з сестринськими гілками голосів, і для конвеєра
    споживача були порожнечею без помилки. Тепер команда кладе в чергу всю
    справу (`plan_case`), а тут береться кожне поле, яке знає `CasePlan`.
    Запис без `plan_case` (черга старшої команди) читається як раніше.
    """
    whole = raw.get("plan_case")
    if isinstance(whole, dict):
        known = {f.name for f in dataclasses.fields(CasePlan)}
        kw = {k: v for k, v in whole.items() if k in known}
        kw["case"] = name
        kw["n_pages"] = pages or int(kw.get("n_pages") or 0)
        return CasePlan(**kw)
    return CasePlan(
        case=name,
        pages_url=str(raw.get("pages_url") or ""),
        n_pages=pages,
        out_dir=str(raw.get("out_dir") or ""),
        case_key=str(raw.get("case_key") or ""),
        local_dir=str(raw.get("case_dir") or ""),
        ckpt_urls=list(raw.get("ckpt_urls") or []),
        resume_urls=list(raw.get("resume_urls") or []),
        pages_bytes=int(raw.get("pages_bytes") or 0),
        pages_parts=[dict(p) for p in (raw.get("pages_parts") or [])],
        pages_path=str(raw.get("pages_path") or ""),
        ckpt_prefix=str(raw.get("ckpt_prefix") or ""),
        ckpt_slots=int(raw.get("ckpt_slots") or 0),
        params=dict(raw.get("params") or {}),
    )


def _remap(rel: Path, out_dir: Path, *, flatten: bool) -> Path:
    """Куди лягає файл із виводу раннера відносно `out_dir`.

    Без `flatten` — як є. З ним `out/x.txt` стає `x.txt`, а `out-diak_v4/x.txt`
    їде в сестринську теку `<справа>-diak_v4/`: саме такої розкладки чекає
    конвеєр споживача, і без неї готовий результат для нього невидимий.
    """
    if not flatten or not rel.parts:
        return rel
    head, rest = rel.parts[0], Path(*rel.parts[1:]) if len(rel.parts) > 1 else Path()
    if head == "out":
        return rest or Path(rel.name)
    if head.startswith("out-"):
        suffix = head[len("out-"):]
        return Path("..") / f"{out_dir.name}-{suffix}" / (rest or Path(rel.name))
    return rel


def _retire_foreign_model(out_dir: Path, src: Path, say: Any = print) -> None:
    """Текст ІНШОЇ моделі в теці — відкласти в `_prev_<модель>/`, а не змішати.

    🔴🔴 Розкладання пропускає наявні `*.txt` («перший запис виграє»), а мету
    перезаписує. 23.09.2026 у 19 теках так лягла мета Писаря v17 поверх тексту
    Скриби v6: звірка бачила «повно» й «v17», а на диску був старий латинський
    текст. Старий декод не видаляється (з нього, наприклад, беруть засів
    сегментації) — він переїжджає поруч і перестає видавати себе за новий.
    """
    from gpurunner.supervise.verify import meta_reading

    # Читання, а не лише модель: та сама модель з іншою висотою сегментації —
    # теж інший текст, і він мусить лягти начисто (відгук 18.10.2026).
    old = meta_reading(out_dir)
    new = meta_reading(src) or meta_reading(src / "out") if src.is_dir() else ""
    if not old or not new or old == new:
        return
    tag = re.sub(r"[^A-Za-z0-9._-]+", "-", old).strip("-") or "model"
    dest = out_dir / f"_prev_{tag}"
    moved = 0
    for item in sorted(out_dir.rglob("*")):
        if not item.is_file() or dest in item.parents or any(
                p.name.startswith("_prev_") for p in item.parents):
            continue
        if item.suffix == ".txt" or item.name.startswith("_htr_meta")                 or item.name in _REFRESHABLE:
            target = dest / item.relative_to(out_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(item), str(target))
            moved += 1
    if moved:
        say(f"[supervise] {out_dir.name}: текст моделі {old} ({moved} файлів) → "
            f"{dest.name}/ — нова модель {new} кладеться начисто")


def _is_refreshable(target: Path) -> bool:
    """Чи можна затерти вже наявний файл свіжішою версією.

    🔴 Правило «перший запис виграє» слушне для `*.txt` і хибне для підсумку:
    аварійний забір кладе ЧАСТКОВИЙ `htr_case_summary.json` (`complete: false`,
    список пропущених), і після переоренди він заслоняв фінальний повний — тож
    наглядач оголошував доведену до кінця справу неповною.
    """
    name = target.name
    return name in _REFRESHABLE or name.startswith("_htr_meta")


def _slug(name: str) -> str:
    """Те саме перетворення імені справи, що й у раннері."""
    keep = "".join(ch for ch in str(name) if ch.isalnum() or ch in "-_.")
    return keep[:64] or "case"
