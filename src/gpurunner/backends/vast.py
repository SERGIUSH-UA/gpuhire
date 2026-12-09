"""VastBackend — rent a GPU on the Vast.ai marketplace, run the job, pull results over SFTP.

Vast.ai is a marketplace, not a batch service: you *rent a box by the hour*. So
the lifecycle differs from Kaggle/Modal/Colab in one important way — **the meter
keeps running until the instance is destroyed**, not until the job finishes. That
shapes every decision here:

  - ``submit`` blocks until the container is up, uploads inputs over SFTP, then
    drops a ``GO`` sentinel that releases the onstart script. Without that
    handshake the job would start before its data arrived.
  - ``status`` reports the *job's* state (from ``_status.json`` on the box) and
    the accrued cost so far ($/h × uptime).
  - ``fetch_outputs`` pulls ``/kaggle/working`` and, when asked, destroys the box.
  - ``cancel`` destroys the instance — that is the only thing that stops billing.

Like the Colab backend, the remote side **emulates the Kaggle filesystem**
(``/kaggle/input/<slug>``, ``/kaggle/working``) and then executes
``job.render_remote_code(params)`` verbatim, so jobs need no Vast-specific code.

REST API (paths verified against vast-ai/vast-cli ``vast.py``):
  ``POST /bundles/``                    search offers  → ``{"offers": [...]}``
  ``PUT  /asks/<offer_id>/``            create instance → ``{"new_contract": <id>}``
  ``GET  /instances/<id>/?owner=me``    instance detail → ``{"instances": {...}}``
  ``DELETE /instances/<id>/``           destroy (stops billing)
  ``POST /instances/<id>/ssh/``         attach an SSH pubkey to a live instance
  ``PUT  /instances/request_logs/<id>/``container logs → ``{"result_url": ...}``

Backend-only params (read from the RAW params, before ``validate_params`` strips
unknown keys): ``inputs`` ``inputs_via`` ``image`` ``disk`` ``max_price`` ``max_hours``
``autodestroy_hours`` ``num_gpus``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import posixpath
import secrets
import stat
import textwrap
import time
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar, NoReturn

from gpurunner.auth.vast import API_BASE
from gpurunner.backends import vast_market
from gpurunner.core import boxes, claims, print_engine, train_out
from gpurunner.core.backend import (
    AuthError,
    Backend,
    BackendError,
    NetworkError,
    SearchQuotaExceeded,
    SshAuthRejected,
)
from gpurunner.core.inputs import resolve_inputs
from gpurunner.core.job import Job
from gpurunner.core.models import BalanceReport, JobHandle, JobStatus, StatusReport
from gpurunner.core.offer_score import Need, Selection, select_offers, target_cores_floor

#: Remote paths. ``/kaggle/*`` is the shim every job already knows how to use.
REMOTE_ROOT = "/workspace/gpurunner"
REMOTE_INPUT = "/kaggle/input"
REMOTE_WORKING = "/kaggle/working"

#: gpurunner GPU name → Vast ``gpu_name`` filter value.
_GPU_TO_VAST: dict[str, str | None] = {
    "any": None,
    "T4": "Tesla T4",
    "L4": "L4",
    "RTX2080Ti": "RTX 2080 Ti",
    "RTX3090": "RTX 3090",
    "RTX4090": "RTX 4090",
    "RTX4060Ti": "RTX 4060 Ti",
    "RTX3060Ti": "RTX 3060 Ti",
    "RTX5060Ti": "RTX 5060 Ti",
    "V100": "Tesla V100",
    # Той самий чип, що V100 (Volta), — під `-p gpus=V100,TitanV,GV100`.
    "TitanV": "Titan V",
    "GV100": "Quadro GV100",
    # Ampere з заміром рівня V100 на PP-голосах (fp32, 11 заходів до 18.11.2026);
    # з fp16 — замір першої партії обходу ф.2.
    "A4000": "RTX A4000",
    "QRTX6000": "Q RTX 6000",
    "QRTX8000": "Q RTX 8000",
    "A5000": "RTX A5000",
    "A6000": "RTX A6000",
    "A100": "A100 PCIE",
    "H100": "H100 PCIE",
    # Датацентрові SXM-карти й L40S: потрібні тренам (kraken_train), яким мало
    # PCIe-версій; в HTR-шляху не вживаються (стеля $0.365 їх і так не пустить).
    "A100SXM": "A100 SXM4",
    "H100SXM": "H100 SXM",
    "H200": "H200",
    "L40S": "L40S",
}

#: Torch+CUDA preinstalled, python3/pip present. Overridable with ``-p image=…``.
DEFAULT_IMAGE = "pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime"
#: Образ під плани з середовищем рушіїв з маніфесту Нишпорки
#: (`engine_requirements`): базовий образ самого Vast, «попередньо закешований на
#: багатьох машинах», з torch 2.14.0+cu126 у `/venv/main` — рівно той torch, що
#: ставить `nysh htr install` під kraken 7.1.1; cu126 тримає sm_70 (V100).
#: Заміри 04.10.2026: SSH через 55–421 с від оренди (не скрізь закешований —
#: решта часу тягнуться шари), рушії — 16–19 с. Для порівняння: torch 2.14
#: колесом на pytorch/pytorch:2.4.1 — від 790 с до обриву на тайм-ауті, а свіжий
#: pytorch/pytorch:2.14.0-cuda12.6 хост за 360 с не стягнув зовсім. Перепис по
#: хостах — `docs/vast-engine-env.md`. Якщо Vast оновить тег на інший torch,
#: бокс поставить 2.14 колесом — повільно, але правильно.
ENGINE_IMAGE = "vastai/pytorch:cuda-12.6.3-auto"
#: 🖨 Образ друку (`engine=paddle_vl`) — той самий закешований образ Vast, що
#: й для рушіїв: свій venv друку (Paddle + vLLM з власним torch) раннер ставить
#: поверх, тож torch образу тут не важить — важать CUDA 12.6 і кеш на хостах.
#: 🔴 Перша проба 12.10.2026 стояла на `pytorch/pytorch:2.6.0-cuda12.6-…`: хост
#: 6 хвилин тягнув його шари й був погашений як `slow_boot` — образу, якого
#: на хості немає, друк не потребує.
PRINT_IMAGE = ENGINE_IMAGE
#: Найстаріша CUDA драйвера хоста (`cuda_max_good`), яку тягне образ.
IMAGE_MIN_CUDA = {DEFAULT_IMAGE: 12.1, ENGINE_IMAGE: 12.6}


def image_for(params: dict[str, Any]) -> str:
    """Образ контейнера: явний `image`, інакше — за тим, що ставитиме бокс.

    План без `engine_requirements` (Нишпорка до 0.25) їде старим образом і
    старим шляхом установки — сумісність в обидва боки.
    """
    if params.get("image"):
        return str(params["image"])
    if print_engine.is_print(params):
        return PRINT_IMAGE
    return ENGINE_IMAGE if params.get("engine_requirements") else DEFAULT_IMAGE


def min_cuda_for(params: dict[str, Any]) -> float:
    """Мінімальна CUDA драйвера хоста під образ цього заходу."""
    if params.get("min_cuda"):
        return float(params["min_cuda"])
    return IMAGE_MIN_CUDA.get(image_for(params), 12.1)

DEFAULT_DISK_GB = 60
DEFAULT_MAX_HOURS = 12

#: Скільки бокс чекає забору після job'а, якщо викликач не сказав свого.
#: Наглядач свого каже завжди (`Plan.autodestroy_hours`, 0.5).
DEFAULT_AUTODESTROY_HOURS = 2.0

#: Скільки чекати, поки onstart скаже, чи звів дедлайн-кілер (`_check_self_destruct`).
SELF_DESTRUCT_CHECK_SEC = 60.0

#: Груба відсічка мертвих хостів у пошуку. Не приймач: заявленій швидкості в
#: картці вірити не можна (див. ``search_offers``).
DEFAULT_MIN_INET_DOWN = 100.0

#: Понад стільки виключених машин `notin` у запит не кладемо — лишається
#: клієнтський відсів.
_MAX_NOTIN = 50

_HEARTBEAT_STALE = timedelta(minutes=10)
#: Загальна стеля очікування SSH.
#:
#: 🔴 Тут важливо НЕ плутати два різні провали. Відмова ключа розпізнається
#: окремо й виходить негайно — саме вона колись коштувала 15 хвилин оплаченого
#: очікування. А от повільний старт контейнера — це не поломка: хост тягне
#: 3-гігабайтний образ своїм каналом, і на холодній машині це законно триває
#: довше за здорові 40-60 секунд. Спроба зробити тут «швидко» (420 с) одразу
#: дала хибний вирок справній машині 2026-08-11.
_SSH_WAIT_TIMEOUT = 900
#: Скільки терпіти відмову ключа після повторної прив'язки (API інколи
#: доносить ключ із запізненням).
#: 🔴 Підняте 90 → 240 разом із прогрес-обізнаністю. Дев'яносто секунд
#: вистачало лише на миттєву прив'язку ключа; на боксі, що ще ставить пакети,
#: це означало вирок справній машині (див. гілку `SshAuthRejected`).
_SSH_AUTH_GRACE = 240
#: Спроби проби заліза і пауза між ними, с (див. `probe_box`).
_PROBE_ATTEMPTS = 3
_PROBE_RETRY_SEC = 20
#: 🔴 Скільки терпіти бокс, який ще не дав контейнера — рахуючи `loading`.
#:
#: Підказка самого Vast: підйом триває «близько 30 секунд, якщо образ повністю
#: закешований, і **від хвилин до годин**, якщо ні». Тобто затяжний `loading`
#: означає рівно одне: на цьому хості нашого образу немає, і ми платимо за
#: його викачування. Замір 2026-08-11: бокс 9 хвилин показував
#: `Pulling from pytorch/pytorch` і не почав роботи.
#:
#: Правило користувача (уточнено 2026-08-11): **шість хвилин** — і гасимо,
#: беремо інший. Спершу стояло три, але це відсіювало й ті хости, що просто
#: тягнуть образ по повільному каналу і за хвилину-другу почали б рахувати:
#: переоренда коштує ВЛАСНОГО холодного старту (~8 хв), тобто дорожча за
#: очікування. Шість — компроміс: чужий `docker pull` на 9+ хвилин ловиться,
#: а нормальний повільний підйом уже ні.
_BOOT_STUCK_SEC = 360
#: 🔴 Скільки чекати SSH ПІСЛЯ того, як Vast сказав `running`.
#:
#: Це окреме число, бо це вже інша хвороба. Поки інстанс `created`/`loading`,
#: чекати законно — хост тягне образ. Але коли статус став `running`, а
#: `status_msg` каже «success, running pytorch/…», контейнер УЖЕ живий: SSH на
#: ньому підіймається за секунди. Замір 2026-08-11: бокс 13 хвилин показував
#: `running, success`, а наглядач мовчки добивав свої 900 с загального
#: таймауту — тринадцять хвилин оренди за нуль роботи.
#: 🔴 Піднято 180 → 360 разом із порогом підйому (рішення користувача,
#: 2026-08-11). Замір того ж дня: контейнер у Чилі працював 261 с, SSH не
#: відповідав — машину знищено й забанено, а це була друга й остання оренда
#: заходу. Для порівняння, успішний бокс на спр.114 узагалі піднявся за 208 с.
#: Тобто стеля відсікала не хворі хости, а повільний проксі Vast — і коштувала
#: цілого заходу.
_SSH_AFTER_RUNNING_SEC = 360
_PROBE_TIMEOUT = 90
#: Запас понад `max_hours` для безумовного дедлайн-кілера: доробити хвіст,
#: віддати результат і дати наглядачу забрати його штатно.
_DEADLINE_GRACE_SEC = 1800
#: Стеля на ВЕСЬ забір і на одне читання. Без них завмерле з'єднання вішає
#: наглядача назавжди (див. `fetch_outputs`). 62 МБ їдуть секунди, кілька ГБ —
#: хвилини, тож година на забір і хвилина на читання — це стеля аварії, а не
#: робочий режим.
FETCH_DEADLINE_SEC = 3600.0

FETCH_READ_TIMEOUT_SEC = 60.0
#: Скільки хвилин стоп-кран `NOSTOP` вважається свіжим. Свіжий кран ВІДКЛАДАЄ
#: самознищення (сторож на боксі чекає), протухлий уже ні: той, хто його
#: поставив, більше не з нами.
_NOSTOP_FRESH_MIN = 30
#: Як часто забір підновлює кран. Сторож чекає, поки кран свіжий, і гасить бокс,
#: щойно той протух, а забір законно триває до години (`FETCH_DEADLINE_SEC`):
#: без підновлення довгий забір обривався б посеред качання.
NOSTOP_REFRESH_SEC = 300.0
#: Знищення з самого бокса: стільки спроб із такою паузою. Один мережевий збій у
#: мить дедлайну інакше означав би бокс, що горить далі вже без жодного сторожа.
#: Вдала спроба гасить бокс разом зі скриптом, тож зайвих спроб на живому
#: інстансі не буває.
_DESTROY_TRIES = 30
_DESTROY_PAUSE_SEC = 60

#: 🔴 Скільки щойно створений інстанс має право НЕ існувати у видачі API.
#: `GET /instances/<id>/` і список кілька хвилин після оренди віддають порожньо,
#: а `DELETE` — 404. Тож «немає» і «404» про інстанс молодший за це вікно —
#: не доказ знищення (те саме вікно, що `Cfg.fresh_rent_grace_sec` наглядача).
BOX_VISIBLE_GRACE_SEC = 300.0
#: Скільки щонайменше перевіряти, що знищений інстанс справді зник.
DESTROY_CONFIRM_SEC = 180.0
#: Крок опитування під час перевірки знищення.
DESTROY_POLL_SEC = 10.0
#: Не частіше за це повторювати `DELETE` інстансу, який досі видно.
REDELETE_SEC = 30.0
#: Скільки спостережень «немає» поспіль потрібно про інстанс із відомим віком.
DESTROY_ABSENT_STREAK = 2
#: Пошук інстансу неоднозначної оренди: після вікна видимості (від миті
#: провалу `PUT`) ще стільки чекати хоч одного успішного списку, перш ніж
#: оголосити «не перевірено». Невдалий список — не «нічого не створено».
AMBIGUOUS_LIST_GRACE_SEC = 60.0

#: Стани, у яких контейнер уже або ще ЙДЕ: карта зайнята навіть при
#: `intended_status=stopped` (зупинка в процесі). `created`/`scheduling`
#: зупиненого інстансу контейнера не мають — там платиться лише диск; без
#: зупинки вони, як і все невідоме, рахуються картою (`billing_of`).
_GPU_LIVE_STATES = frozenset({"running", "loading"})


def billing_of(inst: dict[str, Any]) -> str:
    """За що платиш за цей інстанс: `"gpu"` (карта) чи `"disk"` (лише диск).

    🔴 Будь-який рядок `GET /instances/` тарифікується, доки його не знищено:
    зупинений (`intended_status=stopped`) — за диск (`storage_total_cost`), решта
    — за карту. Інцидент 07.12.2026: інстанс 63929407 88 годин стояв
    `exited`/`stopped`, а всі перевірки «що горить» брали лише
    running/loading/created і казали «нічого».

    «Лише диск» — тільки коли контейнер стоїть І Vast вважає інстанс зупиненим
    (`intended_status` або `cur_state` = `stopped`). Невідомий стан — карта:
    помилитись у бік більшої суми дешевше, ніж у бік «не горить».
    """
    actual = str(inst.get("actual_status") or "").lower()
    intended = str(inst.get("intended_status") or "").lower()
    cur = str(inst.get("cur_state") or "").lower()
    if actual in _GPU_LIVE_STATES:
        return "gpu"               # контейнер іде — карта зайнята, хоч би й просили зупинити
    if "stopped" in (intended, cur):
        return "disk"              # зокрема created/scheduling зупиненого: контейнера немає
    return "gpu"


def burn_dph_of(inst: dict[str, Any]) -> float | None:
    """Скільки інстанс коштує за годину просто зараз, $/год; `None` — невідомо.

    Карта — `dph_total`; зупинений — `storage_total_cost` (Vast віддає його в
    $/год). Поля немає — `None`, а не нуль і не ціна карти: вигадане число тут
    читалось би як заміряне.
    """
    key = "dph_total" if billing_of(inst) == "gpu" else "storage_total_cost"
    raw = inst.get(key)
    if raw is None or raw == "":
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _start_ts(inst: dict[str, Any]) -> float | None:
    """Unix-час створення інстансу з його рядка (`start_date`), якщо є."""
    try:
        ts = float(inst.get("start_date") or 0)
    except (TypeError, ValueError):
        return None
    return ts or None


def _kill_hint(instance_id: str | int) -> str:
    """Як погасити інстанс руками — однаково в усіх гучних повідомленнях."""
    return (f"знищити: gpurunner burn --destroy {instance_id} "
            f"(або https://cloud.vast.ai/instances/), перевірити: gpurunner burn")


class DestroyUnconfirmed(BackendError):
    """`DELETE` відіслано, але зникнення інстансу не підтверджено — він може
    ТАРИФІКУВАТИСЬ. Несе `instance_id`, `destroyed=False`, `outcome`."""


class DestroyUnconfirmedOffline(DestroyUnconfirmed, NetworkError):
    """Не підтверджено, бо лежить НАША мережа: API не відповідав саме через
    обрив. Це водночас `NetworkError` — `net.retry_through_outage` чекає мережу
    й повторює гасіння, а не здається за `DESTROY_CONFIRM_SEC`."""

#: 🔴🔴 Абсолютна стеля ціни картки, $/год. Не параметр і не дефолт: параметри
#: забуваються, дефолти обходяться старими планами. Виміряна причина: заходи
#: раз за разом брали 3-4-карткові збірки по $0.50/год, бо перевірка «за тисячу
#: сторінок» дорогу-швидку карту ПРОПУСКАЄ. Усе, що ми рахуємо (RTX 3090, P40,
#: 4070, 2080), лежить нижче цієї межі з запасом.
ABSOLUTE_MAX_DPH = 0.365

#: 🏋 Сценарій ТРЕНУ — окремий від розпізнавання (рішення дослідника 07.11.2026:
#: «для трену має бути інший сценарій ніж розпізнавання»). `ABSOLUTE_MAX_DPH`
#: рахована від ціни сторінки HTR, де бокси орендуються десятками; трен — одна
#: оренда на годину-дві, і там час дорожчий за різницю в ціні години. Тож job, що
#: оголосив `vast_scenario = "train"`, без `--gpu` бере сильну карту за пріоритетом
#: (перша, що здається на ринку) і має власну стелю на карту. Явні `--gpu` і
#: `-p above_ceiling_per_card` перебивають обидва; HTR-шляхів це не торкається.
TRAIN_GPUS = ("A100SXM", "A100", "H100SXM", "H100")
TRAIN_MAX_DPH = 1.00
#: Скільки недоступних офферів поспіль `submit` відкладає, перш ніж здатись.
_TAKEN_RETRIES = 6


def is_train_job(job: Any) -> bool:
    """Job іде сценарієм трену (`vast_scenario = "train"`), а не правилами HTR."""
    return getattr(job, "vast_scenario", "") == "train"

#: Порти, які просимо прокинути з контейнера НАЗОВНІ при кожній оренді.
#: 🔴 Тільки при оренді: доданий пізніше порт вимагає перестворення інстансу,
#: тобто іншої машини за інші гроші. Зараз тут один — склад `htr/origin.py`,
#: яким їдуть і дані на машину, і результат додому.
DIRECT_PORTS = (8752,)

#: Скільки байтів тягне паралельна проба боксу: 8 діапазонів по 4 МіБ.
PAR_PROBE_BYTES = 8 * 4 * 2 ** 20

_NUMERIC_PROBE_KEYS = frozenset(
    {
        "cores", "cores_all", "ram_gb", "vram_total_mb", "vram_free_mb",
        "vram_free_min_mb", "n_gpus", "disk_free_gb", "net_bps", "net_par_bps",
        "net_par_got",
        # Квота КОНТЕЙНЕРА з cgroup: `cores` (nproc) і `ram_gb` (free) — про
        # хост, і на боксах, де продано частку, розходяться в рази.
        "cores_quota", "ram_limit_gb",
    }
)


#: Слова, якими Vast описує брак коштів у тілі 400. Список навмисно вузький:
#: хибне спрацювання тут спиняє захід, тоді як пропуск лише повертає стару
#: поведінку («оффер зайняли») — тобто помилятись дешевше в бік мовчання.
_NO_CREDIT_MARKERS = (
    "insufficient credit",
    "insufficient funds",
    "insufficient balance",
    "not enough credit",
    "no credit",
    "negative balance",
    "add credit",
    "payment method",
    "billing",
)


def _looks_like_no_credit(e: Exception) -> bool:
    """Чи це 400 «немає грошей», а не 400 «оффер уже зайняли».

    Обидва приходять однаковим кодом, і розрізняє їх лише тіло відповіді.
    Дивимось і в `body` (його зберігає `_request_once`), і в текст помилки:
    у тіла є шанс бути порожнім, якщо Vast відповів без JSON.
    """
    haystack = f"{getattr(e, 'body', '') or ''} {e}".lower()
    return any(marker in haystack for marker in _NO_CREDIT_MARKERS)


def offer_compute_cap(offer: dict[str, Any]) -> float:
    """Compute capability карти з оффера Vast: поле `compute_cap` — ціле ×100 (750 = 7.5).

    Немає поля або воно не число — 0.0, тобто «невідомо»: за заданого мінімуму
    такий оффер не проходить.
    """
    try:
        raw = float(offer.get("compute_cap") or 0)
    except (TypeError, ValueError):
        return 0.0
    return raw / 100.0 if raw >= 20 else raw


class VastBackend(Backend):
    """Run jobs on rented Vast.ai instances."""

    name: ClassVar[str] = "vast"
    gpu_choices: ClassVar[tuple[str, ...]] = tuple(_GPU_TO_VAST.keys())
    default_gpu: ClassVar[str] = "RTX3090"

    def __init__(self) -> None:
        self._key: str | None = None

    # ---- public API -------------------------------------------------------

    def check_auth(self) -> None:
        from gpurunner.auth import vast as vast_auth

        vast_auth.require_ssh_key()
        self._api_key()
        vast_auth.verify()

    def default_gpu_for(self, job: Job) -> str:
        """Карта без `--gpu`: трен — перша з `TRAIN_GPUS`, решта — `default_gpu`."""
        return TRAIN_GPUS[0] if is_train_job(job) else self.default_gpu

    def submit(self, job: Job, params: dict[str, Any], *, gpu: str) -> JobHandle:

        if gpu not in self.gpu_choices:
            raise ValueError(
                f"Unsupported gpu '{gpu}' for vast backend. Choose from: {self.gpu_choices}"
            )
        if self.name not in job.supported_backends:
            raise BackendError(f"Job {job.name!r} does not declare 'vast' in supported_backends")

        opts = _backend_opts(params, job)
        # 🔴 Оффер, якого вже немає, — не кінець заходу. 14.11.2026 пошук шість
        # разів поспіль віддавав оффер 31632904 («no_such_ask … is not
        # available»), `submit` брав саме його, казав «беру наступного
        # кандидата» і виходив, нікого не взявши, — хоча нижче в тій самій
        # видачі стояла придатна машина. Тепер взятий оффер відкладається, і
        # добір іде далі по видачі, доки вона не скінчиться.
        gone: set[int] = set()
        for _ in range(_TAKEN_RETRIES):
            try:
                return self._submit_once(job, params, gpu=gpu, opts=opts, refused=gone)
            except BackendError as e:
                oid = getattr(e, "offer_id", None)
                if getattr(e, "outcome", "") != "offer_taken" or oid is None:
                    raise
                gone.add(int(oid))
                print(f"[vast] оффер {oid} недоступний — беру наступного "
                      f"(відкладено {len(gone)})", flush=True)
        raise BackendError(
            f"{len(gone)} офферів поспіль виявились недоступними "
            f"({', '.join(str(x) for x in sorted(gone))}) — ринок розбирають; повторіть запуск")

    def _submit_once(self, job: Job, params: dict[str, Any], *, gpu: str,
                     opts: dict[str, Any], refused: set[int]) -> JobHandle:
        """Один добір і одна оренда; оффери з `refused` уже відмовили — їх не беремо."""
        # Трен: картки з пріоритету по черзі, доки одна не здасться на ринку
        # (запитана — першою). Решта job'ів — рівно запитана карта, як доти.
        gpus = [gpu]
        if is_train_job(job) and gpu in TRAIN_GPUS:
            gpus += [g for g in TRAIN_GPUS if g != gpu]
        offer = None
        misses: list[str] = []
        for cand in gpus:
            try:
                offer = self.pick_offer(
                    exclude_offer_ids=refused,
                    gpu=cand,
                    max_price=opts["max_price"],
                    disk_gb=opts["disk"],
                    num_gpus=opts["num_gpus"],
                    min_cpu=opts["min_cpu"],
                    min_ram_gb=opts["min_ram_gb"],
                    min_reliability=opts["min_reliability"],
                    min_vram_gb=opts["min_vram_gb"],
                    min_cuda=opts["min_cuda"],
                    datacenter_only=opts["datacenter_only"],
                    ceiling_per_card=opts["ceiling_per_card"],
                )
            except SearchQuotaExceeded:
                raise
            except BackendError as e:
                if len(gpus) == 1:
                    raise
                misses.append(f"{cand}: {e}")
                continue
            if cand != gpu:
                print(f"[vast] трен: {gpu} зараз не здається — беру {cand}", flush=True)
            gpu = cand
            break
        if offer is None:
            ceiling = opts["ceiling_per_card"]
            raise BackendError(
                f"трен: жодна з карт {', '.join(gpus)} не здається"
                + (f" під стелею ${ceiling:.2f}/год на карту" if ceiling else "")
                + " — " + " · ".join(misses))
        try:
            return self.submit_to_offer(job, params, gpu=gpu, offer=offer)
        except BackendError as e:
            # 🔴 Бокс, що не налаштувався, гасимо ТУТ, а не словами «Destroy it now» у
            # повідомленні: 2026-10-17 п'ять таких горіли, доки людина не погасила руками
            # (образ не стягнувся, SSH-ключ відхилено, вхід з R2 обірвався). Власність
            # доведена: інстанс щойно створено цим самим викликом.
            iid = getattr(e, "instance_id", None)
            if not iid:
                if not getattr(e, "ambiguous", None):
                    raise
                # Неоднозначна відмова `PUT`: інстанс міг створитись без номера.
                # Одиночний `gpurunner run` чекає вікно тут (крім виходу, робити
                # йому нічого); `sweep` вмикає `defer_ambiguous` і перевіряє
                # паралельно; наглядач — `Supervisor._sweep_orphans`.
                self._handle_ambiguous(e)
            try:
                self.destroy_box(iid, born=getattr(e, "born", None))
            except Exception as kill_err:
                raise BackendError(f"{e}\n🔴 автогасіння не вдалось ({kill_err}) — "
                                   f"погасіть вручну: gpurunner cancel {iid}") from e
            gone = BackendError(f"{e}\n✓ інстанс {iid} знищено автоматично — тарифікацію спинено")
            gone.outcome = getattr(e, "outcome", "") or ""  # type: ignore[attr-defined]
            gone.instance_id = str(iid)  # type: ignore[attr-defined]
            raise gone from e

    def submit_to_offer(
        self,
        job: Job,
        params: dict[str, Any],
        *,
        gpu: str,
        offer: dict[str, Any],
        verify: Any = None,
        on_created: Any = None,
        require_self_destruct: bool = False,
    ) -> JobHandle:
        """Зайняти КОНКРЕТНИЙ оффер і підготувати бокс до роботи.

        Відділено від `submit` заради наглядача: він ранжує ринок сам і має
        могти піти до наступного кандидата, не повторюючи пошук.

        `verify(handle, client) -> dict | None` — гачок, що виконується
        **після SSH, але до заливки даних і pip**. Саме туди наглядач вішає
        пробу заліза й ворота: якщо машина не така, як обіцяла, ми ще нічого
        на неї не залили (виняток звідти зупиняє підготовку). Повернений
        словник накладається на параметри job'а — так число шардів береться з
        ВИМІРЯНОЇ VRAM, а не з картки оффера.
        """
        from gpurunner.auth import vast as vast_auth

        _, ssh_pub = vast_auth.require_ssh_key()
        opts = _backend_opts(params, job)
        inputs = _resolve_inputs(job, params, opts)
        # Ранній розбір параметрів: краще впасти на друкарській помилці зараз,
        # ніж на оплачуваній машині через дві хвилини.
        normalized = job.validate_params(params)
        # Ваги епох у R2 по ходу трену (`core/train_out.py`). Рішення — ДО оренди:
        # `-p r2_epochs=true` без налаштованого R2 має впасти тут, а не після трену.
        try:
            to_on = train_out.wanted(job.name, params)
        except (RuntimeError, ValueError) as exc:
            raise BackendError(str(exc)) from None

        print(
            f"[vast] offer {offer.get('id')}: {offer.get('gpu_name')}×{offer.get('num_gpus')} · "
            f"cpu_eff={float(offer.get('cpu_cores_effective') or 0):.0f} · "
            f"RAM={float(offer.get('cpu_ram') or 0)/1024:.0f}GB · "
            f"${float(offer.get('dph_total') or 0):.3f}/h · {offer.get('geolocation')}",
            flush=True,
        )

        handle = JobHandle(
            backend=self.name,
            remote_id="<pending>",
            job_name=job.name,
            params=normalized,
            gpu=gpu,
        )

        onstart = self._render_onstart(
            max_hours=opts["max_hours"],
            autodestroy_hours=opts["autodestroy_hours"],
        )
        # 🔴 У мітці — СПРАВА, а не лише id хендла. Інцидент 2026-08-11: дві
        # паралельні сесії на одному акаунті ділять і `runs.sqlite3`, і
        # префікс мітки `gpurunner-htr_case-…`, тож чужий інстанс не
        # відрізнити від свого. Наслідок — знищений чужий бокс посеред
        # роботи. Ім'я справи в мітці робить власника видимим одразу і в
        # UI Vast, і в `/api/v1/instances/`.
        payload = _instance_payload(
            offer, image=opts["image"], disk_gb=float(opts["disk"]),
            label=_instance_label(job.name, params, handle.id),
            onstart=onstart, num_gpus=opts["num_gpus"],
            open_ports=DIRECT_PORTS,
        )
        instance_id = self._create_instance(offer, payload, unique_label=True)  # id хендла в мітці
        born = self._wall()   # вік інстансу — для перевірки знищення (`destroy_box`)
        # 🔴 Повідомити ВІДРАЗУ: з цієї секунди інстанс існує і ТАРИФІКУЄТЬСЯ,
        # хоча до готовності ще хвилини (образ, контейнер, SSH). Доти наглядач
        # дізнавався про нього лише після УСПІШНОГО сабміту, тож у стані стояло
        # «оренд 0, $0.00» — і агент, читаючи цей стан, спокійно чекав, поки
        # машина горить. Заміряно 2026-08-11 неодноразово.
        if on_created is not None:
            try:
                on_created(str(instance_id), offer)
            except Exception as exc:   # гачок не має валити оренду
                print(f"[vast] ⚠ on_created впав: {exc!r}", flush=True)
        handle.remote_id = str(instance_id)
        # `volume_name` is the ABC's generic durable-storage slot; for Vast it
        # records what we rented, so `status` can price the run without re-querying
        # the marketplace.
        handle.volume_name = (
            f"{offer.get('gpu_name')}×{offer.get('num_gpus')} "
            f"@ ${float(offer.get('dph_total') or 0):.3f}/h"
        )

        # 🔴 Реєструємо handle ДО setup. Лічильник уже цокає, і якщо заливка
        # впаде (а вона падала — SSH, 2026-08-09), `gpurunner cancel <id>` мусить
        # працювати. Раніше handle зберігав тільки CLI ПІСЛЯ успішного submit,
        # тож на єдиному сценарії, де cancel і потрібен, він відповідав
        # «Unknown handle», і інстанс доводилось гасити руками через API.
        from gpurunner.core import manifest as _manifest

        handle.status = JobStatus.QUEUED
        handle.updated_at = datetime.now(tz=UTC)
        try:
            _manifest.add(handle)
        except Exception as e:  # реєстр — не привід не віддати id користувачу
            print(f"[vast] ⚠ не вдалось записати handle у реєстр: {e}\n"
                  f"    інстанс {instance_id} орендовано; гасити: "
                  f"gpurunner cancel {handle.id[:8]} або DELETE /instances/{instance_id}/",
                  flush=True)

        try:
            self._request(
                "POST",
                f"/instances/{instance_id}/ssh/",
                json={"ssh_key": ssh_pub.read_text(encoding="utf-8").strip()},
            )
            client = self._wait_for_ssh(handle)
            try:
                self._check_self_destruct(client, required=require_self_destruct)
                # 🔴 Ворота — ТУТ, між SSH і першим байтом даних. Усе, що нижче
                # (заливка, pip, ваги), коштує хвилини; усе, що вище, — секунди.
                if verify is not None:
                    overrides = verify(handle, client) or {}
                    if overrides:
                        normalized = job.validate_params({**params, **overrides})
                        handle.params = normalized
                if to_on:
                    self._stage_train_out(client, job, normalized, params, handle, opts)
                job_py = self._render_job_py(job.render_remote_code(normalized))
                self._upload_text(client, f"{REMOTE_ROOT}/job.py", job_py)
                self._upload_inputs(client, inputs, handle, via=opts.get("inputs_via", "auto"))
                self._exec(client, f"mkdir -p {REMOTE_WORKING} && touch {REMOTE_ROOT}/GO")
            finally:
                client.close()
        except Exception as e:
            # 🔴 Причину не губимо: наглядач за нею вирішує, чи ця машина
            # потрапляє в чорний список і за що саме. Раніше все згорталось у
            # безіменний BackendError, і реєстру не було чого записати.
            failed = BackendError(
                f"instance {instance_id} is RUNNING AND BILLING but setup failed: {e}\n"
                f"Destroy it now:  gpurunner cancel {handle.id[:8]}"
            )
            failed.outcome = getattr(e, "outcome", "") or ""
            failed.instance_id = str(instance_id)  # type: ignore[attr-defined]
            failed.born = born  # type: ignore[attr-defined]
            raise failed from e

        handle.status = JobStatus.RUNNING
        handle.updated_at = datetime.now(tz=UTC)
        return handle

    def _check_self_destruct(self, client: Any, *, required: bool,
                             wait_sec: float | None = None) -> None:
        """Чи може бокс знищити себе сам — за словами самого onstart.

        🔴 Без `CONTAINER_API_KEY`/`CONTAINER_ID` в оточенні контейнера жоден
        сторож на боксі не працює: ні дедлайн, ні «дані не доїхали», ні «по
        результат ніхто не прийшов». Такий бокс горить, доки його не погасять
        ззовні. SSH-сесія тих змінних може й не бачити, тож питаємо не її, а
        лог onstart: він пише, чи звів дедлайн-кілер (14.10.2026).

        `required` (наглядач) — бракувати машину: наглядач гасить її й бере
        наступну. Інакше (`gpurunner run`) — гучне попередження, бо вирішує
        людина, яка цієї миті дивиться.
        """
        log = f"{REMOTE_ROOT}/_runner.log"
        wait = SELF_DESTRUCT_CHECK_SEC if wait_sec is None else wait_sec
        deadline = time.monotonic() + wait
        said = ""
        while True:
            try:
                said = self._exec(client, f"cat {log} 2>/dev/null || true")
            except Exception:
                said = ""
            if "дедлайн-кілер зведено" in said or "дедлайн-кілера НЕМАЄ" in said:
                break
            if time.monotonic() >= deadline:
                print("[vast] ⚠ onstart ще не сказав, чи звів дедлайн-кілер — "
                      "перевірити самознищення не вдалось", flush=True)
                return
            time.sleep(2)
        if "дедлайн-кілера НЕМАЄ" not in said:
            return
        why = ("на боксі немає CONTAINER_API_KEY/CONTAINER_ID: він НЕ МОЖЕ знищити "
               "себе сам — жоден сторож не спрацює")
        if required:
            err = BackendError(why)
            err.outcome = "no_self_destruct"
            raise err
        print(f"[vast] 🔴 {why}. Після забору обов'язково `gpurunner cancel`, "
              f"інакше він горітиме без кінця", flush=True)

    def _create_instance(self, offer: dict[str, Any], payload: dict[str, Any], *,
                         unique_label: bool = False) -> str:
        """`PUT /asks/<offer>/` — і розбір відмови на ті причини, що вимагають
        РІЗНИХ реакцій. Спільне для job'а (`submit_to_offer`) і голої оренди
        (`rent_box`): класифікація 400-х куплена інцидентами, і друга копія
        розійшлася б із першою на першому ж новому тексті помилки Vast.

        🔴 НЕОДНОЗНАЧНИЙ провал — обрив мережі, 5xx, 2xx без `new_contract` —
        не означає «інстансу немає»: запит міг дійти, і Vast створив інстанс,
        номера якого ми не знаємо. Такий виняток несе `ambiguous` (мітка,
        машина, час) — за ним `reap_ambiguous` / сторож сиріт наглядача шукають
        і знищують створене.

        `unique_label` — мітка разова саме для цієї спроби (`rent_box` додає
        суфікс, `submit_to_offer` — id хендла). Лише тоді знахідка за міткою є
        доказом власності: стала мітка (`hraf-budova`) збігається й з
        ПАРАЛЕЛЬНОЮ орендою іншої сесії на тій самій машині.
        """
        t_put = self._wall()
        ambiguous = {"label": str(payload.get("label") or ""),
                     "machine_id": offer.get("machine_id"), "since": t_put,
                     "offer_id": offer.get("id"), "unique": bool(unique_label)}
        try:
            created = self._request("PUT", f"/asks/{offer['id']}/", json=payload)
        except BackendError as e:
            # Мить, з якої рахується вікно видимості: інстанс міг створитись
            # будь-коли, доки запит висів (до таймауту клієнта).
            ambiguous["failed_at"] = self._wall()
            # Взятий чи відхилений оффер — видача в спільному кеші вже не та.
            vast_market.invalidate()
            status = getattr(e, "status_code", None)
            if isinstance(e, NetworkError) or (status and status >= 500):
                e.ambiguous = ambiguous  # type: ignore[attr-defined]
            if status == 400 and _looks_like_no_credit(e):
                # 🔴🔴 Порожній баланс віддає ТОЙ САМИЙ 400, що й зайнятий
                # оффер, і доти читався як «ринок». Ціна 2026-09-04
                # (таращанська кампанія): вісімнадцять запусків наглядача
                # поспіль у нікуди, дві зміни ручки шарда й години
                # розслідування механізму, який працював справно. `--dry-run`
                # при цьому щоразу обіцяв десять кандидатів — він інстансу не
                # створює й на баланс не дивиться.
                broke = BackendError(
                    f"Vast відмовив у створенні інстансу (HTTP 400) через КОШТИ: "
                    f"{str(e)[:200]} — поповнити на https://cloud.vast.ai/billing/"
                )
                broke.outcome = "no_credit"
                raise broke from e
            if status in (400, 404, 409) and "template" not in str(e).lower():
                # 🔴 Гонка за оффер, а не наша помилка. Дві сесії (або ми й
                # чужий покупець) ранжують ринок одночасно й тягнуться до тієї
                # самої найкращої пропозиції; хто другий — дістає 400/404.
                # Машина ні в чому не винна, у реєстр це НЕ пишеться, і захід
                # мусить просто взяти наступного кандидата.
                taken = BackendError(
                    f"оффер {offer.get('id')} уже зайняли, поки ми його ранжували "
                    f"(HTTP {status}) — беру наступного кандидата"
                )
                taken.outcome = "offer_taken"
                taken.offer_id = offer.get("id")  # type: ignore[attr-defined]
                raise taken from e
            if status == 429 or (status and status >= 500):
                busy = BackendError(
                    f"Vast зараз не приймає оренду (HTTP {status}) — це бік ринку, "
                    f"не наш конфіг"
                )
                busy.outcome = "market_busy"
                if status and status >= 500:
                    busy.ambiguous = ambiguous  # type: ignore[attr-defined]
                raise busy from e
            if "template" in str(e).lower():
                # 🔴 Дефолтний темплейт акаунта накладається на все, що
                # створюється, і порожній/зламаний темплейт валить оренду ще
                # до контейнера. Це не наш конфіг — це налаштування в UI, і
                # полагодити його може тільки власник акаунта.
                raise BackendError(
                    f"Vast відхилив оренду через ТЕМПЛЕЙТ АКАУНТА: {e}\n"
                    f"Це налаштування в UI, не параметр gpurunner. Полагодити:\n"
                    f"  cloud.vast.ai → Templates → зробити дефолтним робочий "
                    f"({DEFAULT_IMAGE}) або прибрати дефолтний зовсім.\n"
                    f"Ознака та сама, якщо інстанс створився, але висить у "
                    f"`created` і SSH не піднімається взагалі."
                ) from e
            raise
        vast_market.invalidate()
        instance_id = created.get("new_contract")
        if not instance_id:
            ambiguous["failed_at"] = self._wall()
            err = BackendError(f"Vast did not return an instance id: {created}")
            err.ambiguous = ambiguous  # type: ignore[attr-defined]
            raise err
        return str(instance_id)

    def find_ambiguous(self, amb: dict[str, Any]) -> list[dict[str, Any]]:
        """Інстанси, які міг створити неоднозначно проваленій `PUT /asks` (`amb`).

        Разова мітка спроби (`amb["unique"]`): збіг мітки й машини — і є доказ,
        бо такої мітки до цієї спроби не існувало; час тут не потрібен (а
        `start_date` свіжого інстансу на живих даних не перевірено). Стала
        мітка — ще й створення не раніше за хвилину до запиту, і рядок без
        `start_date` не береться; але знахідку за сталою міткою НЕ гасять (див.
        `_ambiguous_step`). Помилка API — виняток (невідомо ≠ немає).
        """
        label, mid = str(amb.get("label") or ""), amb.get("machine_id")
        since = float(amb.get("since") or 0)
        if not label or mid is None or not since:
            return []
        unique = bool(amb.get("unique"))
        out = []
        for row in self._list_instances():
            if str(row.get("label") or "") != label or str(row.get("machine_id")) != str(mid):
                continue
            start = _start_ts(row)
            if unique or (start is not None and start >= since - 60.0):
                out.append(row)
        return out

    @staticmethod
    def _ambiguous_where(amb: dict[str, Any]) -> str:
        return f"машина {amb.get('machine_id')}, мітка «{amb.get('label')}»"

    def _ambiguous_step(self, entry: dict[str, Any]) -> str:
        """Один крок пошуку інстансу неоднозначної оренди (`entry["amb"]`).

        Повертає `"pending"` (ще не відомо), `"gone"` (успішний список ПІСЛЯ
        вікна видимості нічого не показав), `"reaped"` (знайдено й знищено,
        номер у `entry["iid"]`) або `"bad"` (гучна проблема в
        `entry["problem"]`: кілька збігів, стала мітка, список так і не
        прочитався). `destroy_box` знахідки може кинути `DestroyUnconfirmed`.
        """
        amb = entry["amb"]
        where = self._ambiguous_where(amb)
        if not amb.get("unique"):
            # 🔴 Стала мітка — не доказ: на тій самій машині з тією самою міткою
            # може щойно орендувати ПАРАЛЕЛЬНА сесія, і знахідку гасити не можна.
            entry["problem"] = (
                f"🔴 неоднозначна відмова оренди ({where}): мітка не разова — інстанс, "
                f"якщо створився, автоматично не шукаю й не гашу (можна зачепити чужу "
                f"оренду). Перевірити: gpurunner burn; свій — gpurunner burn --destroy <id>")
            return "bad"
        base = float(amb.get("failed_at") or amb.get("since") or self._wall())
        visible_by = base + BOX_VISIBLE_GRACE_SEC + 2 * DESTROY_POLL_SEC
        try:
            rows: list[dict[str, Any]] | None = self.find_ambiguous(amb)
        except AuthError:
            raise
        except BackendError as e:
            entry["last_error"] = str(e)[:160]
            rows = None
        now = self._wall()
        if rows is None:
            # Невідомо ≠ немає: «не створився» кажемо лише за успішним списком.
            if now >= visible_by + AMBIGUOUS_LIST_GRACE_SEC:
                entry["problem"] = (
                    f"🔴 неоднозначна відмова оренди ({where}): список інстансів так і не "
                    f"прочитався ({entry.get('last_error') or '?'}) — чи створився інстанс, "
                    f"НЕ ПЕРЕВІРЕНО, він може ТАРИФІКУВАТИСЬ. Перевірити: gpurunner burn; "
                    f"свій — gpurunner burn --destroy <id>")
                return "bad"
            return "pending"
        if len(rows) > 1:
            ids = ", ".join(str(r.get("id")) for r in rows)
            entry["problem"] = (
                f"🔴 після неоднозначної відмови оренди ({where}) видно КІЛЬКА інстансів "
                f"({ids}) — котрий наш, не доведено, не гашу. Перевірити: gpurunner burn; "
                f"свій — gpurunner burn --destroy <id>")
            return "bad"
        if rows:
            iid = str(rows[0].get("id"))
            entry["iid"] = iid
            print(f"[vast] 🔴 неоднозначна відмова оренди таки створила інстанс {iid} — "
                  f"гашу", flush=True)
            self.destroy_box(iid, born=_start_ts(rows[0]))
            return "reaped"
        return "gone" if now >= visible_by else "pending"

    def reap_ambiguous(self, amb: dict[str, Any]) -> str | None:
        """Дочекатись, чи неоднозначний `PUT` створив інстанс, і знищити його.

        Блокує до вікна видимості свіжого інстансу від миті провалу. Один
        збіг разової мітки — знищити й перевірити (`destroy_box`), повертає
        його номер; успішний список після вікна без збігу — `None`. Кілька
        збігів, стала мітка чи список, що так і не прочитався, — гучний
        `BackendError` з `outcome="ambiguous_unverified"` (невідомо ≠ немає).
        """
        entry: dict[str, Any] = {"amb": amb}
        while True:
            st = self._ambiguous_step(entry)
            if st == "reaped":
                return str(entry["iid"])
            if st == "gone":
                return None
            if st == "bad":
                err = BackendError(str(entry["problem"]))
                err.outcome = "ambiguous_unverified"  # type: ignore[attr-defined]
                err.ambiguous = amb  # type: ignore[attr-defined]
                raise err
            self._pause(DESTROY_POLL_SEC)

    def _handle_ambiguous(self, e: BackendError) -> NoReturn:
        """Неоднозначний провал оренди (`e.ambiguous`): шукати й гасити — завжди кидає.

        `defer_ambiguous` — у чергу (`sweep_ambiguous`) і далі той самий `e`.
        Інакше блокуюче (`reap_ambiguous`): знайдено й знищено — виняток з
        `instance_id` і `destroyed=True` (outcome той самий, напр.
        `market_busy`); нічого не створено — сам `e`; знищення не підтверджено —
        `outcome="destroy_unconfirmed"`, `destroyed=False`; не перевірено (кілька
        збігів, список не читався) — `outcome="ambiguous_unverified"`. Обидва
        останні — гучно, з командою, і НЕ ринкові: перебір кандидатів мусить
        спинитись, а не брати ще один бокс поверх можливо живого.
        """
        amb = dict(getattr(e, "ambiguous", None) or {})
        if self.defer_ambiguous:
            self._defer_ambiguous(amb, e)
            raise e
        print(f"[vast] відмова оренди неоднозначна ({str(e)[:100]}) — перевіряю, чи "
              f"інстанс не створився (до ~{BOX_VISIBLE_GRACE_SEC:.0f} с)", flush=True)
        try:
            reaped = self.reap_ambiguous(amb)
        except BaseException as reap_exc:
            iid = getattr(reap_exc, "instance_id", None)
            if not isinstance(reap_exc, Exception):
                print(f"[vast] 🔴 перервано: чи лишила інстанс неоднозначна оренда "
                      f"({self._ambiguous_where(amb)}), НЕ ПЕРЕВІРЕНО — "
                      + (_kill_hint(iid) if iid else "перевірити: gpurunner burn"),
                      flush=True)
                raise
            failed = BackendError(
                f"🔴 інстанс {iid} неоднозначної оренди НЕ ЗНИЩЕНО й може ТАРИФІКУВАТИСЬ — "
                f"{_kill_hint(iid)} ({reap_exc}); оренда: {e}" if iid else
                f"{reap_exc}; оренда: {e}")
            failed.outcome = (  # type: ignore[attr-defined]
                "destroy_unconfirmed" if iid else "ambiguous_unverified")
            failed.instance_id = str(iid) if iid else None  # type: ignore[attr-defined]
            failed.destroyed = False  # type: ignore[attr-defined]
            failed.ambiguous = amb  # type: ignore[attr-defined]
            print(f"[vast] {str(failed).splitlines()[0]}", flush=True)
            raise failed from e
        if not reaped:
            raise e
        gone = BackendError(f"{e}\n✓ інстанс {reaped}, що таки створився, знищено")
        gone.outcome = getattr(e, "outcome", "") or ""  # type: ignore[attr-defined]
        gone.instance_id = reaped  # type: ignore[attr-defined]
        gone.destroyed = True  # type: ignore[attr-defined]
        raise gone from e

    # ---- неблокуючий пошук (кілька кандидатів поспіль) -------------------------

    #: Увімкнути викликачеві, що перебирає кандидатів (плагін Нишпорки, `sweep`):
    #: неоднозначна оренда не блокує ~5 хв, а стає в чергу (`sweep_ambiguous`),
    #: і перебір іде далі. 🔴 Хто вмикає — той МУСИТЬ наприкінці кликати
    #: `sweep_ambiguous(final=True)`, інакше знахідка лишиться без перевірки.
    defer_ambiguous: bool = False

    def _ambiguous_pending(self) -> list[dict[str, Any]]:
        pending = self.__dict__.get("_amb_pending")
        if pending is None:
            pending = self.__dict__["_amb_pending"] = []
        return pending

    def ambiguous_pending(self) -> list[dict[str, Any]]:
        """Неоднозначні оренди в черзі пошуку (копії `amb`)."""
        return [dict(e["amb"]) for e in self._ambiguous_pending()]

    def _defer_ambiguous(self, amb: dict[str, Any], err: BaseException) -> None:
        self._ambiguous_pending().append({"amb": dict(amb)})
        err.ambiguous_deferred = True  # type: ignore[attr-defined]
        print(f"[vast] відмова оренди неоднозначна ({str(err)[:100]}) — чи не створився "
              f"інстанс ({self._ambiguous_where(amb)}), перевіряю паралельно з "
              f"наступними кандидатами", flush=True)

    def sweep_ambiguous(self, *, final: bool = False) -> list[str]:
        """Крок пошуку для черги неоднозначних оренд; `final` — до кінця.

        Без `final` — по одному списку на запис, без очікування (лише знищення
        знахідки чекає підтвердження). `final=True` — опитує, доки кожен запис
        не вирішиться (вікно видимості від провалу + запас на список).
        Повертає гучні проблеми (і друкує їх): кілька збігів, «не
        перевірено», знищення не підтверджено — з командою для людини.
        """
        pending = self._ambiguous_pending()
        problems: list[str] = []
        while pending:
            for entry in list(pending):
                try:
                    st = self._ambiguous_step(entry)
                except (AuthError, BackendError) as e:
                    # Ключ відхилено чи знищення не підтверджено — запис не
                    # вирішити автоматично: гучно людині, а не виняток посеред
                    # перебору (викликач може вже тримати живий бокс).
                    pending.remove(entry)
                    iid = getattr(e, "instance_id", None) or entry.get("iid")
                    problems.append(
                        f"🔴 інстанс {iid} неоднозначної оренди НЕ ЗНИЩЕНО й може "
                        f"ТАРИФІКУВАТИСЬ — {_kill_hint(iid)} ({e})" if iid else
                        f"🔴 неоднозначна оренда ({self._ambiguous_where(entry['amb'])}): "
                        f"{e} — перевірити: gpurunner burn")
                    continue
                if st == "pending":
                    continue
                pending.remove(entry)
                if st == "bad":
                    problems.append(str(entry["problem"]))
                elif st == "reaped":
                    print(f"[vast] ✓ інстанс {entry['iid']} неоднозначної оренди знищено",
                          flush=True)
            if not final or not pending:
                break
            self._pause(DESTROY_POLL_SEC)
        for p in problems:
            print(f"[vast] {p}", flush=True)
        return problems

    # ---- оренда без job'а --------------------------------------------------

    def rent_box(
        self,
        offer: dict[str, Any],
        *,
        disk_gb: float,
        label: str,
        image: str | None = None,
        autodestroy_hours: float | None = None,
        on_created: Any = None,
    ) -> dict[str, Any]:
        """Орендувати бокс БЕЗ job'а: інстанс, ключ, SSH — і більше нічого.

        Для викликача, який працює на машині сам (плагін Нишпорки веде свій
        конвеєр по SSH). Тому тут немає ні `job.py`, ні сентинела `GO`, ні
        Kaggle-подібної файлової системи: onstart лише зводить таймер
        самознищення.

        🔴 Таймер — не опція. `autodestroy_hours=None` означає дефолт, а не
        «без страховки»: у цього шляху немає наглядача, який погасив би бокс
        за мертвого викликача, тож без таймера закритий ноутбук дорівнює
        рахунку до ручного втручання.

        🔴 Будь-який провал ПІСЛЯ створення інстансу гасить його перед тим, як
        віддати виняток, — включно з Ctrl+C (`BaseException`): очікування SSH
        триває хвилини, і саме тоді людина найчастіше перериває. Виняток несе
        `outcome` (для реєстру боксів), `instance_id` і `destroyed`.

        `on_created(instance_id, offer)` кличеться в мить, коли пішли гроші.

        🔴 До мітки додається разовий суфікс спроби (`{label}-{6 hex}`;
        фактична — `info["label"]`, префікс для `--label-prefix` той самий).
        Викликачі дають сталу мітку (`hraf-budova`) на всі спроби й сесії, і
        пошук інстансу неоднозначної оренди за нею гасив би ПАРАЛЕЛЬНУ оренду
        іншої сесії на тій самій машині.
        """
        from gpurunner.auth import vast as vast_auth

        label = f"{label}-{secrets.token_hex(3)}"
        hours = float(_RENT_AUTODESTROY_HOURS if autodestroy_hours is None
                      else autodestroy_hours)
        if hours <= 0:
            raise ValueError("rent_box: autodestroy_hours мусить бути > 0 — без таймера "
                             "самознищення бокс не орендується")
        cards = max(1, int(offer.get("num_gpus") or 1))
        dph = float(offer.get("dph_total") or 0)
        # Стеля вже стоїть у запиті до ринку (`search_offers`), але оффер сюди
        # може прийти й не звідти. Незнімна стеля мусить бути незнімною на
        # кожному вході, інакше вона — лише звичай одного з викликачів.
        if dph > ABSOLUTE_MAX_DPH * cards:
            raise BackendError(
                f"оффер {offer.get('id')}: ${dph:.3f}/год понад абсолютну стелю "
                f"${ABSOLUTE_MAX_DPH:.3f}/год на карту (карт {cards}) — не орендую"
            )

        _, ssh_pub = vast_auth.ensure_ssh_key()
        payload = _instance_payload(
            offer, image=str(image or DEFAULT_IMAGE), disk_gb=float(disk_gb),
            label=label, onstart=self._render_rent_onstart(autodestroy_hours=hours),
            num_gpus=cards, open_ports=DIRECT_PORTS,
        )
        print(
            f"[vast] rent offer {offer.get('id')}: {offer.get('gpu_name')}×{cards} · "
            f"${dph:.3f}/h · {offer.get('geolocation')} · самознищення через {hours:g} год",
            flush=True,
        )
        t0 = time.monotonic()
        try:
            instance_id = self._create_instance(offer, payload, unique_label=True)
        except BackendError as e:
            if not getattr(e, "ambiguous", None):
                raise
            # 🔴 Запит міг дійти: Vast створив інстанс, номера якого ми не
            # знаємо. Без цього кроку він лишався поза будь-яким обліком.
            self._handle_ambiguous(e)
        # Мить, від якої рахується вік інстансу для перевірки знищення: взята
        # ПІСЛЯ відповіді, тож вік лише недооцінюється (довше чекаємо, а не
        # раніше віримо «немає»).
        born = self._wall()
        try:
            handle = JobHandle(backend=self.name, remote_id=instance_id,
                               job_name="rent_box", gpu="any")
            if on_created is not None:
                try:
                    on_created(instance_id, offer)
                except Exception as exc:   # гачок не має валити оренду
                    print(f"[vast] ⚠ on_created впав: {exc!r}", flush=True)
            self._request(
                "POST", f"/instances/{instance_id}/ssh/",
                json={"ssh_key": ssh_pub.read_text(encoding="utf-8").strip()},
            )
            self._wait_for_ssh(handle).close()
            inst = self._instance(handle) or {}
            # Шлях, яким SSH щойно відповів (посередник, а коли той відмовив, —
            # прямий порт): доти тут стояв лише посередник, і без нього оренда
            # падала, хоч машина приймала напряму.
            routes = self._ordered_routes(handle, inst)
            host, port = (routes[0][1], routes[0][2]) if routes else (None, None)
            if not host or not port:
                raise BackendError(
                    f"instance {instance_id}: SSH відповів, але API не віддає адреси")
        except BaseException as e:
            # 🔴🔴 «Знищено» — лише коли інстанс ПЕРЕСТАВ ІСНУВАТИ, а не коли
            # `DELETE` не впав. Доти 404 на свіжий інстанс (його ще немає у
            # видачі) читався як «уже знищено», і `destroyed=True` ішов
            # викликачеві про бокс, який потім з'являвся й лишався на рахунку.
            destroyed = False
            try:
                print(f"[vast] гашу невдалий інстанс {instance_id} і перевіряю, що він "
                      f"зник (до ~{self._confirm_window(born):.0f} с)", flush=True)
                self.destroy_box(instance_id, born=born)
                destroyed = True
                print(f"[vast] 🔥 невдалий інстанс {instance_id} знищено", flush=True)
            except BaseException as kill_exc:
                print(f"[vast] 🔴 інстанс {instance_id} НЕ ЗНИЩЕНО й може ТАРИФІКУВАТИСЬ "
                      f"({kill_exc!r}) — {_kill_hint(instance_id)}", flush=True)
                if not isinstance(kill_exc, Exception):
                    raise      # другий Ctrl+C під час перевірки — команду вже надруковано
            if not isinstance(e, Exception):
                raise          # Ctrl+C / SystemExit — не перефарбовуємо
            # Попередження ПЕРШИМ: викликачі ріжуть повідомлення (`[:160]`), і
            # хвіст «НЕ знищено» доти губився.
            failed = BackendError(
                f"instance {instance_id}: бокс не піднявся — {e}" if destroyed else
                f"🔴 instance {instance_id} НЕ ЗНИЩЕНО й ТАРИФІКУЄТЬСЯ — "
                f"{_kill_hint(instance_id)}; бокс не піднявся — {e}"
            )
            failed.outcome = getattr(e, "outcome", "") or "setup_failed"
            failed.instance_id = instance_id  # type: ignore[attr-defined]
            failed.destroyed = destroyed  # type: ignore[attr-defined]
            failed.billed_sec = int(time.monotonic() - t0)  # type: ignore[attr-defined]
            raise failed from e

        gpu_ram_mb = float(offer.get("gpu_ram") or 0)
        return {
            "instance_id": instance_id,
            "label": label,          # фактична мітка — з разовим суфіксом спроби
            "machine_id": offer.get("machine_id"),
            "host_id": offer.get("host_id"),
            "ssh_host": str(host),
            "ssh_port": int(port),
            "ssh_user": "root",
            # обидва шляхи окремо — щоб сторонній скрипт міг перейти на другий сам
            "ssh_routes": [{"route": r, "host": h, "port": p} for r, h, p in _ssh_routes(inst)],
            "gpu_name": str(offer.get("gpu_name") or inst.get("gpu_name") or ""),
            "num_gpus": cards,
            "cores": float(offer.get("cpu_cores_effective") or 0),
            "ram_gb": float(offer.get("cpu_ram") or 0) / 1024.0,
            "vram_gb": gpu_ram_mb / 1024.0 * cards,
            "disk_gb": float(disk_gb),
            "dph_total": dph,
            "geolocation": offer.get("geolocation"),
            "boot_sec": int(time.monotonic() - t0),
        }

    def destroy_box(self, instance_id: str | int, *, label_prefix: str = "",
                    born: float | None = None, confirm_sec: float | None = None) -> None:
        """Знищити інстанс І ПЕРЕКОНАТИСЬ, що він зник. Ідемпотентно: якого вже
        немає (і давно) — не помилка.

        `DELETE` шлеться ЗАВЖДИ, а не лише коли інстанс видно в API: свіжий
        інстанс кілька хвилин у видачі відсутній, і «не бачу — отже нема чого
        гасити» лишило б горіти саме той бокс, який щойно створили.

        🔴🔴 Після `DELETE` API перепитується (`_confirm_destroyed`): інстанс,
        якого досі видно в будь-якому стані, гаситься ще раз. `born` — unix-час
        створення, якщо викликач його знає (щойно орендував): тоді ні 404, ні
        «немає у видачі» доказом не є, доки інстансу не мине
        `BOX_VISIBLE_GRACE_SEC`. Не підтвердилось — `DestroyUnconfirmed`.

        `label_prefix` — доказ власності для викликача без запису в реєстрі
        прогонів: якщо мітку видно і вона НЕ наша, відмовляємось
        (`ForeignInstance`). Номер інстансу приходить зі стану, який пережив
        правку руками, а чужий бокс на тому самому акаунті — це чужа робота.
        """
        # Рядок ДО `DELETE`: мітка (доказ власності) і факт «бачили у видачі» —
        # після цього зникнення з видачі вже доказ, а не лаг свіжого інстансу.
        info: dict[str, Any] | None = None
        try:
            info = self.box_info(instance_id)
        except AuthError:
            raise
        except BackendError:
            if label_prefix:
                raise          # мітку не перевірити — не гасимо наосліп чуже
        if label_prefix:
            label = str((info or {}).get("label") or "")
            if label and not label.startswith(label_prefix):
                raise ForeignInstance(
                    f"інстанс {instance_id} має мітку «{label}», а не «{label_prefix}…» — "
                    f"гасити не буду: на ньому може йти чужа робота"
                )
        # Власність доведена міткою вище або самим викликачем (він щойно створив
        # цей інстанс); запису в реєстрі прогонів у голої оренди немає за побудовою.
        accepted = False
        try:
            accepted = self._delete_instance(instance_id)
        except (AuthError, ForeignInstance):
            raise
        except BackendError as e:
            # Транзитна відмова (5xx, мережа) — не привід здатись до перевірки:
            # цикл нижче сам повторить `DELETE`, поки інстанс видно чи він свіжий.
            print(f"[vast] ⚠ DELETE інстансу {instance_id} не пройшов ({str(e)[:120]}) — "
                  f"перевіряю й повторюю", flush=True)
        if born is None and info is not None:
            born = _start_ts(info)
        self._confirm_destroyed(str(instance_id), born=born, confirm_sec=confirm_sec,
                                seen_present=info is not None,
                                deleted_after_seen=info is not None and accepted)

    # ---- перевірка знищення -------------------------------------------------

    def _wall(self) -> float:
        """Unix-час (окремим методом, щоб тести підміняли годинник)."""
        return time.time()

    def _pause(self, sec: float) -> None:
        """Сон між опитуваннями (окремим методом — для тестів)."""
        time.sleep(sec)

    def _confirm_window(self, born: float | None, confirm_sec: float | None = None) -> float:
        """Скільки секунд від цієї миті перевіряти зникнення інстансу."""
        window = float(DESTROY_CONFIRM_SEC if confirm_sec is None else confirm_sec)
        if born is not None:
            # Доки інстанс молодший за вікно видимості, «немає» нічого не
            # доводить — чекаємо, поки воно мине, і ще кроки опитування на
            # `DESTROY_ABSENT_STREAK` спостережень «немає» (плюс один про запас).
            left = born + BOX_VISIBLE_GRACE_SEC - self._wall()
            window = max(window, left + (DESTROY_ABSENT_STREAK + 1) * DESTROY_POLL_SEC)
        return window

    def _presence(self, instance_id: str) -> tuple[str, dict[str, Any] | None, bool]:
        """`("present", рядок, _)` | `("absent", None, _)` | `("unknown", None, мережа)`.

        Двома шляхами: рядок інстансу (v0) і список акаунта (v1). Видно хоч в
        одному — є. «Немає» — лише коли ОБИДВА відповіли й обидва порожні;
        помилка будь-якого — «невідомо», не «немає». Третій елемент — чи всі
        помилки цього спостереження були обривом НАШОЇ мережі (`NetworkError`).
        """
        errors: list[BackendError] = []
        row: dict[str, Any] | None = None
        try:
            row = self.box_info(instance_id)
        except AuthError:
            raise
        except BackendError as e:
            errors.append(e)
        if row is not None:
            return "present", row, False
        try:
            for r in self._list_instances():
                if str(r.get("id")) == str(instance_id):
                    return "present", r, False
        except AuthError:
            raise
        except BackendError as e:
            errors.append(e)
        if errors:
            return "unknown", None, all(isinstance(e, NetworkError) for e in errors)
        return "absent", None, False

    def _confirm_destroyed(self, instance_id: str, *, born: float | None,
                           confirm_sec: float | None = None, seen_present: bool = False,
                           deleted_after_seen: bool = False) -> None:
        """Опитувати API, доки знищений інстанс не зникне; видно — `DELETE` ще раз.

        Доказ зникнення — `DESTROY_ABSENT_STREAK` спостережень «немає» (між ними
        «невідомо» лічильника не скидає, «є» — скидає), і кожне з них «старше»
        за лаг видачі: або інстанс старший за `BOX_VISIBLE_GRACE_SEC`, або його
        вже БАЧИЛИ у видачі й після того `DELETE` дістав 2xx (тоді зникнення —
        не лаг свіжого, а знищення). Вік невідомий і інстансу не бачили (давно
        знищений, ручний виклик) — досить одного «немає»: так лишається
        ідемпотентність без хвилин очікування на кожному повторному гасінні.

        `DestroyUnconfirmed` — лише коли до строку останнє ВИЗНАЧЕНЕ
        спостереження «є», «немає» було ще не доказом (свіжий), або визначених
        не було зовсім. Якщо після останнього визначеного «невідомо» давала
        лише наша мережа — `DestroyUnconfirmedOffline` (він же `NetworkError`):
        викликач, що вміє чекати мережу (`net.retry_through_outage`), чекає.
        """
        start = self._wall()
        deadline = start + self._confirm_window(born, confirm_sec)
        last_delete = start
        absent = 0
        last_definite: str | None = None    # "present" | "absent_proof" | "absent_fresh"
        offline = False                     # «невідомо» після останнього визначеного — мережа
        unknown_run = 0                     # скільки «невідомо» поспіль після визначеного
        last_state = "?"

        def redelete() -> bool | None:
            try:
                return self._delete_instance(instance_id)
            except AuthError:
                raise
            except BackendError:
                return None

        while True:
            seen, row, net_down = self._presence(instance_id)
            now = self._wall()
            if seen == "present":
                absent = 0
                last_definite, offline, unknown_run = "present", False, 0
                seen_present = True
                last_state = (f"{(row or {}).get('actual_status') or '?'}/"
                              f"{(row or {}).get('intended_status') or '?'}")
                if born is None and row is not None:
                    born = _start_ts(row)
                if now - last_delete >= REDELETE_SEC:
                    print(f"[vast] інстанс {instance_id} після знищення досі видно "
                          f"({last_state}) — гашу ще раз", flush=True)
                    if redelete():
                        deleted_after_seen = True
                    last_delete = now
            elif seen == "absent":
                proof = (born is None or now - born >= BOX_VISIBLE_GRACE_SEC
                         or (seen_present and deleted_after_seen))
                offline, unknown_run = False, 0
                if proof:
                    absent += 1
                    last_definite = "absent_proof"
                    last_state = "немає у видачі"
                else:
                    absent = 0
                    last_definite = "absent_fresh"
                    last_state = "немає у видачі (але інстанс ще надто свіжий)"
                if (born is None and not seen_present) or absent >= DESTROY_ABSENT_STREAK:
                    return
                if not proof and now - last_delete >= REDELETE_SEC:
                    # Свіжого не видно, але `DELETE` міг би його вже взяти:
                    # повтор дешевий (невидимий — 404), а не залежить від того,
                    # чи `GET` устигне його показати раніше за вікно.
                    redelete()
                    last_delete = now
            else:
                # «Невідомо» лічильника «немає» не скидає: обрив API між двома
                # «немає» нічого не воскрешає.
                offline = net_down if unknown_run == 0 else (offline and net_down)
                unknown_run += 1
                last_state = "API не відповів" + (" (немає мережі)" if net_down else "")
            if now >= deadline:
                if last_definite == "absent_proof":
                    return       # останнє визначене — доказове «немає», після нього лише «невідомо»
                cls = (DestroyUnconfirmedOffline if offline and unknown_run
                       else DestroyUnconfirmed)
                err = cls(
                    f"🔴 інстанс {instance_id} НЕ підтверджено знищеним за "
                    f"{now - start:.0f} с (останнє: {last_state}) — він може "
                    f"ТАРИФІКУВАТИСЬ; {_kill_hint(instance_id)}")
                err.instance_id = instance_id  # type: ignore[attr-defined]
                err.destroyed = False  # type: ignore[attr-defined]
                err.outcome = "destroy_unconfirmed"  # type: ignore[attr-defined]
                raise err
            self._pause(DESTROY_POLL_SEC)

    def box_info(self, instance_id: str | int) -> dict[str, Any] | None:
        """Рядок інстансу з API або `None`, якщо його там немає.

        ⚠ `None` — «API його не показує», а не «його знищено»: щойно створений
        інстанс теж деякий час відсутній. Висновок робить викликач, який знає
        вік оренди.
        """
        stub = JobHandle(backend=self.name, remote_id=str(instance_id),
                         job_name="rent_box", gpu="any")
        try:
            return self._instance(stub)
        except BackendError as e:
            if getattr(e, "status_code", None) == 404:
                return None
            raise

    def _list_instances(self) -> list[dict[str, Any]]:
        """Сирий список інстансів акаунта (усі стани). Помилка API — виняток."""
        # v0 віддає 410 deprecated_endpoint; список живе тільки в v1.
        data = self._request("GET", "/instances/", params={"owner": "me"}, api_version="v1")
        rows = data.get("instances")
        # 🔴 Порожня чи не-JSON відповідь 200 у `_request_once` — це `{}`. Читати
        # її як «інстансів немає» — саме та тиша, що коштує грошей: невідомо ≠ нуль.
        if not isinstance(rows, list):
            raise BackendError(
                f"Vast віддав список інстансів без поля `instances` (список): "
                f"{str(data)[:200]!r} — що тарифікується, невідомо")
        return [r for r in rows if isinstance(r, dict)]

    def live_instances(self, *, gpu_only: bool = False) -> list[dict[str, Any]]:
        """Що зараз ТАРИФІКУЄТЬСЯ на акаунті — прямим запитом, повз наш реєстр.

        Те саме, що показує `gpurunner burn`. Кидає `BackendError`, якщо API
        не відповів: порожній список мусить означати «нічого не тарифікується»,
        а не «не вдалось спитати».

        🔴🔴 УСІ інстанси акаунта, зокрема `exited`/`stopped`/`offline`: Vast
        бере плату за кожен, доки його не знищено, — зупинений платить за диск.
        Доти тут стояв фільтр running/loading/created, і 07.12.2026 інстанс
        63929407 88 годин платив за диск, поки всі перевірки казали «нічого не
        горить». Кожен рядок несе `_billing` (`"gpu"` — горить карта, `"disk"` —
        лише диск, `billing_of`) і `_burn_dph` (поточна ціна, $/год; `None` —
        невідома, `burn_dph_of`).

        `gpu_only=True` — лише ті, що тримають карту: для питань «чи живий бокс,
        чи можна на ньому працювати», а не «чи платимо».
        """
        out = []
        for row in self._list_instances():
            row = dict(row)
            row["_billing"] = billing_of(row)
            row["_burn_dph"] = burn_dph_of(row)
            if gpu_only and row["_billing"] != "gpu":
                continue
            out.append(row)
        return out

    def _render_rent_onstart(self, *, autodestroy_hours: float) -> str:
        deadline = int(float(autodestroy_hours) * 3600)
        return _RENT_ONSTART.format(
            root=REMOTE_ROOT,
            deadline_seconds=deadline,
            destroy=_render_destroy(log="$LOG", why=f"дедлайн {deadline}s"),
        )

    def status(self, handle: JobHandle) -> StatusReport:
        inst = self._instance(handle)
        if inst is None:
            return StatusReport(
                status=JobStatus.UNKNOWN,
                message=f"instance {handle.remote_id} no longer exists (destroyed?)",
            )

        actual = str(inst.get("actual_status") or inst.get("cur_state") or "").lower()
        cost = _accrued_cost(inst)
        note = f"{inst.get('gpu_name', '?')} · ${inst.get('dph_total', 0):.3f}/h · spent ≈ ${cost:.2f}"

        if actual in ("created", "loading", "scheduling"):
            return StatusReport(
                status=JobStatus.QUEUED,
                message=f"instance {actual} ({inst.get('status_msg') or 'booting'}) · {note}",
            )

        raw = self._read_status(handle)
        if raw is None:
            if actual in ("exited", "offline", "stopped"):
                return StatusReport(
                    status=JobStatus.FAILED,
                    error=f"instance {actual} before the job reported anything · {note}",
                )
            return StatusReport(status=JobStatus.QUEUED, message=f"container up, job starting · {note}")

        state = str(raw.get("status", "")).lower()
        if state == "completed":
            return StatusReport(
                status=JobStatus.COMPLETED,
                message=(
                    f"{raw.get('message') or 'done'} · {note} — "
                    f"⚠ still billing until destroyed: gpurunner cancel {handle.id[:8]}"
                ),
            )
        if state == "failed":
            return StatusReport(
                status=JobStatus.FAILED,
                message=f"{raw.get('message') or ''} · {note}",
                error=raw.get("error"),
            )
        if state in ("running", "starting"):
            beat = _parse_ts(raw.get("heartbeat") or raw.get("ts"))
            if beat is not None and datetime.now(tz=UTC) - beat > _HEARTBEAT_STALE:
                return StatusReport(
                    status=JobStatus.UNKNOWN,
                    message=f"heartbeat stale — job may have died, instance alive · {note}",
                )
            return StatusReport(status=JobStatus.RUNNING, message=f"{raw.get('message') or ''} · {note}")
        return StatusReport(status=JobStatus.UNKNOWN, message=f"unrecognized job status {state!r} · {note}")

    def fetch_outputs(self, handle: JobHandle, out_dir: Path,
                      *, deadline_sec: float = FETCH_DEADLINE_SEC,
                      only: Sequence[str] = (), skip_present: bool = False) -> list[Path]:
        """Забрати вивід ЦІЛКОМ, обходом теки. З ТАЙМАУТАМИ.

        🔴 Це шлях аварії, а не робочий. Штатно тіло результату приїжджає зі
        сховища одним об'єктом на чекпоінт, а службові файли — одним архівом на
        справу; сюди наглядач заходить лише коли у сховищі не виявилось нічого.
        Причина в обертах: одна справа це 2379 дрібних файлів, і на черзі з
        восьми пофайловий SFTP дає 11-22 хвилини, скільки б не було мегабайтів.
        Тут же жив `only_meta=True` — «дотяг лише службового», який на черзі
        вироджувався в ~2600 обертів і вішав забір понад 30 хвилин при цілому
        результаті вдома (23.09.2026). Його немає: службові файли везе сховище.

        🔴🔴 Тут не було ні keepalive, ні таймауту читання, ні спільного
        дедлайну. Завмерле TCP-з'єднання посеред качання блокує `sftp.get()`
        НАЗАВЖДИ: наглядач лишається живий, але стоїть у читанні — стан не
        оновлюється, бокс тарифікується, і зовні це виглядає як «працює».
        Заміряно 2026-08-12 ДВІЧІ за ніч, у двох незалежних кампаніях: обидва
        наглядачі завмерли саме на `fetching` (01:10 і 01:34) і простояли 4.8 і
        4.4 години; в одній із них устигла піднятись друга оренда, тож горіли
        дві машини. `htr state` увесь цей час показував старі числа — не тому,
        що бреше, а тому, що його нема кому оновити.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        client = self._ssh(handle)
        failures: list[str] = []
        stop_at = time.monotonic() + max(60.0, float(deadline_sec))
        try:
            transport = client.get_transport()
            if transport is not None:
                # Мертвого сусіда видно за півхвилини, а не ніколи.
                transport.set_keepalive(30)
            sftp = client.open_sftp()
            # 🔴 СТОП-КРАН на час забору. Самознищення заводиться на голий
            # `sleep` одразу після job'а (дефолт 30 хв), а власна стеля забору —
            # година: черга з десятками тисяч дрібних файлів (`*.txt` і
            # `*.lines.json` по 17 КБ на кадр) законно тягнеться довше. Бокс
            # гасив себе ПОСЕРЕД качання, забір падав, і повністю прорахована
            # оплачена черга лишалась тільки в чекпоінтах. Сторож питав
            # годинник; тепер він питає, чи ми зараз качаємо.
            with contextlib.suppress(Exception):
                sftp.open(f"{REMOTE_ROOT}/NOSTOP", "w").close()
            touched = [time.monotonic()]

            def keep_brake() -> None:
                # 🔴 Кран свіжий лише `_NOSTOP_FRESH_MIN` хвилин, а забір іде до
                # години; сторож на боксі гасить, щойно кран протух. Відкриття
                # на запис, а не `utime`: час файлу ставить годинник БОКСА, тож
                # розбіжність із домашнім годинником кран не старить.
                if time.monotonic() - touched[0] < NOSTOP_REFRESH_SEC:
                    return
                with contextlib.suppress(Exception):
                    sftp.open(f"{REMOTE_ROOT}/NOSTOP", "w").close()
                touched[0] = time.monotonic()

            try:
                chan = sftp.get_channel()
                if chan is not None:
                    chan.settimeout(FETCH_READ_TIMEOUT_SEC)
                if only:
                    # Добір лише названих справ (`<working>/<справа>`): решта вже
                    # удома зі сховища, і обхід усієї теки повторив би її даремно.
                    written = []
                    for slug in only:
                        written += self._download_tree(
                            sftp, f"{REMOTE_WORKING}/{slug}", out_dir / slug,
                            failures=failures, stop_at=stop_at, on_file=keep_brake,
                            skip_present=skip_present)
                else:
                    written = self._download_tree(
                        sftp, REMOTE_WORKING, out_dir, failures=failures, stop_at=stop_at,
                        on_file=keep_brake, skip_present=skip_present)
                if failures:
                    print(f"[vast] ⚠ не забрано {len(failures)} файл(ів): "
                          f"{failures[0]}" + (f" (і ще {len(failures) - 1})"
                                              if len(failures) > 1 else ""), flush=True)
                for name in ("_runner.log", "_status.json", "_progress.json", "_telemetry.jsonl"):
                    target = out_dir / name
                    try:
                        sftp.get(f"{REMOTE_ROOT}/{name}", str(target))
                        written.append(target)
                    except OSError:
                        continue  # job may not have written it (yet)
                # Логи шардів тут приїжджають самі: вони лежать усередині
                # `<working>/<справа>/logs`, тобто в тому ж обході теки.
                return written
            finally:
                # Кран знімаємо ЗАВЖДИ: лишити його означало б бокс, який не
                # погасить себе ніколи (у самому шаблоні це названо
                # «STILL BILLING»).
                with contextlib.suppress(Exception):
                    sftp.remove(f"{REMOTE_ROOT}/NOSTOP")
                sftp.close()
        finally:
            client.close()

    def balance(self) -> BalanceReport:
        """Prepaid credit left on the account, plus what running instances burn."""
        data = self._request("GET", "/users/current")
        credit = data.get("credit", data.get("balance"))
        burn = 0.0
        stopped: list[dict[str, Any]] = []
        other: list[dict[str, Any]] = []
        try:
            rows = self.live_instances()
            burn = sum(
                float(i.get("dph_total") or 0)
                for i in rows
                if str(i.get("actual_status") or "").lower() in ("running", "loading")
            )
            # Зупинені платять за диск — окремим рядком, не в суму карт.
            stopped = [i for i in rows if i.get("_billing") == "disk"]
            # Решта класу «карта» поза running/loading (created, scheduling,
            # offline, exited без зупинки…): у суму не йдуть, як і доти, але й
            # мовчки не зникають.
            other = [i for i in rows if i.get("_billing") == "gpu"
                     and str(i.get("actual_status") or "").lower() not in ("running", "loading")]
        except BackendError:
            pass
        detail = "prepaid credit"
        if burn:
            detail += f" · ⚠ {burn:.3f} $/h витрачається просто зараз (живі інстанси)"
        if stopped:
            known = [i["_burn_dph"] for i in stopped if i.get("_burn_dph") is not None]
            cost = (f"{sum(known):.4f} $/h" if len(known) == len(stopped)
                    else "ціна диска невідома")
            detail += (f" · ⚠ {len(stopped)} зупинених інстансів платять за диск "
                       f"({cost}) — gpurunner burn")
        if other:
            states = ", ".join(sorted({str(i.get("actual_status") or "?") for i in other}))
            detail += f" · ⚠ ще {len(other)} інстансів у стані {states} — gpurunner burn"
        return BalanceReport(
            backend=self.name,
            available=float(credit) if credit is not None else None,
            unit="$",
            detail=detail,
            url="https://cloud.vast.ai/billing/",
        )

    def cancel(self, handle: JobHandle, *, force: bool = False) -> None:
        """Знищити інстанс. Це ЄДИНЕ, що спиняє тарифікацію.

        🔴🔴 Перевірка власності стоїть ТУТ, а не лише в CLI. Спершу вона жила
        тільки в команді `gpurunner cancel` — і це захист не на тому рівні:
        будь-який код, що збере `JobHandle` руками й покличе цей метод, іде
        повз неї. 2026-08-11 автор цього захисту сам так і зробив, намагаючись
        добити «вцілілий» інстанс (який насправді вже гасився — список Vast
        віддає стан із затримкою). Захист, який можна обійти зсередини на
        одному рядку, захистом не є.

        `force=True` дозволено рівно там, де провенанс доведений іншим
        способом: гасіння сироти, чий `instance_id` ми щойно дістали з винятку
        власної оренди.

        🔴 Фолбек на v1 обов'язковий. `API_BASE` вказує на v0, а Vast уже
        перевів частину ендпоінтів на v1 (список інстансів на v0 віддає
        410 deprecated). 2026-08-11 тричі прилетів 404 на живий інстанс — і
        кожен раз ми лишали бокс горіти, бо запасного шляху не було.
        """
        if not force:
            self._assert_ours(handle)
        self._delete_instance(handle.remote_id)

    def _delete_instance(self, instance_id: str | int) -> bool:
        """`DELETE /instances/<id>/` (v0, запасний v1). `True` — Vast прийняв (2xx),
        `False` — 404 на обох («немає»: давно знищений АБО ще невидимий свіжий).

        ⚠ `False` — не доказ знищення; висновок робить `_confirm_destroyed`.
        """
        last: BackendError | None = None
        for version in ("v0", "v1"):
            try:
                self._request(
                    "DELETE", f"/instances/{instance_id}/",
                    json={}, api_version=version,
                )
                return True
            except BackendError as e:
                status = getattr(e, "status_code", None)
                # 404 після успішного знищення — норма (його вже немає).
                if status == 404 and version == "v1":
                    return False
                if status in (404, 410) or status is None:
                    last = e
                    continue
                raise
        assert last is not None
        raise last

    def logs(self, handle: JobHandle) -> list[str]:
        try:
            client = self._ssh(handle)
        except (AuthError, BackendError) as e:
            return [f"(no SSH to instance {handle.remote_id}: {e})", *self._container_logs(handle)]
        try:
            sftp = client.open_sftp()
            try:
                with sftp.open(f"{REMOTE_ROOT}/_runner.log") as fh:
                    return fh.read().decode("utf-8", errors="replace").splitlines()
            except OSError:
                return [
                    "(no _runner.log yet — falling back to container logs)",
                    *self._container_logs(handle),
                ]
            finally:
                sftp.close()
        finally:
            client.close()

    def wait_for_log_line(
        self, handle: JobHandle, needle: str, *, timeout: int = 1800, poll: int = 60
    ) -> str | None:
        """Poll the remote log until a line contains ``needle``. None on timeout."""
        start = time.monotonic()
        while True:
            try:
                for line in self.logs(handle):
                    if needle in line:
                        return line
            except BackendError:
                pass
            if time.monotonic() - start > timeout:
                return None
            time.sleep(poll)

    # ---- marketplace ------------------------------------------------------

    def search_offers(
        self,
        *,
        gpu: str,
        max_price: float | None = None,
        disk_gb: int = DEFAULT_DISK_GB,
        num_gpus: int = 1,
        limit: int = 20,
        min_cpu: float = 0.0,
        min_ram_gb: float = 0.0,
        min_reliability: float = 0.0,
        min_vram_gb: float = 0.0,
        min_inet_down: float = DEFAULT_MIN_INET_DOWN,
        machine_ids: Iterable[int] | None = None,
        exclude_machine_ids: Iterable[int] | None = None,
        order: list[list[str]] | None = None,
        min_cuda: float = 12.1,
        price_is_total: bool = False,
        datacenter_only: bool = False,
        ceiling_per_card: float | None = None,
        interruptible: bool = False,
    ) -> list[dict[str, Any]]:
        """Rentable offers matching the filters, cheapest first by default.

        ``interruptible`` — переривна оренда (Vast `type=bid`). Оффер дістає
        ``_bid_price`` (ставка: мінімальна ставка ринку × ``BID_MARGIN``), яку
        `_instance_payload` кладе в запит оренди, а ``dph_total`` — ту саму
        ставку, щоб кошторис і стелі рахувались за тим, що справді платимо.

        ``ceiling_per_card`` знімає абсолютну стелю ``ABSOLUTE_MAX_DPH`` для
        ОДНОГО запиту. Лише для job'ів з ``allows_above_ceiling`` (трени:
        ``kraken_train``) і лише коли людина явно назвала число
        (``-p above_ceiling_per_card=…``); HTR-шлях цього параметра не має.

        🔴 ``min_cpu`` — не косметика. Найдешевший оффер із потрібною картою
        регулярно має 4 ефективні ядра, а CPU-bound job (як ``htr_case``: 74%
        часу сторінки — геометрія kraken на процесорі) на такій машині працює
        ПОВІЛЬНІШЕ за домашній ноутбук. Замір 2026-08-09 на Beam: 2 ядра/шард
        дали 38.3 с/стор проти 17.5 с на 6 ядрах. Без цього фільтра «взяли
        найдешевше» означає «взяли найгірше».

        🔴 ``min_vram_gb`` — друга половина тієї самої помилки. VRAM визначає,
        СКІЛЬКИ ШАРДІВ підняти (~2.6 ГБ на шард у піку), тобто скільки з
        оплачених ядер узагалі працюватиме. Фільтра тут не було, і 2026-08-11
        це дало бокс із 16 ГБ під 8 шардів: CUDA OOM тихо з'їв 46 сторінок при
        ``rc=0``. Карту за назвою вгадувати не можна — у RTX 4060 Ti буває 8 і
        16 ГБ, у RTX 4090 — 23 і 24.

        ``machine_ids`` / ``exclude_machine_ids`` — адресний пошук доброї
        машини й чорний список поганої (`core.boxes`). Виключення дублюється
        клієнтським відсівом: серверний фільтр міг бути проігнорований мовчки,
        а мовчазний бан — це той самий поганий бокс удруге.

        ``datacenter_only`` — лише машини датацентрів (`hosting_type=1`; домашній
        хост — 0). Так само дубльовано клієнтським відсівом.
        """
        exclude = {int(m) for m in (exclude_machine_ids or [])}
        hard_cap = float(ceiling_per_card) if ceiling_per_card else ABSOLUTE_MAX_DPH
        query: dict[str, Any] = {
            "verified": {"eq": True},
            "external": {"eq": False},
            "rentable": {"eq": True},
            "rented": {"eq": False},
            # `gte`, а не `eq`: 2/4/8-карткові бокси тепер придатні — шарди
            # розкладаються по всіх картах. `num_gpus=1` означає «щонайменше
            # одна», а не «рівно одна».
            "num_gpus": {"gte": int(num_gpus)},
            "disk_space": {"gte": float(disk_gb)},
            "cuda_max_good": {"gte": float(min_cuda)},
            "order": order or [["dph_total", "asc"]],
            "type": "bid" if interruptible else "on-demand",
            "limit": int(limit),
            "allocated_storage": float(disk_gb),
        }
        if min_inet_down > 0:
            # Груба відсічка мертвих хостів. ⚠ Заявленому числу вірити не можна
            # (оффер із 755 Mbps віддавав 0.5) — канал міряється на самому боксі
            # перед заливкою, `probe_box`.
            query["inet_down"] = {"gte": float(min_inet_down)}
        if min_cpu:
            query["cpu_cores_effective"] = {"gte": float(min_cpu)}
        if min_ram_gb:
            query["cpu_ram"] = {"gte": float(min_ram_gb) * 1024.0}
        if min_vram_gb:
            # `gpu_ram` — мегабайти НА КАРТУ.
            query["gpu_ram"] = {"gte": float(min_vram_gb) * 1024.0}
        if min_reliability:
            # Надійність хоста корелює з тим, чи доживе добовий прогін до кінця.
            query["reliability2"] = {"gte": float(min_reliability)}
        if datacenter_only:
            query["hosting_type"] = {"eq": 1}
        # Перелік дозволених карт (`V100,A4000`) — ОДНИМ запитом `in`: окремий
        # запит на кожну карту множив видачу й денну квоту рядків на число карт
        # (19.11.2026 квоту 20 000 вичерпано за вечір).
        names = [_GPU_TO_VAST[g.strip()] for g in str(gpu).split(",") if g.strip()]
        if len(names) > 1:
            if all(names):
                query["gpu_name"] = {"in": names}
        elif names and names[0]:
            query["gpu_name"] = {"eq": names[0]}
        # 🔴🔴 ТВЕРДА стеля, яку не обійде жоден план. Дефолт у `Plan` можна
        # перебити (або взяти старий план, згенерований до появи ручки) — і
        # саме так на ринку бралися картки по $0.50/год. Рішення користувача
        # 2026-08-12: жодної дорожчої за $0.365/год, крапка. Стеля живе в
        # ЗАПИТІ ДО РИНКУ, тобто дорогі оффери навіть не потрапляють у добір.
        # 🔴 Стеля — НА КАРТУ (06.09.2026): бокс із двома картами коштує
        # вдвічі, але й дає вдвічі (шарди розкладаються по картах). Стеля на
        # бокс різала 2×3090 за $0.40 із видачі, хоч на карту це $0.20 — і
        # двокартковий замір не міг відбутись узагалі.
        if price_is_total and max_price:
            # Режим цілі: `max_price` — стеля ВСЬОГО бокса (похідна від цілі й
            # стелі тисячі сторінок). Стеля НА КАРТУ лишається незнімною й
            # перевіряється нижче поділом на число карт — у запиті Vast такого
            # поділу нема, а без нього багатокарткові бокси, що дають 12+
            # шардів, не потрапляли у видачу взагалі.
            query["dph_total"] = {"lte": float(max_price)}
        else:
            # 🔴 `num_gpus` тут — НИЖНЯ межа карт (`gte`), а не їх кількість. Стеля
            # «на карту × num_gpus» у запиті різала багатокарткові бокси ще на
            # сервері: 18.11.2026 8×V100 за $0.536 ($0.067 на карту) не пройшов під
            # $0.365. Сервер отримує стелю з запасом на `_QUERY_CARDS` карт, а
            # точний відсів на карту — клієнтський, нижче.
            cap = min(float(max_price), hard_cap) if max_price else hard_cap
            query["dph_total"] = {"lte": cap * max(_QUERY_CARDS, int(num_gpus or 1))}
        if machine_ids:
            query["machine_id"] = {"in": sorted({int(m) for m in machine_ids})}
        elif exclude and len(exclude) <= _MAX_NOTIN:
            # Довгий `notin` ризикує впертись у ліміт запиту; понад стелю
            # покладаємось лише на клієнтський відсів нижче.
            query["machine_id"] = {"notin": sorted(exclude)}
        offers = self._search_bundles(query)
        if interruptible:
            offers = [_as_bid(o) for o in offers]
        per_card = (min(float(max_price), hard_cap)
                    if max_price and not price_is_total else hard_cap)
        offers = [o for o in offers
                  if float(o.get("dph_total") or 0)
                  <= per_card * max(1, int(o.get("num_gpus") or 1)) + 1e-9]
        if exclude:
            offers = [o for o in offers if int(o.get("machine_id") or 0) not in exclude]
        if datacenter_only:
            offers = [o for o in offers if int(o.get("hosting_type") or 0) == 1]
        # Поле відсутнє — лишаємо: на нього вже відфільтрував сервер, а
        # драйвер на самому боксі звіряють ворота (`driver_old`).
        offers = [o for o in offers
                  if o.get("cuda_max_good") in (None, "")
                  or float(o["cuda_max_good"]) >= float(min_cuda) - 1e-9]
        return offers

    def _search_bundles(self, query: dict[str, Any]) -> list[dict[str, Any]]:
        """`POST /bundles/` через запобіжник квоти, спільний кеш і журнал рядків."""
        hit = vast_market.cached(query)
        if hit is not None:
            vast_market.audit(limit=int(query.get("limit") or 0), rows=len(hit),
                              status="ok", cached=True)
            return hit
        stop = vast_market.blocked()
        if stop is not None:
            vast_market.audit(limit=int(query.get("limit") or 0), rows=0, status="blocked")
            raise stop
        try:
            resp = self._request("POST", "/bundles/", json=query)
        except SearchQuotaExceeded as e:
            vast_market.audit(limit=int(query.get("limit") or 0), rows=0, status="quota",
                              remaining=e.remaining)
            raise
        except BackendError:
            vast_market.audit(limit=int(query.get("limit") or 0), rows=0, status="error")
            raise
        offers = list(resp.get("offers") or [])
        vast_market.audit(limit=int(query.get("limit") or 0), rows=len(offers), status="ok")
        vast_market.store(query, offers)
        return offers

    def pick_offer(
        self,
        *,
        gpu: str,
        max_price: float | None,
        disk_gb: int,
        num_gpus: int,
        min_cpu: float = 0.0,
        min_ram_gb: float = 0.0,
        min_reliability: float = 0.0,
        min_vram_gb: float = 0.0,
        min_cuda: float = 12.1,
        datacenter_only: bool = False,
        ceiling_per_card: float | None = None,
        exclude_offer_ids: Iterable[int] | None = None,
    ) -> dict[str, Any]:
        """Найдешевший придатний оффер — простий шлях для не-HTR job'ів.

        `exclude_offer_ids` — оффери, які щойно відмовили при оренді: пошук
        Vast віддає їх далі, тож без відсіву добір брав би той самий.

        ⚠ Для HTR користуйся `find_candidates`: там ранжування за виміряною
        продуктивністю, пам'ять про погані машини й деградація порогів.
        Тут — «найдешевше, що проходить фільтри», і саме ця простота колись
        дала бокс із 4 ядрами.
        """
        offers = self.search_offers(
            gpu=gpu, max_price=max_price, disk_gb=disk_gb, num_gpus=num_gpus,
            min_cpu=min_cpu, min_ram_gb=min_ram_gb, min_reliability=min_reliability,
            min_vram_gb=min_vram_gb, min_cuda=min_cuda,
            exclude_machine_ids=_banned_machines(),
            datacenter_only=datacenter_only, ceiling_per_card=ceiling_per_card,
        )
        skip = {int(x) for x in (exclude_offer_ids or ())}
        if skip:
            offers = [o for o in offers if int(o.get("id") or 0) not in skip]
        if not offers:
            raise BackendError(
                f"no rentable {gpu} offer with ≥{disk_gb} GB disk"
                + (f", ≥{min_cpu:g} cpu cores" if min_cpu else "")
                + (f", ≥{min_ram_gb:g} GB RAM" if min_ram_gb else "")
                + (f" under ${max_price}/h" if max_price else "")
                + ". Try another --gpu, a higher -p max_price, or a smaller -p disk/min_cpu."
            )
        return offers[0]

    def find_candidates(
        self,
        *,
        gpu: str,
        need: Need,
        num_gpus: int = 1,
        max_price: float | None = None,
        limit: int = 40,
        now: datetime | None = None,
        min_compute_cap: float = 0.0,
        min_cuda: float = 12.1,
        machine_ids: list[int] | None = None,
        claim_session: str | None = None,
    ) -> Selection:
        """Кандидати на оренду: пам'ять реєстру + ціль темпу + ранжування за ціною.

        `min_compute_cap` — найстаріша архітектура карти, яку потягне середовище
        замовника (7.0 = Volta/Turing і новіше); 0 — не відсівати. 🔴 Справжня
        оренда 19.09.2026: найдешевші машини ринку — Pascal і Maxwell (5.2–6.1),
        а колеса torch, які ставить Нишпорка, під них ядер не мають — «CUDA
        error: no kernel image», нуль сторінок за оплачений підйом. Оффер без
        поля `compute_cap` при заданому мінімумі теж відсівається: перевірити
        нічим — не орендуємо.

        Проходи:

        1. **Адресно по зірках** — `machine_id.eq` окремим запитом на кожну
           машину, яка вже відпрацювала: «був добрий бокс — знайди саме його».
        2. **Ринок без забанених** — двома порядками видачі (ядра спаданням і
           ціна зростанням) з підлогою ядер, похідною від цілі.
        3. **Вибір** — `select_offers`: ціль, бюджет і строк не
           послаблюються ніколи.

        Порожній результат означає «не орендуємо нічого» — і це правильна
        відповідь, а не привід узяти будь-що.

        `claim_session` — сесія наглядача: машини, які зараз бронюють ІНШІ
        живі сесії (`core.claims`), не опитуються адресно й не потрапляють у
        вибір. Це не вирок машині: рядок у лозі, реєстр не чіпається.
        Закріпленої машини (`machine_ids`) фільтр не стосується — чужу бронь
        на ній наглядач зустріне при оренді й поведеться як з `offer_taken`.
        """

        verdicts_map = boxes.verdicts(now=now)
        banned = {mid for mid, v in verdicts_map.items() if v.banned}

        if machine_ids:
            # 🔴 Закріплена машина (`--machine`): лише її оферти, без ринку й без
            # цілі темпу — машину обрала людина. Бюджет, години й бан діють;
            # `datacenter_only` — ні: людина назвала саме цю машину.
            try:
                found = self.search_offers(
                    gpu=gpu, max_price=max_price, disk_gb=need.disk_gb,
                    num_gpus=num_gpus, min_cuda=min_cuda, limit=8,
                    machine_ids=list(machine_ids), interruptible=need.interruptible)
            except SearchQuotaExceeded:
                raise
            except BackendError as e:
                print(f"[vast] ⚠ закріплену машину {machine_ids} не опитати: {e}", flush=True)
                found = []
            if not found:
                print(f"[vast] закріплена машина {machine_ids} зараз не здається", flush=True)
            return select_offers(found, dataclasses.replace(need, target_pph=0.0),
                                 verdicts_map)

        # 🖨 Стелю картки друку піднімає лише явна стеля людини (`max_price` плану,
        # `nysh cloud go --max-price`): рішення дослідника 22.10.2026 — під
        # $0.365 датацентрових Ampere ≥ 20 ГБ на ринку не лишилось. Рукопис і
        # будь-що без явного числа — під незнімною стелею, як доти.
        ceiling = (float(max_price) if need.engine and max_price
                   and float(max_price) > ABSOLUTE_MAX_DPH else None)
        gates: dict[str, Any] = {
            "interruptible": need.interruptible,
            "min_reliability": need.min_reliability,
            "min_inet_down": max(DEFAULT_MIN_INET_DOWN, need.min_inet_down),
            "ceiling_per_card": ceiling,
        }
        others = _claimed_elsewhere(claim_session)
        pool: dict[int, dict[str, Any]] = {}
        for star in boxes.starred(gpu=None, limit=8, now=now):
            if star.machine_id in others:
                print(f"[vast] ★ машину {star.machine_id} бронює "
                      f"{claims.describe(others[star.machine_id])} — пропускаю", flush=True)
                continue
            try:
                with vast_market.purpose(f"{vast_market.current_purpose()}:star"):
                    found = self.search_offers(
                        gpu=gpu, max_price=(need.max_dph if need.target_pph > 0 else max_price),
                        disk_gb=need.disk_gb, num_gpus=num_gpus, min_cuda=min_cuda,
                        limit=4, machine_ids=[star.machine_id],
                        price_is_total=need.target_pph > 0,
                        datacenter_only=need.datacenter_only, **gates,
                    )
            except SearchQuotaExceeded:
                raise
            except BackendError as e:
                print(f"[vast] ⚠ зірку {star.machine_id} не опитати: {e}", flush=True)
                continue
            for offer in found:
                pool[int(offer.get("id") or 0)] = offer
            if found:
                print(f"[vast] ★ машина {star.machine_id} вільна ({star.reason})", flush=True)

        # 🔴🔴 Підлоги запиту — ВІД ЦІЛІ, а не від тірів. Машина, якій на ціль
        # бракує ядер, не пройде вибору за жодних умов, тож і тягнути її з ринку
        # нема чого: вона лише витісняє з ліміту видачі ті, що проходять.
        # Без цілі (старий режим) — колишні 8 ядер і місце під один шард.
        floor_cores, floor_vram, pass_limit = 8.0, need.gb_per_shard, limit
        if need.engine:
            # 🖨 Друк читає карта (vLLM), а ядер треба кілька — на клієнт і
            # розкладку. Підлога 8 ядер від kraken відсікала датацентри, які
            # продають 3090/A5000 із 6 ядрами (12.10.2026: ринок «порожній»).
            floor_cores = print_engine.CORE_FLOOR
        if need.target_pph > 0:
            floor_cores = max(8.0, target_cores_floor(need))
            pass_limit = max(limit, 100)
        # Стеля ціни години з ціллю — похідна (`Need.max_dph`), а не $0.365:
        # машина, що ДАЄ ціль, може коштувати стільки, скільки дозволяє стеля
        # тисячі сторінок, — інакше багатокарткові бокси на 12+ шардів не
        # потрапляли у видачу взагалі.
        price_cap = max_price
        if need.target_pph > 0 and need.max_dph > 0:
            price_cap = need.max_dph
        # Два порядки видачі: за ЯДРАМИ спаданням (швидкі машини) і за ЦІНОЮ
        # зростанням (дешеві серед придатних). Видача Vast обрізана лімітом,
        # тож один порядок завжди бачить лише свій край ринку.
        # 🔴 Третій зріз — КЛАСТЕРИ (від 4 карт) за ціною. 18.11.2026 8× V100 за
        # $0.49 ($0.061 на карту, найдешевше на ринку) не потрапив у жоден із
        # двох зрізів: за ціною бокса його витісняли одиночні карти по $0.05–0.15,
        # за ядрами — десятки 128-ядерних машин. Наглядач кластера просто не
        # бачив і брав 1× V100 за $0.13.
        answered = 0  # скільки запитів ринку відповіли (хай і порожньо)
        for take, order, cards in (
            (pass_limit, [["cpu_cores_effective", "desc"]], num_gpus),
            (pass_limit, None, num_gpus),
            (pass_limit, None, max(int(num_gpus or 1), CLUSTER_MIN_CARDS)),
        ):
            try:
                found = self.search_offers(
                    gpu=gpu, max_price=price_cap, disk_gb=need.disk_gb, num_gpus=cards,
                    limit=take, min_cpu=floor_cores, min_vram_gb=floor_vram, min_cuda=min_cuda,
                    exclude_machine_ids=banned, order=order,
                    price_is_total=need.target_pph > 0,
                    datacenter_only=need.datacenter_only, **gates,
                )
            except SearchQuotaExceeded:
                raise
            except BackendError as e:
                print(f"[vast] ⚠ запит ринку не вдався: {e}", flush=True)
                continue
            answered += 1
            for offer in found:
                pool[int(offer.get("id") or 0)] = offer

        offers = list(pool.values())
        dropped: list[str] = []
        if others:
            kept = [o for o in offers if _offer_machine(o) not in others]
            if len(kept) < len(offers):
                skipped = sorted({_offer_machine(o) for o in offers} & set(others))
                print(f"[vast] пропущено {len(offers) - len(kept)} офферів на машинах, "
                      f"які бронюють сусідні сесії: {', '.join(map(str, skipped[:8]))}",
                      flush=True)
                dropped.append(f"{len(offers) - len(kept)} бронюють сусідні сесії")
            offers = kept
        if min_compute_cap > 0:
            kept = [o for o in offers if offer_compute_cap(o) >= min_compute_cap]
            if len(kept) < len(offers):
                print(f"[vast] відсіяно {len(offers) - len(kept)} офферів: архітектура "
                      f"карти старша за {min_compute_cap:g}", flush=True)
                dropped.append(f"{len(offers) - len(kept)} — карта старша за "
                               f"{min_compute_cap:g}")
            offers = kept
        # Стеля години з цілі стояла в ЗАПИТІ — вибір мусить знати її число,
        # інакше порожня видача пояснюється «бюджетом і строком» (19.11.2026).
        # Але лише коли порожньою була сама видача і ринок справді відповів:
        # інакше винна не стеля, і назвати її — та сама неправда.
        derived = (need.max_dph if need.target_pph > 0 and need.max_dph > 0
                   and not pool and answered else 0.0)
        selection = select_offers(offers, need, verdicts_map, queried_max_dph=derived)
        if not offers and pool:
            selection = dataclasses.replace(
                selection,
                reason=(f"ринок дав {len(pool)} офферів, але всіх відсіяли фільтри "
                        f"заходу: {'; '.join(dropped)}"))
        elif not offers and not answered:
            selection = dataclasses.replace(
                selection,
                reason="жоден запит до ринку не вдався (причини — у рядках «⚠ запит "
                       "ринку» вище)")
        if selection.empty and need.datacenter_only and need.home_fallback:
            # 🖨 Датацентрів під друк немає — домашні хости з воротами, а не
            # `market_empty` (рішення дослідника 22.10.2026). Явне
            # `-p datacenter_only=true` сюди не доходить: `home_fallback` тоді
            # вимкнено, і порожній ринок лишається порожнім.
            home = dataclasses.replace(
                need, datacenter_only=False, home_fallback=False,
                min_reliability=max(need.min_reliability, print_engine.HOME_MIN_RELIABILITY),
                min_inet_down=max(need.min_inet_down, print_engine.HOME_MIN_INET_DOWN))
            print(f"[vast] датацентрів під друк немає — шукаю серед домашніх хостів "
                  f"(надійність ≥ {home.min_reliability:g}, канал ≥ "
                  f"{home.min_inet_down:g} Мбіт/с)", flush=True)
            return self.find_candidates(
                gpu=gpu, need=home, num_gpus=num_gpus, max_price=max_price, limit=limit,
                now=now, min_compute_cap=min_compute_cap, min_cuda=min_cuda,
                claim_session=claim_session)
        return selection

    # ---- remote side ------------------------------------------------------

    def _render_job_py(self, body: str) -> str:
        """Повний модуль, що поїде на бокс ФАЙЛОМ (не через onstart — див. _ONSTART)."""
        return _RUNNER_WRAPPER.replace("__RUNNER_SRC__", json.dumps(body, ensure_ascii=False))

    def _render_onstart(self, *, max_hours: int, autodestroy_hours: float) -> str:
        """Bash that prepares the Kaggle-shaped FS and waits for its inputs.

        The job source itself is **not** in here any more: an onstart script is
        embedded in a JSON payload and then re-quoted by the container's shell,
        so inlining arbitrary source is a quoting minefield (it used to travel
        base64-encoded for exactly that reason). It now goes over the same SFTP
        session as the inputs — one transport, size-verified — and this script
        only waits for the `GO` sentinel that the upload touches.
        """
        destroy = ""
        if autodestroy_hours > 0:
            destroy = _render_autodestroy(grace_seconds=int(autodestroy_hours * 3600))
        return _ONSTART.format(
            root=REMOTE_ROOT,
            working=REMOTE_WORKING,
            inputs=REMOTE_INPUT,
            max_seconds=int(max_hours * 3600),
            deadline_guard=_render_deadline_guard(
                deadline_seconds=int(max_hours * 3600) + _DEADLINE_GRACE_SEC),
            go_wait=_render_go_wait(),
            autodestroy=destroy,
        )

    def _upload_text(self, client: Any, remote_path: str, text: str) -> None:
        """Записати текстовий файл на бокс і звірити розмір: мовчки обрізаний
        job.py упав би вже на оплачуваній машині, і то синтаксичною помилкою.

        🔴🔴 `set_pipelined(True)` — не оптимізація, а виправлення 25 хвилин
        оренди. Без нього paramiko пише СИНХРОННО шматками по 32 КБ: кожен
        шматок чекає підтвердження, тож ціна файла — не смуга, а
        `розмір / 32 КБ × круговий оберт`. Заміряно 23.09.2026: `job.py` на
        48 МБ (черга з 194 справ вшивала 121 832 presigned-посилання) поїхав до
        Кореї півтори тисячі обертами й забрав 25 хвилин, а в лозі це виглядало
        як тиша. Розмір посилань полагоджено окремо (`CKPT_PAGES_PER_SLOT`), але
        синхронний запис — це вада сама собою: наступний великий файл заплатив
        би те саме.
        """
        blob = text.encode("utf-8")
        self._exec(client, f"mkdir -p {posixpath.dirname(remote_path)}")
        sftp = client.open_sftp()
        try:
            with sftp.open(remote_path, "wb") as fh:
                fh.set_pipelined(True)
                fh.write(blob)
            landed = sftp.stat(remote_path).st_size
        finally:
            sftp.close()
        if landed != len(blob):
            raise BackendError(f"{remote_path}: uploaded {landed} B, expected {len(blob)} B")

    def _stage_train_out(self, client: Any, job: Job, normalized: dict[str, Any],
                         params: dict[str, Any], handle: JobHandle,
                         opts: dict[str, Any]) -> None:
        """Покласти на бокс presigned PUT під ваги епох (`core/train_out.py`).

        Збій тут оренду не зриває (трен без страховки кращий за зірвану оренду),
        якщо страховку не запитано явно `-p r2_epochs=true`.
        """
        try:
            hours = train_out.url_hours(opts["max_hours"], opts["autodestroy_hours"])
            spec = train_out.build_spec(job.name, normalized, params, handle.id, hours=hours)
            self._upload_text(client, f"{REMOTE_ROOT}/{train_out.SPEC_NAME}",
                              json.dumps(spec, ensure_ascii=False))
            print(f"[r2-epochs] {len(spec['named'])} імен + {len(spec['slots'])} слотів → "
                  f"{spec['prefix']} (посилання дійсні {hours:.0f} год)", flush=True)
        except Exception as exc:
            if train_out.mode(params) == "on":
                raise BackendError(f"r2_epochs: специфікацію не покладено: {exc}") from exc
            print(f"[r2-epochs] ⚠ вимкнено для цього заходу ({type(exc).__name__}: {exc}) — "
                  f"ваги епох лише на боксі до fetch", flush=True)

    def _upload_inputs(self, client: Any, inputs: dict[str, Path],
                       handle: JobHandle | None = None, via: str = "auto") -> None:
        """Залити локальні теки входів — ОДНИМ архівом на теку, системним `scp`.

        🔴🔴 Тут стояв paramiko SFTP, і це найгірший канал з усіх наявних:
        заміряно на орендованому боксі 20.09.2026 на 150 МБ — SFTP paramiko
        **0.48 МБ/с** проти 7.56 у системного `scp` і 20.07 у HTTP. Причина
        відома: paramiko жене дані одним вікном. Плюс на кожен файл ішло ДВА
        обміни (`put` і `stat`), тобто тека з тисячі кадрів платила дві тисячі
        кругових обертів через океан.
        ⚠ Я двічі звітував, що «paramiko прибрано з передачі даних», маючи на
        увазі забір і службові файли, — а цей шлях лишався. Тому тут явно:
        paramiko більше немає, канал — `scp`.

        Чому `scp`, а не HTTP, яким їде решта: склад (`htr/origin.py`) на цей
        момент ЩЕ НЕ ПІДНЯТИЙ — його ставлять ворота, а вони спрацьовують
        пізніше; а цей шлях узагалі працює лише там, де ні бакета, ні складу
        немає (при них теки входів порожні за побудовою). Тобто вибір тут між
        0.48 і 7.56, і він однозначний.

        Приймач подвійний: розмір архіву НА МАШИНІ (його звіряє `push`) і
        КІЛЬКІСТЬ розпакованих файлів. Обірвана заливка інакше лишає теку, що
        виглядає повною, і виявляється це вже на оплачуваній карті.
        """
        if not inputs:
            return
        import tarfile
        import tempfile

        from gpurunner.core import r2_inputs as RI
        from gpurunner.htr import box_transport as bt

        if handle is None:                     # pragma: no cover — захисний шлях
            raise BackendError("заливка входів без handle: нема куди стукати scp")
        ep = bt.endpoint_of(self, handle)
        # R2 спершу: та сама тека заливається раз за ключем вмісту, а бокс тягне її
        # з дата-центру (`core/r2_inputs.py`). `scp` — запасний шлях і шлях для дрібного.
        try:
            use_r2 = RI.wanted(via, inputs)
        except RuntimeError as exc:
            raise BackendError(str(exc)) from None
        for slug, local in inputs.items():
            remote_dir = f"{REMOTE_INPUT}/{slug}"
            files = [p for p in sorted(local.iterdir()) if p.is_file()]
            if not files:
                raise BackendError(f"input dir {local} has no files")
            remote_tar = f"/tmp/_in_{slug}.tar"
            self._exec(client, f"mkdir -p {remote_dir}")
            sent = False
            if use_r2:
                try:
                    url, size = RI.stage(slug, files, log=lambda m: print(m, flush=True))
                    out = self._exec(client, RI.fetch_cmd(url, remote_tar))
                    landed_size = int((out or "0").strip().splitlines()[-1] or 0)
                    if landed_size != size:
                        raise BackendError(f"{slug}: з R2 доїхало {landed_size} Б із {size} Б")
                    sent = True
                except Exception as exc:
                    if (via or "").strip().lower() == "r2":
                        raise BackendError(f"{slug}: вхід через R2 не доїхав: {exc}") from None
                    print(f"[inputs] {slug}: R2 не вдався ({type(exc).__name__}: {exc}) — "
                          f"заливаю scp", flush=True)
            if not sent:
                with tempfile.TemporaryDirectory(prefix="grinput-") as tmp:
                    ball = Path(tmp) / f"{slug}.tar"
                    with tarfile.open(ball, "w") as tf:
                        for p in files:
                            tf.add(p, arcname=p.name)
                    bt.push(ep, ball, remote_tar,
                            verify_with=lambda cmd: self._exec(client, cmd))
            landed = self._exec(
                client,
                f"tar -xf {remote_tar} -C {remote_dir} && rm -f {remote_tar} "
                f"&& ls -1 {remote_dir} | wc -l")
            got = int((landed or "0").strip().splitlines()[-1] or 0)
            if got < len(files):
                raise BackendError(
                    f"{slug}: розпакувалось {got} файл(ів) із {len(files)} — "
                    f"заливка обірвалась. На машині це виглядало б як неповна "
                    f"тека входу вже під час роботи.")

    def _download_tree(
        self, sftp: Any, remote_dir: str, out_dir: Path, *,
        failures: list[str] | None = None, stop_at: float | None = None,
        on_file: Callable[[], None] | None = None, skip_present: bool = False,
    ) -> list[Path]:
        """Забрати дерево. Один непрочитаний файл НЕ валить увесь забір.

        ``skip_present`` — не тягнути файл, що вже лежить удома того самого розміру
        (ваги епох трену приїхали з R2 швидше, ніж їх віддав би бокс).

        🔴 Виміряно 2026-08-11 на живому прогоні: `sftp.get` упав із
        `FileNotFoundError` на п'ятому файлі (запис на боксі ще тривав), виняток
        пройшов крізь увесь `fetch`, наглядач вважав це крахом і **знищив бокс,
        на якому лежали всі 391 готові сторінки**. Робота вціліла лише тому, що
        паралельно писались чекпоінти в R2.

        Тепер збій окремого файла збирається у `failures`, а решта дерева
        доїжджає. Неповноту потім однаково спіймають ворота — але вже маючи на
        руках те, що вдалось забрати.
        """
        written: list[Path] = []
        try:
            entries = sftp.listdir_attr(remote_dir)
        # 🔴 `OSError` мало. Розрив каналу посеред багатогодинного забору
        # paramiko віддає `SSHException`/`EOFError` — жоден не `OSError`, тож
        # виняток проходив НАСКРІЗЬ повз усю цю оборону, і забір валився
        # цілком. Рівно та поломка, проти якої написано коментар вище, тільки
        # для іншого класу винятків.
        except Exception as e:
            if failures is not None:
                failures.append(f"{remote_dir}/: {e}")
            return written
        for entry in entries:
            # Дедлайн перевіряється МІЖ ФАЙЛАМИ: краще віддати наглядачу те, що
            # встигли, ніж стояти в читанні, поки тарифікація йде.
            if stop_at is not None and time.monotonic() > stop_at:
                if failures is not None:
                    failures.append(f"{remote_dir}/: вичерпано стелю часу на забір")
                break
            remote = posixpath.join(remote_dir, entry.filename)
            target = out_dir / entry.filename
            if stat.S_ISDIR(entry.st_mode or 0):
                target.mkdir(parents=True, exist_ok=True)
                written.extend(self._download_tree(sftp, remote, target,
                                                   failures=failures, stop_at=stop_at,
                                                   on_file=on_file, skip_present=skip_present))
                continue
            if skip_present and target.is_file() and target.stat().st_size == (entry.st_size or -1):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if on_file is not None:
                on_file()
            try:
                sftp.get(remote, str(target))
            except Exception as e:
                if failures is not None:
                    failures.append(f"{remote}: {e}")
                target.unlink(missing_ok=True)
                continue
            written.append(target)
        return written

    def instance_charges(self, start_ts: float, end_ts: float) -> list[dict[str, Any]]:
        """Списання Vast по інстансах за період — ті самі числа, що на порталі.

        Кожен запис: `instance`, `label`, `amount` і розклад `items`
        (gpu, disk, bwd — трафік завантаження, bwu — вивантаження). Трафіку
        немає в ціні за годину, тож лише цей рахунок каже, скільки заплачено.
        """
        import urllib.parse

        out: list[dict[str, Any]] = []
        params: dict[str, Any] = {
            "select_filters": {"day": {"gte": int(start_ts), "lte": int(end_ts)},
                               "type": {"in": ["instance"]}},
            "latest_first": True, "limit": 100, "format": "tree"}
        for _ in range(50):
            query = "&".join(f"{k}={urllib.parse.quote_plus(json.dumps(v))}"
                             for k, v in params.items())
            data = self._request("GET", f"/charges/?{query}")
            for row in data.get("results") or []:
                src = str(row.get("source") or "")
                out.append({
                    "instance": src.removeprefix("instance-"),
                    "label": str((row.get("metadata") or {}).get("label") or ""),
                    "amount": float(row.get("amount") or 0),
                    "day": row.get("start"),
                    "items": {str(i.get("type")): float(i.get("amount") or 0)
                              for i in row.get("items") or []},
                })
            token = data.get("next_token")
            if not token:
                break
            params["after_token"] = token
        return out

    def request_checkpoint(self, handle: JobHandle, *, wait_sec: int = 120) -> str:
        """Попросити раннер залити чекпоінт ЗАРАЗ і дочекатись відповіді.

        Один SSH-виклик; текст іде в сховище HTTP-заливкою раннера. Повертає
        `done`, `no_runner` (циклу чекпоінтів немає — раннер завершився, і
        фінальні чекпоінти вже в сховищі) або `timeout`.
        """
        n = max(1, int(wait_sec // 2))
        cmd = (
            "P=$(cat /tmp/htrcase/ckpt.pid 2>/dev/null); "
            "{ [ -n \"$P\" ] && kill -0 \"$P\" 2>/dev/null; } || exit 3; "
            "rm -f /tmp/htrcase/ckpt_done; touch /tmp/htrcase/ckpt_now; "
            f"i=0; while [ $i -lt {n} ]; do "
            "[ -f /tmp/htrcase/ckpt_done ] && exit 0; sleep 2; i=$((i+1)); done; exit 4"
        )
        client = self._ssh(handle)
        try:
            _, out, _ = client.exec_command(cmd, timeout=wait_sec + 30)
            rc = out.channel.recv_exit_status()
        finally:
            client.close()
        return {0: "done", 3: "no_runner"}.get(rc, "timeout")

    def case_files(self, handle: JobHandle, slug: str) -> dict[str, int]:
        """Файли теки справи на машині: відносний шлях → розмір. Один обмін.

        Клейми не входять: це стан флоту цієї машини, удома вони нічого не значать.
        """
        client = self._ssh(handle)
        try:
            _, out, _ = client.exec_command(
                f"cd {REMOTE_WORKING}/{slug} 2>/dev/null && "
                f"find . -type f -not -path '*/_claims/*' -printf '%P\\t%s\\n'",
                timeout=120)
            files: dict[str, int] = {}
            for line in out.read().decode("utf-8", "replace").splitlines():
                rel, _, size = line.rpartition("\t")
                if rel:
                    with contextlib.suppress(ValueError):
                        files[rel] = int(size)
            return files
        finally:
            client.close()

    #: Яким каналом приїхав останній архів догону: `http` або `sftp`.
    last_delta_via: str = ""

    def fetch_case_files(self, handle: JobHandle, slug: str, rels: Sequence[str],
                         dest: Path, *, put_url: str = "", serve_at: str = "",
                         get_url: str = "") -> int:
        """Забрати названі файли справи ОДНИМ архівом у `dest`. Повертає їх число.

        Пофайловий SFTP через океан платить оберт на кожен файл, а справа — це
        тисячі дрібних файлів; архів — один обмін.

        🔴 Сам архів — HTTP, коли є куди: машина кладе його в бакет за
        presigned PUT (`put_url`) або в теку складу на машині (`serve_at`), а
        дім бере за `get_url`. Через paramiko SFTP той самий архів ішов одним
        вікном, ~0.48 МБ/с (замір 20.09.2026), і на тисячі бракуючих сторінок
        це хвилини оренди. SFTP лишається запасним, якщо HTTP не вийшов.
        """
        import io
        import tarfile

        self.last_delta_via = ""
        if not rels:
            return 0
        client = self._ssh(handle)
        lst, arc = f"/tmp/_delta_{slug}.lst", f"/tmp/_delta_{slug}.tgz"
        try:
            sftp = client.open_sftp()
            try:
                with contextlib.suppress(Exception):
                    sftp.open(f"{REMOTE_ROOT}/NOSTOP", "w").close()
                sftp.putfo(io.BytesIO(("\n".join(rels) + "\n").encode("utf-8")), lst)
                _, out, _ = client.exec_command(
                    f"cd {REMOTE_WORKING}/{slug} && tar czf {arc} -T {lst}; echo $?",
                    timeout=900)
                out.read()
                # Пакування саме могло з'їсти пів життя крана — підновити перед
                # перевезенням (див. `_WAIT_BRAKE`).
                with contextlib.suppress(Exception):
                    sftp.open(f"{REMOTE_ROOT}/NOSTOP", "w").close()
                dest.mkdir(parents=True, exist_ok=True)
                local = dest.parent / f"_delta_{slug}.tgz"
                if get_url and (put_url or serve_at) and self._delta_over_http(
                        client, arc, local, put_url=put_url, serve_at=serve_at,
                        get_url=get_url):
                    self.last_delta_via = "http"
                else:
                    sftp.get(arc, str(local))
                    self.last_delta_via = "sftp"
                try:
                    with tarfile.open(local) as tf:
                        tf.extractall(dest, filter="data")
                finally:
                    local.unlink(missing_ok=True)
                return len(rels)
            finally:
                with contextlib.suppress(Exception):
                    sftp.remove(f"{REMOTE_ROOT}/NOSTOP")
                sftp.close()
        finally:
            client.close()

    @staticmethod
    def _delta_over_http(client: Any, arc: str, local: Path, *, put_url: str,
                         serve_at: str, get_url: str) -> bool:
        """Архів догону: машина → HTTP-точка → дім. False — не вийшло, далі SFTP.

        Перевіряється все, що може збрехати мовчки: код `curl`/`mv` на машині
        і цілість tar удома (обірване качання дає архів, що відкривається, але
        без хвоста).
        """
        import shlex
        import tarfile

        from gpurunner.htr.fetch_ckpt import fetch_url

        if put_url:
            cmd = (f"curl -sS -f --retry 3 -T {shlex.quote(arc)} "
                   f"{shlex.quote(put_url)} >/dev/null")
        else:
            # Копія, не перенос: якщо HTTP не вийде, запасний SFTP бере `arc`.
            cmd = (f"mkdir -p {shlex.quote(posixpath.dirname(serve_at))} && "
                   f"cp -f {shlex.quote(arc)} {shlex.quote(serve_at)}")
        try:
            _, out, _ = client.exec_command(f"{cmd}; echo rc=$?", timeout=900)
            if not out.read().decode("utf-8", "replace").strip().endswith("rc=0"):
                return False
            fetch_url(get_url, local, tries=3)
            with tarfile.open(local) as tf:
                tf.getmembers()
            return True
        except Exception:
            local.unlink(missing_ok=True)
            return False
        finally:
            if serve_at:
                with contextlib.suppress(Exception):
                    client.exec_command(f"rm -f {shlex.quote(serve_at)}", timeout=30)

    def _read_status(self, handle: JobHandle) -> dict[str, Any] | None:
        try:
            client = self._ssh(handle)
        except (AuthError, BackendError):
            return None
        try:
            sftp = client.open_sftp()
            try:
                with sftp.open(f"{REMOTE_ROOT}/_status.json") as fh:
                    data = json.loads(fh.read().decode("utf-8"))
                return data if isinstance(data, dict) else None
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                return None
            finally:
                sftp.close()
        finally:
            client.close()

    # ---- SSH --------------------------------------------------------------

    def ssh_endpoint(self, handle: JobHandle) -> dict[str, Any] | None:
        """Куди й чим стукати СТОРОННІМ інструментом (`scp`, `rsync`).

        Потрібне транспорту `box`: системний `scp` везе архів у рази швидше за
        SFTP того самого paramiko (7.56 проти 0.48 МБ/с на живому боксі), але
        він окремий процес і мусить дістати адресу з ключем сам. `None` —
        машина ще не назвала SSH-точки.
        """
        from gpurunner.auth import vast as vast_auth

        inst = self._instance(handle)
        if inst is None:
            return None
        routes = self._ordered_routes(handle, inst)
        if not routes:
            return None
        _, host, port = routes[0]
        priv, _ = vast_auth.require_ssh_key()
        return {"host": host, "port": port, "key": str(priv), "user": "root"}

    def _ordered_routes(self, handle: JobHandle,
                        inst: dict[str, Any]) -> list[tuple[str, str, int]]:
        """Шляхи SSH до машини: той, що спрацював востаннє, — першим."""
        routes = _ssh_routes(inst)
        pref = self.__dict__.setdefault("_ssh_route", {}).get(str(handle.remote_id))
        if pref:
            routes.sort(key=lambda r: r[0] != pref)
        return routes

    def http_endpoint(self, handle: JobHandle, port: int = 0) -> dict[str, Any] | None:
        """Куди стукати ЗНАДВОРУ в порт, прокинутий із контейнера.

        🔴 Зовнішній порт майже ніколи не дорівнює внутрішньому: Vast мапить
        його на випадковий вільний порт хоста, і знає про це лише сам інстанс.
        Тому адреса не вгадується, а читається — `ports` інстансу плюс
        `public_ipaddr`. `None` означає «порту немає або він ще не мапнутий», і
        це нормальний стан: доставка тоді йде запасним плечем.
        """
        from gpurunner.htr.box_transport import ORIGIN_PORT

        want = int(port or ORIGIN_PORT)
        inst = self._instance(handle)
        if inst is None:
            return None
        ports = inst.get("ports") or {}
        bound = ports.get(f"{want}/tcp") or ports.get(str(want)) or []
        if isinstance(bound, dict):
            bound = [bound]
        outside = 0
        for item in bound:
            if isinstance(item, dict) and str(item.get("HostPort") or "").isdigit():
                outside = int(item["HostPort"])
                break
        host = str(inst.get("public_ipaddr") or "").strip()
        if not outside or not host:
            return None
        return {"host": host, "port": outside, "inside": want}

    def _ssh(self, handle: JobHandle, *, timeout: int = 30) -> Any:
        from gpurunner.auth import vast as vast_auth

        try:
            import paramiko
        except ImportError as e:
            raise AuthError(
                f"paramiko not installed: {e}\nRun: uv sync --extra vast"
            ) from e
        # 🔴 Поки бокс підіймається, кожен стук у ще мертвий sshd paramiko пише
        # у свій логер ПОВНИЙ трейсбек («Error reading SSH protocol banner»), а
        # без обробників логер Python друкує його просто в stderr. Перша оренда
        # через плагін Нишпорки показала людині п'ять таких трейсбеків поспіль
        # за штатного підйому. Повтори ми ведемо самі й кажемо про них словами.
        import logging

        logging.getLogger("paramiko.transport").setLevel(logging.CRITICAL)

        inst = self._instance(handle)
        if inst is None:
            raise BackendError(f"instance {handle.remote_id} no longer exists")
        # 🔴🔴 Два шляхи: посередник Vast (`sshN.vast.ai`) і прямий порт машини
        # (`public_ipaddr` + зовнішній порт `22/tcp`; його дає `runtype
        # ssh_direc` при оренді). Доти ходили лише через посередника, і коли
        # він відмовляв, живу машину гасили як мертву: 85 вироків
        # `ssh_unreachable` на старті (усі з `sshN.vast.ai` у тексті, 39 — на
        # машинах з успіхами деінде) і 9 гасінь посеред прогону. 03.12.2026
        # ssh9 відмовляв, а та сама машина приймала напряму.
        routes = self._ordered_routes(handle, inst)
        if not routes:
            raise BackendError(f"instance {handle.remote_id} has no SSH endpoint yet")

        priv, _ = vast_auth.require_ssh_key()
        pkey = _load_private_key(priv)
        memory = self.__dict__.setdefault("_ssh_route", {})
        rid = str(handle.remote_id)
        failures: list[tuple[str, BackendError]] = []
        auth_rejected: SshAuthRejected | None = None
        for name, host, port in routes:
            client = paramiko.SSHClient()
            # Інстанс щоразу новий і живе годину — постійного host key в нього
            # немає, тож звіряти нема з чим. Ключі НЕ пишуться в
            # ~/.ssh/known_hosts (save_host_keys не викликається), щоб не
            # засмічувати його ефемерними.
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            try:
                client.connect(
                    hostname=host,
                    port=port,
                    username="root",
                    pkey=pkey,
                    # 🔴 Обидва False — і заради надійності, і заради приватності:
                    # інакше paramiko сам обходить ~/.ssh і ssh-agent і ПРОПОНУЄ
                    # орендованому чужому боксу всі наявні ключі по черзі. Нам
                    # потрібен рівно один, і решта сервера не стосується.
                    look_for_keys=False,
                    allow_agent=False,
                    timeout=timeout,
                    banner_timeout=timeout,
                    auth_timeout=timeout,
                )
            except Exception as e:
                with contextlib.suppress(Exception):
                    client.close()
                err = _classify_ssh_error(e, host=host, port=port)
                if isinstance(err, SshAuthRejected) and auth_rejected is None:
                    auth_rejected = err
                failures.append((name, err))
                continue
            if memory.get(rid) != name and (memory.get(rid) or name != "proxy"):
                lost = "; ".join(f"{n}: {str(f)[:120]}" for n, f in failures)
                print(f"[vast] {rid}: SSH іде шляхом «{name}» ({host}:{port})"
                      + (f" — {lost}" if lost else ""), flush=True)
            memory[rid] = name
            break
        else:
            # 🔴 Відмова ключа важливіша за мовчання іншого шляху: на неї в
            # `_wait_for_ssh` окреме правило (перев'язка ключа, коротке вікно).
            if auth_rejected is not None:
                raise auth_rejected
            if len(failures) == 1:
                raise failures[0][1]
            both = BackendError(
                "SSH не відповідає жодним шляхом: "
                + "; ".join(f"{n}: {f}" for n, f in failures))
            both.outcome = "ssh_unreachable"
            raise both
        # 🔴🔴 Таймаут на САМ СОКЕТ, а не лише на з'єднання. `connect(timeout=…)`
        # обмежує рукостискання й більше нічого: після нього читання блокується
        # НАЗАВЖДИ, якщо бокс зник посеред обміну. Заміряно 17.08.2026 — бокс
        # віддав 404 під час забору, і наглядач висів на мертвому сокеті 30
        # хвилин, доки його не вбили руками; стан увесь цей час показував фазу
        # `fetching` і не старів, бо процес був живий і чемно чекав.
        with contextlib.suppress(Exception):
            transport = client.get_transport()
            if transport is not None:
                transport.sock.settimeout(float(_SFTP_IO_TIMEOUT))
                # Keepalive додатково: мовчазний хост розірве канал сам, а не
                # триматиме нас у стані «з'єднання ніби живе».
                transport.set_keepalive(30)
        return client

    def _wait_for_ssh(self, handle: JobHandle, *, timeout: int = _SSH_WAIT_TIMEOUT) -> Any:
        """Дочекатись робочого SSH — або зрозуміти, що чекати нема сенсу.

        Машина станів, а не «спи й пробуй», бо три різні причини вимагають
        трьох різних реакцій, і дві з них — негайних:

        - **ключ відхилено** → одна повторна спроба (ключ, прив'язаний через
          API, інколи доїжджає з запізненням ~30 с), далі вихід. 🔴 Раніше це
          ретраїлось 15 хвилин як «ще вантажиться».
        - **контейнер не створюється** (`created`/`scheduling` довше
          `_BOOT_STUCK_SEC`) → його не буде ніколи: битий образ, темплейт
          акаунта, CDI. Вихід із `never_booted`.
        - **решта** → бокс справді вантажиться, ретраїмо.
        """
        start = time.monotonic()
        auth_since: float | None = None
        running_since: float | None = None
        rebound_key = False
        last: Exception | None = None
        #: Підпис стану й мить, коли він востаннє змінився. Секундомір
        #: «застряг» рахується ВІД ЦІЄЇ МИТІ, а не від оренди.
        sig: tuple[str, str] = ("", "")
        sig_since = start
        #: Коли востаннє друкували рядок стану `loading`. Під час збирання образу
        #: Vast міняє `status_msg` щосекунди (рядки apt і docker), і перша ж
        #: оренда через плагін Нишпорки висипала людині сотню таких рядків.
        #: Секундомір «застряг» від цього не залежить — він рахує зміни, не друк.
        loading_said = 0.0

        while time.monotonic() - start < timeout:
            try:
                return self._ssh(handle, timeout=15)
            except SshAuthRejected as e:
                last = e
                now = time.monotonic()
                if auth_since is None:
                    auth_since = now
                # 🔴🔴 ТРЕТІЙ таймер у цій функції, і найшкідливіший: він
                # виносить `ssh_auth_denied` — найсуворіший вердикт реєстру.
                # Поки контейнер ще ставить пакети, SSH-демон уже відповідає, а
                # наш ключ у `authorized_keys` ще не потрапив: Vast прокидає
                # його не миттєво. Дев'яносто секунд на це — при боксах, що
                # піднімаються по 204 і 511 с, — означало звинувачувати
                # СПРАВНІ машини. Заміряно двічі: 144417 і 97081, обидві з
                # УСПІШНИМ прогоном напередодні («391 з 391 сторінок»), назавтра
                # дістали «хост відхилив наш ключ».
                # Тому: поки хост посувається, лічильник починається заново, і
                # ключ прив'язується ще раз — це дешево й ідемпотентно.
                now_sig = self._status_signature(handle)
                if now_sig != sig:
                    sig, sig_since, auth_since = now_sig, now, now
                    if now_sig[1]:
                        print(f"[vast] {now_sig[0]}: {now_sig[1][:90]}", flush=True)
                    with contextlib.suppress(BackendError):
                        self._attach_ssh_key(handle)
                    time.sleep(10)
                    continue
                if not rebound_key:
                    rebound_key = True
                    self._attach_ssh_key(handle)
                    time.sleep(10)
                    continue
                if now - auth_since > _SSH_AUTH_GRACE:
                    raise
                time.sleep(10)
            except (AuthError, BackendError) as e:
                last = e
                # Контейнер уже піднявся, а SSH не відповідає — це не «ще
                # вантажиться». Даємо йому коротке окреме вікно й виходимо.
                if self._container_running(handle):
                    now = time.monotonic()
                    if running_since is None:
                        running_since = now
                        print("[vast] контейнер піднявся; чекаю SSH ще "
                              f"{_SSH_AFTER_RUNNING_SEC}s", flush=True)
                    # 🔴🔴 І ТУТ теж дивимось на ПОСУВАННЯ. Спершу я зробив це
                    # лише для фази образу — і цього виявилось мало: Vast
                    # ставить `running`, щойно контейнер створено, а `onstart`
                    # у цей час ще ставить пакети (`Get:85 …libstemmer0d`).
                    # Тобто найдовша частина підйому відбувається ВЖЕ в стані
                    # `running`, і секундомір її не бачив. Ціна помилки
                    # виміряна 2026-08-11: убито машину 135791 — RTX 3090 з
                    # **80 ядрами за $0.017/год**, тобто найкраще, що ринок дав
                    # за весь день (≈$0.006 за тисячу сторінок), — на 511-й
                    # секунді, коли в статусі йшов живий лічильник apt.
                    elif (now_sig := self._status_signature(handle)) != sig:
                        if now_sig[1]:
                            print(f"[vast] {now_sig[0]}: {now_sig[1][:90]}", flush=True)
                        sig, sig_since, running_since = now_sig, now, now
                    elif now - running_since > _SSH_AFTER_RUNNING_SEC:
                        dead = BackendError(
                            f"контейнер {handle.remote_id} працює вже "
                            f"{now - running_since:.0f}s, але SSH не відповідає: {e}. "
                            f"Це хост (порт закритий/проксі не піднявся), не наш ключ."
                        )
                        dead.outcome = "ssh_unreachable"
                        raise dead from e
                # Підпис змінився — хост посувається (тягне шари образу,
                # розпаковує). Секундомір починається заново.
                now_sig = self._status_signature(handle)
                if fatal := _fatal_status(now_sig[1]):
                    doomed = BackendError(
                        f"хост не може підняти контейнер і сам це не полагодить: "
                        f"«{now_sig[1][:160]}» (ознака: {fatal}). "
                        f"{_fatal_cause(now_sig[1])} — чекати нема чого, беремо іншу машину."
                    )
                    doomed.outcome = "never_booted"
                    raise doomed from e
                if now_sig != sig:
                    quiet = (now_sig[0] == "loading"
                             and time.monotonic() - loading_said < 30.0)
                    if now_sig[1] and now_sig != ("", "") and not quiet:
                        print(f"[vast] {now_sig[0]}: {now_sig[1][:90]}", flush=True)
                        if now_sig[0] == "loading":
                            loading_said = time.monotonic()
                    sig, sig_since = now_sig, time.monotonic()
                if time.monotonic() - sig_since > _BOOT_STUCK_SEC and self._boot_stuck(handle):
                    state = self._instance_status(handle)
                    stuck = BackendError(
                        f"instance {handle.remote_id} за {_BOOT_STUCK_SEC}s БЕЗ ЖОДНОГО "
                        f"зрушення не дала контейнера (стан «{state}», останнє "
                        f"повідомлення Vast: «{sig[1] or '—'}»). Найчастіше — на хості немає "
                        f"нашого образу в кеші, і ми платимо за його викачування "
                        f"(Vast: «від хвилин до годин, якщо не закешований»). "
                        f"Остання помилка SSH: {e}"
                    )
                    # `loading` — це не поломка машини, а холодний кеш образу;
                    # `created`/`scheduling` — контейнер не створюється взагалі.
                    stuck.outcome = "slow_boot" if state == "loading" else "never_booted"
                    raise stuck from e
                time.sleep(10)

        timed_out = BackendError(f"instance never became SSH-reachable within {timeout}s: {last}")
        timed_out.outcome = "ssh_unreachable"
        raise timed_out

    def _attach_ssh_key(self, handle: JobHandle) -> None:
        """Прив'язати наш публічний ключ до живого інстансу (ідемпотентно)."""
        from gpurunner.auth import vast as vast_auth

        _, ssh_pub = vast_auth.require_ssh_key()
        self._request(
            "POST",
            f"/instances/{handle.remote_id}/ssh/",
            json={"ssh_key": ssh_pub.read_text(encoding="utf-8").strip()},
        )

    def _status_signature(self, handle: JobHandle) -> tuple[str, str]:
        """(стан, повідомлення) від Vast — ознака ПОСУВАННЯ, а не лише стану.

        🔴 Vast увесь час розповідає, що робить хост: `Pulling from
        pytorch/pytorch`, `Downloading`, `Extracting`, `success`. Ми це
        читали лише щоб надрукувати, а рішення ухвалювали за голим
        секундоміром — тож бокс, який СУМЛІННО тягне образ, помирав за тим
        самим порогом, що й намертво завислий. Поки підпис МІНЯЄТЬСЯ, робота
        йде, і вбивати нема за що.
        """
        try:
            inst = self._instance(handle)
        except BackendError:
            return "", ""
        if inst is None:
            return "", ""
        actual = str(inst.get("actual_status") or inst.get("cur_state") or "").lower()
        return actual, str(inst.get("status_msg") or "").strip()

    def _assert_ours(self, handle: JobHandle) -> None:
        """Довести право знищити цей інстанс — або відмовитись.

        Два незалежні докази, і досить будь-якого: запис у реєстрі прогонів на
        наше ім'я, або мітка інстансу, що несе id нашого хендла. Мітка сама по
        собі НЕ доказ власності (обидві сесії пишуть `gpurunner-htr_case-…`),
        тому звіряється саме id, а не префікс.
        """
        from gpurunner.core import manifest

        owner = manifest.current_owner()
        try:
            known = manifest.get(handle.id)
        except Exception:
            known = None
        if known is not None and (known.owner or "") == owner and owner:
            return
        if known is not None and not (known.owner or ""):
            return  # нічий запис із давніх заходів — наш же реєстр
        label = ""
        try:
            inst = self._instance(handle)
            label = str((inst or {}).get("label") or "")
        except BackendError:
            label = ""
        if label and handle.id[:8] and handle.id[:8] in label:
            return
        raise ForeignInstance(
            f"інстанс {handle.remote_id} не підтверджено як наш: у реєстрі "
            f"{'немає запису' if known is None else 'власник ' + (known.owner or '—')}, "
            f"мітка «{label or '—'}», наш власник «{owner or 'не заданий'}». "
            f"Гасити не буду — на тому боксі може йти чужа робота."
        )

    def _instance_status(self, handle: JobHandle) -> str:
        """Сирий стан інстансу одним словом ("" якщо не дізнатись)."""
        try:
            inst = self._instance(handle)
        except BackendError:
            return ""
        if inst is None:
            return ""
        return str(inst.get("actual_status") or inst.get("cur_state") or "").lower()

    def _container_running(self, handle: JobHandle) -> bool:
        """Чи Vast уже вважає контейнер запущеним."""
        try:
            inst = self._instance(handle)
        except BackendError:
            return False
        if inst is None:
            return False
        actual = str(inst.get("actual_status") or inst.get("cur_state") or "").lower()
        return actual == "running"

    def _boot_stuck(self, handle: JobHandle) -> bool:
        """Чи інстанс досі не дав робочого контейнера.

        `loading` включено СВІДОМО: це «хост тягне образ», і саме воно
        коштувало 9 хвилин оренди за нуль роботи. Машина не зламана — просто
        без нашого образу в кеші; інша віддасть SSH за 30 секунд.
        """
        try:
            inst = self._instance(handle)
        except BackendError:
            return False
        if inst is None:
            return False
        actual = str(inst.get("actual_status") or inst.get("cur_state") or "").lower()
        return actual in ("created", "scheduling", "loading")

    def probe_box(self, handle: JobHandle, *, net_probe_url: str = "") -> dict[str, Any]:
        """Заміряти РЕАЛЬНЕ залізо боксу — одним викликом, ~15-20 с.

        🔴 Порядок тут важливіший за вміст. Раніше єдиний замір (канал) жив
        усередині job'а, тобто після встановлення kraken/torch — і за
        «оффер обіцяв 755 Мбіт/с, віддає 0.5» ми платили спершу вісьмома
        хвилинами pip. Тепер це відбувається ДО заливки даних і ДО pip: ціна
        помилкового оффера падає з години до півхвилини.

        Міряється `memory.free`, а не `memory.total`: сусід на тій самій карті
        робить «16 ГБ» ще меншими, а шарди рахуються саме з вільного.

        Канал міряється з ТОГО САМОГО джерела, звідки поїдуть дані — інакше
        це вимір «до Cloudflare», а не «до нашого архіву».
        """
        script = _PROBE_SCRIPT.replace("__NET_URL__", net_probe_url or "")
        # 🔴 Кілька спроб. SSH свіжого боксу вже відповів (`_wait_for_ssh`), але
        # проксі Vast може один раз зірвати наступне з'єднання, поки контейнер
        # доставляє пакети: одна така відмова гасила машину через хвилину з
        # вироком `ssh_unreachable` (52409272, 24.09.2026, ssh3 — 68 с від оренди).
        # Відмова ключа не повторюється: на неї окреме правило.
        last: Exception | None = None
        for attempt in range(_PROBE_ATTEMPTS):
            if attempt:
                time.sleep(_PROBE_RETRY_SEC)
            try:
                client = self._ssh(handle, timeout=60)
            except SshAuthRejected:
                raise
            except BackendError as e:
                last = e
                continue
            try:
                _, stdout, _ = client.exec_command(script, timeout=_PROBE_TIMEOUT)
                stdout.channel.recv_exit_status()
                raw = stdout.read().decode("utf-8", errors="replace")
            except Exception as e:
                last = e
                continue
            finally:
                client.close()
            probe = self.parse_probe(raw)
            if "cores" in probe or "gpu" in probe:
                return probe
            last = BackendError("проба повернула порожній вивід")
        err = last if isinstance(last, BackendError) else BackendError(
            f"проба заліза не вдалась за {_PROBE_ATTEMPTS} спроби: {last!r}")
        if not getattr(err, "outcome", ""):
            err.outcome = "ssh_unreachable"
        raise err

    @staticmethod
    def parse_probe(raw: str) -> dict[str, Any]:
        """`key=value` рядки проби → словник; повторний ключ перемагає."""
        probe: dict[str, Any] = {}
        for line in raw.splitlines():
            if "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip()
            if not key:
                continue
            try:
                probe[key] = float(value) if _NUMERIC_PROBE_KEYS & {key} else value
            except ValueError:
                probe[key] = value

        probe["vram_total_gb"] = float(probe.get("vram_total_mb") or 0) / 1024.0
        probe["vram_free_gb"] = float(probe.get("vram_free_mb") or 0) / 1024.0
        probe["net_mbps"] = float(probe.get("net_bps") or 0) * 8 / 1_000_000
        probe["net_par_mbps"] = float(probe.get("net_par_bps") or 0) * 8 / 1_000_000
        # Паралельна проба, що довезла менше половини свого обсягу, нічого не
        # виміряла: обірвані діапазони — це ознака хворого маршруту, а не
        # швидкості. Стара проба (без `net_par_got`) лишається як була.
        got = probe.get("net_par_got")
        # Узято більше, ніж замовлено, або від'ємна швидкість — сміття (склеєні
        # числа, переповнення в оболонці), а не вимір: ні «швидкий», ні «повільний».
        if (got is not None and (float(got or 0) < PAR_PROBE_BYTES / 2
                                or float(got or 0) > PAR_PROBE_BYTES * 1.01)) or float(probe.get("net_par_bps") or 0) < 0:
            probe["net_par_mbps"] = probe["net_par_bps"] = 0.0
        return probe

    @staticmethod
    def _exec(client: Any, command: str) -> str:
        _, stdout, stderr = client.exec_command(command, timeout=120)
        rc = stdout.channel.recv_exit_status()
        out = stdout.read().decode("utf-8", errors="replace")
        if rc != 0:
            err = stderr.read().decode("utf-8", errors="replace")
            raise BackendError(f"remote command failed ({rc}): {command}\n{err}")
        return out

    # ---- REST -------------------------------------------------------------

    def _api_key(self) -> str:
        if self._key is None:
            from gpurunner.auth import vast as vast_auth

            self._key, _ = vast_auth.find_api_key()
        return self._key

    def _request(self, method: str, path: str, *, api_version: str = "v0",
                 **kwargs: Any) -> dict[str, Any]:
        """Запит до Vast із МІЖПРОЦЕСНИМ дроселем і повагою до `retry_after`.

        🔴 Стеля 5 запитів/с — на КЛЮЧ, а не на процес. Дві паралельні сесії
        (а в нас це норма: один захід рахує, другий шукає ринок) ділять її, і
        429 сипле в ОБИДВА логи — при тому, що кожна окремо поводиться чемно.
        Наслідок не косметичний: `POST /bundles/` падає, добір лишається без
        ринку й ходить по колу («⚠ запит ринку не вдався»), а на оренді той
        самий 429 читається як `market_busy` і витрачає спробу.

        Дросель тримає позначку часу в СПІЛЬНОМУ для всіх процесів файлі під
        `data_dir()`, тож інтервал витримується між сесіями, а не всередині
        однієї.
        """

        attempts = 0
        while True:
            attempts += 1
            _throttle_vast_api()
            try:
                return self._request_once(method, path, api_version=api_version, **kwargs)
            except BackendError as e:
                status = getattr(e, "status_code", None)
                if status == 429 and path.startswith("/bundles"):
                    # 🔴 Денна квота — не rate-limit: її `retry_after` (8181 с
                    # 06.10.2026) не перечекати всередині запиту, а різати до 30 с
                    # і повторювати — це три марні звернення і «ринок порожній».
                    quota = vast_market.quota_from_body(getattr(e, "body", ""))
                    if quota is not None:
                        vast_market.block(quota)
                        raise quota from e
                if status != 429 or attempts >= _RATE_RETRIES:
                    raise
                # Vast сам каже, скільки чекати («retry_after»: 7) — беремо його
                # число, а не власне: воно єдине знає, наскільки ми в боргу.
                time.sleep(_retry_after_sec(getattr(e, "body", "")))

    def _request_once(self, method: str, path: str, *, api_version: str = "v0",
                      **kwargs: Any) -> dict[str, Any]:
        import httpx

        url = f"{API_BASE}{path}"
        if api_version != "v0":
            url = f"{API_BASE.rsplit('/', 1)[0]}/{api_version}{path}"
        headers = {"Authorization": f"Bearer {self._api_key()}", "Accept": "application/json"}
        try:
            # follow_redirects: Vast answers 301 on some endpoints (`/users/current/`
            # among them), and httpx does NOT follow redirects by default — the call
            # then fails with "Redirect response '301 Moved Permanently'" instead of
            # returning data. `auth/vast.py::verify` already had this; `_request` did
            # not, which is why `gpurunner balance -b vast` broke (caught 2026-08-02).
            resp = httpx.request(
                method, url, headers=headers, timeout=60, follow_redirects=True, **kwargs
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            if e.response.status_code in (401, 403):
                raise AuthError(f"Vast.ai rejected the API key on {method} {path}: {e}") from e
            err = BackendError(
                f"Vast.ai {method} {path} failed: {e} — {e.response.text[:300]}"
            )
            # 🔴 Машинно-читний код помилки. Без нього єдиний спосіб дізнатись
            # статус — regex по тексту, і саме тому 400 («оффер уже зайняли»)
            # був невідрізненний від битого конфігу й термінально спиняв захід.
            err.status_code = e.response.status_code
            err.body = e.response.text[:500]
            raise err from e
        except httpx.TransportError as e:
            # Запит не дійшов: це наша мережа, а не відповідь Vast (`core.net`).
            raise NetworkError(f"Vast.ai {method} {path} failed: {e}") from e
        except httpx.HTTPError as e:
            raise BackendError(f"Vast.ai {method} {path} failed: {e}") from e
        if not resp.content:
            return {}
        try:
            data = resp.json()
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {"result": data}

    def _instance(self, handle: JobHandle) -> dict[str, Any] | None:
        data = self._request(
            "GET", f"/instances/{handle.remote_id}/", params={"owner": "me"}
        )
        inst = data.get("instances")
        if isinstance(inst, list):
            inst = inst[0] if inst else None
        return inst if isinstance(inst, dict) else None

    def _container_logs(self, handle: JobHandle) -> list[str]:
        """Docker logs via the async request_logs endpoint (result lands on a CDN URL)."""
        import httpx

        try:
            resp = self._request(
                "PUT", f"/instances/request_logs/{handle.remote_id}/", json={"tail": "500"}
            )
        except BackendError as e:
            return [f"(container logs unavailable: {e})"]
        url = resp.get("result_url")
        if not url:
            return [f"(container logs unavailable: {resp.get('msg') or resp})"]
        for _ in range(20):
            time.sleep(1)
            try:
                r = httpx.get(str(url), timeout=30)
                if r.status_code == 200:
                    return r.text.splitlines()
            except httpx.HTTPError:
                continue
        return ["(container logs did not materialize in time)"]


# ---- helpers ---------------------------------------------------------------


#: Повідомлення Vast, після яких чекати НЕМА ЧОГО: хост не може дістати образ.
#: `Error response from daemon: Get "https://registry-1.docker.io/v2/": … read:
#: connection reset by peer` — це мережа ХОСТА до Docker Hub, і сама вона не
#: полагодиться. Без цього списку такий бокс висів повну стелю підйому й лише
#: потім класифікувався — тобто шість хвилин оренди за гарантовано нульовий
#: результат, щоразу.
_FATAL_STATUS_PATTERNS = (
    "error response from daemon",
    "connection reset by peer",
    "no space left on device",
    "manifest unknown",
    "unauthorized: authentication required",
    "failed to resolve reference",
)


def _fatal_status(msg: str) -> str:
    """Чому цей стан безнадійний — або порожньо, якщо ще є шанс."""
    low = (msg or "").lower()
    for pat in _FATAL_STATUS_PATTERNS:
        if pat in low:
            return pat
    return ""


def _fatal_cause(msg: str) -> str:
    """Чия це вада — словами для журналу.

    🔴 `Error response from daemon` буває двох родів. `Get "https://registry…"`
    — мережа хоста до реєстру образів. `OCI runtime create failed: could not
    apply required modification …` — образ уже на хості, але середовище
    контейнерів не прокидає в нього карту (CDI). 06.10.2026 машина 90944 тричі
    дала саме другу, а журнал тричі писав «мережа до реєстру», що вело шукати
    не там.
    """
    low = (msg or "").lower()
    if "oci runtime" in low or "cdi" in low:
        return ("Образ на хості є, але його середовище контейнерів не прокидає "
                "карти (OCI/CDI) — найчастіше збій однієї з карт цієї машини")
    if "no space left" in low:
        return "На диску ХОСТА немає місця під образ"
    if "manifest unknown" in low or "unauthorized" in low:
        return "Реєстр не віддає образ (немає такого тегу або потрібен вхід)"
    return "Це мережа ХОСТА до реєстру образів"


class ForeignInstance(BackendError):
    """Інстанс належить іншій сесії. Знищувати його ми не маємо права."""


def _instance_label(job_name: str, params: dict[str, Any], handle_id: str) -> str:
    """Мітка інстансу: чия це робота, видно без бази даних."""
    case = str(params.get("case") or "").strip()
    case = "".join(ch for ch in case if ch.isalnum() or ch in "-_.")[:32]
    parts = ["gpurunner", job_name, case, handle_id[:8]]
    return "-".join(p for p in parts if p)


def _instance_payload(
    offer: dict[str, Any], *, image: str, disk_gb: float, label: str,
    onstart: str, num_gpus: int, open_ports: Sequence[int] = (),
) -> dict[str, Any]:
    """Тіло `PUT /asks/<offer>/` — одне на job і на голу оренду.

    🔴 `open_ports` — порти, які Vast мусить прокинути з контейнера назовні.
    Просити їх треба ПРИ ОРЕНДІ: доданий пізніше порт вимагає перестворення
    інстансу, тобто нової машини за нові гроші. Проситься завжди, навіть коли
    транспорт цього заходу — бакет: зайвий прокинутий порт не коштує нічого
    (склад на ньому просто не піднімають), а його відсутність коштує оренди.
    Форма саме така, як розуміє Vast: ключ — аргумент docker, значення — «1».
    """
    env: dict[str, Any] = {f"-p {int(p)}:{int(p)}": "1" for p in open_ports}
    return {
        "client_id": "me",
        "image": image,
        "disk": float(disk_gb),
        "label": label,
        "onstart": onstart,
        "runtype": "ssh_direc ssh_proxy",
        "env": env,
        # 🔴 Явна кількість карт і порожній темплейт — інакше Vast бере їх із
        # ТЕМПЛЕЙТА АКАУНТА, вибраного в UI. 2026-08-11: у користувача був
        # активний порожній темплейт (`image: hub.docker.com/r/null/`), і два
        # інстанси поспіль (Таїланд, Квебек) не змогли створити контейнер:
        # «Template not found» + «failed to inject CDI devices … gpu=2:
        # unknown» — хост намагався прокинути другу карту на машині з однією.
        # Помилка КОШТУЄ ГРОШЕЙ мовчки: інстанс висить у стані `created`,
        # тарифікація йде, job лишається `queued`, а SSH не піднімається
        # взагалі (підключатись нема до чого).
        # ⚠ Поля темплейта тут НЕ передаються навмисно: Vast відхиляє `null`,
        # а вгадувати чужий hash небезпечніше, ніж скинути темплейт в UI.
        # Орендуємо те, що відскорили: скоринг рахує VRAM × карти оффера,
        # тож і замовляти треба всі його карти, а не «одну» з плану.
        "num_gpus": int(offer.get("num_gpus") or num_gpus or 1),
        # Переривна оренда: ставка на машину, $/год (`search_offers(interruptible=…)`).
        **({"price": float(offer["_bid_price"])} if offer.get("_bid_price") else {}),
    }


#: Скільки карт бокса закладати в стелю ЗАПИТУ до ринку (точна стеля на карту —
#: клієнтським відсівом у `search_offers`).
_QUERY_CARDS = 8
#: Від скількох карт бокс вважається кластером (окремий зріз ринку).
CLUSTER_MIN_CARDS = 4
#: Ставка переривної оренди відносно мінімальної ставки ринку. Ставка рівно на
#: мінімумі програє першому ж, хто поставить на цент більше, і машина
#: зупиняється; +15 % лишає її дешевшою за звичайну оренду (знижка на наших
#: класах 15–50 %, замір 18.11.2026) і не на межі.
BID_MARGIN = 1.15


def _as_bid(offer: dict[str, Any]) -> dict[str, Any]:
    """Оффер переривної оренди → зі ставкою `_bid_price` і `dph_total` = ставка."""
    base = float(offer.get("min_bid") or 0) or float(offer.get("dph_total") or 0)
    bid = round(base * BID_MARGIN, 4)
    return {**offer, "_bid_price": bid, "_interruptible": True,
            "dph_total": max(float(offer.get("dph_total") or 0), bid)}


def _offer_machine(offer: dict[str, Any]) -> int:
    try:
        return int(offer.get("machine_id") or 0)
    except (TypeError, ValueError):
        return 0


def _claimed_elsewhere(session: str | None) -> dict[int, dict[str, Any]]:
    """Броні інших живих сесій; без сесії — фільтра немає.

    Збій читання броні не має валити пошук: тоді просто без фільтра, а гонку
    зловить `offer_taken`, як доти.
    """
    if session is None:
        return {}
    try:
        return claims.held_by_others(session=session)
    except Exception as e:
        print(f"[vast] ⚠ броні сусідніх сесій не прочитати: {e}", flush=True)
        return {}


def _banned_machines() -> set[int]:
    """Чорний список реєстру. Збій реєстру не має валити оренду."""
    try:
        return boxes.banned_ids()
    except Exception as e:
        print(f"[vast] ⚠ реєстр боксів недоступний ({e}) — фільтр не застосовано", flush=True)
        return set()


def _backend_opts(params: dict[str, Any], job: Job | None = None) -> dict[str, Any]:
    """Backend-only knobs, read from RAW params (validate_params drops unknown keys).

    ``job`` (необов'язково) додає два job-специфічні правила:
    - ``vast_image`` — образ за замовчуванням, коли ``-p image`` не задано
      (``kraken_train`` потребує образу з готовим torch 2.14, див.
      ``docs/vast-engine-env.md``);
    - ``allows_above_ceiling`` — дозвіл прийняти ``-p above_ceiling_per_card``,
      тобто зняти ``ABSOLUTE_MAX_DPH`` для ОДНОГО заходу. Job без дозволу, якому
      це число передали, — помилка, а не мовчазне ігнорування: стеля —
      рішення користувача (12.08.2026), її не обходять випадково;
    - ``vast_scenario = "train"`` — сценарій трену: без явного числа стеля —
      ``TRAIN_MAX_DPH`` на карту, а не ``ABSOLUTE_MAX_DPH`` (рішення 07.11.2026).
    """
    raw_ceiling = params.get("above_ceiling_per_card")
    ceiling = float(raw_ceiling) if raw_ceiling else None
    if ceiling is not None:
        if job is None or not (getattr(job, "allows_above_ceiling", False) or is_train_job(job)):
            raise BackendError(
                f"-p above_ceiling_per_card не діє для job "
                f"{getattr(job, 'name', '?')!r}: абсолютна стеля ${ABSOLUTE_MAX_DPH}/год "
                f"знімається лише для тренів, що це оголосили")
        if ceiling <= 0:
            raise BackendError("above_ceiling_per_card мусить бути > 0")
    elif job is not None and is_train_job(job):
        ceiling = TRAIN_MAX_DPH
    default_image = getattr(job, "vast_image", None) if job is not None else None
    if default_image and not params.get("image"):
        params = {**params, "image": default_image}
    max_price = params.get("max_price")
    return {
        "ceiling_per_card": ceiling,
        "datacenter_only": str(params.get("datacenter_only", "")).lower()
                           in ("1", "true", "yes"),
        "image": image_for(params),
        "disk": int(params.get("disk") or DEFAULT_DISK_GB),
        "num_gpus": int(params.get("num_gpus") or 1),
        "max_price": float(max_price) if max_price else None,
        "max_hours": int(params.get("max_hours") or DEFAULT_MAX_HOURS),
        # 🔴 Типово 2 год після job'а (рішення дослідника 14.10.2026), а не
        # «вимкнено». Доти без `-p autodestroy_hours` трен на Vast, після якого
        # агент помер чи забув `cancel`, горів до дедлайну — `max_hours` + 30 хв,
        # тобто до 12.5 год. Забір підновлює `NOSTOP`, тож довгий `fetch` бокс
        # не обріже; `-p autodestroy_hours=0` вимикає явно.
        "autodestroy_hours": (DEFAULT_AUTODESTROY_HOURS
                              if params.get("autodestroy_hours") in (None, "")
                              else float(params["autodestroy_hours"])),
        "inputs": params.get("inputs") or {},
        # як везти входи: auto (R2 від 20 МБ, якщо налаштований) | r2 | scp — core/r2_inputs.py
        "inputs_via": str(params.get("inputs_via") or "auto"),
        "input_root": params.get("input_root"),
        # CPU-bound job'и (htr_case) без цього беруть найдешевшу машину з 4 ядрами
        # і працюють повільніше за домашній ноутбук — див. search_offers.
        "min_cpu": float(params.get("min_cpu") or 0),
        "min_ram_gb": float(params.get("min_ram_gb") or 0),
        "min_reliability": float(params.get("min_reliability") or 0),
        # VRAM визначає, скільки шардів підняти, тобто скільки з оплачених
        # ядер узагалі працюватиме. Без цього фільтра беруться 16 ГБ під
        # 8 шардів — і сторінки зникають в OOM.
        "min_vram_gb": float(params.get("min_vram_gb") or 0),
        # Мінімальна CUDA драйвера хоста (`cuda_max_good`). Образ vLLM 0.29 зібрано
        # під CUDA 13.0 (`VLLM_ENABLE_CUDA_COMPATIBILITY=0`) — на хості з 12.x
        # контейнер не підніме модель, а оренда вже тарифікується.
        "min_cuda": min_cuda_for(params),
    }


def _resolve_inputs(job: Job, params: dict[str, Any], opts: dict[str, Any]) -> dict[str, Path]:
    """``{slug: local dir}`` to upload into ``/kaggle/input/<slug>/``.

    Explicit ``-p inputs='{"slug": "E:/path"}'`` wins. Otherwise the job's declared
    inputs (``colab_input_dirs``, which most jobs get for free from
    ``dataset_sources``) are looked up under ``-p input_root=<dir>``.
    """
    return resolve_inputs(job, params, inputs=opts["inputs"], input_root=opts["input_root"])


#: Скільки терпимо ОДНУ операцію на сокеті, перш ніж визнати його мертвим. Забір
#: іде пофайлово, і жоден окремий обмін не буває довгим: 300 с — це вже не
#: повільний канал, а хост, якого немає.
#:
#: 🔴 МЕЖА ДЛЯ ТИХ, ХТО ДОДАВАТИМЕ ВИКЛИКИ: таймаут стоїть на транспорті, тож
#: він стосується КОЖНОГО обміну через це з'єднання. Довга команда, що мовчить
#: понад 300 с, буде вбита — і це навмисно, бо мовчазне зависання на мертвому
#: боксі коштувало пів години оренди (17.08.2026).
#:
#: ⚠ Зворотний бік перевірено аудитом 04.09.2026: усі наявні виклики вже
#: обмежені коротше — проба 90 с, службові команди 120 с, читання каналу при
#: заборі 60 с. Тобто жоден продуктовий шлях цим таймаутом не ламається.
#: Зламався лише одноразовий скрипт, який тримав канал відкритим на весь
#: багатохвилинний прогін без жодного виводу. Так робити не можна: довгу роботу
#: пускати відчепленою на боксі, а результат забирати коротким запитом.
_SFTP_IO_TIMEOUT = 300


def _load_private_key(path: Path) -> Any:
    """Приватний ключ, прочитаний САМЕ своїм класом.

    🔴 З ``key_filename=`` paramiko перебирає класи ключів по черзі, і на
    DSA-парсері падає ``ValueError: q must be exactly 160, 224, or 256 bits
    long`` — ЩЕ ДО того, як дійде до RSA. Це не «ключ не підійшов», а обрив усієї
    спроби автентифікації: інстанс так і не стає доступним, а лічильник оренди
    цокає. Замір 2026-08-09: 15 хвилин оплаченого очікування SSH на боксі, куди
    звичайний ``ssh -i id_rsa`` заходить із першого разу.

    DSSKey у списку немає навмисно — SSH-сервери його вже не приймають, а
    єдиний його внесок тут був у вигляді описаного вище падіння.

    Файл читається локально й НІКУДИ не передається: на бокс іде лише публічна
    половина, через API Vast.
    """
    import paramiko

    errors: list[str] = []
    for cls in (paramiko.Ed25519Key, paramiko.RSAKey, paramiko.ECDSAKey):
        try:
            return cls.from_private_key_file(str(path))
        except paramiko.PasswordRequiredException as e:
            raise AuthError(
                f"SSH key {path} is passphrase-protected; gpurunner cannot unlock it "
                f"non-interactively. Use an unencrypted key or point "
                f"GPURUNNER_VAST_SSH_KEY at one."
            ) from e
        except Exception as e:  # не той клас — пробуємо наступний
            errors.append(f"{cls.__name__}: {type(e).__name__}")
    raise AuthError(
        f"cannot read SSH private key {path} as ed25519/rsa/ecdsa ({'; '.join(errors)})"
    )


#: Ознаки того, що хост саме ВІДХИЛИВ ключ, а не був недосяжним. paramiko не
#: завжди кидає `AuthenticationException` — інколи це загальний `SSHException`
#: із текстом, тож звіряємо і клас, і слова.
_AUTH_MARKERS = (
    "permission denied",
    "authentication failed",
    "no authentication methods",
    "not a valid",
    "bad authentication type",
)


def _ssh_routes(inst: dict[str, Any]) -> list[tuple[str, str, int]]:
    """(шлях, хост, порт): посередник Vast, потім прямий порт машини.

    Прямий — `public_ipaddr` і зовнішній порт, на який Vast мапить `22/tcp`.
    Поки контейнер вантажиться, мапи ще немає — тоді лише посередник.
    """
    out: list[tuple[str, str, int]] = []
    host, port = inst.get("ssh_host"), str(inst.get("ssh_port") or "")
    if host and port.isdigit() and int(port) > 0:
        out.append(("proxy", str(host), int(port)))
    ip = str(inst.get("public_ipaddr") or "").strip()
    bound = (inst.get("ports") or {}).get("22/tcp") or []
    if isinstance(bound, dict):
        bound = [bound]
    for item in bound:
        hp = str(item.get("HostPort") or "") if isinstance(item, dict) else ""
        if ip and hp.isdigit() and int(hp) > 0:
            out.append(("direct", ip, int(hp)))
            break
    return out


def _classify_ssh_error(exc: Exception, *, host: str, port: int) -> BackendError:
    """Відмова ключа чи «ще не піднявся»? Від цього залежить, скільки чекати."""
    try:
        import paramiko
    except ImportError:  # pragma: no cover — сюди не дійти без paramiko
        paramiko = None  # type: ignore[assignment]

    text = str(exc).lower()
    is_auth = bool(paramiko) and isinstance(
        exc, (paramiko.AuthenticationException, paramiko.BadAuthenticationType)
    )
    if not is_auth and any(marker in text for marker in _AUTH_MARKERS):
        is_auth = True

    if is_auth:
        return SshAuthRejected(
            f"хост {host}:{port} відхилив наш ключ ({exc}). Це не «ще вантажиться»: "
            f"чекати далі на цьому інстансі марно. Часто це збій прив'язки ключа на "
            f"боці Vast, а не хост — вирок машині виносить реєстр (бан лише з "
            f"другого удару)."
        )
    err = BackendError(f"SSH to {host}:{port} failed: {exc}")
    err.outcome = "ssh_unreachable"
    return err


def _accrued_cost(inst: dict[str, Any]) -> float:
    dph = float(inst.get("dph_total") or 0)
    start = inst.get("start_date")
    if not start:
        return 0.0
    try:
        started = datetime.fromtimestamp(float(start), tz=UTC)
    except (TypeError, ValueError):
        return 0.0
    return dph * max(0.0, (datetime.now(tz=UTC) - started).total_seconds() / 3600.0)


def _parse_ts(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


# ---- стеля запитів до API --------------------------------------------------

#: Мінімальний інтервал між запитами до Vast, секунд. Стеля ринку — 5/с НА
#: КЛЮЧ; беремо ~3.3/с, щоб лишався запас на сторонні виклики (`vastai` з рук,
#: веб-консоль) і на те, що дві сесії прокидаються майже одночасно.
_RATE_MIN_INTERVAL_SEC = 0.30
#: Скільки разів перепитати після 429, перш ніж віддати помилку нагору.
_RATE_RETRIES = 3
#: Скільки чекати на чужий дросель, перш ніж вважати його покинутим. Довго:
#: тримач спить щонайбільше `_RATE_MIN_INTERVAL_SEC`, тож усе, що довше, — це
#: процес, який помер із заблокованим файлом.
_RATE_LOCK_STALE_SEC = 30.0


def _rate_state_path() -> Path:
    """Спільна для ВСІХ процесів позначка часу останнього запиту."""
    from gpurunner.config import data_dir

    return data_dir() / "vast_ratelimit"


def _throttle_vast_api() -> None:
    """Витримати інтервал від останнього запиту — свого чи чужої сесії.

    Лок — `os.mkdir`: єдина атомарна операція, яка однаково працює на Windows і
    POSIX без залежностей. Тримач спить усередині локу навмисно: так черга
    вишиковується, а не збігається знову на виході.
    """
    path = _rate_state_path()
    lock = path.with_suffix(".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    waited = 0.0
    while True:
        try:
            os.mkdir(lock)
            break
        except FileExistsError:
            if waited > _RATE_LOCK_STALE_SEC:
                # Тримач мертвий: знімаємо лок і йдемо далі. Гірше, що може
                # статись, — один зайвий запит поспіль.
                with contextlib.suppress(OSError):
                    os.rmdir(lock)
                continue
            time.sleep(0.02)
            waited += 0.02
        except OSError:
            return  # немає де писати — краще запит без дроселя, ніж падіння
    try:
        try:
            last = float(path.read_text(encoding="utf-8") or 0)
        except (OSError, ValueError):
            last = 0.0
        now = time.time()
        # Годинник міг стрибнути назад (або файл із майбутнього) — не чекаємо вічність.
        wait = min(_RATE_MIN_INTERVAL_SEC, last + _RATE_MIN_INTERVAL_SEC - now)
        if wait > 0:
            time.sleep(wait)
        with contextlib.suppress(OSError):
            path.write_text(str(time.time()), encoding="utf-8")
    finally:
        with contextlib.suppress(OSError):
            os.rmdir(lock)


def _retry_after_sec(body: str) -> float:
    """Скільки чекати після 429 — з відповіді Vast, із запасом на розсинхрон."""
    try:
        value = float(json.loads(body or "{}").get("retry_after") or 0)
    except (ValueError, TypeError, AttributeError):
        value = 0.0
    # Плюс невеликий доважок: дві сесії, розбуджені тим самим `retry_after`,
    # інакше прокидаються одночасно й дістають 429 знову — тепер удвох.
    return min(30.0, max(1.0, value) + _RATE_MIN_INTERVAL_SEC)


# ---- remote templates ------------------------------------------------------

#: Проба заліза. Виводить `KEY=VALUE`, нічого не встановлює, нічого не лишає.
#: ⚠ Кожен рядок мусить пережити голий образ — тому скрізь `|| echo` і
#: `2>/dev/null`: відсутній `nvidia-smi` має дати порожнє значення (і ворота
#: скажуть «карти немає»), а не обірвати всю пробу.
_PROBE_SCRIPT = r"""
echo "cores=$(nproc 2>/dev/null || echo 0)"
echo "cores_all=$(nproc --all 2>/dev/null || echo 0)"
echo "ram_gb=$(free -g 2>/dev/null | awk '/^Mem:/{print $2}' || echo 0)"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits 2>/dev/null \
  | awk -F', *' '{tot+=$2; free+=$3; n++; if(NR==1){name=$1; mn=$3} else if($3<mn){mn=$3}} \
      END{if(n){printf "gpu=%s\nn_gpus=%d\nvram_total_mb=%s\nvram_free_mb=%s\nvram_free_min_mb=%s\n", \
      name,n,tot,free,mn}}'
# Найстаріша CUDA, яку тягне ДРАЙВЕР хоста (шапка `nvidia-smi`), — не картка
# оффера: ворота звіряють її з образом заходу (`driver_old`).
echo "cuda_drv=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9][0-9.]*\).*/\1/p' | head -1)"
# 🔴 Квота КОНТЕЙНЕРА, а не хоста. `nproc` рапортував 192 там, де продано 48,
# і план поїхав на вчетверо неіснуючому залізі (машина 39565, 2026-08-19).
# Знає про це лише cgroup. Порожній рядок = «не обмежено або не прочитали»,
# і ворота тоді лишаються на `nproc` — гірше, ніж раніше, не стає.
if [ -r /sys/fs/cgroup/cpu.max ]; then
  awk '{if ($1 != "max" && $2 > 0) print "cores_quota=" $1/$2}' /sys/fs/cgroup/cpu.max 2>/dev/null
elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
  _q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null || echo -1)
  _p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null || echo 0)
  awk -v q="$_q" -v p="$_p" 'BEGIN{if (q+0 > 0 && p+0 > 0) print "cores_quota=" q/p}' 2>/dev/null
fi
# Те саме про RAM: `free -g` дає пам'ять машини. Число завбільшки з терабайт
# означає «ліміту немає» — такі не друкуємо, щоб не вдавати вимір.
for _f in /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes; do
  [ -r "$_f" ] || continue
  awk '{if ($1 ~ /^[0-9]+$/ && $1+0 < 1099511627776) print "ram_limit_gb=" $1/1073741824}' "$_f" 2>/dev/null
  break
done
echo "disk_free_gb=$(df -BG --output=avail / 2>/dev/null | tail -1 | tr -dc 0-9 || echo 0)"
echo "py=$(python3 -c 'import sys;print("%d.%d"%sys.version_info[:2])' 2>/dev/null || echo '')"
U="__NET_URL__"
if [ -n "$U" ]; then
  # 🔴 Разом зі швидкістю знімаємо КОД ВІДПОВІДІ. Протухле presigned-посилання
  # віддає 403 з дрібним XML за мілісекунди — і без коду це не відрізнити від
  # «у хоста мертвий канал»: справна машина летіла в бан на 14 днів за НАШУ
  # прострочену URL, і так по черзі всі кандидати.
  # 🔴 Кожне значення ОКРЕМИМ рядком із власною міткою. Спільний рядок через
  # `cut -d' '` уже дав «HTTP 2060» (швидкість потрапила в поле коду) — і це
  # не косметика: гілка «наше посилання протухло» ТЕРМІНАЛЬНА, тож помилка
  # розбору спиняла весь захід із хибним діагнозом.
  # 🔴 Код виходу — окремим рядком, а не `|| echo "net_bps=0"`. curl друкує
  # `-w` і на помилці, а розбір бере ОСТАННІЙ ключ: на `--max-time` (rc=28,
  # канал повільніший ~22 Мбіт/с) справжня швидкість перетиралась нулем, і
  # вирок звучав «канал 0.0 Мбіт/с» (11.09.2026, машини 31846 і 138981).
  # Нуль лишається лише там, де curl немає взагалі.
  if command -v curl >/dev/null 2>&1; then
    curl -o /dev/null -s --max-time 12 -r 0-33554432 -w 'net_bps=%{speed_download}
net_http=%{http_code}
' "$U" 2>/dev/null
    echo "net_rc=$?"
    # 🔴 ДРУГЕ число: той самий обсяг, але ВІСЬМОМА діапазонами. Транспорт на
    # боксі ескалює до 8 з'єднань нижче 4 МБ/с, тобто однопотокова проба міряє
    # не те, чим потім качають, і систематично занижує саме там, де транспорт
    # виграє. Звідси й бралось «раз 10 МБ/с, раз 1.5»: часто це той самий
    # канал, зміряний одним потоком і використаний вісьмома.
    # Обсяг навмисно ТОЙ САМИЙ (32 МБ): порівнюються два способи, а не два
    # розміри, тож їхнє відношення і є відповідь «чи дає тут паралельність».
    # 🔴 Рахуються ВЗЯТІ байти, а не замовлені. Доти діапазон, обірваний на
    # `--max-time`, ішов у суму як повні 4 МБ, і на поганому маршруті паралель
    # виходила «швидкою» саме тоді, коли вона не довезла нічого (рев'ю 04.10).
    T0=$(date +%s%N 2>/dev/null); case "$T0" in *N*|"") T0=$(($(date +%s)*1000000000));; esac
    rm -f /tmp/_np_* 2>/dev/null
    i=0
    while [ $i -lt 8 ]; do
      b=$((i*4194304)); e=$((b+4194303))
      curl -o /dev/null -s --max-time 12 -r $b-$e -w '%{size_download}' "$U" > /tmp/_np_$i 2>/dev/null &
      i=$((i+1))
    done
    wait
    T1=$(date +%s%N 2>/dev/null); case "$T1" in *N*|"") T1=$(($(date +%s)*1000000000));; esac
    D=$((T1-T0)); [ "$D" -lt 1000000 ] && D=1000000
    # 🔴 `-w '%{size_download}'` не друкує переведення рядка, тож `cat` склеює
    # вісім чисел в одне («41943044194304…») і awk бачив 1.8e19. Кожен файл —
    # з власним рядком. (15.10.2026: net_par_got=1.8e19, net_par_bps=-1.)
    G=$(for f in /tmp/_np_*; do [ -f "$f" ] && { cat "$f"; echo; }; done 2>/dev/null | awk '{s+=$1} END {printf "%d", s}')
    rm -f /tmp/_np_* 2>/dev/null
    [ -n "$G" ] || G=0
    echo "net_par_got=$G"
    echo "net_par_bps=$((G*1000000000/D))"
  else
    echo "net_bps=0"
  fi
else
  echo "net_bps="
fi
"""

_ONSTART = """\
#!/bin/bash
# gpurunner onstart — prepare the Kaggle-shaped filesystem, wait for inputs, run.
mkdir -p {root} {working} {inputs}
{deadline_guard}
# gpurunner uploads inputs over SFTP after the box is reachable and then touches
# GO. Starting before that would run the job against an empty /kaggle/input.
{go_wait}
cd {root}
# Образи самого Vast тримають torch у /venv/main, а `python3` там — системний,
# без torch; у pytorch/pytorch навпаки. Беремо той, де середовище є.
PY=/venv/main/bin/python
[ -x "$PY" ] || PY=python3
timeout {max_seconds}s "$PY" -u job.py 2>&1 | tee -a {root}/_runner.log
{autodestroy}
# 🔴 Не виходити, поки живий фоновий дедлайн-сторож. Чи переживає фоновий
# процес кінець onstart на хостах Vast, ніхто не заміряв, а від цього залежить,
# чи бокс узагалі колись згасне: без `autodestroy` і без забору (агент помер,
# `cancel` забули) після job'а лишається ЛИШЕ він. Так само, як `_RENT_ONSTART`,
# скрипт тепер чекає на передньому плані (14.10.2026).
wait
"""

#: Скільки годин живе голо орендований бокс, якщо викликач не сказав свого.
#: Те саме, що дефолтна стеля заходу (`Plan.max_hours` = 8) плюс година на забір.
_RENT_AUTODESTROY_HOURS = 9.0

#: onstart голої оренди (`rent_box`): job'а немає, тож від скрипта лишається
#: одне — страховка грошей.
#:
#: 🔴 Таймер тут ЖОРСТКИЙ, без стоп-крана `NOSTOP`. У шляху з наглядачем кран
#: ставить сам наглядач на час забору й він протухає за 30 хвилин; тут його
#: нема кому ні ставити, ні знімати, а забутий кран — це бокс, який не погасить
#: себе ніколи. Запас на забір закладає викликач у саме число годин.
#:
#: 🔴 Скрипт НЕ виходить, а спить на передньому плані: так таймер не залежить
#: від того, чи переживає фоновий процес завершення onstart на конкретному
#: хості. Спроба знищення повторюється — один мережевий збій у мить дедлайну
#: інакше означав би бокс, що горить далі вже без жодного сторожа.
#:
#: ⚠ `curl` доставляється у фоні, якщо його немає: ним користується і сам
#: таймер (із запасним шляхом через python3), і викликач, який ставить на бокс
#: своє середовище. Невдача тут не фатальна й лише пишеться в лог.
_RENT_ONSTART = """\
#!/bin/bash
# gpurunner rent onstart — no job: only the self-destruct timer.
mkdir -p {root}
LOG={root}/_rent.log
if ! command -v curl >/dev/null 2>&1; then
    ( (apt-get update -qq && apt-get install -y -qq curl ca-certificates) >> $LOG 2>&1 \\
        || echo "[gpurunner] curl не доставлено" >> $LOG ) &
fi
if [ -z "$CONTAINER_API_KEY" ] || [ -z "$CONTAINER_ID" ]; then
    echo "[gpurunner] ⚠ немає CONTAINER_API_KEY/CONTAINER_ID — самознищення НЕМАЄ" >> $LOG
    exit 0
fi
echo "[gpurunner] самознищення зведено на {deadline_seconds}s" >> $LOG
sleep {deadline_seconds}
{destroy}
"""

#: Знищення інстанса з самого бокса — ОДНЕ для всіх сторожів (голої оренди,
#: дедлайну, «по результат ніхто не прийшов»). Спроба повторюється: див.
#: `_DESTROY_TRIES`. `curl` є не скрізь, тож запасний шлях — python3.
_DESTROY_LOOP = """\
for _ in $(seq 1 {tries}); do
    echo "[gpurunner] {why} — знищую інстанс" >> {log}
    if command -v curl >/dev/null 2>&1; then
        curl -s -X DELETE "{api_base}/instances/$CONTAINER_ID/" \\
            -H "Authorization: Bearer $CONTAINER_API_KEY" -H "Content-Type: application/json" \\
            -d '{{}}' >> {log} 2>&1
    else
        python3 -c 'import os,urllib.request as u; u.urlopen(u.Request("{api_base}/instances/"+os.environ["CONTAINER_ID"]+"/", data=b"{{}}", method="DELETE", headers={{"Authorization":"Bearer "+os.environ["CONTAINER_API_KEY"],"Content-Type":"application/json"}}), timeout=60)' >> {log} 2>&1
    fi
    sleep {pause}
done"""

#: Стоп-кран `NOSTOP` ВІДКЛАДАЄ самознищення, а не скасовує його.
#:
#: 🔴🔴 Раніше сторож дивився на кран ОДИН раз: свіжий — `exit 0`, і більше не
#: повертався. А свіжий кран буває саме під час забору, який законно триває до
#: години. Ланцюг: дедлайн настав посеред забору → обидва сторожі побачили
#: кран і вийшли → наглядач помер або ПК вимкнули → бокс, який уже ніщо не
#: погасить. Те, що кран «сам протухає за 30 хвилин», нічого не давало: після
#: виходу на нього ніхто не дивився. Тепер сторож чекає, поки кран свіжий
#: (забір його підновлює, `NOSTOP_REFRESH_SEC`), і гасить бокс, щойно той
#: протух.
_WAIT_BRAKE = """\
_brake=0
while [ -n "$(find {root}/NOSTOP -mmin -{fresh_min} 2>/dev/null)" ]; do
    [ "$_brake" = 1 ] || echo "[gpurunner] {why}, але є СВІЖИЙ NOSTOP (йде забір) — чекаю, доки протухне; ТАРИФІКАЦІЯ ЙДЕ" >> {log}
    _brake=1
    sleep {pause}
done"""


def _render_destroy(*, log: str, why: str, api_base: str = API_BASE) -> str:
    return _DESTROY_LOOP.format(log=log, why=why, api_base=api_base,
                                tries=_DESTROY_TRIES, pause=_DESTROY_PAUSE_SEC)


def _render_wait_brake(*, root: str, log: str, why: str) -> str:
    return _WAIT_BRAKE.format(root=root, log=log, why=why,
                              fresh_min=_NOSTOP_FRESH_MIN, pause=_DESTROY_PAUSE_SEC)


#: Скільки бокс чекає `GO`, якщо наглядач не назвав свого строку (`GO_UNTIL`).
GO_WAIT_FLOOR_SEC = 1800

#: Файл, у який наглядач кладе строк доставки: unix-час за годинником БОКСА.
GO_UNTIL_NAME = "GO_UNTIL"


#: Скільки бокс чекає далі за підлогою, якщо доставка не подає ознак життя.
#: 🔴 Інцидент 14.10.2026: пісочниця Codex убила наглядача одразу після виклику
#: `nysh cloud go`, а бокси чекали `GO` до обіцяного `GO_UNTIL` (стеля — уся
#: `max_hours`) і горіли без роботи. Обіцянка мертвого наглядача лишається
#: обіцянкою, тож строк тепер тримає не вона сама, а пульс: файли, які пише
#: доставка (`.part` складу, `scp`, тар із R2), ростуть безперервно — живу
#: доставку 77 хв на 25 ГБ (9.10.2026) пульс не обриває. 15 хвилин без жодного
#: записаного байта — це вже не повільний канал, а мертвий.
GO_STALL_SEC = 900


def _go_pulse_paths(root: str) -> tuple[str, ...]:
    """Куди пише доставка на боксі: склад (`htr/box_transport.py`), теки входів
    (`_upload_inputs`) і сам `GO_UNTIL` — наглядач підновлює його, заміривши канал."""
    from gpurunner.htr import box_transport as bt

    return (bt.REMOTE_ROOT, REMOTE_INPUT, posixpath.join(root, GO_UNTIL_NAME))


def _render_go_wait(*, root: str = REMOTE_ROOT, floor_seconds: int = GO_WAIT_FLOOR_SEC,
                    poll_seconds: int = 2, stall_seconds: int = GO_STALL_SEC,
                    pulse: tuple[str, ...] | None = None, tmp_dir: str = "/tmp",
                    api_base: str = API_BASE) -> str:
    """Чекати на дані стільки, скільки наглядач пообіцяв їх везти — і поки вони їдуть.

    🔴 Була стала: 900 разів по 2 с, тобто пів години від старту контейнера. А
    наглядач веде доставку на машину годинами, якщо канал повільний: 9.10.2026
    25 ГБ їхали 77 хвилин, раннер на 30-й вийшов з `inputs never arrived`,
    доставка доїхала в порожнечу, і наглядач, не дивлячись на `_status.json`,
    узяв наступну машину — щоб повторити все ще раз.

    Тепер наглядач перед доставкою кладе `GO_UNTIL` (час БОКСА, тож годинник
    дому не важить), і після підлоги бокс чекає до нього, але лише поки є пульс
    доставки (`GO_STALL_SEC`).

    🔴🔴 Здавшись, бокс ЗНИЩУЄ СЕБЕ ТУТ ЖЕ, на передньому плані. Доти гілка
    робила `exit 1` і покладалась на фонового дедлайн-сторожа: це `max_hours` +
    30 хв оренди без роботи, а на хостах, де фон не переживає кінця onstart
    (див. `_RENT_ONSTART`), — взагалі без сторожа. Свіжий `NOSTOP` знищення
    відкладає, як і в інших сторожів.
    """
    until = posixpath.join(root, GO_UNTIL_NAME)
    paths = " ".join(pulse if pulse is not None else _go_pulse_paths(root))
    log, why = f"{root}/_runner.log", "дані так і не доїхали (немає GO)"
    brake = textwrap.indent(_render_wait_brake(root=root, log=log, why=why), " " * 4)
    destroy = textwrap.indent(_render_destroy(log=log, why=why, api_base=api_base), " " * 4)
    return f"""echo "[gpurunner] waiting for GO sentinel" >> {root}/_runner.log
_go_t0=$(date +%s)
_go_floor=$((_go_t0 + {int(floor_seconds)}))
_go_stamp={root}/.go_pulse
# Без `touch -d @…` (не GNU) пульс не міряється — тоді чекаємо до обіцянки, як до 14.10.
_go_pulse() {{
    touch -d "@$(( $(date +%s) - {int(stall_seconds)} ))" $_go_stamp 2>/dev/null || return 0
    [ -n "$(find {paths} -newer $_go_stamp 2>/dev/null | head -n 1)" ] && return 0
    [ -n "$(find {tmp_dir} -maxdepth 1 -name '_in_*' -newer $_go_stamp 2>/dev/null | head -n 1)" ]
}}
while [ ! -f {root}/GO ]; do
    _go_now=$(date +%s)
    if [ "$_go_now" -ge "$_go_floor" ]; then
        _go_more=""
        [ -f {until} ] && _go_more=$(tr -cd 0-9 < {until})
        [ -n "$_go_more" ] || break
        [ "$_go_now" -lt "$_go_more" ] || break
        if ! _go_pulse; then
            echo "[gpurunner] доставка мовчить {int(stall_seconds)}s — наглядач, найімовірніше, мертвий" >> {root}/_runner.log
            break
        fi
    fi
    sleep {int(poll_seconds)}
done
if [ ! -f {root}/GO ]; then
    echo '{{"status": "failed", "error": "inputs never arrived (no GO sentinel) — дані не доїхали на машину за обіцяний строк"}}' > {root}/_status.json
    if [ -n "$CONTAINER_API_KEY" ] && [ -n "$CONTAINER_ID" ]; then
{brake}
{destroy}
    else
        echo "[gpurunner] ⚠ немає CONTAINER_API_KEY/CONTAINER_ID — бокс без даних НЕ знищено, ТАРИФІКАЦІЯ ЙДЕ" >> {root}/_runner.log
    fi
    exit 1
fi
"""


def _render_deadline_guard(*, deadline_seconds: int, root: str = REMOTE_ROOT,
                           api_base: str = API_BASE) -> str:
    log, why = f"{root}/_runner.log", f"дедлайн {deadline_seconds}s"
    return _DEADLINE_GUARD.format(
        deadline_seconds=deadline_seconds,
        root=root,
        wait_brake=textwrap.indent(_render_wait_brake(root=root, log=log, why=why), " " * 8),
        destroy=textwrap.indent(_render_destroy(log=log, why=why, api_base=api_base), " " * 8),
    )


def _render_autodestroy(*, grace_seconds: int, root: str = REMOTE_ROOT,
                        api_base: str = API_BASE) -> str:
    log, why = f"{root}/_runner.log", f"{grace_seconds}s після job'а, а по результат ніхто не прийшов"
    return _AUTODESTROY.format(
        grace_seconds=grace_seconds,
        root=root,
        wait_brake=textwrap.indent(_render_wait_brake(root=root, log=log, why=why), " " * 4),
        destroy=textwrap.indent(_render_destroy(log=log, why=why, api_base=api_base), " " * 4),
    )


_DEADLINE_GUARD = """
# 🔴 БЕЗУМОВНИЙ дедлайн, і саме ТУТ — на початку та у фоні.
#
# Раніше єдиний запобіжник (`_AUTODESTROY`) стояв ПІСЛЯ `python3 job.py`, тобто
# у послідовному потоці скрипта. Наслідок: гілка «дані так і не приїхали →
# exit 1» його просто оминала, і бокс, на який ми не змогли нічого залити,
# горів до ручного втручання. Так само його оминав будь-який `exit` вище.
#
# Тут таймер живе окремим процесом від першої секунди життя контейнера, тож
# він переживає і провал заливки, і смерть job'а, і смерть наглядача разом із
# ноутбуком. Стоп-кран той самий — файл NOSTOP, і він лише ВІДКЛАДАЄ
# знищення (`_WAIT_BRAKE`).
if [ -n "$CONTAINER_API_KEY" ] && [ -n "$CONTAINER_ID" ]; then
    (
        sleep {deadline_seconds}
{wait_brake}
{destroy}
    ) &
    echo "[gpurunner] дедлайн-кілер зведено на {deadline_seconds}s" >> {root}/_runner.log
else
    echo "[gpurunner] ⚠ немає CONTAINER_API_KEY/CONTAINER_ID — дедлайн-кілера НЕМАЄ" \\
        >> {root}/_runner.log
fi
"""

_AUTODESTROY = """
# opt-in runaway guard: destroy this instance after a grace period so a finished
# (or hung) job cannot bill forever. Fetch your outputs before it fires.
if [ -n "$CONTAINER_API_KEY" ] && [ -n "$CONTAINER_ID" ]; then
    echo "[gpurunner] self-destruct in {grace_seconds}s (a fresh {root}/NOSTOP postpones it)" >> {root}/_runner.log
    sleep {grace_seconds}
    # Стоп-кран. Знадобився в перший же день (2026-08-09): job упав на pip,
    # таймер пішов, і поки залежності доставляли руками, він знищив бокс разом
    # із уже залитими 302 МБ. Тепер його ставить сам наглядач на час забору.
    #
    # 🔴🔴 Кран САМ ПРОТУХАЄ за 30 хвилин, і це принципово: якщо наглядач
    # помре посеред качання (сталося тричі за добу), вічний кран означав би
    # бокс, який не погасить себе НІКОЛИ. Свіжий файл = «зараз хтось качає»;
    # протухлий = «той, хто його поставив, більше не з нами». Тому сторож
    # ЧЕКАЄ, поки кран свіжий, а не виходить (`_WAIT_BRAKE`).
{wait_brake}
{destroy}
else
    echo "[gpurunner] no CONTAINER_API_KEY/CONTAINER_ID — cannot self-destruct, still billing" \\
        >> {root}/_runner.log
fi
"""

#: Runs on the instance. Same ``_status.json`` contract as the Colab backend
#: (status/ts/heartbeat/error + terminal latch), so status logic reads the same.
_RUNNER_WRAPPER = '''\
import json, os, sys, threading, traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/workspace/gpurunner")
ROOT.mkdir(parents=True, exist_ok=True)
Path("/kaggle/working").mkdir(parents=True, exist_ok=True)

_LOCK = threading.Lock()
_FINALIZED = []


def _now():
    return datetime.now(tz=timezone.utc).isoformat()


def write_status(status, **extra):
    """Publish job state; terminal states latch so a late heartbeat can't undo them."""
    with _LOCK:
        if _FINALIZED:
            return
        if status in ("completed", "failed"):
            _FINALIZED.append(status)
        payload = {"status": status, "ts": _now(), "heartbeat": _now()}
        payload.update(extra)
        tmp = ROOT / "_status.json.tmp"
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, ROOT / "_status.json")


write_status("running", message="job started")
_stop = threading.Event()


def _heartbeat():
    while not _stop.wait(60):
        try:
            write_status("running", message="in progress")
        except Exception:
            pass


_beat = threading.Thread(target=_heartbeat, daemon=True)
_beat.start()

RUNNER_SRC = __RUNNER_SRC__
_err = None
try:
    exec(compile(RUNNER_SRC, "<gpurunner_job>", "exec"), {"__name__": "__main__"})
except BaseException as e:
    traceback.print_exc()
    _err = repr(e)
finally:
    _stop.set()

_beat.join(timeout=90)
_n = sum(1 for p in Path("/kaggle/working").rglob("*") if p.is_file())
if _err is None:
    write_status("completed", message="%d files in /kaggle/working" % _n)
    print("[gpurunner] DONE — %d output files" % _n, flush=True)
else:
    write_status("failed", error=_err, message="%d files in /kaggle/working (partial)" % _n)
    print("[gpurunner] FAILED: %s" % _err, flush=True)
    sys.exit(1)
'''
