"""HTRCaseRunner — прогін справи НАШИМ ЖЕ ``htr_case_run.py``, лише на чужій карті.

Чому subprocess, а не порт логіки в раннер: ``htr_case_run.py`` (раннер справи
nyshporka) — це 2200 рядків, у яких сидять два патчі гарячих функцій kraken, детектор
орієнтації, посторінковий CLAHE, автопідйом стелі сегментації та kraken-голос із
``pad=16``. Порт розійшовся б із локальним конвеєром ТИХО — і замір швидкості
порівнював би вже не карти, а два різні конвеєри. Тут їде той самий файл із тими
самими прапорцями; різниця тільки в залізі.

‼ РЕЗУЛЬТАТ НЕ МОЖНА ВТРАТИТИ. Довгий прогін гине трьома способами, і кожен
обробляється окремо:
  · виняток у раннері      → бекенд синхронізує ``/kaggle/working`` у ``finally``;
  · вбитий контейнер       (таймаут, витиснення, стеля витрат) — ``finally`` НЕ
    відпрацює, тому власний тред кожні ``checkpoint_sec`` копіює новий текст на
    змонтований том; вікно втрати = інтервал, а не весь прогін;
  · кінець грошей/часу між запусками → ``state_slug`` тримає копію на ВХІДНОМУ
    томі, і наступний запуск бачить її як стартовий стан.
Сам ``htr_case_run.py`` пише посторінково і при рестарті пропускає готові
сторінки (``known_pages``), тож чекпоінт — це просто його ж тека, донесена до
наступного запуску.

Вхід ``/kaggle/input/``:
  ``<pages_slug>/``   — кадри справи (*.jpg / *.png), рекурсивно
  ``<models_slug>/``  — ваги: ``*.pt`` (Писар) + ``*.mlmodel`` (Дяк-голос)
  ``<scripts_slug>/`` — htr_case_run.py, pysar_lines_infer.py, gpu_sato.py, fast_geom.py,
  seg_ceiling.py, seg_resize.py

Вихід ``/kaggle/working/``: ``out*/`` (тексти, рамки рядків, мета) і
``htr_case_summary.json`` — саме останній і є замір: с/стор, рядків/с, паралелізм.

⚠ БЕЗ ``from __future__ import annotations`` — код інжектиться після PARAMS.
"""
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")

#: Скрипти, без яких прогін не поїде. Патчі теж обов'язкові: без них сегментація
#: іде старим CPU-шляхом (30-43 с/стор при util 0%) і замір збрехав би вдвічі.
#: `seg_ceiling` імпортується з `main` БЕЗУМОВНО — його брак валить прогін уже
#: після завантаження моделей, тобто на оплачуваній карті.
#: ⚠ `clan_anchors` / `clan_review` / `htr_clan_scan` сюди НЕ входять: вони
#: потрібні лише рятувальному проходу (`--rescue`) і тягнуть приватний пакет замовника, якого
#: в контейнері немає. Тому рятунок тут недоступний — він і не потрібен, це вже
#: пошук по готовому тексту, а не декод.
NEEDED_SCRIPTS = ("htr_case_run.py", "pysar_lines_infer.py", "gpu_sato.py",
                  "fast_geom.py", "seg_ceiling.py", "seg_resize.py")

PAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".tif", ".tiff")

#: Куди бекенд монтує вихідний том. Відносний шлях — не помилка: Beam монтує
#: томи під робочою текою контейнера і АБСОЛЮТНИЙ ігнорує мовчки.
OUT_MOUNTS = ("./outputs", "/mnt/outputs", "outputs")
IN_MOUNTS = ("./inputs", "/mnt/inputs", "inputs")


def _pp_line_lift_args(model_path, runner):
    """Запас угору для кропів рядка — лише Регентові (виносні літери скоропису XVI–XVII ст.).

    Те саме правило, що в `nyshporka.htr.run.PP_LINE_LIFT` для локального читання: вмикає модель, а не
    людина. Старий раннер прапора не знає й упав би на розборі аргументів — тоді читаємо без запасу.
    """
    if not Path(str(model_path)).name.lower().startswith("regent_"):
        return []
    try:
        known = "--pp-line-lift" in Path(runner).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        known = False
    if not known:
        print("[htr-case] ⚠ раннер без --pp-line-lift — Регент читає без запасу угору", flush=True)
        return []
    return ["--pp-line-lift", "0.1"]


def _slug_dir(slug):
    """Тека слага під /kaggle/input — або перша, що містить його ім'я."""
    direct = KAGGLE_INPUT / slug
    if direct.is_dir():
        return direct
    for cand in sorted(KAGGLE_INPUT.rglob(slug)):
        if cand.is_dir():
            return cand
    raise RuntimeError("немає теки входу %r під %s" % (slug, KAGGLE_INPUT))


def _mount(candidates):
    for c in candidates:
        p = Path(c)
        if p.is_dir():
            return p.resolve()
    return None


def _pages_of(root):
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in PAGE_SUFFIXES)


def _script_pages(case_dir):
    """Сторінки РІВНО так, як їх бачить сам ``htr_case_run.py``.

    🔴 Не те саме, що ``_pages_of``: скрипт бере ``iterdir()`` (без вкладених
    тек) і лише jpg/jpeg/png. Індекси для ``--pages`` мусять рахуватись у
    ЙОГО порядку, інакше догінний прохід перечитає не ті кадри — і зробить це
    мовчки, бо номери будуть валідні.
    """
    return sorted(p for p in Path(case_dir).iterdir()
                  if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"))


#: Канал прогресу самого ``htr_case_run.py`` (`--progress-json`).
PROGRESS_PREFIX = "@@PROGRESS@@ "
#: Куди наглядач дивиться замість логів.
PROGRESS_PATH = Path("/workspace/gpurunner/_progress.json")
#: 🔴 Один рядок на ПРОГІН — на відміну від «✓ готово:», яке друкує КОЖЕН шард.
#: Саме на тій фразі конвеєр вирішив, що справа готова, і забрав 203 з 323
#: сторінок; шукати треба те, чого не може бути більше одного.
DONE_SENTINEL = "@@HTRCASE_DONE@@ "

#: Тиша шарда, після якої він вважається завислим. Здоровий HTR емітить подію
#: на кожній сторінці (найповільніша — десятки секунд), тож 10 хвилин мовчання
#: means OOM або дедлок. Те саме число, що в локальній черзі Нишпорки.
STALL_SEC_DEFAULT = 600
WATCH_TICK = 5
#: Скільки разів піднімати шард, що не дає прогресу. Лічильник — саме
#: «поспіль БЕЗ прогресу»: будь-яка нова сторінка його обнуляє.
SHARD_RESTART_MAX = 3
#: Скільки разів та сама сторінка має підвісити шард, щоб піти в карантин.
#: Перший раз не карантинить: сусідній OOM не має викидати справний аркуш.
QUARANTINE_HITS = 2


def _quarantine_add(out_dir, page, reason):
    """Дописати сторінку в карантин — його читає сам ``htr_case_run.py``."""
    path = Path(out_dir) / "_htr_quarantine.json"
    data = {"version": 1, "pages": {}}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("pages"), dict):
                data = loaded
        except Exception:
            pass
    data.setdefault("pages", {})[str(page)] = {"reason": reason, "at": _utc_iso()}
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _kill_tree(proc):
    """Убити ГРУПУ процесів шарда, а не голову.

    ``htr_case_run.py`` тримає CUDA-контекст; ``terminate()`` голови лишає
    дітей живими, і вони далі тримають VRAM — тобто перезапуск одразу впаде
    в OOM.
    """
    try:
        os.killpg(os.getpgid(proc.pid), 9)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _start_shard(k, shards, base, env, logs_dir, fleet, role=None):
    """Підняти шард k і повісити на нього помпу прогресу.

    ``start_new_session=True`` — щоб вотчдог міг убити ГРУПУ (див. _kill_tree).
    stdout іде через PIPE, а не одразу у файл: помпа і в лог пише, і читає з
    нього події прогресу. Без цього тиша шарда невідрізненна від роботи.

    ``role`` — `reader` (читає) чи `seg` (сегментатор, `--segment-only`). Не
    задано — роль попереднього процесу з цим номером: вотчдог піднімає
    завислого сегментатора сегментатором, а не читачем.
    """
    role = role or (fleet["shards"].get(k + 1) or {}).get("role") or "reader"
    cmd = list(base)
    if role == "seg" and "--segment-only" not in cmd:
        cmd.append("--segment-only")
    if shards > 1:
        cmd += ["--shard", "%d/%d" % (k + 1, shards)]
        if fleet.get("dynamic"):
            # 🧲 клейми: шард бере кадри з повного списку, а не свій зріз
            cmd.append("--claim")
    # 🔴 Шард k їде на карту k % N. Без цього рядка ВСІ шарди сідали на
    # `cuda:0`, і бокс із 2/4/8 картами працював рівно як однокартковий:
    # решта карт простоювала, а бюджет VRAM рахувався по всій машині.
    n_gpus = max(1, int(fleet.get("n_gpus") or 1))
    if n_gpus > 1:
        device = "cuda:%d" % (k % n_gpus)
        for i, arg in enumerate(cmd):
            if arg == "--device":
                cmd[i + 1] = device
                break
        fleet["shards_by_gpu"] = fleet.get("shards_by_gpu") or {}
        fleet["shards_by_gpu"][str(k + 1)] = device
        # Лок — свій на кожну карту: спільний звів би 8 карт до однієї.
        for i, arg in enumerate(cmd):
            if arg == "--gpu-lock":
                cmd[i + 1] = "%s.%d" % (cmd[i + 1], k % n_gpus)
                break
    # Шард із цим номером стартує НЕзлитим: прапорець від попереднього власника
    # номера (або від минулого флоту) інакше випустив би його після першої ж
    # сторінки.
    out_arg = next((cmd[i + 1] for i, a in enumerate(cmd[:-1]) if a == "--out-dir"), None)
    if out_arg:
        _clear_drains(Path(out_arg), k + 1)
    queue_arg = next((cmd[i + 1] for i, a in enumerate(cmd[:-1]) if a == "--queue"), None)
    if queue_arg:
        _clear_drains(Path(queue_arg).parent, k + 1)
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env=env, cwd="/tmp/htrcase", text=True, encoding="utf-8", errors="replace",
        bufsize=1, start_new_session=True,
    )
    prev = fleet["shards"].get(k + 1) or {}
    state = {
        "k": k + 1, "pid": proc.pid, "alive": True, "rc": None, "role": role,
        "i": 0, "n": 0,
        "done": prev.get("done", 0), "failed": prev.get("failed", 0),
        "skipped": prev.get("skipped", 0),
        "inflight": None, "last_out": time.time(),
        "restarts": prev.get("restarts", 0),
        "done_at_restart": prev.get("done", 0),
        "result": None,
    }
    fleet["shards"][k + 1] = state
    thread = threading.Thread(
        target=_pump, args=(proc, state, fleet, logs_dir / ("shard%02d.log" % (k + 1))),
        daemon=True,
    )
    thread.start()
    state["_proc"] = proc
    state["_thread"] = thread
    return proc


def _is_oom_line(line):
    """Слід нестачі пам'яті у виводі шарда: CUDA OOM і `MemoryError` процесора."""
    low = line.lower()
    return "out of memory" in low or "memoryerror" in low


def _pump(proc, state, fleet, log_path):
    """Читати вивід шарда: у лог — усе, у стан — події прогресу.

    Дзеркало ``HtrManager._pump`` із локальної черги. Саме звідси береться
    ``inflight`` — сторінка, яку шард молотить ЗАРАЗ; без неї вотчдог знає,
    що хтось завис, але не знає, на чому.
    """
    try:
        with open(log_path, "a", encoding="utf-8") as log:
            for raw in proc.stdout:
                log.write(raw)
                log.flush()
                state["last_out"] = time.time()
                line = raw.strip()
                if line.startswith(PROGRESS_PREFIX):
                    try:
                        ev = json.loads(line[len(PROGRESS_PREFIX):])
                    except Exception:
                        continue
                    phase = ev.get("phase")
                    if phase in ("page_start", "htr", "case_done", "queue_wait", "queue_done",
                                 "seg", "seg_done"):
                        # Шард уже йде чергою (модель завантажена). Доти він
                        # не тримає жодної справи — див. `_case_left_by_all`.
                        state["queue_seen"] = True
                    if ev.get("qi") is not None and phase != "case_done":
                        state["qi"] = ev.get("qi")
                    v = ev.get("vram_rest_mb")
                    if phase in ("htr", "seg") and isinstance(v, (int, float)):
                        # спокій процесу після сторінки (кеш віддано) — за ним
                        # регулятор рахує, скільки процесів кожної ролі влізе
                        rest = state.setdefault("vram_rest", [])
                        rest.append(int(v))
                        del rest[:-REG_PAGE_PEAKS_KEEP]
                    if phase == "htr" and ev.get("qi") is not None and not ev.get("error"):
                        per = fleet.setdefault("qi_pages", {})
                        qi = int(ev.get("qi"))
                        per[qi] = per.get(qi, 0) + 1
                    if phase == "case_done":
                        # 🚂 конвеєр: шард вийшов зі справи — її мета дописана
                        state["qi_done"] = max(int(state.get("qi_done") or 0),
                                               int(ev.get("qi") or 0))
                        # Справу хтось пройшов до кінця — стан флоту, а не
                        # шарда: піднятий на місце мертвого шард цього не знає.
                        fleet.setdefault("qi_left", {})[int(ev.get("qi") or 0)] = True
                    elif phase == "page_start":
                        state["inflight"] = ev.get("page")
                        state["i"] = ev.get("i") or state["i"]
                        state["n"] = ev.get("n") or state["n"]
                    elif phase == "htr":
                        state["i"] = ev.get("i") or state["i"]
                        state["n"] = ev.get("n") or state["n"]
                        if ev.get("error"):
                            state["failed"] += 1
                            # 🔴 Текст — у стан, а не лише в лог шарда. 11.09.2026
                            # (904-24-198) 34 збої за 45 с поклали флот, наглядач
                            # переорендував бокс, а причина лишилась у логах, які
                            # згоріли разом із ним.
                            state["last_error"] = ("%s: %s" % (
                                ev.get("page") or "?", ev.get("error")))[:300]
                        elif ev.get("skipped"):
                            state["skipped"] += 1
                        else:
                            state["done"] += 1
                            _BOX_PAGES[0] += 1
                        state["inflight"] = None
                        # Час і пам'ять сторінки — те, з чого регулятор флоту
                        # міряє темп і межу VRAM (раннер пише їх у подію `htr`).
                        sec = ev.get("sec")
                        if isinstance(sec, (int, float)) and not ev.get("skipped"):
                            secs = state.setdefault("secs", [])
                            secs.append(float(sec))
                            del secs[:-30]
                        for key in ("vram_peak_mb", "rss_peak_mb"):
                            v = ev.get(key)
                            if isinstance(v, (int, float)):
                                state[key] = max(int(state.get(key) or 0), int(v))
                        v = ev.get("vram_peak_mb")
                        if isinstance(v, (int, float)) and not ev.get("skipped"):
                            # кожна сторінка окремо: запас регулятора — з розподілу,
                            # а не з одного найбільшого піку (див. `_FleetRegulator`)
                            pp = state.setdefault("page_peaks", [])
                            pp.append(int(v))
                            del pp[:-REG_PAGE_PEAKS_KEEP]
                        if "seg_hit" in ev and not ev.get("skipped") and not ev.get("error"):
                            # ✂ сторінка прийшла з готовою нарізкою сегментатора —
                            # з частки «різав сам» регулятор вирішує, чи їх бракує
                            hits = state.setdefault("seg_hits", [])
                            hits.append(bool(ev.get("seg_hit")))
                            del hits[:-REG_SEG_HITS_KEEP]
                    elif phase == "seg":
                        # сегментатор нарізав сторінку в кеш; сторінкою «зроблено»
                        # її не рахуємо — це робить читач
                        state["seg_cut"] = int(state.get("seg_cut") or 0) + 1
                    elif phase == "done":
                        state["result"] = ev
                elif line.startswith("[htr-oom]"):
                    oom = _parse_oom_line(line) or {}
                    state["oom_structured"] = True
                    if oom.get("outcome") == "fail":
                        # Сторінка впала й після повтору: це втрата (як доти), але
                        # з етапом — регулятор вирішить, пік це чи тіснота.
                        fleet["oom_events"] += 1
                        fleet["oom_events_total"] = fleet.get("oom_events_total", 0) + 1
                        fleet["oom_peak_total"] = fleet.get("oom_peak_total", 0) + 1
                    else:
                        # retry / split: пік пережито, сторінка ціла
                        fleet["oom_recovered"] = fleet.get("oom_recovered", 0) + 1
                elif (state.get("oom_structured") and _is_oom_line(line)
                      and not _is_cpu_oom_line(line)):
                    # CUDA OOM шарда, що вже говорить `[htr-oom]`: цей рядок —
                    # текст винятку тієї самої події, і її вже пораховано
                    pass
                elif _is_oom_line(line):
                    # 🔴 Єдиний слід OOM, який узагалі існує: шард ловить його
                    # як звичайний виняток сторінки, лічить у «збої» власного
                    # лога і завершується з rc=0. На рівні job'а це виглядало
                    # як повний успіх — саме так зникли 46 сторінок.
                    fleet["oom_events"] += 1
                    # Сумарний — не обнуляється між раундами звуження флоту:
                    # саме він іде в підсумок і в калібрування.
                    fleet["oom_events_total"] = fleet.get("oom_events_total", 0) + 1
    except Exception:
        pass
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass


def _shard_rc(state, rc):
    """Код виходу шарда, яким його бачать вотчдог і наглядач.

    ✂ Сегментатор тексту не пише, тож його код повернення про повноту справи не
    каже нічого: недорізане доріже читач, а повноту доводить диск. 05.10.2026
    п'ять сегментаторів вийшли з «неповно» (голова `--supervise` не бачила
    тексту), і наглядач прочитав це як «флот сиплеться» — погасив робочий бокс.
    Сирий код лишається в `rc_raw` (SIGKILL ядра — однаково OOM процесора).
    """
    if rc is not None and rc != 0 and state.get("role") == "seg":
        state["rc_raw"] = rc
        return 0
    return rc


def _watch_fleet(fleet, out_dir, *, shards, stall_sec, restart_max, base, env, logs_dir, t0,
                 regulator=None, out_dir_of=None):
    """Вотчдог шардів: тиша → карантин → перезапуск, поки є прогрес.

    Три речі, кожна куплена інцидентом:

    1. **Тиша рахується пошардово.** Спільний лічильник ховав завислий шард
       за виводом сусідів — той міг мовчати годину, поки решта працювала.
    2. **Карантин з другого удару.** Перше зависання може бути наслідком
       OOM сусіда, а не отруйної сторінки; викидати аркуш одразу — втрачати
       справні дані.
    3. **Стеля на перезапуски БЕЗ прогресу, а не на перезапуски.** Шард, що
       після підйому дочитав хоч сторінку, отримує лічильник наново; шард,
       який тричі підряд не зрушив, лишається мертвим і йде у звіт.
    """
    rcs = {}
    last_publish = 0.0
    # Знаменник `--shard k/N` для перезапуску: у режимі регулятора він більший
    # за число живих шардів (номери — лише мітки, див. REG_DENOM).
    denom = int(fleet.get("denom") or shards)
    while True:
        alive = 0
        now = time.time()
        # Набір шардів ЖИВИЙ: регулятор додає й зливає їх на ходу.
        for k in sorted(fleet["shards"]):
            state = fleet["shards"].get(k)
            if state is None or state.get("rc") is not None:
                continue
            proc = state["_proc"]
            rc = _shard_rc(state, proc.poll())
            if rc is not None:
                state["rc"] = rc
                state["alive"] = False
                state["finished_at"] = round(time.time(), 1)
                thread = state.get("_thread")
                if thread is not None:
                    thread.join(timeout=10)
                # 🚰 Злитий шард вийшов СВІДОМО: регулятор сам попросив його не
                # брати нових сторінок. Раннер nyshporka до 12.09.2026 при цьому
                # звітував rc=3 («неповно», бо сусіди ще не дочитали), і справа
                # падала з «шарди впали» саме тоді, коли флот звужувався
                # (904-24-70, 11.09.2026: [13, 14, 15, 16] при 16 → 12). Злив не
                # є збоєм, хоч би що шард повернув: недочитане ловлять ворота
                # повноти з диска.
                rcs[k] = 0 if state.get("draining") else rc
                print("[htr-case] шард %d/%d rc=%s (%.0f с)%s"
                      % (k, denom, rc, time.time() - t0,
                         " — злито" if state.get("draining") else ""), flush=True)
                # 🚂 У конвеєрі шард живе всю чергу: помер посеред неї — флот
                # тоншав би до кінця заходу. Піднімаємо знову; сторінка, на якій
                # він помер ДВІЧІ, іде в карантин, як і при зависанні (нативна
                # смерть сегментатора не лишає ні винятку, ні рядка в лозі).
                if (out_dir_of is not None and rc not in (0, None)
                        and not state.get("draining")
                        and state.get("revives", 0) < restart_max):
                    page = state.get("inflight")
                    if page:
                        suspects = fleet.setdefault("suspects", {})
                        suspects[page] = suspects.get(page, 0) + 1
                        if suspects[page] >= QUARANTINE_HITS:
                            _quarantine_add(out_dir_of(state), page,
                                            "шард помирав на ній %d рази" % suspects[page])
                            if page not in fleet["quarantine"]:
                                fleet["quarantine"].append(page)
                    revives = state.get("revives", 0) + 1
                    print("[htr-case] ↻ шард %d помер посеред черги (rc=%s) — піднімаю "
                          "(%d/%d)" % (k, rc, revives, restart_max), flush=True)
                    _start_shard(k - 1, denom, base, env, logs_dir, fleet)
                    fleet["shards"][k]["revives"] = revives
                    rcs.pop(k, None)
                if state.get("rc_raw", rc) in (137, -9) and not state.get("draining"):
                    # SIGKILL, якого ми не посилали, — майже завжди OOM-кілер
                    # ядра: процесорна пам'ять скінчилась, і рядка «out of
                    # memory» у лозі не буде взагалі.
                    fleet["oom_events"] = fleet.get("oom_events", 0) + 1
                    fleet["oom_events_total"] = fleet.get("oom_events_total", 0) + 1
                    fleet["oom_kills"] = fleet.get("oom_kills", 0) + 1
                    print("[htr-case] ☠ шард %d убито SIGKILL — схоже на OOM-кілер "
                          "(RAM контейнера)" % k, flush=True)
                continue

            alive += 1
            silent = now - state["last_out"]
            if silent <= stall_sec:
                continue
            if state.get("draining"):
                # Злитий шард завис на останній сторінці — піднімати його
                # немає сенсу: регулятор уже вирішив, що він зайвий.
                _kill_tree(proc)
                proc.wait(timeout=60)
                state["rc"] = proc.returncode if proc.returncode is not None else -9
                state["alive"] = False
                state["finished_at"] = round(time.time(), 1)
                rcs[k] = 0
                print("[htr-case] ⏱ злитий шард %d мовчав %.0f хв — добиваю"
                      % (k, silent / 60), flush=True)
                continue

            page = state.get("inflight") or "?"
            suspects = fleet.setdefault("suspects", {})
            suspects[page] = suspects.get(page, 0) + 1
            note = ""
            if page != "?" and suspects[page] >= QUARANTINE_HITS:
                # У конвеєрі тека — тієї справи, де шард завис, а не одна на флот.
                qdir = out_dir_of(state) if out_dir_of is not None else out_dir
                _quarantine_add(qdir, page, "вотчдог: %d хв тиші ×%d"
                                % (stall_sec // 60, suspects[page]))
                if page not in fleet["quarantine"]:
                    fleet["quarantine"].append(page)
                note = "; у карантин"
            print("[htr-case] ⏱ вотчдог: шард %d мовчить %.0f хв на %s — вбиваю%s"
                  % (k, silent / 60, page, note), flush=True)
            _kill_tree(proc)
            proc.wait(timeout=60)

            advanced = state["done"] > state.get("done_at_restart", 0)
            restarts = 0 if advanced else state.get("restarts", 0) + 1
            if restarts > restart_max:
                state["rc"] = proc.returncode if proc.returncode is not None else -9
                state["alive"] = False
                state["finished_at"] = round(time.time(), 1)
                rcs[k] = state["rc"]
                print("[htr-case] ✗ шард %d не дає прогресу %d рестарти поспіль — здаюсь"
                      % (k, restart_max), flush=True)
                continue
            state["restarts"] = restarts
            print("[htr-case] ↻ шард %d піднімаю наново (спроба %d, зроблено %d стор.)"
                  % (k, restarts, state["done"]), flush=True)
            _start_shard(k - 1, denom, base, env, logs_dir, fleet)
            fleet["shards"][k]["restarts"] = restarts

        if regulator is not None:
            # Регулятор ніколи не має права покласти флот: його збій — рядок у
            # лозі, а флот їде далі тим, що є.
            try:
                regulator.tick(now)
            except Exception as exc:
                print("[htr-case] ⚠ регулятор: %r — флот їде як є" % (exc,), flush=True)
        if now - last_publish >= 10:
            _publish(fleet, t0)
            last_publish = now
        if alive == 0 and all(s.get("rc") is not None for s in fleet["shards"].values()):
            break
        time.sleep(WATCH_TICK)

    _publish(fleet, t0)
    return rcs


#: Сторінки, прочитані на цьому боксі від старту заходу. Монотонний: лише
#: він дає наглядачу темп оренди без знання індексів і фаз. Посправний
#: `pages_done` і `case_index` на переході з конвеєра до великих справ
#: розходились із чергою наглядача — лічильник падав до нуля, і правило
#: «гроші проти сторінок» погасило машину, що читала (spr-80, 24.09.2026).
_BOX_PAGES = [0]
#: Сторінки, що вже мали текст на вході справи (підняті з чекпоінтів), за захід.
_BOX_RESUMED = [0]


def _publish(fleet, t0):
    """Зібрати стан флоту у файл, який читає наглядач."""
    shards = []
    done = failed = skipped = 0
    now = time.time()
    for k in sorted(fleet["shards"]):
        s = fleet["shards"][k]
        done += s["done"]
        failed += s["failed"]
        skipped += s["skipped"]
        shards.append({
            "k": k, "pid": s.get("pid"), "alive": s.get("rc") is None, "rc": s.get("rc"),
            "i": s.get("i"), "n": s.get("n"), "done": s["done"], "failed": s["failed"],
            "skipped": s["skipped"], "inflight": s.get("inflight"),
            "silent_sec": round(now - s.get("last_out", now)),
            "restarts": s.get("restarts", 0),
            # коли шард закінчив — метрика хвоста: (max − min)/span по флоту
            "finished_at": s.get("finished_at"),
            "draining": bool(s.get("draining")),
            "vram_peak_mb": s.get("vram_peak_mb"),
            "rss_peak_mb": s.get("rss_peak_mb"),
            "last_error": s.get("last_error"),
        })
    wall = max(1e-6, now - t0)
    expected = fleet.get("n_pages_expected") or 0
    total_done = done + fleet.get("resumed_pages", 0)
    pph = 3600.0 * done / wall if done else 0.0
    left = max(0, expected - total_done)
    fleet_out = {
        "schema": fleet.get("schema", 1),
        "ts": _utc_iso(),
        "case": fleet.get("case"),
        "phase": fleet.get("phase"),
        "n_pages_expected": expected,
        "pages_done": total_done,
        # 🔴 Скільки з них ПІДНЯТО з чекпоінтів, а не прочитано зараз. Без
        # цього числа наглядач не може відрізнити «бокс працює» від «бокс
        # успадкував чужу роботу»: ворота дозрілості темпу рахують сторінки, і
        # на відновленій справі вони виконані з першого ж тіку.
        "pages_resumed": fleet.get("resumed_pages", 0),
        # Прочитане на цьому боксі за ВЕСЬ захід: не скидається ні між справами,
        # ні на переході з конвеєра до великих справ (див. `_BOX_PAGES`).
        "box_pages_done": _BOX_PAGES[0],
        "box_pages_resumed": _BOX_RESUMED[0],
        "pages_failed": failed,
        "pages_skipped": skipped,
        "pages_per_hour": round(pph),
        "eta_sec": round(3600.0 * left / pph) if pph and left else (0 if not left else None),
        "oom_events": fleet.get("oom_events", 0),
        "oom_events_total": fleet.get("oom_events_total", 0),
        "regulator": fleet.get("regulator"),
        "quarantine": list(fleet.get("quarantine", [])),
        "threads_per_shard": fleet.get("threads_per_shard"),
        "started": fleet.get("started"),
        "wall_sec": round(wall, 1),
        "shards": shards,
    }
    # 🔴 `case_index` губився саме тут: `_set_phase` клав його у прогрес між
    # справами, а перший же `_publish` від флоту затирав увесь payload — і
    # наглядач до кінця черги писав сторінки п'ятої справи у стан ПЕРШОЇ.
    # Агент бачив «справа 1 застрягла», решта лишалась `pending`.
    for key in ("missing", "missing_count", "complete", "catchup_rounds", "result_url",
                "case_index", "cases_total", "final_case", "ckpt", "pipeline"):
        if key in fleet:
            fleet_out[key] = fleet[key]
    if _QUEUE_RESULTS:
        fleet_out["results"] = list(_QUEUE_RESULTS)
    _write_progress(fleet_out)


#: Скільки VRAM тримає один шард. Типове споживання ~1.8, пік на щільній
#: сторінці — 2.63. 🔴 Планування по 2.0 дало на Царевці 1478 записів
#: «out of memory» і 740 збоїв із 1488 сторінок — тобто більше збоїв, ніж
#: зробленого. Тримаємо 2.5: майже пік, але без надмірної обережності 2.6.
#: Скільки записів «out of memory» уважати не випадковістю, а тіснотою.
#: Один OOM буває на найщільнішій сторінці; кілька означають, що флот просто
#: не влазить у карту.
OOM_SHRINK_TRIGGER = 3
#: Скільки разів звужувати. Дві спроби доводять флот з 8 до 4, далі шукати
#: щастя дорожче, ніж дорахувати догоном.
OOM_SHRINK_MAX = 2

#: 🔴 Дубль сталих `core/htr_sizing.py` — цей файл їде на бокс сам, без пакета.
#: Розбіжність ловить `test_runner_constants_match_the_planner`: до 06.09.2026
#: тут стояло 2.5 ГБ проти 3.3 у ядрі, тобто резервний шлях рахував інший флот.
#: Дефолт невідомого матеріалу; наглядач передає `vram_gb_per_shard` від
#: площі кадру (`gb_per_shard_for`), і тоді ця стала не діє.
GB_PER_SHARD = 3.3
VRAM_HEADROOM = 0.90
#: Шард бере ~одне ядро (std160 05.09.2026: 12 шардів на квоті 11.5 — loadavg
#: 10.2 і 5040 стор/год). Стара «2 ядра/шард = 38.3 с/стор» мірялась без
#: ліміту потоків BLAS і описувала оверсабскрайб, а не апетит шарда.
CORES_PER_SHARD = 1.0
MAX_SHARDS = 32
#: Тека кешу сегментації всередині робочої теки справи. Дублює
#: `htr/plan_build.SEG_CACHE_ARC`: засів із плану лягає саме сюди.
SEG_CACHE_ARC = "data/derived/htr_seg/case"

# ── 🎛 регулятор флоту ────────────────────────────────────────────────────────
# 🔴 Щільність справи (рядків на сторінку, розмір кадру) наперед не вгадується,
# а від неї залежить і пам'ять шарда, і те, скільки шардів карта взагалі тягне.
# План рахував флот із площі кадру: 8591 (10.09.2026) дістав 28 шардів по
# 1.95 ГБ на 2×V100 і дав 4850 стор/год проти обіцяних 6160 — карта насичується
# раніше (заміри 04.09: 8→16 шардів = +0% темпу, ×2 VRAM). Тому флот стартує
# обережно, росте кроками й сам міряє, де коліно: більше шардів, ніж дає темп,
# і більше пам'яті, ніж є, він не бере.
#: Стартова оцінка VRAM на шард, коли наглядач не передав своєї (`vram_gb_per_shard`
#: від площі кадру) — виміряна база важких розворотів (3.2–3.6 ГБ).
REG_START_GB = 3.3
#: Не більше стількох шардів на карту на старті — далі лише за заміром темпу.
REG_START_PER_CARD_MAX = 8
#: Мінімальне вікно заміру темпу після зміни флоту, с (без розгону шардів).
REG_MIN_EPOCH_SEC = 180
#: І щонайменше стільки готових сторінок на шард у вікні.
REG_PAGES_PER_SHARD = 3
#: Крок угору вартий, лише якщо темп виріс хоча б на стільки.
REG_GAIN_MIN = 1.08
#: Більший флот лишається, лише якщо він помітно швидший за менший.
REG_KEEP_BIGGER = 1.02
#: Запас на пік VRAM понад виміряне, і частка RAM контейнера, яку беремо.
REG_VRAM_SAFETY = 1.15
REG_RAM_FRACTION = 0.85
#: Ядер на шард. Заміряно 04.09: 8 шардів — 11.7 ядра, 16 — 17.0 (1.5 → 1.1).
REG_CORES_PER_SHARD = 1.25
#: Карта зайнята понад цю частку — зливаємо шард, не чекаючи OOM.
REG_VRAM_PRESSURE = 0.95
#: Як часто міряти пам'ять (nvidia-smi + /proc), с.
REG_SAMPLE_SEC = 15
#: CUDA-контекст процесу поверх `max_memory_reserved`, МБ.
REG_CTX_MB = 400

# ── пік чи спокій ─────────────────────────────────────────────────────────────
# 🔴 05.10.2026 (DAZHO 1-78-1037, 1×V100 16 ГБ): ОДИН рядок «out of memory» від
# піку одного шарда назавжди зупинив флот на 6 шардах, хоча карта в середньому
# була зайнята на 5–9 ГБ із 16, а 11 ядер із 17 стояли. Пік і тіснота — різні
# речі: пік минає за секунду, і раннер (nyshporka ≥ 0.25) повторює сторінку сам,
# друкуючи `[htr-oom] … outcome=retry|split|fail`. Тіснота — це коли карта
# повна вже у спокої. Перше дає поріг флоту на час, друге — назавжди.
#: Пікова втрата сторінки ставить поріг флоту на стільки секунд…
REG_PEAK_KNEE_SEC = 600
#: …і стільки дочитаних сторінок без нового OOM.
REG_PEAK_KNEE_PAGES = 60
#: Спокій флоту понад цю частку карти — OOM уже не пік, а тіснота.
REG_REST_FRACTION = 0.80
#: Скільки вибірок пам'яті процесів тримати (по одній на `REG_SAMPLE_SEC`).
REG_PROC_WINDOW = 40
#: Процес вище спокою на стільки МБ — у піку.
REG_PEAK_MIN_MB = 500
#: Ядер на сегментатор (`--segment-only`): геометрія — один потік під GIL.
REG_SEG_CORES = 1.0
#: Як часто додавати сегментатор, с, і частка сторінок, які читачі ще ріжуть самі,
#: понад яку сегментаторів бракує.
REG_SEG_STEP_SEC = 60
REG_SEG_MISS_GROW = 0.20
#: Скільки останніх сторінок читача пам'ятати для частки «різав сам».
REG_SEG_HITS_KEEP = 30


def _parse_oom_line(line):
    """`[htr-oom] stage=… page=… outcome=…` → словник; None — не такий рядок."""
    if not line.startswith("[htr-oom]"):
        return None
    out = {}
    for bit in line[len("[htr-oom]"):].split():
        if "=" in bit:
            key, val = bit.split("=", 1)
            out[key] = val
    return out


def _is_cpu_oom_line(line):
    """`MemoryError` процесора (не CUDA): повтор його не лікує."""
    low = line.lower()
    return ("memoryerror" in low and "outofmemoryerror" not in low
            and "cuda" not in low)


def _proc_mem_model(samples, min_peak_mb=REG_PEAK_MIN_MB):
    """Спокій і пік процесу на карті з вибірок nvidia-smi — без прив'язки до PID.

    ``samples`` — список вибірок, кожна — МБ усіх наших процесів на картах.
    Повертає ``(спокій, надлишок піку, навантаження піків на процес)``: спокій —
    медіана всіх значень (більшість процесів більшість часу в спокої), надлишок
    — p95 того, наскільки один процес у піку вищий за спокій, навантаження —
    p95 по вибірках СУМИ надлишків над спокоєм, поділеної на число процесів.
    None — даних замало.

    🔴 Доти третім числом була частка процесів у піку, і прогноз брав
    «p95 частки × p95 надлишку»: ніби кожен піднятий процес стоїть на
    найбільшому піку, і всі найбільші піки збігаються. 05.10.2026 (1×V100,
    1037): прогноз 19.6 ГБ на 10 процесів при фактичних 7–10 ГБ на 9 — п'ятий
    сегментатор не пустило. Сума надлишків у вибірці — це те, що карта справді
    тримала, тож збіг піків у ній уже виміряно.

    🔴 Без PID свідомо: у контейнері Vast `--query-compute-apps` віддає PID-и
    хоста (05.10.2026: 2960105… проти 936… у контейнері), і зіставити їх із
    шардами нічим. Розподілу значень для прогнозу досить.
    """
    samples = [s for s in samples if s]
    if len(samples) < 4:
        return None
    vals = sorted(v for s in samples for v in s)
    rest = vals[len(vals) // 2]
    over = sorted(v - rest for v in vals if v > rest + min_peak_mb)
    excess = over[int(0.95 * (len(over) - 1))] if over else 0.0
    loads = sorted(sum(max(0.0, v - rest) for v in s) / float(len(s)) for s in samples)
    load = loads[int(0.95 * (len(loads) - 1))]
    return float(rest), float(excess), float(load)


def _oom_kind(peak_new, rest_new, rest_total_mb, card_total_mb, repeat):
    """`peak` — поріг флоту на час; `rest` — назавжди.

    Пік: усі нові OOM — сторінки, що впали на етапі з піком (раннер сам це
    сказав рядком `[htr-oom]`), спокій флоту далеко від стелі карти, і на цьому
    розмірі флоту пікового OOM ще не було. Решта — тіснота: старий раннер без
    `[htr-oom]`, `MemoryError` процесора, SIGKILL ядра, повна у спокої карта.
    """
    if rest_new or not peak_new or repeat:
        return "rest"
    if card_total_mb and rest_total_mb and rest_total_mb >= REG_REST_FRACTION * card_total_mb:
        return "rest"
    return "peak"

#: Скільки виміряних сторінок треба, щоб запас VRAM рахувався прогнозом з
#: розмірів кадрів, а не найбільшим піком за захід.
REG_PEAK_FIT_MIN = 20
#: Скільки останніх піків сторінок тримає кожен шард.
REG_PAGE_PEAKS_KEEP = 64
#: Висота входу сегментатора kraken (бойова модель) і стеля входу раннера, Мп.
SEG_NET_HEIGHT = 1800
SEG_MAX_MPX_DEFAULT = 8.0


def _seg_input_mpx(path, height=SEG_NET_HEIGHT, cap=0.0):
    """Мегапікселі входу сегментатора для кадру — з заголовка, без декодування.

    Kraken зводить кадр до висоти входу моделі, зберігаючи пропорції, тож
    пам'ять сегментації росте з площею входу (~0.5 ГБ/Мп), а не з числом
    рядків. None — файл не читається (заглушка прочитаної частини, битий кадр).
    """
    try:
        from PIL import Image
        with Image.open(path) as im:
            w, h = im.size
    except Exception:
        return None
    if not w or not h:
        return None
    mpx = height * height * w / h / 1e6
    return min(mpx, cap) if cap else mpx
#: Знаменник `--shard k/N` у режимі регулятора: номер шарда — лише мітка
#: (клейми роздають сторінки), а номери не перевикористовуються, щоб новий шард
#: не переписав парт мети злитого.
REG_DENOM = 64
#: 🎛 Пам'ять флоту між томами черги переноситься, лише коли кадри схожі за
#: площею: не більше ніж у стільки разів різниці p95 мегапікселів.
FLEET_MEMORY_MPX_RATIO = 1.3


def _free_vram_per_card():
    """Вільна VRAM КОЖНОЇ видимої карти, у ГБ: `[cuda:0, cuda:1, …]`.

    🔴 Раніше тут стояла СУМА по всіх картах, а всі шарди йшли на `cuda:0` —
    тобто бюджет рахувався по всій машині, а працювала одна карта. На боксі з
    2/4/8 картами це давало вдвічі-увосьмеро більше шардів, ніж влазить, і
    гарантований CUDA OOM.

    Тепер список повертається покартково, а шарди РОЗКЛАДАЮТЬСЯ по картах
    (`_start_shard` дає шарду k пристрій `cuda:(k % N)`), тож обидва числа
    знову чесні. Ці дві речі міняються лише разом.

    Вільну, а не загальну: сусід на карті реальний.
    """
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=30,
        )
        return [float(v.strip()) / 1024.0 for v in out.split("\n") if v.strip()]
    except Exception:
        return []


def _cgroup_quota_cores(root="/sys/fs/cgroup"):
    """Квота cgroup у ядрах, або ``None`` якщо ліміту немає.

    ``root`` параметром, щоб перевірку можна було написати: на Windows цих
    файлів немає, і без нього тест довів би лише те, що функція не падає.
    """
    root = Path(root)
    try:  # cgroup v2: рядок "<квота> <період>" або "max <період>"
        raw = (root / "cpu.max").read_text().split()
        if raw and raw[0] != "max":
            period = float(raw[1]) if len(raw) > 1 else 100000.0
            if period > 0:
                return float(raw[0]) / period
    except (OSError, ValueError, IndexError):
        pass
    try:  # cgroup v1
        quota = float((root / "cpu" / "cpu.cfs_quota_us").read_text().strip())
        period = float((root / "cpu" / "cpu.cfs_period_us").read_text().strip())
        if quota > 0 and period > 0:
            return quota / period
    except (OSError, ValueError):
        pass
    return None


def _usable_cores():
    """Скільки ядер продано НАМ, а не скільки їх у хоста.

    🔴 ``os.cpu_count()`` показує машину цілком, і на орендованому боксі це
    інше число: 04.09.2026 — 96 видимих проти квоти 46.08. Рахувати флот і
    потоки на видимих означає двічі перебрати: більший флот, ніж машина тягне,
    і більше потоків на шард, ніж є ядер. Обидві помилки тихі — з'являються не
    як збій, а як просто повільний прогін.
    """
    cores = float(os.cpu_count() or 1)
    try:
        allowed = len(os.sched_getaffinity(0))
        if allowed:
            cores = min(cores, float(allowed))
    except (AttributeError, OSError):
        pass
    quota = _cgroup_quota_cores()
    if quota and quota > 0:
        cores = min(cores, quota)
    return max(1, int(cores))


def _auto_shards(gb_per_shard=GB_PER_SHARD, cores_per_shard=CORES_PER_SHARD):
    """Скільки шардів тримає ЦЕЙ бокс — з УСІМА його картами.

    Дублює формулу з ``core/htr_sizing.py`` свідомо: ``_embedded`` не імпортує
    gpurunner (код інжектиться в контейнер окремим файлом). Дублювання
    маленьке, а альтернатива — вгадування числа на іншому континенті.

    Кожна карта дає свій запас шардів; шарди потім розкладаються по картах
    круговим порядком, тож 4 карти по 24 ГБ — це вчетверо більше шардів, а не
    вчетверо більший бюджет однієї карти.
    """
    cards = _free_vram_per_card()
    cores = _usable_cores()
    by_vram = sum(int(v * VRAM_HEADROOM // max(0.1, gb_per_shard)) for v in cards)
    by_cpu = int(cores // max(0.1, cores_per_shard))
    shards = max(1, min(by_vram, by_cpu, MAX_SHARDS))
    limiter = "VRAM" if by_vram <= by_cpu else "ядра"
    print("[htr-case] шардів рахую сам: %d · карт %d (%s ГБ вільно) · %d ядер · "
          "обмежувач — %s" % (shards, len(cards),
                              ", ".join("%.1f" % v for v in cards) or "?",
                              cores, limiter), flush=True)
    return shards


def _gpu_mem_per_card():
    """``[(used_mb, total_mb), …]`` по картах; ``[]`` — nvidia-smi недоступний.

    Покарткове ``memory.used``, а не пер-процесне: у контейнері Vast
    ``--query-compute-apps`` віддає pid-и хоста або нічого.
    """
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total",
             "--format=csv,noheader,nounits"], text=True, timeout=20)
    except Exception:
        return []
    cards = []
    for row in out.splitlines():
        parts = [p.strip() for p in row.split(",")]
        if len(parts) != 2:
            continue
        try:
            cards.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue
    return cards


def _gpu_proc_mem():
    """МБ кожного обчислювального процесу на картах — один список на весь бокс.

    PID-и тут не потрібні (і в контейнері Vast вони хостові): потрібен розподіл
    — скільки процес тримає у спокої і на скільки виростає в піку
    (`_proc_mem_model`). ``[]`` — nvidia-smi недоступний або процесів не видно.
    """
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=used_memory",
             "--format=csv,noheader,nounits"], text=True, timeout=20)
    except Exception:
        return []
    vals = []
    for row in out.splitlines():
        try:
            vals.append(float(row.strip()))
        except ValueError:
            continue
    return vals


def _group_rss_mb(pgid, proc_root="/proc"):
    """Сума VmRSS усіх процесів групи шарда, МБ.

    Шард — це голова (`--supervise`) і дитина-воркер; обидва в одній групі,
    бо ``_start_shard`` піднімає їх із ``start_new_session``.
    """
    total = 0.0
    try:
        entries = list(Path(proc_root).iterdir())
    except OSError:
        return 0.0
    for d in entries:
        if not d.name.isdigit():
            continue
        try:
            # "pid (comm) state ppid pgrp …" — comm буває з пробілами
            fields = (d / "stat").read_text().rsplit(")", 1)[1].split()
            if int(fields[2]) != int(pgid):
                continue
            for line in (d / "status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) / 1024.0
                    break
        except (OSError, ValueError, IndexError):
            continue
    return total


def _ram_limit_mb(root="/sys/fs/cgroup", meminfo="/proc/meminfo"):
    """Скільки RAM продано НАМ (cgroup), МБ; інакше вся пам'ять машини; None — невідомо.

    🔴 ``free`` показує хост, а не нашу частку (див. `_usable_cores` про ядра).
    """
    root = Path(root)
    for f in (root / "memory.max", root / "memory" / "memory.limit_in_bytes"):
        try:
            raw = f.read_text().strip()
        except OSError:
            continue
        if not raw or raw == "max":
            continue
        try:
            v = float(raw)
        except ValueError:
            continue
        if 0 < v < 2 ** 60:        # v1 «без ліміту» — 9223372036854771712
            return v / 2 ** 20
    try:
        for line in Path(meminfo).read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        pass
    return None


def _drain_dir(out_dir):
    return Path(out_dir) / "_drain"


def _request_drain(out_dir, k):
    """Попросити шард k (1-based) дочитати сторінку й вийти — див. раннер."""
    d = _drain_dir(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / str(int(k))).write_text(str(time.time()), encoding="utf-8")


def _clear_drains(out_dir, k=None):
    d = _drain_dir(out_dir) if out_dir else None
    if d is None or not d.is_dir():
        return 0
    n = 0
    for f in d.iterdir():
        if k is not None and f.name != str(int(k)):
            continue
        try:
            f.unlink()
            n += 1
        except OSError:
            pass
    return n


#: Нижні межі заспокоєння й вікна заміру для ШВИДКИХ сторінок, с.
REG_FAST_SETTLE_SEC = 20.0
REG_FAST_EPOCH_SEC = 45.0


def _epoch_timing(med):
    """(заспокоєння, вікно заміру) під тривалість сторінки `med`, с.

    🔴 Скриба на готовій сегментації (15.09.2026) читав том у 400 сторінок за
    ~70 с, а регулятор дозрівав 60 + 180 с — флот не робив жодного кроку, і
    стеля в 14 шардів лишалась стартом на всю чергу. Межі масштабуються з
    тривалістю сторінки: від ~12 с і повільніше вони ті самі 60 і 180 с, на
    яких знайдено коліна; швидше — до 20 і 45 с. Невідома тривалість — старі.
    """
    if not med:
        return 60.0, float(REG_MIN_EPOCH_SEC)
    settle = max(1.5 * med, min(60.0, max(REG_FAST_SETTLE_SEC, 5.0 * med)))
    epoch = max(2.5 * med, min(float(REG_MIN_EPOCH_SEC), max(REG_FAST_EPOCH_SEC, 15.0 * med)))
    return settle, epoch


def _regulate_decision(s):
    """Скільки шардів тримати далі — і чому. Чиста функція, без жодного I/O.

    ``s``: n, n_gpus, ceiling, knee, oom_new, card_total_mb, card_used_mb,
    epoch_rate (None — вікно заміру не дозріло), rates {n: стор/год},
    pages_left, vram_per_shard_mb, rss_per_shard_mb, ram_limit_mb, cores.
    Повертає ``(target, reason | None, knee)``; ``knee`` не None — вище не ростемо.
    """
    n = int(s["n"])
    g = max(1, int(s.get("n_gpus") or 1))
    up, down = 2 * g, g
    floor = max(1, min(g, n))
    ceiling = max(1, int(s.get("ceiling") or n))
    knee = s.get("knee")

    oom = int(s.get("oom_new") or 0)
    if oom and n > floor:
        t = max(floor, n - down)
        if s.get("oom_kind") == "peak":
            return t, ("пік OOM ×%d → %d → %d шардів; поріг на %d хв і %d стор., далі "
                       "пробую знову" % (oom, n, t, REG_PEAK_KNEE_SEC // 60,
                                          REG_PEAK_KNEE_PAGES)), t
        return t, "OOM ×%d → %d → %d шардів, вище не ростемо" % (oom, n, t), t
    total = float(s.get("card_total_mb") or 0)
    used = float(s.get("card_used_mb") or 0)
    if total and used > REG_VRAM_PRESSURE * total and n > floor:
        if s.get("pressure_kind") == "peak":
            # 🔴 Вибірка в піку — не привід зливати: раннер переживає пік сам
            # (повтор сторінки, `[htr-oom] … retry`), а злитий читач — це
            # втрачений темп. 05.10.2026, 1×V100 з сегментаторами: дві такі
            # вибірки злили читачів 5 → 3 при спокої флоту 5.6 ГБ із 16.
            # Рости далі теж не можна — межу VRAM перевіряє `_growth_limit`.
            return n, ("карта зайнята на %.0f%% у піку (спокій далеко від стелі) — "
                       "не зливаю, пік переживе повтор сторінки" % (100.0 * used / total)), knee
        t = max(floor, n - down)
        return t, ("карта зайнята на %.0f%% → %d → %d шардів, вище не ростемо"
                   % (100.0 * used / total, n, t)), t

    rate = s.get("epoch_rate")
    if rate is None:
        return n, None, knee
    rates = dict(s.get("rates") or {})
    lower = sorted(m for m in rates if m < n)
    if lower and knee is None:
        p = lower[-1]
        if rate < rates[p] * REG_GAIN_MIN:
            t = n if rate > rates[p] * REG_KEEP_BIGGER else p
            return t, ("коліно: %d шардів — %.0f стор/год, %d — %.0f (приріст < %d%%) → "
                       "тримаю %d" % (n, rate, p, rates[p],
                                      round(100 * (REG_GAIN_MIN - 1)), t)), t
    if knee is not None and n >= knee:
        return n, None, knee

    nxt = min(ceiling, n + up)
    if nxt <= n:
        return n, "стеля %d шардів" % ceiling, knee
    if int(s.get("pages_left") or 0) < 3 * nxt:
        return n, "хвіст справи — рости вже не окупиться", knee
    if not total:
        return n, "VRAM карти невідома — наосліп не ростемо", knee
    # 🔴 Повний крок не влазить — пробуємо менший, по шарду на карту. Інакше
    # флот стоїть там, де ще є місце: 01.10.2026 V100×2 тримала 10 шардів, бо
    # 14 «не влазили», а 12 влазили; GTX 1070×2 — 4 замість 6.
    why = None
    for cand in range(nxt, n, -g):
        why = _growth_limit(s, cand, g, total)
        if why is None:
            return cand, ("темп %.0f стор/год на %d шардах, пам'яті вистачає → пробую %d"
                          % (rate, n, cand)), knee
    return n, why, knee


def _growth_limit(s, nxt, g, total):
    """Чому флот на ``nxt`` читачів (плюс ``segs`` сегментаторів) не влазить; None — влазить."""
    segs = int(s.get("segs") or 0)
    per_card = -(-(nxt + segs) // g)
    card_per_shard = float(s.get("card_per_shard_mb") or 0)
    rest = float(s.get("proc_rest_mb") or 0)
    if rest:
        # Спокій кожного процесу + піки, що збігаються в часі: виміряне
        # навантаження піків на процес у найгірший момент (p95 вибірок) × число
        # процесів, але не менше одного найбільшого піку. Спокій — за роллю, коли
        # раннер його сказав: сегментатор не тримає моделей розпізнавання.
        rest_r = float(s.get("rest_reader_mb") or 0) or rest
        rest_s = float(s.get("rest_seg_mb") or 0) or rest
        pcr, pcs = -(-nxt // g), -(-segs // g)
        excess = float(s.get("proc_peak_excess_mb") or 0)
        load = float(s.get("proc_peak_load_mb") or 0)
        peaks = max(excess, load * per_card)
        projected = (rest_r * pcr + rest_s * pcs + peaks) * REG_VRAM_SAFETY
        if projected > total:
            return ("межа VRAM: %d процесів на карту (спокій %.0f/%.0f МБ) + піки %.0f МБ "
                    "(%.0f на процес, один пік %.0f) → %.0f > %.0f МБ"
                    % (per_card, rest_r, rest_s, peaks, load, excess, projected, total))
    elif card_per_shard:
        # 🔴 Прогноз — із ЗАЙНЯТОСТІ КАРТИ, а не з суми піків шардів: піки різних
        # шардів у часі не збігаються. 316-1-39 (10.09.2026): пік шарда 4.0 ГБ ×
        # 9 на карту «не влазив» у 32 ГБ, а карта з 8 шардами була зайнята
        # максимум на 11.3 ГБ. Запас — один пік понад середнє (найгірший шард).
        spike = max(0.0, float(s.get("peak_shard_mb") or 0) - card_per_shard)
        projected = (card_per_shard * per_card + spike) * REG_VRAM_SAFETY
        if projected > total:
            return ("межа VRAM: %d на карту × %.0f МБ (виміряно на карті) + пік "
                    "%.0f → %.0f > %.0f МБ"
                    % (per_card, card_per_shard, spike, projected, total))
    else:
        need = float(s.get("vram_per_shard_mb") or REG_START_GB * 1024)
        if per_card * need * REG_VRAM_SAFETY > total:
            return ("межа VRAM: %d на карту × %.0f МБ × %.2f > %.0f МБ"
                    % (per_card, need, REG_VRAM_SAFETY, total))
    ram = s.get("ram_limit_mb")
    rss = float(s.get("rss_per_shard_mb") or 0)
    rss_seg = float(s.get("rss_per_seg_mb") or 0) or rss
    if ram and rss and nxt * rss + segs * rss_seg > REG_RAM_FRACTION * float(ram):
        if segs:
            return ("межа RAM: %d × %.0f + %d сегментаторів × %.0f МБ > %.0f%% з %.0f МБ"
                    % (nxt, rss, segs, rss_seg, 100 * REG_RAM_FRACTION, float(ram)))
        return ("межа RAM: %d × %.0f МБ > %.0f%% з %.0f МБ"
                % (nxt, rss, 100 * REG_RAM_FRACTION, float(ram)))
    cores = float(s.get("cores") or 0)
    per_shard = float(s.get("cores_per_shard") or REG_CORES_PER_SHARD)
    if cores and nxt * per_shard + segs * REG_SEG_CORES > cores:
        if segs:
            return ("межа ядер: %d × %.2f + %d сегментаторів > %.1f"
                    % (nxt, per_shard, segs, cores))
        return "межа ядер: %d × %.2f > %.1f" % (nxt, per_shard, cores)
    return None


def _segmenter_decision(s):
    """Скільки сегментаторів тримати далі — ``(target, reason | None)``. Без I/O.

    ``s``: як у `_regulate_decision`, плюс mode (`off` | `auto` | число), segs,
    readers, miss_frac (частка сторінок, які читачі різали самі; None — замало
    сторінок), since_change (с від останньої зміни сегментаторів).
    `auto` додає по одному, поки читачі ще ріжуть самі понад
    `REG_SEG_MISS_GROW` сторінок і є ядра й пам'ять; не зменшує — сегментатор,
    що вирвався наперед, ріже сторінки, які читачі однаково прочитають.
    """
    mode = str(s.get("mode") or "off")
    segs = int(s.get("segs") or 0)
    if mode == "off":
        return 0, ("сегментатори вимкнено → %d" % segs) if segs else None
    readers = int(s.get("readers") or 0)
    g = max(1, int(s.get("n_gpus") or 1))
    total = float(s.get("card_total_mb") or 0)
    if mode == "auto":
        if float(s.get("since_change") or 0) < REG_SEG_STEP_SEC:
            return segs, None
        miss = s.get("miss_frac")
        if miss is not None and miss <= REG_SEG_MISS_GROW:
            return segs, None
        if int(s.get("pages_left") or 0) < 3 * max(1, readers + segs):
            return segs, None
        want = segs + 1
    else:
        want = max(0, int(mode))
    if want <= segs:
        return want, ("сегментаторів %d → %d" % (segs, want)) if want < segs else None
    if not total:
        return segs, None
    # стільки, скільки влазить: задане число — стеля, а не «все або нічого»
    why = None
    for cand in range(want, segs, -1):
        why = _growth_limit(dict(s, segs=cand), readers, g, total)
        if why is None:
            miss = s.get("miss_frac")
            return cand, ("читачі ріжуть самі %s сторінок → сегментаторів %d → %d"
                          % ("?" if miss is None else "%.0f%%" % (100 * miss), segs, cand))
    return segs, "сегментатор %d не влазить — %s" % (segs + 1, why)


class _FleetRegulator:
    """Флот сам знаходить коліно: скільки шардів дає найбільший темп на ЦІЙ
    справі й на ЦЬОМУ залізі — у межах ВИМІРЯНОЇ пам'яті.

    Росте кроками по два шарди на карту (клейми роздають сторінки новим без
    перезапуску флоту), звужується зливом (`_request_drain`): шард дочитує
    сторінку й виходить із rc=0, тож нічого не губиться і не рахується збоєм.
    """

    def __init__(self, fleet, *, out_dir, base, env, logs_dir, denom, ceiling, cores, t0,
                 memory=None, cores_per_shard=None, frames_source=None, seg_cap_mpx=0.0,
                 seg_mode="off"):
        self.fleet = fleet
        #: Сегментатори (`--segment-only`): `off` | `auto` | число.
        self.seg_mode = str(seg_mode or "off")
        self.seg_changed = 0.0
        self.seg_note = None
        #: Поріг флоту від ПІКОВОГО OOM — тимчасовий (див. `_oom_kind`).
        self.knee_temp = False
        self.knee_until = 0.0
        self.knee_pages0 = 0
        #: Розміри флоту, на яких уже був піковий OOM: другий там — тіснота.
        self.peak_oom_sizes = set()
        self.oom_peak_seen = int(fleet.get("oom_peak_total") or 0)
        #: Вибірки пам'яті процесів і «карта / процес» — ковзні вікна, а не
        #: максимум за захід: пік одного кадру не має права різати флот до кінця.
        self.proc_samples = []
        self.card_ratio = []
        self.proc_model = None
        self.rss_per_seg = 0.0
        self.out_dir = Path(out_dir)
        self.base, self.env, self.logs_dir = base, env, logs_dir
        self.denom = int(denom)
        self.ceiling = int(ceiling)
        self.cores = float(cores)
        self.cores_per_shard = float(cores_per_shard or REG_CORES_PER_SHARD)
        self.t0 = t0
        self.n_gpus = max(1, int(fleet.get("n_gpus") or 1))
        self.rates = {}
        self.knee = None
        self.t_change = time.time()
        self.window = None
        self.oom_seen = int(fleet.get("oom_events_total") or 0)
        self.last_sample = 0.0
        self.card_total = 0.0
        self.card_used = 0.0
        self.card_used_max = 0.0
        self.vram_per_shard = 0.0
        #: Зайнятість карти на шард (nvidia-smi / живі шарди на карті), максимум.
        self.card_per_shard = 0.0
        #: Пік одного шарда (подія `htr` раннера + контекст CUDA), максимум.
        self.peak_shard = 0.0
        self.rss_per_shard = 0.0
        #: Звідки брати кадри для прогнозу піку: callable → [(тека кадрів, тека
        #: виходу)]. None — запас за найбільшим піком, як доти.
        self._frames_source = frames_source
        self._seg_cap = float(seg_cap_mpx or 0)
        #: тека кадрів → [кадри за спаданням входу (Мп, txt), позиція, p90 Мп]
        self._frames = {}
        self._predict_note = None
        self.ram_limit = _ram_limit_mb()
        self.note = None
        self.history = []
        #: Найбільший флот, який тримали без OOM і без коліна, — з нього стартує
        #: наступний том черги.
        self.n_stable = len(self.active())
        #: Що прийшло з попереднього тому (None — перший том або інший матеріал).
        self.carried = None
        if memory:
            # Темп (`rates`) НЕ переноситься: абсолютне число сторінок на годину
            # різниться від тому до тому (1856–5395 у черзі spr-2461), тож коліно
            # на новому томі шукається від перенесеного розміру заново.
            self.knee = memory.get("knee")
            self.card_per_shard = float(memory.get("card_per_shard") or 0)
            self.peak_shard = float(memory.get("peak_shard") or 0)
            self.rss_per_shard = float(memory.get("rss_per_shard") or 0)
            self.vram_per_shard = max(self.card_per_shard, self.peak_shard)
            self.carried = {"n_stable": memory.get("n_stable"), "knee": self.knee}
        fleet["regulator"] = self.view()

    # ---- що є ----

    def _card_of(self, k):
        return (int(k) - 1) % self.n_gpus

    def _live(self):
        return [k for k, s in self.fleet["shards"].items() if s.get("rc") is None]

    def active(self):
        """Живі незлиті ЧИТАЧІ (сегментатори — окремо, `segs_active`)."""
        return sorted(k for k, s in self.fleet["shards"].items()
                      if s.get("rc") is None and not s.get("draining")
                      and s.get("role", "reader") != "seg")

    def segs_active(self):
        return sorted(k for k, s in self.fleet["shards"].items()
                      if s.get("rc") is None and not s.get("draining")
                      and s.get("role") == "seg")

    def _miss_frac(self):
        """Частка останніх сторінок, які читачі різали самі; None — замало."""
        hits = [h for s in self.fleet["shards"].values() if s.get("rc") is None
                for h in (s.get("seg_hits") or [])]
        if len(hits) < 10:
            return None
        return 1.0 - sum(1 for h in hits if h) / float(len(hits))

    def _done_total(self):
        return sum(int(s.get("done") or 0) for s in self.fleet["shards"].values())

    def _page_sec_median(self):
        secs = sorted(x for s in self.fleet["shards"].values() for x in (s.get("secs") or []))
        return secs[len(secs) // 2] if secs else 0.0

    def sample(self, now):
        """Пам'ять: карта (nvidia-smi), процеси (/proc), пік із подій раннера."""
        if now - self.last_sample < REG_SAMPLE_SEC:
            return
        self.last_sample = now
        live = self._live()
        cards = _gpu_mem_per_card()
        if cards:
            self.card_total = min(t for _, t in cards)
            self.card_used = max(u for u, _ in cards)
            self.card_used_max = max(self.card_used_max, self.card_used)
            per_card = {}
            for k in live:
                c = self._card_of(k)
                per_card[c] = per_card.get(c, 0) + 1
            ratios = [used / per_card[c] for c, (used, _total) in enumerate(cards)
                      if per_card.get(c)]
            if ratios:
                # 🔴 Ковзне p90, а не максимум за весь захід. Максимум стояв тут,
                # доки раннер тримав кеш алокатора між сторінками; тепер кеш
                # віддається після кожної сторінки (nyshporka 0.21), і максимум
                # фіксував один збіг піків назавжди: 05.10.2026 1×V100 — 14 757 МБ
                # на 7 шардах, тобто 2108 МБ «на шард» до кінця заходу при
                # 0.8 ГБ спокою процесу.
                self.card_ratio.append(max(ratios))
                del self.card_ratio[:-REG_PROC_WINDOW]
                srt = sorted(self.card_ratio)
                self.card_per_shard = srt[int(0.9 * (len(srt) - 1))]
        procs = _gpu_proc_mem()
        if procs:
            self.proc_samples.append(procs)
            del self.proc_samples[:-REG_PROC_WINDOW]
            self.proc_model = _proc_mem_model(self.proc_samples)
        predicted = self._predicted_peak()
        if predicted is not None:
            self.peak_shard = predicted + REG_CTX_MB
        else:
            peaks = [int(s.get("vram_peak_mb") or 0) for s in self.fleet["shards"].values()]
            if peaks and max(peaks):
                self.peak_shard = max(self.peak_shard, max(peaks) + REG_CTX_MB)
        self.vram_per_shard = max(self.card_per_shard, self.peak_shard)
        # RSS — за роллю: сегментатор без моделей розпізнавання легший за читача,
        # і рахувати його читацьким числом означало б недодати сегментаторів
        for k in live:
            r = _group_rss_mb(self.fleet["shards"][k].get("pid") or 0)
            if r <= 0:
                continue
            if self.fleet["shards"][k].get("role") == "seg":
                self.rss_per_seg = max(self.rss_per_seg, r)
            else:
                self.rss_per_shard = max(self.rss_per_shard, r)

    def _rest_of(self, role):
        """Спокій процесу ролі на карті, МБ (з подій раннера + контекст); 0 — невідомо."""
        vals = sorted(v for s in self.fleet["shards"].values()
                      if s.get("rc") is None and (s.get("role") == "seg") == (role == "seg")
                      for v in (s.get("vram_rest") or []))
        if len(vals) < 5:
            return 0.0
        return float(vals[len(vals) // 2]) + REG_CTX_MB

    def _frames_of(self, root, out_dir):
        """Кадри теки за спаданням входу сегментатора — раз на теку."""
        key = str(root)
        got = self._frames.get(key)
        if got is None:
            items = []
            for f in _script_pages(root) if Path(root).is_dir() else []:
                mpx = _seg_input_mpx(f, cap=self._seg_cap)
                if mpx:
                    items.append((mpx, Path(out_dir) / (f.stem + ".txt")))
            items.sort(key=lambda x: -x[0])
            sizes = sorted(m for m, _ in items)
            p90 = sizes[int(0.9 * (len(sizes) - 1))] if sizes else 0.0
            got = self._frames[key] = [items, 0, p90]
        return got

    def _predicted_peak(self):
        """Пік сторінки, який ще може прийти, МБ; None — прогнозу немає.

        🔴 Доти запасом був найбільший пік за ВЕСЬ захід. ANRM 134-249
        (01.10.2026): етикетка плівки FamilySearch 7461×1802 — перший кадр,
        вісім «рядків» — узяла 6.8 ГБ проти 2.2 ГБ звичайної сторінки, і
        регулятор тримав під неї запас до кінця: 12 шардів на 2×16 ГБ замість
        16. Пам'ять сегментації росте з площею входу, тож пік, що ще попереду,
        — це p90 виміряних сторінок, помножений на те, у скільки разів
        найбільший НЕпрочитаний кадр більший за типовий (p90 кадрів справи).
        Аномалію прочитано — запас повертається до звичайного.
        """
        if self._frames_source is None:
            return None
        samples = [v for s in self.fleet["shards"].values()
                   for v in (s.get("page_peaks") or [])]
        if len(samples) < REG_PEAK_FIT_MIN:
            return None
        try:
            sources = list(self._frames_source() or [])
        except Exception:
            return None
        ratio, typical = 0.0, 0.0
        for root, out_dir in sources:
            entry = self._frames_of(root, out_dir)
            items, pos, p90 = entry
            while pos < len(items) and items[pos][1].exists():
                pos += 1
            entry[1] = pos
            if pos < len(items) and p90:
                ratio = max(ratio, items[pos][0] / p90)
                typical = max(typical, p90)
        if not typical:
            return None
        samples.sort()
        p90_peak = samples[int(0.9 * (len(samples) - 1))]
        predicted = p90_peak * max(1.0, ratio)
        note = round(max(1.0, ratio), 1)
        if note != self._predict_note:
            self._predict_note = note
            print("[htr-case] 🎛 запас VRAM: найбільший непрочитаний кадр — %.1f× "
                  "типового → пік до ~%.0f МБ (p90 сторінок %.0f МБ)"
                  % (note, predicted, p90_peak), flush=True)
        return predicted

    # ---- рішення ----

    def tick(self, now):
        self.sample(now)
        act = self.active()
        n = len(act)
        if not n:
            return
        # 🔴 Поки злитий шард дочитує сторінку, він тримає пам'ять і може ще раз
        # упасти в OOM: рішення за тими самими ознаками злили б каскадом
        # пів флоту. Чекаємо, доки злиті вийдуть.
        if any(s.get("draining") and s.get("rc") is None
               for s in self.fleet["shards"].values()):
            return
        oom_total = int(self.fleet.get("oom_events_total") or 0)
        oom_new = oom_total - self.oom_seen
        self.oom_seen = oom_total
        peak_total = int(self.fleet.get("oom_peak_total") or 0)
        peak_new = min(oom_new, peak_total - self.oom_peak_seen)
        self.oom_peak_seen = peak_total
        segs = len(self.segs_active())
        pm = self.proc_model
        rest_total = pm[0] * (n + segs) if pm else 0.0
        oom_kind = None
        if oom_new:
            oom_kind = _oom_kind(peak_new, oom_new - peak_new, rest_total, self.card_total,
                                 n in self.peak_oom_sizes)
        pressure = bool(not oom_new and self.card_total
                        and self.card_used > REG_VRAM_PRESSURE * self.card_total)
        pressure_kind = (_oom_kind(1, 0, rest_total, self.card_total,
                                   n in self.peak_oom_sizes) if pressure else None)
        if (self.knee_temp and self.knee is not None and now >= self.knee_until
                and self._done_total() - self.knee_pages0 >= REG_PEAK_KNEE_PAGES):
            print("[htr-case] 🎛 регулятор: поріг після піку знято — %d хв і %d стор. без "
                  "OOM, пробую рости знову" % (REG_PEAK_KNEE_SEC // 60, REG_PEAK_KNEE_PAGES),
                  flush=True)
            self.knee = None
            self.knee_temp = False
        med = self._page_sec_median()
        epoch_rate = None
        if self.window is not None and self.window[2] != n:
            # 🔴 Шард вийшов сам (кінець його частки, хвіст справи): темп цього
            # вікна вже не про n шардів. Так у spr-2461 з'явилось
            # `rates {"1": 4008}` — сторінки чотирнадцяти шардів, записані одному.
            self.window = None
            self.t_change = now
        settle, epoch = _epoch_timing(med)
        if self.window is None:
            if now - self.t_change >= settle:
                self.window = (now, self._done_total(), n)
        else:
            t_w, d_w, _ = self.window
            span, pages = now - t_w, self._done_total() - d_w
            if span >= epoch and pages >= REG_PAGES_PER_SHARD * n:
                epoch_rate = 3600.0 * pages / span
        expected = int(self.fleet.get("n_pages_expected") or 0)
        left = max(0, expected - self._done_total() - int(self.fleet.get("resumed_pages") or 0))
        s = {
            "n": n, "n_gpus": self.n_gpus, "ceiling": self.ceiling, "knee": self.knee,
            "oom_new": oom_new, "oom_kind": oom_kind, "pressure_kind": pressure_kind,
            "card_total_mb": self.card_total,
            "card_used_mb": self.card_used, "epoch_rate": epoch_rate, "rates": self.rates,
            "pages_left": left, "vram_per_shard_mb": self.vram_per_shard,
            "card_per_shard_mb": self.card_per_shard, "peak_shard_mb": self.peak_shard,
            "rss_per_shard_mb": self.rss_per_shard, "ram_limit_mb": self.ram_limit,
            "cores": self.cores, "cores_per_shard": self.cores_per_shard, "segs": segs,
        }
        if pm:
            s.update(proc_rest_mb=pm[0], proc_peak_excess_mb=pm[1], proc_peak_load_mb=pm[2],
                     rest_reader_mb=self._rest_of("reader"), rest_seg_mb=self._rest_of("seg"))
        if self.rss_per_seg:
            s["rss_per_seg_mb"] = self.rss_per_seg
        target, why, knee = _regulate_decision(s)
        if epoch_rate is not None:
            self.rates[n] = round(epoch_rate)
            self.window = None
            self.t_change = now
        if knee is not None and knee != self.knee:
            self.n_stable = int(knee)
            # поріг від OOM чи повної карти — тимчасовий, якщо це пік
            kind = oom_kind or pressure_kind
            if (oom_new or pressure) and kind == "peak":
                self.knee_temp = True
                self.knee_until = now + REG_PEAK_KNEE_SEC
                self.knee_pages0 = self._done_total()
                self.peak_oom_sizes.add(n)
            elif oom_new or pressure:
                self.knee_temp = False
        self.knee = knee
        if target != n:
            self.apply(target, act, now)
            self.t_change = now
            self.window = None
        elif self.seg_mode != "off" or segs:
            # ✂ Сегментатори — лише на тіку, де читачі не мінялись: дві зміни
            # разом не дали б виміряти темп жодної.
            want, swhy = _segmenter_decision(dict(
                s, mode=self.seg_mode, readers=n, miss_frac=self._miss_frac(),
                since_change=now - self.seg_changed))
            if want != segs:
                self.apply_segs(want, now)
                self.seg_changed = now
                # темп читачів зі зміною сегментаторів — уже інше вікно
                self.window = None
                self.t_change = now
            if swhy and swhy != self.seg_note:
                print("[htr-case] ✂ сегментатори: %s" % swhy, flush=True)
                self.seg_note = swhy
        if why and why != self.note:
            print("[htr-case] 🎛 регулятор: %s" % why, flush=True)
            self.note = why
        self.fleet["regulator"] = self.view()

    def apply_segs(self, target, now):
        segs = self.segs_active()
        if target > len(segs):
            for _ in range(target - len(segs)):
                k = self._free_slot()
                if k is None:
                    break
                _start_shard(k - 1, self.denom, self.base, self.env, self.logs_dir,
                             self.fleet, role="seg")
        else:
            for k in sorted(segs)[target - len(segs):]:
                _request_drain(self.out_dir, k)
                self.fleet["shards"][k]["draining"] = True
        got = len(self.segs_active())
        print("[htr-case] ✂ сегментаторів %d → %d" % (len(segs), got), flush=True)
        self.history.append({"t": round(now - self.t0), "segs_from": len(segs), "segs_to": got})

    def apply(self, target, act, now):
        n = len(act)
        if target > n:
            for _ in range(target - n):
                k = self._free_slot()
                if k is None:
                    break
                # новий номер — без ролі попередника, тобто читач
                _start_shard(k - 1, self.denom, self.base, self.env, self.logs_dir, self.fleet)
        else:
            for k in self._victims(n - target, act):
                _request_drain(self.out_dir, k)
                self.fleet["shards"][k]["draining"] = True
        got = len(self.active())
        if got > n and self.knee is None:
            self.n_stable = max(self.n_stable, got)
        print("[htr-case] 🎛 флот %d → %d шардів" % (n, got), flush=True)
        self.history.append({"t": round(now - self.t0), "from": n, "to": got})

    def _free_slot(self):
        """Номер для нового шарда на НАЙМЕНШ зайнятій карті; номери не повторюються."""
        loads = {c: 0 for c in range(self.n_gpus)}
        for k in self._live():
            loads[self._card_of(k)] += 1
        card = min(loads, key=lambda c: (loads[c], c))
        for k in range(1, self.denom + 1):
            if k not in self.fleet["shards"] and self._card_of(k) == card:
                return k
        return None

    def _victims(self, count, act):
        """Кого зливати: найновіші шарди на найзавантаженіших картах."""
        by_card = {}
        for k in act:
            by_card.setdefault(self._card_of(k), []).append(k)
        out = []
        for _ in range(count):
            card = max(by_card, key=lambda c: (len(by_card[c]), c))
            if not by_card[card]:
                break
            k = max(by_card[card])
            by_card[card].remove(k)
            out.append(k)
        return out

    def remember(self):
        """Що передати наступному тому черги (див. `_carried_fleet`)."""
        return {
            "n_stable": int(self.n_stable or len(self.active()) or 1),
            # тимчасовий поріг піку на наступний том не переходить: там свій кадр
            "knee": None if self.knee_temp else self.knee,
            "card_per_shard": round(self.card_per_shard),
            "peak_shard": round(self.peak_shard),
            "rss_per_shard": round(self.rss_per_shard),
        }

    def view(self):
        return {
            "active": len(self.active()), "ceiling": self.ceiling, "knee": self.knee,
            "knee_temporary": bool(self.knee_temp and self.knee is not None),
            "segmenters": len(self.segs_active()), "seg_mode": self.seg_mode,
            "seg_miss": (None if self._miss_frac() is None
                         else round(self._miss_frac(), 2)),
            "proc_mem": ({"rest_mb": round(self.proc_model[0]),
                          "peak_excess_mb": round(self.proc_model[1]),
                          "peak_load_mb": round(self.proc_model[2])}
                         if self.proc_model else None),
            "oom_recovered": int(self.fleet.get("oom_recovered") or 0),
            "n_stable": getattr(self, "n_stable", None),
            "carried": getattr(self, "carried", None),
            "rates": {str(k): v for k, v in sorted(self.rates.items())},
            "vram_per_shard_mb": round(self.vram_per_shard),
            "card_per_shard_mb": round(self.card_per_shard),
            "peak_shard_mb": round(self.peak_shard),
            "card_total_mb": round(self.card_total),
            "card_used_max_mb": round(self.card_used_max),
            "rss_per_shard_mb": round(self.rss_per_shard),
            "ram_limit_mb": round(self.ram_limit) if self.ram_limit else None,
            "note": self.note,
            "history": self.history[-12:],
        }


def _quarantined_stems(out_dir):
    path = Path(out_dir) / "_htr_quarantine.json"
    if not path.is_file():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {Path(name).stem for name in (data.get("pages") or {})}
    except Exception:
        return set()


def _missing_pages(out_dir, expected_stems):
    """Кадри, для яких немає тексту. Знаменник — з ДИСКА, не з мети.

    Мета — це самозвіт конвеєра, а ми саме його й перевіряємо. Карантин
    віднімається: ці сторінки визнані нечитаними свідомо й задокументовано.
    """
    produced = {p.stem for p in Path(out_dir).glob("*.txt")}
    skip = _quarantined_stems(out_dir)
    return [s for s in expected_stems if s not in produced and s not in skip]


#: Поля, які належать справі черги й ніколи не беруться з верхнього рівня job'а.
CASE_OWN_KEYS = ("pages_url", "pages_parts", "ckpt_urls", "resume_urls",
                 "service_put_url", "estimated_n_pages", "case_key")


def _seg_cap_of(params, runner_path):
    """Стеля входу сегментатора, Мп, з якою працюватиме раннер шарда (0 — без).

    Раннер Нишпорки має її сам (типово 8 Мп); старий раннер в ассетах — ні, і
    тоді прогноз піку рахує кадри без стелі."""
    if not _runner_supports(runner_path, "--seg-max-mpx"):
        return 0.0
    v = params.get("seg_max_mpx")
    return SEG_MAX_MPX_DEFAULT if v is None else float(v)


def _seg_mode_of(params, runner_path):
    """Режим сегментаторів (`-p segmenters=off|auto|N`) для раннера, що їх уміє.

    Типово `auto`. Замір 05.10.2026 на тій самій V100 і тих самих 600 кадрах
    ДАЖО 1-78-1037: без сегментаторів 1 867 стор/год і 12.3 с на сторінку
    читача, з ними 2 262 і 7.2 с; 3 OOM сегментації — усі пережиті повтором.
    Старий раннер в ассетах `--segment-only` не знає — тоді `off` хоч би що
    задали, і про це рядок у лозі.
    """
    mode = str(params.get("segmenters") or "auto").strip().lower()
    if mode in ("", "0", "off", "false", "no"):
        return "off"
    if mode != "auto":
        try:
            mode = str(max(0, int(mode)))
        except ValueError:
            print("[htr-case] ⚠ segmenters=%r не розібрано — сегментатори вимкнено"
                  % params.get("segmenters"), flush=True)
            return "off"
    if not _runner_supports(runner_path, "--segment-only"):
        print("[htr-case] ⚠ раннер в ассетах не знає --segment-only — сегментатори "
              "вимкнено", flush=True)
        return "off"
    return mode


def _seg_max_mpx_flag(params, runner_path):
    """`--seg-max-mpx` для раннера — лише заданий явно і лише раннеру, що знає."""
    v = params.get("seg_max_mpx")
    if v is None or not _runner_supports(runner_path, "--seg-max-mpx"):
        return []
    return ["--seg-max-mpx", str(float(v))]


def _pysar_fp16_flag(params):
    """`--pysar-fp16` для раннера шарда — лише коли задано явно.

    Раннер сам вирішує за картою (`auto`: fp16 там, де є тензорні ядра). Ключ
    потрібен, щоб вимкнути чи примусити. Без ключа прапорця немає, тож старий
    раннер в ассетах, який його не знає, не падає на аргументах.
    """
    mode = str(params.get("pysar_fp16") or "").strip().lower()
    return ["--pysar-fp16", mode] if mode in ("auto", "on", "off") else []


#: Вимикачі прискорень раннера Нишпорки 0.21. Кожен дає результат до біта як
#: без нього, тож вимикати їх варто лише для заміру «до/після» на тій самій машині.
ENGINE_PATCH_SWITCHES = ("--fast-geom", "--fast-order", "--fast-seam",
                         "--seg-resize", "--fast-clahe")


def _engine_patch_flags(params, runner_path):
    """`engine_patches=off` → `--no-…` на кожен патч, який раннер знає.

    Раннер без вимикача (старіший в ассетах) прапорця не отримує: невідомий
    аргумент поклав би шард ще до першої сторінки.
    """
    if str(params.get("engine_patches") or "").strip().lower() != "off":
        return []
    return ["--no-" + sw[2:] for sw in ENGINE_PATCH_SWITCHES
            if _runner_supports(runner_path, sw)]


def _form_cells_flag(params, runner_path):
    """`form_cells=1` → `--form-cells`: бланк поклітинно, голос `<out>-cells`.

    Лише коли раннер прапорець знає і поруч лежить модуль клітинок: старіші
    ассети без нього поклали б шард ще до першої сторінки.
    """
    if str(params.get("form_cells") or "").strip().lower() not in ("1", "true", "yes", "on"):
        return []
    rp = Path(runner_path)
    if not (_runner_supports(rp, "--form-cells") and (rp.parent / "cells_read.py").is_file()
            and (rp.parent / "form_cells.py").is_file()):
        print("[htr-case] ⚠ form_cells: раннер в ассетах клітинок не вміє — без них",
              flush=True)
        return []
    return ["--form-cells"]


def _whole_line_flag(params, runner_path):
    """`whole_line=1` → `--whole-line`: кадр — це вже рядок (кроп номера, клітинки).

    Сегментації немає: kraken на кропі в кілька символів рядків не знаходить, і
    текст виходить порожнім (опис 558 ЦДІАК ф.442, 20.11.2026). Раннер без
    прапорця (старіші ассети) — відмова на старті, а не тихе читання з
    сегментацією: тоді ВСІ кропи дали б порожній текст, і захід виглядав би
    «прочитаним».
    """
    if str(params.get("whole_line") or "").strip().lower() not in ("1", "true", "yes", "on"):
        return []
    if not _runner_supports(Path(runner_path), "--whole-line"):
        raise RuntimeError("whole_line: раннер в ассетах не знає --whole-line — "
                           "оновити ассети (Нишпорка з режимом «готові рядки»)")
    return ["--whole-line"]


#: Сторінка голосу клітинок опрацьована, коли є хоч один із цих файлів — бланк
#: без сітки тексту не має, лише позначку (дзеркало `htr_case_run.CELLS_DONE`).
CELLS_DONE = (".txt", ".nogrid", ".cellsfail")


def _frame_parts(params):
    """Архіви кадрів справи: [(посилання, імена кадрів або None)].

    Справа частинами несе `pages_parts` зі складом кожної; справа одним архівом
    — лише `pages_url`, і тоді складу ми не знаємо (None).
    """
    parts = [(str(p.get("url") or ""), [str(f) for f in (p.get("frames") or [])])
             for p in (params.get("pages_parts") or []) if isinstance(p, dict)]
    parts = [(url, frames) for url, frames in parts if url]
    if parts:
        return parts
    url = str(params.get("pages_url") or "")
    return [(url, None)] if url else []


def _known_pages(out_dir):
    """Сторінки з мети прогону — те саме, що `known_pages` у ``htr_case_run.py``."""
    out = Path(out_dir)
    seen = set()
    for meta in [out / "_htr_meta.json", *sorted(out.glob("_htr_meta.part*.json"))]:
        try:
            seen.update(json.loads(meta.read_text(encoding="utf-8")).get("pages") or {})
        except Exception:
            continue
    return seen


def _part_is_read(out_dir, frames, n_voices=0):
    """Чи прочитано КОЖЕН кадр частини — за правилом, суворішим за шардове.

    Шард пропускає сторінку, коли є її текст і запис у меті. Тут вимагається ще
    й текст у кожній теці голосу, а самих тек — не менше, ніж голосів у заході:
    інакше частина без кадрів лишила б сторінку без голосу назавжди.
    🔴 Будь-який сумнів — «не прочитано»: зайва частина коштує хвилин каналу,
    а порожній файл замість потрібного кадру — сторінки.
    """
    out = Path(out_dir)
    if not frames:
        return False
    sides = [d for d in sorted(out.parent.glob(out.name + "-*")) if d.is_dir()]
    if len(sides) < int(n_voices or 0):
        return False
    known = _known_pages(out)
    for name in frames:
        stem = Path(name).stem
        if name not in known or not (out / (stem + ".txt")).is_file():
            return False
        for d in sides:
            done = (CELLS_DONE if d.name.endswith("-cells") else (".txt",))
            if not any((d / (stem + suf)).is_file() for suf in done):
                return False
    return True


def _touch_placeholders(pages_root, skipped_parts):
    """Порожні файли на місці кадрів частин, яких не качали. Скільки створено.

    Справжній кадр не перезаписується: частина могла доїхати попереднім
    проходом цієї ж справи (повтор тому на теплому боксі).
    """
    made = 0
    for _url, frames in skipped_parts:
        for name in frames:
            path = Path(pages_root) / name
            if not path.exists():
                path.write_bytes(b"")
                made += 1
    return made


def _runner_supports(script, flag):
    """Чи знає раннер прапорець — за текстом файла, без запуску."""
    try:
        return ('"%s"' % flag) in Path(script).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False


def _clear_claims(out_dir):
    """Зняти всі клейми в теці виводу. Тексти й мету не чіпає."""
    if not out_dir:
        return 0
    n = 0
    # і заявки сегментаторів: живий чужий pid у старій заявці змусив би читача
    # чекати на нарізку, якої ніхто не робить
    for d in (Path(out_dir) / "_claims", Path(out_dir) / "_segq" / "_claims"):
        if not d.is_dir():
            continue
        for c in d.glob("*.claim"):
            try:
                c.unlink()
                n += 1
            except OSError:
                pass
    return n


def _catchup_pass(base, indices, env, logs_dir, round_no):
    """Перечитати пропущені сторінки ОДНИМ процесом.

    🔴 Без ``--shard`` не лише заради VRAM. ``htr_case_run.py`` іменує файл
    мети за номером шарда (``_htr_meta.part1..N``), тож догін на шардах
    ПЕРЕЗАПИСАВ би мету основного прогону — і знаменник поїхав би тихо.
    Без ``--shard`` він пише в ``_htr_meta.json``, який ``merge_meta`` бере
    базовим шаром: колізії немає за побудовою.
    """
    cmd = [a for a in base if a != "--progress-json"]
    cmd += ["--pages", ",".join(str(i) for i in indices)]
    # Догін іде без `--shard`, отже й без `--claim`: клеймів він не читає, а
    # сироти флоту йому не заважають за побудовою. Чистимо лише для порядку.
    out_dir = next((base[i + 1] for i, a in enumerate(base[:-1]) if a == "--out-dir"), None)
    _clear_claims(Path(out_dir) if out_dir else None)
    log_path = logs_dir / ("catchup%02d.log" % round_no)
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                env=env, cwd="/tmp/htrcase", start_new_session=True)
        return proc.wait()


#: Останнє опубліковане тіло прогресу — його освіжає серцебиття.
_LAST_PROGRESS = {}
#: Підсумки закритих томів черги: `{index, case, complete, n_pages_txt, attempt, error?}`.
#: Їде в кожну публікацію прогресу, щоб наглядач бачив провал тому одразу, а не
#: на заборі (irnbuv1 q23, 14.09.2026: 8 томів із 23 впали мовчки).
_QUEUE_RESULTS = []
_HEARTBEAT_STOP = threading.Event()
#: Presigned PUT серцебиття в сховищі (з параметрів плану); порожній — немає.
_BEAT_URL = [""]
#: Як часто серцебиття їде в сховище, с.
REMOTE_BEAT_SEC = 300
_BOX_STARTED = time.time()


def _beat_to_store(final=False):
    """Серцебиття в сховище: лог раннера, стан, прогрес і `beat.json`.

    Один об'єкт, що перезаписується: без наглядача з нього видно, що бокс
    робив, на чому зупинився і коли востаннє жив — тобто скільки коштував.
    """
    url = _BEAT_URL[0]
    if not url:
        return False
    root = PROGRESS_PATH.parent
    tmp = Path("/tmp/htrcase/_beat.tgz")
    try:
        tmp.parent.mkdir(parents=True, exist_ok=True)
        beat = {"ts": _utc_iso(), "t": time.time(), "started": _BOX_STARTED,
                "final": bool(final),
                "container": os.environ.get("CONTAINER_ID") or os.environ.get("VAST_CONTAINERLABEL") or "",
                "box_pages_done": _BOX_PAGES[0], "box_pages_resumed": _BOX_RESUMED[0],
                "results": list(_QUEUE_RESULTS)}
        with tarfile.open(tmp, "w:gz", compresslevel=6) as tf:
            data = json.dumps(beat, ensure_ascii=False).encode("utf-8")
            info = tarfile.TarInfo("beat.json")
            info.size = len(data)
            info.mtime = int(time.time())
            import io as _io
            tf.addfile(info, _io.BytesIO(data))
            for name in SERVICE_FILES:
                src = root / name
                if src.is_file():
                    tf.add(src, arcname=name)
        rc = subprocess.call(["curl", "-fsS", "--retry", "2",
                              "--max-time", str(_upload_ceiling(tmp.stat().st_size)),
                              "-X", "PUT", "--upload-file", str(tmp), url],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return rc == 0
    except Exception:
        return False
    finally:
        tmp.unlink(missing_ok=True)


def _heartbeat(period=10):
    """Оновлювати мітку часу в `_progress.json`, поки живий процес.

    🔴 Без цього між справами черги настає повна тиша: шарди першої вже
    завершились, кадри другої ще качаються, мету зводимо — і ніхто не пише
    прогрес. Наглядач бачить «20 хвилин без оновлень при живому SSH»,
    оголошує раннер мертвим і **переорендовує бокс посеред успішної
    роботи** (виміряно 2026-08-11: перша справа зроблена повністю, 10 шардів
    rc=0, і саме тоді захід перезапустився).

    Серцебиття належить ПРОЦЕСУ, а не циклу спостереження за шардами: воно
    мусить битись і тоді, коли шардів немає взагалі.
    """
    last_remote = 0.0
    while not _HEARTBEAT_STOP.wait(period):
        if _BEAT_URL[0] and time.time() - last_remote >= REMOTE_BEAT_SEC:
            last_remote = time.time()
            _beat_to_store()
        if not _LAST_PROGRESS:
            continue
        try:
            payload = dict(_LAST_PROGRESS)
            payload["ts"] = _utc_iso()
            # 🔴 Серцебиття доводить, що ЖИВИЙ ПРОЦЕС, а не що йде РОБОТА.
            # Освіжаючи мітку часу, воно вимикало обидва детектори застрягання
            # у наглядача: завислий `curl` без `--max-time` або pip у мертве
            # дзеркало тарифікувались до самої стелі годин, бо «прогрес
            # свіжий». Тому окремо публікуємо мітку РОБОТИ: наглядач міряє вік
            # саме її, а `ts` лишає для «чи живий процес».
            payload["heartbeat"] = True
            payload["work_ts"] = _LAST_WORK_TS[0] or payload.get("ts")
            _write_progress(payload, remember=False)
        except Exception:
            pass


#: Коли востаннє публікувався РЕАЛЬНИЙ поступ (не серцебиття).
#: Порожній до першої публікації — щоб не залежати від порядку склейки
#: раннера з `_common.py` на боксі.
_LAST_WORK_TS = [""]


def _set_phase(phase, **extra):
    """Позначити фазу поза шардами (качання, злиття, наступна справа)."""
    _telemetry_event("phase", phase=phase, **{k: v for k, v in extra.items()
                                              if isinstance(v, (str, int, float))})
    payload = dict(_LAST_PROGRESS)
    payload.update(extra)
    payload["phase"] = phase
    payload["ts"] = _utc_iso()
    _write_progress(payload)


def _write_progress(state, remember=True):
    """Атомарно опублікувати стан. Це і є те, що читає наглядач."""
    if remember:
        # Реальна публікація (не серцебиття) = робота зрушила.
        _LAST_WORK_TS[0] = _utc_iso()
        state.setdefault("work_ts", _LAST_WORK_TS[0])
        _LAST_PROGRESS.clear()
        _LAST_PROGRESS.update(state)
    try:
        PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = PROGRESS_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, PROGRESS_PATH)
    except Exception:
        pass  # прогрес — не привід валити прогін


def _find_model(root, name):
    """Ваги за іменем файла; шлях приймається як є, якщо він абсолютний."""
    cand = Path(name)
    if cand.is_absolute() and cand.is_file():
        return cand
    hits = [p for p in root.rglob(cand.name) if p.is_file()]
    if not hits:
        raise RuntimeError("ваг %r немає під %s" % (cand.name, root))
    return hits[0]


def _gpu_name():
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return "?"


#: Модуль → дистрибутив, з метаданих якого береться версія.
_DIST_OF = {"torch": "torch", "kraken": "kraken", "skimage": "scikit-image",
            "shapely": "shapely", "PIL": "pillow"}


def _versions():
    """Версії рушіїв у підсумку справи.

    🔴 Спершу метадані дистрибутива, потім `__version__`: kraken 7.x атрибута не
    має, і в підсумках стояло «?» — тобто з підсумку не видно, яким kraken
    читано, хоча саме його патчі вирішують результат.
    """
    out = {}
    for mod, dist in _DIST_OF.items():
        try:
            m = __import__(mod)
            out[mod] = _dist_version(dist) or str(getattr(m, "__version__", "?"))
        except Exception as exc:
            out[mod] = "ERR %s" % type(exc).__name__
    try:
        import torch
        out["cuda"] = str(torch.version.cuda or "")
        if torch.cuda.is_available():
            # sm_XY кожної карти: саме архітектура вирішує, чи є в колесі ядра
            # під карту і чи пішов fp16 на тензорні ядра
            out["gpu_arch"] = ",".join("sm_%d%d" % torch.cuda.get_device_capability(i)
                                       for i in range(torch.cuda.device_count()))
    except Exception:
        pass
    return out


#: (шлях, розмір, mtime) → sha256: у черзі підсумок пишеться на кожну справу,
#: а ваги ті самі — сотня МБ Писаря не має хешуватись щоразу.
_SHA_MEMO = {}


def _models_sha256(paths):
    """{ім'я файла: sha256} основної моделі й голосів.

    Ім'я не каже, які ваги читали: `pysar_cyr_v19.pt` перезібраний під тим самим
    іменем — це вже інша модель, і без хешу з підсумку цього не видно.
    """
    import hashlib

    out = {}
    for p in paths:
        if not str(p):
            continue
        p = Path(str(p))
        try:
            st = p.stat()
            key = (str(p), st.st_size, st.st_mtime_ns)
            if key not in _SHA_MEMO:
                h = hashlib.sha256()
                with open(p, "rb") as fh:
                    for block in iter(lambda: fh.read(1 << 20), b""):
                        h.update(block)
                _SHA_MEMO[key] = h.hexdigest()
            out[p.name] = _SHA_MEMO[key]
        except OSError as exc:
            out[p.name] = "ERR %s" % type(exc).__name__
    return out


def _engine_switches(params, runner_path):
    """Що шардам ЗАПИТАНО про прискорення рушія: кожен відомий раннеру патч і fp16.

    Це запит, не підтвердження: `on` — перемикач раннер знає і його не вимикали,
    тобто патч іде за замовчуванням раннера; `default` для fp16 — рішення лишено
    раннеру (він вмикає fp16 там, де є тензорні ядра). Патчі, яких раннер не знає,
    у перелік не потрапляють — порожній перелік означає старий раннер, а не «вимкнено».
    Код самих патчів відбито в `scripts_sha256`: вони їдуть серед скриптів.
    """
    off = {f[len("--no-"):] for f in _engine_patch_flags(params, runner_path)}
    out = {sw[2:]: ("off" if sw[2:] in off else "on")
           for sw in ENGINE_PATCH_SWITCHES if _runner_supports(runner_path, sw)}
    fp16 = _pysar_fp16_flag(params)
    out["pysar-fp16"] = fp16[1] if fp16 else "default"
    return out


def _fingerprint(params, model_path, voice_paths, runner_path):
    """Чим саме прочитано справу — у підсумок обох шляхів (черга й одна справа)."""
    return {
        "versions": _versions(),
        "models_sha256": _models_sha256([model_path, *voice_paths]),
        "engine_switches": _engine_switches(params, runner_path),
    }


#: Що НЕ їде у проміжний чекпоінт.
#:
#: 🔴 Тут був `.lines.json` — «важать сотні КБ і потрібні лише в кінці». Це
#: помилка: після смерті боксу нова оренда бачить сторінку в меті як зроблену
#: й пропускає її, тож рамки для вже зробленої половини справи не породжуються
#: НІКОЛИ. Ворота повноти рахують лише `*.txt` і кажуть «повно», а на ділі для
#: половини справи не працює підсвітка рядка у в'ювері й немає з чого різати
#: кропи для доказ-файлів. Замір: 17 КБ на кадр (не сотні), тобто на справі в
#: 3400 кадрів це ~58 МБ — дешевше за повторний прохід.
CKPT_SKIP_SUFFIXES = ()


def _new_files(src_root, seen):
    """Нові/дорослі файли під src_root. Ключ — розмір, не mtime.

    `_htr_meta.part*.json` переписується цілком і росте, тож розміру досить, щоб
    не ганяти те саме двічі.
    """
    out = []
    if not src_root.is_dir():
        return out
    for src in src_root.rglob("*"):
        if not src.is_file():
            continue
        rel = src.relative_to(src_root).as_posix()
        if rel.endswith(CKPT_SKIP_SUFFIXES) or Path(rel).name.startswith("ckpt_"):
            continue
        # 🧲 Клейми — стан ЦЬОГО флоту (pid-и цієї машини); у чекпоінт їм не
        # можна: на іншому боксі перевірка життя власника збрехала б.
        if "/_claims/" in "/" + rel:
            continue
        try:
            size = src.stat().st_size
        except OSError:
            continue
        if seen.get(rel) == size:
            continue
        out.append((src, rel, size))
    return out


def _mirror(src_root, dst_root, seen):
    """Скопіювати нові файли src→dst ПОФАЙЛОВО. Повертає, скільки скопійовано.

    ‼ Лише для фіналу. На мережевому томі один дрібний файл коштує ~1 секунду
    (замір Beam 2026-08-09: +60 файлів за 62 с), тож проміжний чекпоінт так
    робити НЕ МОЖНА — він з'їдає рівно той час, який мав би рятувати.
    """
    n = 0
    for src, rel, size in _new_files(src_root, seen):
        dst = dst_root / rel
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            seen[rel] = size
            n += 1
        except OSError as exc:
            print("[htr-case] ⚠ чекпоінт %s: %s" % (rel, exc), flush=True)
    return n


def _mirror_archive(src_root, dst_root, seen, index):
    """Інкрементальний чекпоінт ОДНИМ архівом: 1 запис на том замість N.

    Архіви накопичуються (`ckpt_0001.tgz`, `ckpt_0002.tgz`, …) і разом дають повний
    стан: наступний запуск розпаковує їх по порядку, пізніший перекриває раніший.
    """
    fresh = _new_files(src_root, seen)
    if not fresh:
        return 0
    dst_root.mkdir(parents=True, exist_ok=True)
    tmp = Path("/tmp/htrcase/ckpt_%04d.tgz" % index)
    with tarfile.open(tmp, "w:gz", compresslevel=1) as tf:
        for src, rel, _ in fresh:
            tf.add(src, arcname=rel)
    shutil.copy2(tmp, dst_root / tmp.name)
    tmp.unlink(missing_ok=True)
    for _, rel, size in fresh:
        seen[rel] = size
    return len(fresh)


#: Що конвеєр вимагає в контейнері, коли план НЕ несе `engine_requirements`
#: (застосунок до kraken 7.1.1). На Beam/Modal це запікається в образ, а на
#: Vast орендується гола машина з pytorch-образом — там ставить сам раннер.
PIP_DEPS = (
    "kraken==7.0.2",          # пін із KRAKEN_PATCHES.md: патчі б'ють приватні функції
    "timm>=0.9",
    "pytorch-lightning>=2.0",
    "nltk",
    "git+https://github.com/baudm/parseq.git",   # strhub — код PARSeq під ваги Писаря
)


def _engine_pin(reqs, dist):
    """`kraken==7.1.1` у переліку → `7.1.1`; немає точного піна — порожньо."""
    for spec in reqs:
        name, sep, ver = spec.partition("==")
        if sep and name.strip().lower() == dist:
            return ver.split(";")[0].strip()
    return ""


def _ensure_engine_requirements(reqs):
    """Поставити середовище рушіїв ЗА ВЕРСІЯМИ з маніфесту Нишпорки — одним `uv pip`.

    🔴 Не «імпорт пройшов → пропустити»: теплий бокс зі старим kraken
    імпортується так само, і прогін пішов би на неперевіреній версії з тихо
    іншими рядками. `uv pip install` ставить лише те, що не задовольняє піни,
    тож на теплому боксі це секунди, а torch образу (у межах kraken) не чіпає.
    Приймач — версія kraken ПІСЛЯ установки, не код повернення.
    """
    import shutil as _sh

    # uv може лежати поруч з інтерпретатором (/venv/main/bin), а не в PATH
    here = str(Path(sys.executable).parent)
    uv = _sh.which("uv") or _sh.which("uv", path=here)
    if not uv:
        rc = subprocess.call([sys.executable, "-m", "pip", "install", "uv"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        uv = _sh.which("uv") or _sh.which("uv", path=here) or ""
        if rc != 0 or not uv:
            raise RuntimeError("uv не встав на боксі — середовища рушіїв не зібрати")
    print("[htr-case] рушії з маніфесту (%d вимог) …" % len(reqs), flush=True)
    # torch — окремим кроком і з індексу під карту: образ лишається
    # закешованим (зі старим torch), а колесо з PyPI за замовчуванням на Linux
    # — cu130, де немає sm_70 (V100).
    torch_reqs = [r for r in reqs
                  if r.partition("==")[0].strip().lower() in ("torch", "torchvision")]
    tag, rebuild = _torch_index_tag(reqs) if torch_reqs else ("", False)
    if tag:
        # Та сама версія іншої збірки (`2.14.0+cu126` → cu128) для uv вже
        # «задоволена» — без `--reinstall-package` він її не чіпає.
        again = ["--reinstall-package", "torch", "--reinstall-package", "torchvision"] \
            if rebuild else []
        _uv_install(uv, [*torch_reqs, *again, "--index-url", TORCH_INDEX % tag],
                    "/tmp/uv_torch.log", "torch %s %s" % (_engine_pin(reqs, "torch"), tag))
    _uv_install(uv, list(reqs), "/tmp/uv_engine.log", "рушії")
    for dist in ("kraken", "torch", "torchvision"):
        want = _engine_pin(reqs, dist)
        if want:
            have = _dist_version(dist, fresh=True).split("+")[0]
            if have != want:
                raise RuntimeError("%s %s після установки, а план вимагає %s"
                                   % (dist, have, want))
    # Версії збігаються й тоді, коли torchvision зібраний під іншу збірку torch:
    # тоді його C-операції не вантажаться, і падає вже імпорт раннера
    # («operator torchvision::nms does not exist», образ Vast 04.10.2026).
    probe = subprocess.run([sys.executable, "-c", "import torch, torchvision, kraken"],
                           capture_output=True, text=True)
    if probe.returncode != 0:
        raise RuntimeError("середовище рушіїв не імпортується: %s"
                           % ((probe.stderr or "").strip().splitlines() or ["?"])[-1])
    return list(reqs)


def _torch_index_tag(reqs):
    """З якого індексу ставити torch/torchvision і чи перезбирати наявний torch.

    → `(тег, перезбирати)`; порожній тег — окремого кроку не треба.

    - torch не тієї версії → новий torch під карту (`_torch_tag`);
    - torch тієї версії, але не рахує на цій карті (образ cu126 на Blackwell
      sm_120) → та сама версія під карту, з перевстановленням;
    - torch той, а torchvision ні → torchvision під ЗБІРКУ torch, що вже стоїть
      (`2.14.0+cu126` → cu126). Колесо з PyPI зібране під іншу CUDA, і на образі
      Vast із torch cu126 воно ламало імпорт torchvision;
    - torch без локальної позначки (колесо з PyPI) → torchvision теж з PyPI,
      тобто загальним кроком.
    """
    want_torch = _engine_pin(reqs, "torch")
    if not want_torch:
        return "", False
    base, _, local = _dist_version("torch").partition("+")
    if base != want_torch:
        return _torch_tag(want_torch), False
    if not _torch_runs_on_card():
        return _torch_tag(want_torch), True
    want_tv = _engine_pin(reqs, "torchvision")
    if want_tv and _dist_version("torchvision").split("+")[0] != want_tv:
        return local, False
    return "", False


def _torch_runs_on_card():
    """Чи torch рахує на карті — справжнім ядром, а не `is_available()`: той
    каже True і тоді, коли в колесі немає ядер під цю карту."""
    code = "import torch; print(float((torch.ones(4, device='cuda') * 2).sum()))"
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                             text=True, timeout=300)
    except Exception:
        return False
    return out.returncode == 0 and (out.stdout or "").strip() == "8.0"


#: Колеса torch під карту — той самий поділ, що в маніфесті рушіїв Нишпорки:
#: cu128 не несе sm_70 (V100) і старших, тож для карт до 8.9 — cu126.
TORCH_INDEX = "https://download.pytorch.org/whl/%s"

#: 🔴 Індекси-кандидати за compute capability, по черзі — і береться перший,
#: де ПОТРІБНА версія справді є. PyTorch не випускає кожну версію під кожну
#: CUDA: 2.14 вийшов для cu126/cu130/cu132, а стеля cu128 — 2.11, тож бокс на
#: Blackwell (sm_120: RTX 50xx, RTX PRO 6000, B200), де torch образу (cu126)
#: не має ядер, падав на `torch==2.14.0` з cu128 (знайдено 15.10.2026 збіркою
#: Docker `:cuda128`; оренд Blackwell після 04.10 не було). cu126 несе sm_90,
#: тож H100 бере його, а cu130 — запасний для Blackwell, якщо драйвер тягне.
TORCH_TAGS = ((10.0, ("cu128", "cu130")), (9.0, ("cu128", "cu126")), (0.0, ("cu126",)))

#: Найстаріший драйвер Linux під колесо: CUDA 13 — 580, CUDA 12.x — 525.
TORCH_TAG_MIN_DRIVER = {"cu130": 580.0, "cu132": 580.0}


def _gpu_query(field):
    """Поле першої карти з `nvidia-smi`; порожньо — не вдалось."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=%s" % field,
                              "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=60).stdout
        return out.strip().splitlines()[0].strip()
    except Exception:
        return ""


def _index_has(tag, version):
    """Чи є колесо torch `version` в індексі `tag`; не вдалось спитати — так
    (тоді відмову скаже сама установка, як і доти)."""
    import re
    import urllib.request

    try:
        with urllib.request.urlopen(TORCH_INDEX % tag + "/torch/", timeout=30) as r:
            page = r.read().decode("utf-8", errors="replace")
    except Exception:
        return True
    return re.search(r"torch-%s(\+|%%2B)%s-" % (re.escape(version), tag), page) is not None


def _torch_tag(want=""):
    """Тег колеса під першу карту — перший кандидат (`TORCH_TAGS`), де є `want`.

    Жоден не підходить — `RuntimeError` словами: бокс відпадає на установці
    з причиною, а не з «no version of torch» від резолвера.
    """
    try:
        cap = float(_gpu_query("compute_cap"))
    except ValueError:
        return "cu126"
    tags = next(t for floor, t in TORCH_TAGS if cap >= floor)
    try:
        driver = float(".".join(_gpu_query("driver_version").split(".")[:2]))
    except ValueError:
        driver = 0.0
    tried = []
    for tag in tags:
        need = TORCH_TAG_MIN_DRIVER.get(tag, 0.0)
        if driver and driver < need:
            tried.append("%s (драйвер %g < %g)" % (tag, driver, need))
            continue
        if not want or _index_has(tag, want):
            return tag
        tried.append("%s (немає torch %s)" % (tag, want))
    raise RuntimeError("torch %s під карту sm_%g не ставиться: %s"
                       % (want, cap, "; ".join(tried)))


def _dist_version(dist, fresh=False):
    """Версія встановленого пакета; `fresh` — питати новий процес (після установки
    метадані в цьому процесі застарілі)."""
    code = "import importlib.metadata as m; print(m.version(%r))" % dist
    if fresh:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        return (out.stdout or "").strip()
    try:
        import importlib.metadata as m
        return m.version(dist)
    except Exception:
        return ""


#: Тайм-аут читання одного колеса для `uv`, с. Його дефолт — 30 с, а колеса
#: CUDA з download.pytorch.org на частині хостів ідуть по ~5 МБ/с: 04.10.2026
#: на RTX 3090 `nvidia-nvjitlink` обірвався саме на ньому, і torch не став.
UV_HTTP_TIMEOUT = "300"


def _uv_install(uv, args, log, what):
    """Один `uv pip install` у Python раннера; при збої — хвіст лога і виняток."""
    t = time.time()
    env = dict(os.environ)
    env.setdefault("UV_HTTP_TIMEOUT", UV_HTTP_TIMEOUT)
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.call([uv, "pip", "install", "--python", sys.executable, *args],
                             stdout=fh, stderr=subprocess.STDOUT, env=env)
    print("[htr-case] %s: rc=%s за %.0f с" % (what, rc, time.time() - t), flush=True)
    if rc != 0:
        try:
            tail = Path(log).read_text(encoding="utf-8", errors="replace")[-2000:]
        except OSError:
            tail = "(лог недоступний)"
        print("[htr-case] --- хвіст %s ---\n%s" % (log, tail), flush=True)
        raise RuntimeError("%s: uv pip rc=%s" % (what, rc))


def _ensure_deps(params=None):
    """Поставити те, чого бракує — ПО ОДНОМУ пакету за раз (старий шлях).

    Якщо план несе `engine_requirements` (Нишпорка з kraken 7.1.1), ставиться
    рівно воно — `_ensure_engine_requirements`; нижче — шлях планів без них.

    ‼ Одним списком не можна: ``pip install kraken==7.0.2 timm nltk
    pytorch-lightning>=2.0 git+…/parseq`` падає резолвером, бо kraken тягне свій
    ``lightning``, і вимога поруч конфліктує. Кожен пакет ОКРЕМО ставиться чисто
    (перевірено на боксі 2026-08-09: kraken rc=0, timm rc=0, strhub rc=0), а
    разом — rc≠0. Ціна помилки: оренда, доведена до самого прогону, і падіння
    за секунду до роботи.

    ‼ І БЕЗ ``-q``: перший раз причина падіння була невідома саме тому, що вивід
    приглушили. Лог кожного пакета лягає у /tmp, хвіст друкується при помилці.
    """
    reqs = [ln.strip() for ln in str((params or {}).get("engine_requirements") or "")
            .splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if reqs:
        return _ensure_engine_requirements(reqs)
    plan = [("kraken", PIP_DEPS[0]), ("timm", PIP_DEPS[1]),
            ("pytorch_lightning", PIP_DEPS[2]), ("nltk", PIP_DEPS[3]),
            ("strhub", PIP_DEPS[4])]
    installed = []
    for i, (mod, spec) in enumerate(plan):
        try:
            __import__(mod)
            continue
        except Exception:
            pass
        log = "/tmp/pip_%02d.log" % i
        print("[htr-case] pip install %s …" % spec, flush=True)
        t = time.time()
        with open(log, "w", encoding="utf-8") as fh:
            rc = subprocess.call([sys.executable, "-m", "pip", "install", spec],
                                 stdout=fh, stderr=subprocess.STDOUT)
        print("[htr-case] %s: rc=%s за %.0f с" % (spec, rc, time.time() - t), flush=True)
        if rc != 0:
            try:
                tail = Path(log).read_text(encoding="utf-8",
                                           errors="replace")[-2000:]
            except OSError:
                tail = "(лог недоступний)"
            print("[htr-case] --- хвіст %s ---\n%s" % (log, tail), flush=True)
            raise RuntimeError("pip install %s провалився (rc=%s)" % (spec, rc))
        installed.append(spec)
    return installed


#: Службові файли заходу: лог раннера, стан, прогрес. Дрібні, але саме через
#: них забір висів понад 30 хвилин — пофайловим SFTP на КОЖНУ справу черги.
SERVICE_FILES = ("_runner.log", "_status.json", "_progress.json", "_telemetry.jsonl")

#: Підлога стелі часу на одну віддачу, с, і песимістичний темп, МБ/с.
#:
#: 🔴 `curl` без `--max-time` висне НАВІЧНО, і саме це ми вже ловили в
#: наглядача. У раннера це дорожче: віддача чекпоінта стоїть у циклі роботи,
#: тож завислий `curl` спиняє не забір, а ЧИТАННЯ — бокс тарифікується,
#: прогрес не рухається, і зовні це виглядає як «працює».
#:
#: Темп навмисно втричі-вчотирнадцятеро нижчий за виміряний (HTTP до бакета
#: дає одиниці-десятки МБ/с): це стеля АВАРІЇ, а не очікуваний час. Вона
#: мусить ловити мертвий сокет, а не карати повільний, але живий канал.
UPLOAD_MIN_SEC = 120
UPLOAD_MB_PER_SEC = 0.5


def _upload_ceiling(size_bytes):
    """Скільки секунд щонайбільше давати одній віддачі такого розміру."""
    return int(max(UPLOAD_MIN_SEC, (size_bytes or 0) / 1e6 / UPLOAD_MB_PER_SEC))


def _service_to_url(url, case_out, root=None):
    """Службові файли ОДНИМ архівом через той самий presigned PUT.

    🔴 Навіщо. Доти дім забирав їх по SFTP, і на черзі це вироджувалось у
    `listdir` на кожну справу плюс `get` на кожен лог шарда — ~2600 операцій на
    236 справах, понад 30 хвилин оплаченої оренди, після чого фаза забору
    здавалась. Тіло результату при цьому давно лежало в сховищі.

    Тут той самий шлях, що й у чекпоінтів: один tar, один `curl -X PUT`. Дім
    бере його одним GET.

    Best-effort і за побудовою: діагностика не варта того, щоб через неї падала
    справа. Чого немає — того немає; помилку друкуємо й повертаємо 0.
    """
    if not url:
        return 0
    # Той самий корінь, у якому лежить канал прогресу, — другого літерала тут
    # бути не має: розійдуться вони тихо.
    root = root or str(PROGRESS_PATH.parent)
    try:
        tmp = Path("/tmp/htrcase/service.tgz")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        added = 0
        with tarfile.open(tmp, "w:gz", compresslevel=1) as tf:
            for name in SERVICE_FILES:
                src = Path(root) / name
                if src.is_file():
                    tf.add(src, arcname=name)
                    added += 1
            logs = Path(case_out) / "logs" if case_out else None
            if logs and logs.is_dir():
                for log in sorted(logs.glob("*.log")):
                    tf.add(log, arcname="logs/" + log.name)
                    added += 1
        if not added:
            tmp.unlink(missing_ok=True)
            return 0
        size = tmp.stat().st_size
        rc = subprocess.call(
            ["curl", "-fsS", "--retry", "2",
             "--max-time", str(_upload_ceiling(size)),
             "-X", "PUT", "--upload-file", str(tmp), url])
        tmp.unlink(missing_ok=True)
        if rc != 0:
            print("[htr-case] \u26a0 службовий архів не залився (curl rc=%s) \u2014 "
                  "діагностика лишиться на боксі" % rc, flush=True)
            return 0
        print("[htr-case] службовий архів: %d файл(ів), %.1f КБ \u2192 сховище"
              % (added, size / 1024.0), flush=True)
        return added
    except Exception as exc:
        print("[htr-case] \u26a0 службовий архів не склався: %r" % (exc,), flush=True)
        return 0


#: Прохання наглядача «чекпоінт ЗАРАЗ» і відповідь раннера. Наглядач перед
#: забором ставить прапорець одним SSH-викликом і чекає відповіді: текст іде в
#: сховище HTTP-заливкою, а не пофайловим SFTP через океан.
CKPT_NOW = Path("/tmp/htrcase/ckpt_now")
CKPT_DONE = Path("/tmp/htrcase/ckpt_done")
#: Хто відповідає на прохання: pid процесу з живим циклом чекпоінтів.
CKPT_PID = Path("/tmp/htrcase/ckpt.pid")
#: Як часто цикл перевіряє прохання, с.
CKPT_POLL_SEC = 2.0


def _checkpoint_loop(stop, every, push):
    """Раунд чекпоінта кожні `every` с — або одразу, щойно попросив наглядач."""
    try:
        CKPT_PID.parent.mkdir(parents=True, exist_ok=True)
        CKPT_PID.write_text(str(os.getpid()))
    except OSError:
        pass
    last = time.time()
    while not stop.wait(CKPT_POLL_SEC):
        asked = CKPT_NOW.exists()
        if not asked and time.time() - last < every:
            continue
        try:
            push()
        except Exception as exc:
            print("[htr-case] ⚠ чекпоінт упав: %r" % (exc,), flush=True)
        last = time.time()
        if asked:
            CKPT_NOW.unlink(missing_ok=True)
            try:
                CKPT_DONE.write_text(_utc_iso())
            except OSError:
                pass
            print("[htr-case] чекпоінт на прохання наглядача — у сховищі", flush=True)


class _CkptSink:
    """Чекпоінти справи в presigned PUT-слоти — такі, що НЕ вичерпуються.

    🔴🔴 Слоти нумеровані й кінечні, а раунд чекпоінта — кожні `checkpoint_sec`.
    Коли слоти закінчувались, чекпоінти мовчки припинялись до кінця заходу,
    фінальний теж. 23.09.2026 книга ЦДІАК spr-68: план дав 16 слотів на 1 308
    сторінок (одна точка на ~100 сторінок), раннер спалив їх за перші ~32 хв,
    у сховищі лишилось 719 сторінок, решта 589 — лише на диску бокса, який
    знищили. Тому ОСТАННІЙ слот ковзний: presigned PUT на той самий ключ
    перезаписує об'єкт, і кожен раунд після вичерпання перезаливає туди ВСЕ, що
    з'явилось після передостаннього слота. Розпакування по порядку (як і
    раніше) дає повний стан, бо ковзний архів — надмножина свого хвоста.

    Потокобезпечний: у конвеєрі пише і періодичний потік, і закриття справи.
    """

    #: Скільки провалених заливок поспіль означає «точки відновлення немає»
    #: (протухлі посилання, мертвий канал) — це бачить наглядач.
    FAIL_STREAK_STUCK = 3

    def __init__(self, work, urls, start=0, label=""):
        self.work = Path(work)
        self.urls = list(urls or [])
        self.label = label
        self.rounds = int(start or 0)   # зайняті слоти, разом із попередньою орендою
        self.seen = {}
        self.base = None                # `seen` до першого запису в ковзний слот
        self.lock = threading.Lock()
        self.ok = 0
        self.files = 0
        self.last_ok = None
        self.last_sec = None
        self.tail_rewrites = 0
        self.fail_streak = 0
        self.last_tail = False

    def push(self):
        """Один раунд. Повертає, скільки НОВИХ файлів тепер у сховищі (0 — нічого)."""
        with self.lock:
            if not self.urls:
                return 0
            fresh = _new_files(self.work, self.seen)
            if not fresh:
                return 0
            n = len(self.urls)
            if self.rounds + 1 < n:
                index, files = self.rounds + 1, fresh
            else:
                if self.base is None:
                    self.base = dict(self.seen)
                index, files = n, _new_files(self.work, self.base)
            t = time.time()
            ok, size = _put_archive(files, self.urls[index - 1])
            self.last_sec = round(time.time() - t, 1)
            if not ok:
                self.fail_streak += 1
                print("[htr-case] ⚠ чекпоінт %s№%d не залився — файли лишаються в "
                      "позначених, спробуємо наступним раундом"
                      % (self.label + " " if self.label else "", index), flush=True)
                return 0
            self.fail_streak = 0
            for _, rel, sz in files:
                self.seen[rel] = sz
            self.last_tail = index == n and self.rounds >= n
            if self.last_tail:
                self.tail_rewrites += 1
            self.rounds = max(self.rounds, index)
            self.ok += 1
            self.files += len(fresh)
            self.last_ok = _utc_iso()
            print("[htr-case] чекпоінт %s№%d%s → хмара: %d нових, %d у архіві, %.1f МБ за %.1f с"
                  % (self.label + " " if self.label else "", index,
                     " (ковзний)" if self.last_tail else "", len(fresh), len(files),
                     size / 1e6, self.last_sec), flush=True)
            return len(fresh)

    @property
    def stuck(self):
        return self.fail_streak >= self.FAIL_STREAK_STUCK


def _put_archive(files, url):
    """Запакувати `files` і залити одним PUT. (вдалось?, байтів)."""
    import tempfile

    Path("/tmp/htrcase").mkdir(parents=True, exist_ok=True)
    # Ім'я унікальне: у конвеєрі кілька справ пишуть чекпоінти одночасно.
    fd, name = tempfile.mkstemp(prefix="ckpt_", suffix=".tgz", dir="/tmp/htrcase")
    os.close(fd)
    tmp = Path(name)
    try:
        with tarfile.open(tmp, "w:gz", compresslevel=1) as tf:
            for src, rel, _ in files:
                tf.add(src, arcname=rel)
        size = tmp.stat().st_size
        # 🔴 Стеля рахується від РОЗМІРУ: `curl` без `--max-time` на завислому
        # сокеті стоїть навічно.
        rc = subprocess.call(["curl", "-fsS", "--retry", "2",
                              "--max-time", str(_upload_ceiling(size)),
                              "-X", "PUT", "--upload-file", str(tmp), url])
        return rc == 0, size
    except OSError as exc:
        print("[htr-case] ⚠ архів чекпоінта не зібрався: %r" % (exc,), flush=True)
        return False, 0
    finally:
        tmp.unlink(missing_ok=True)


def _ckpt_health(health, sinks):
    """Здоров'я чекпоінтів для наглядача — сумою по справах."""
    sinks = [k for k in sinks if k is not None]
    health["ok"] = sum(k.ok for k in sinks)
    health["files"] = sum(k.files for k in sinks)
    oks = [k.last_ok for k in sinks if k.last_ok]
    health["last_ok"] = max(oks) if oks else None
    health["tail_rewrites"] = sum(k.tail_rewrites for k in sinks)
    health["exhausted"] = any(k.stuck for k in sinks)
    return health


def main(params):
    """Точка входу. Одна справа — або ЧЕРГА справ на одному боксі.

    🔴 Черга тут не оптимізація, а виправлення дурості. Холодний старт коштує
    ~8 хвилин (pip по одному пакету, 105 МБ моделей, завантаження ваг), і на
    семи дрібних справах це майже година оренди, за яку не прочитано жодної
    сторінки. Обходити це сімома паралельними орендами — платити всемеро за
    ту саму ваду. Тому бокс піднімається ОДИН раз, а справи йдуть чергою:
    залежності, моделі й скрипти вже на місці, і кожна наступна коштує лише
    завантаження власних кадрів.
    """
    _BEAT_URL[0] = str((params or {}).get("heartbeat_put_url") or "")
    _PARALLEL_FIRST[0] = bool((params or {}).get("download_parallel"))
    beat = threading.Thread(target=_heartbeat, daemon=True)
    beat.start()
    try:
        return _main_inner(params)
    finally:
        _HEARTBEAT_STOP.set()
        _beat_to_store(final=True)


#: Куди наглядач дописує справи ЖИВОМУ боксу. Формат — JSONL, по справі на
#: рядок, і саме тому JSONL: дописування одного короткого рядка з `O_APPEND`
#: атомарне, тож читач ніколи не побачить половини запису. Спільний JSON-масив
#: довелося б перечитувати-переписувати, і гонка з'явилась би на рівному місці.
APPEND_FILE = "/tmp/htrcase/_append.jsonl"
#: Скільки 404 поспіль у серії resume-посилань означають кінець серії.
#: Три, а не один — запас на транзієнтний 4xx від сховища.
RESUME_MISSES_TO_STOP = 3
#: Як часто теплий бокс перечитує довісок у фазі `idle`, с.
IDLE_POLL_SEC = 10


def _read_appended(seen):
    """Справи, дописані ззовні, поки бокс уже працює.

    🔴 Ідемпотентність за ІМЕНЕМ справи: повторний довісок того самого запису
    (наглядач перезапустився, людина натиснула двічі) не сміє перечитати справу
    вдруге — це прямі гроші за вже зроблене.

    ⚠ Битий рядок пропускається з голосним рядком у лозі, а не валить чергу:
    решта справ уже оплачена, і губити її через одну зіпсовану кому безглуздо.
    """
    path = Path(APPEND_FILE)
    if not path.is_file():
        return []
    try:
        raw_lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        print("[htr-case] ⚠ довісок не прочитався: %r" % (exc,), flush=True)
        return []

    fresh = []
    for raw in raw_lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            case = json.loads(raw)
        except ValueError:
            print("[htr-case] ⚠ довісок: рядок не JSON, пропускаю: %.80s" % raw, flush=True)
            continue
        if not isinstance(case, dict) or not str(case.get("case") or "").strip():
            print("[htr-case] ⚠ довісок: запис без імені справи, пропускаю", flush=True)
            continue
        key = str(case["case"]).strip()
        if key in seen:
            continue
        seen.add(key)
        fresh.append(case)
    if fresh:
        print("[htr-case] 🧊 довісок: +%d справ(и) — %s" % (
            len(fresh), ", ".join(str(c.get("case")) for c in fresh)), flush=True)
    return fresh


#: Підлога швидкості качання: нижче за 1 МБ/с протягом хвилини — обрив і
#: повтор. 🔴 Було 10 КБ/с за 120 с — це не підлога, а її відсутність: архів
#: кадрів на 400 МБ при 20 КБ/с проходив перевірку і качався б годинами.
#: 06.09.2026 (P2, ф.230) друга справа черги простояла на качанні годину.
DOWNLOAD_MIN_BPS = 1048576
#: 🔴 Підлога ПОВТОРНИХ спроб. irnbuv1 q23 (14.09.2026, бокс у Таїланді): маршрут
#: до R2 просідав нижче 1 МБ/с, обидві спроби обривались на `rc=28`, і 8 томів
#: із 23 впали, не прочитавши жодного кадру. Архіви при цьому були 60–130 МБ — на
#: 0.3 МБ/с це кілька хвилин, а сусідні томи тієї ж хвилини качались на 2–9 МБ/с.
#: Перша спроба лишає строгу підлогу (ловить завислий канал), наступні — м'якшу.
DOWNLOAD_RETRY_MIN_BPS = 262144
#: Абсолютна підлога — канал мертвий (~1 Мбіт/с, як `gate.DEAD_NET_MBPS`).
DOWNLOAD_DEAD_BPS = 131072
#: Частка вже виміряної швидкості качання, нижче якої спроба вважається завислою.
#:
#: 🔴 Стала 1 МіБ/с на першій спробі обривала кожен том на боксі з каналом 6
#: Мбіт/с (0.76 МБ/с): `--retry 3` × 60 с — до 4 хв на том, і лише потім м'якша
#: підлога. Підлога від ВИМІРЯНОГО тим самим маршрутом ловить зависання, не
#: караючи повільний, але живий канал.
DOWNLOAD_FLOOR_SHARE = 0.3
DOWNLOAD_TRIES = 3
#: Швидкості успішних качань цього боксу, Б/с.
_DOWNLOAD_SEEN_BPS = []


def _download_floor(attempt):
    """Підлога швидкості для спроби: від виміряного каналу, у межах [мертвий, 1 МіБ/с]."""
    seen = sorted(_DOWNLOAD_SEEN_BPS)
    base = seen[len(seen) // 2] * DOWNLOAD_FLOOR_SHARE if seen else DOWNLOAD_RETRY_MIN_BPS
    if attempt > 1:
        base /= 2
    return int(max(DOWNLOAD_DEAD_BPS, min(DOWNLOAD_MIN_BPS, base)))
DOWNLOAD_RETRY_SLEEP_SEC = 10
DOWNLOAD_HEARTBEAT_SEC = 15


#: Скільки з'єднань відкривати на один архів кадрів, коли один потік не тягне.
#:
#: 🔴🔴 Навіщо взагалі: ОДИН потік до R2 на далекому плечі стає причиною
#: ВІДМОВ, а не просто повільності. Бокс міряє собі 166-424 Мбіт/с, а реальне
#: качання давало 913 МБ за 417 с (2.2 МБ/с ≈ 17.5 Мбіт/с) — удесятеро нижче.
#: 22.09.2026 на цьому впали ДВІ машини поспіль (`spr-1067`: rc=28, далі «бокс
#: завис на качанні архіву»), 14.09 на irnbuv1 q23 так загинуло 8 томів із 23.
#:
#: 🔴🔴 І чому це НЕ вмикається завжди. Заміряно 22.09.2026 на здоровому
#: каналі, чергуючи способи на різних зрізах того самого архіву R2:
#:
#:     1 з'єднання  — 20.07 МБ/с
#:     4 з'єднання  — 14.63 МБ/с
#:     8 з'єднань   — 15.95 МБ/с
#:
#: Там, де один потік уже вибирає канал, дроблення коштує ЧВЕРТЬ швидкості:
#: вісім TLS-рукостискань, вісім підписів і конкуренція за ту саму трубу. Тому
#: паралель не стан за замовчуванням, а РЯТУНОК: качання починається одним
#: потоком і переходить у кілька лише тоді, коли виміряний темп цього заходу
#: виявився поганим (`DOWNLOAD_ESCALATE_BPS`). Здоровий маршрут при цьому
#: працює рівно як раніше.
DOWNLOAD_PARTS = 8
#: Скільки дивитись на один потік, перш ніж судити про його темп.
DOWNLOAD_ESCALATE_SEC = 45
#: Нижче цього темпу один потік визнається безнадійним і решта файла береться
#: кількома з'єднаннями. 4 МБ/с чисто розділяє здоровий маршрут (20+ МБ/с
#: заміряно) і хворий (0.3-2.2 МБ/с, Таїланд).
DOWNLOAD_ESCALATE_BPS = 4 * 2 ** 20
#: Внутрішній код: «один потік безнадійний, качай решту частинами».
_ESCALATE = -3
#: Качати діапазонами з ПЕРШОГО байта, без 45 с одного потоку. Ставить
#: наглядач за пробою цієї машини (`download_parallel`): паралельна проба
#: обігнала однопотокову щонайменше в 1.3 раза. 29.09.2026 один потік давав
#: ~38 Мбіт/с — вище порогу ескалації, тож вона не спрацьовувала ніколи, а
#: томи 4–5 ГБ відсіювались воротами на кожній машині.
_PARALLEL_FIRST = [False]
#: Дрібний архів дробити немає сенсу: накладні на пробу з'їдять виграш.
DOWNLOAD_PARALLEL_MIN_BYTES = 32 * 2 ** 20
#: Найменша частина. Двадцять з'єднань по 3 МБ — це не швидше, а лише 20 шансів
#: обірватись.
DOWNLOAD_MIN_PART_BYTES = 8 * 2 ** 20
#: Запас диска для склейки: частини + готовий файл живуть поруч.
DOWNLOAD_PARALLEL_DISK_FACTOR = 2.2


def _part_paths(local, parts):
    return [local.parent / ("%s.part%02d" % (local.name, i)) for i in range(parts)]


def _drop_parts(paths):
    for p in paths:
        try:
            p.unlink()
        except OSError:
            pass


# 🔴🔴 Привезене переживає обрив. 24.09.2026, RTX 3090 (Мічиган): маршрут до R2
# просів з 26 МБ/с до 0-4 МБ/с, і том spr-102 (5.6 ГБ) шість разів поспіль
# качався З НУЛЯ. Одна з восьми частин падала нижче підлоги — і `_drop_parts`
# стирав усі вісім, зокрема докачані; після цього продовження вимикалось, а
# невдале передзавантаження стирало свій огризок, і звичайне качання того самого
# тому починало знову. ~2.3 ГБ викинуто, ~30 хв оплаченого простою, бокс
# погашено як удвічі дорожчий.
#
# Тепер поруч із файлом лежить реєстр `<ім'я>.dl.json`: повний розмір об'єкта,
# його ETag і розкладка частин. Доки реєстр збігається, частини докачуються з
# того байта, на якому стали. Не збігся (інший об'єкт, інша розкладка) — усе
# стирається, і качання йде з нуля, як раніше.

#: ETag об'єкта з останньої проби діапазону, за шляхом файла.
_OBJECT_TAG = {}


def _ledger_path(local):
    return local.parent / ("%s.dl.json" % local.name)


def _read_ledger(local):
    try:
        return json.loads(_ledger_path(local).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_ledger(local, **fields):
    led = _read_ledger(local) or {}
    led.update(fields)
    try:
        _ledger_path(local).write_text(json.dumps(led), encoding="utf-8")
    except OSError:
        pass


def _file_size(path):
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _parts_bytes(local):
    """Скільки привезено в частинах, що ще не склеєні."""
    return sum(_file_size(p) for p in _part_paths(local, DOWNLOAD_PARTS))


def _have_bytes(local):
    return _file_size(local) + _parts_bytes(local)


def _drop_download(local):
    """Стерти все качання: файл, частини, реєстр."""
    _drop_parts([local, *_part_paths(local, DOWNLOAD_PARTS), _ledger_path(local)])


def _adopt_leftovers(local, total):
    """Привезене попереднім викликом — лишити, якщо це той самий об'єкт.

    Той самий — це той самий повний розмір і той самий непорожній ETag. Усе
    інше (реєстру немає, ETag не прийшов, об'єкт змінився) стирається: чужі
    байти в архіві кадрів — найдорожчий клас помилок.
    """
    leftovers = local.exists() or _parts_bytes(local) > 0 or _ledger_path(local).exists()
    if not leftovers:
        return
    led = _read_ledger(local) or {}
    tag = _OBJECT_TAG.get(str(local), "")
    if total and tag and led.get("total") == total and led.get("etag") == tag:
        have = _have_bytes(local)
        if have > 0 and _file_size(local) < total:
            print("[htr-case] ⏬ %s: продовжую з %.0f МБ, привезених раніше"
                  % (local.name, have / 1e6), flush=True)
            return
    _drop_download(local)


def _ranged_plan(url, local):
    """Повний розмір об'єкта — або 0, якщо дробити на діапазони не можна.

    🔴 Проба робиться ЗАПИТОМ GET із діапазоном `0-0`, а не `HEAD`: підпис
    presigned-посилання R2 прив'язаний до методу, тож `HEAD` на ньому дає 403,
    і сервер, який чудово вміє діапазони, виглядав би як такий, що не вміє.

    🔴 Приймач — саме `Content-Range` у відповіді. Сервер, який діапазон
    ІГНОРУЄ, віддає 200 і все тіло; якби ми повірили йому на слово, кожна з
    восьми частин привезла б увесь архів, а склейка дала б сміття.
    """
    try:
        out = subprocess.run(["curl", "-fsS", "--max-time", "60", "-r", "0-0",
                              "-D", "-", "-o", os.devnull, url],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             timeout=90).stdout.decode("utf-8", "replace")
    except Exception as exc:
        print("[htr-case] ⏬ проба діапазону не вдалась (%r) — качаю одним потоком" % (exc,),
              flush=True)
        return 0
    total = 0
    tag = ""
    for line in out.splitlines():
        low = line.lower()
        if low.startswith("etag:"):
            tag = line.split(":", 1)[1].strip()
        if low.startswith("content-range:") and "/" in line and not total:
            tail = line.rsplit("/", 1)[-1].strip()
            if tail.isdigit():
                total = int(tail)
    _OBJECT_TAG[str(local)] = tag
    if total < DOWNLOAD_PARALLEL_MIN_BYTES:
        return 0
    free = _disk_free_bytes(local.parent)
    if free is not None and free < total * DOWNLOAD_PARALLEL_DISK_FACTOR:
        print("[htr-case] ⏬ на склейку не вистачить диска (%.1f ГБ вільно) — одним потоком"
              % (free / 2 ** 30,), flush=True)
        return 0
    return total


def _stop(proc):
    """Погасити ОДИН curl. Рівно як було до поділу шляхів: `kill` + `wait`.

    🔴 Без `poll()`: однопотокову гілку тести описують мінімальним двійником
    `Popen`, у якого є лише `wait` і `kill`, і це правильно — саме ці два
    виклики вона й робила весь час у продакшені.
    """
    proc.kill()
    try:
        proc.wait(timeout=60)
    except Exception:
        pass


def _kill_all(procs):
    """Погасити флот діапазонних з'єднань (там `Popen` справжній)."""
    for p in procs:
        if p.poll() is None:
            p.kill()
    for p in procs:
        try:
            p.wait(timeout=60)
        except Exception:
            pass


def _watch(procs, sizes_of, name, heartbeat, min_free_bytes, attempt, where):
    """Нагляд за ПАРАЛЕЛЬНИМ качанням: серцебиття, застій, обрив по диску.

    Повертає список кодів повернення або `None` при обриві через диск.

    🔴 Однопотокова гілка свідомо має власний цикл на `proc.wait(timeout=…)`:
    вона працює в продакшені з самого початку, і її форму стережуть тести.
    Тут, де процесів вісім, `poll()` доречний — але тільки тут.
    """
    last = -1
    while any(p.poll() is None for p in procs):
        time.sleep(DOWNLOAD_HEARTBEAT_SEC)
        size = sizes_of()
        if heartbeat:
            _set_phase("downloading", download=name, bytes=size, attempt=attempt,
                       streams=len(procs), stalled=(size == last))
        if min_free_bytes:
            free = _disk_free_bytes(where)
            if free is not None and free < min_free_bytes:
                _kill_all(procs)
                print("[htr-case] ⚠ качання %s обірвано: вільного диска %.1f ГБ"
                      % (name, free / 2 ** 30), flush=True)
                return None
        last = size
    return [p.wait() for p in procs]


def _download_ranged(url, local, name, total, parts, floor, heartbeat, min_free_bytes,
                     attempt, begin=0):
    """Архів кількома з'єднаннями, кожне — свій діапазон байтів.

    ``begin`` — з якого байта качати: те, що один потік уже встиг привезти,
    лишається на диску й дописується, а не качається вдруге.

    Підлога швидкості ділиться на число частин: вимагати мегабайт за секунду
    від КОЖНОГО з восьми з'єднань означало б обривати цілком здорове качання.

    🔴🔴 Обрив частини НЕ стирає інших. Частини тієї самої розкладки (реєстр
    `.dl.json`: `begin` і число частин) живуть між спробами, і кожна докачується
    з байта, на якому стала: curl бере `-r <старт+є>-<кінець>` і дописує в кінець
    файла. Тому в curl тут немає `--retry`: власний повтор curl почав би діапазон
    наново й дописав би ті самі байти вдруге. Повтор робить цикл спроб вище.
    """
    paths = _part_paths(local, parts)
    led = _read_ledger(local) or {}
    if led.get("total") != total or led.get("begin") != begin or led.get("n") != parts:
        _drop_parts(_part_paths(local, DOWNLOAD_PARTS))
        _write_ledger(local, total=total, etag=_OBJECT_TAG.get(str(local), ""),
                      begin=begin, n=parts)
    step = (total - begin) // parts
    procs, spans, sinks = [], [], []
    for i, path in enumerate(paths):
        start = begin + i * step
        end = total - 1 if i == parts - 1 else (start + step - 1)
        span = end - start + 1
        spans.append(span)
        have = _file_size(path)
        if have > span:
            # Довша за свій діапазон — битий стан, лише з нуля.
            _drop_parts([path])
            have = 0
        if have == span:
            continue
        sink = path.open("ab")
        sinks.append(sink)
        procs.append(subprocess.Popen(
            ["curl", "-fsSL", "--max-time", "7200",
             "--speed-limit", str(max(16384, floor // parts)), "--speed-time", "60",
             "-r", "%d-%d" % (start + have, end), url], stdout=sink))

    def _size():
        return sum(_file_size(p) for p in paths)

    try:
        rcs = _watch(procs, _size, name, heartbeat, min_free_bytes, attempt, local.parent)
    finally:
        for sink in sinks:
            sink.close()
    if rcs is None:
        _drop_parts(paths)
        return -2
    bad = [rc for rc in rcs if rc != 0]
    if bad:
        # Частини лишаються: наступна спроба докачає лише те, чого бракує.
        return bad[0]
    # 🔴 Звіряємо ДОВЖИНУ кожної частини. Сервер, що мовчки віддав не той
    # діапазон, інакше склеївся б у файл правильного вигляду й неправильного
    # вмісту — а це найдорожчий клас помилок: tar розпакується, кадри будуть
    # чужі, і знаменник повноти цього не побачить.
    for path, want in zip(paths, spans):
        got = _file_size(path) if path.exists() else -1
        if got != want:
            print("[htr-case] ⚠ частина %s: %s Б замість %d — склейку скасовано"
                  % (path.name, got, want), flush=True)
            _drop_parts(paths)
            return 1
    try:
        with local.open("ab" if begin else "wb") as out:
            for path in paths:
                with path.open("rb") as src:
                    shutil.copyfileobj(src, out, 4 * 2 ** 20)
                path.unlink()
    except OSError as exc:
        print("[htr-case] ⚠ склейка %s не вдалась: %r" % (name, exc), flush=True)
        _drop_download(local)
        return 1
    _write_ledger(local, begin=None, n=None)
    return 0


def _download_stream(url, local, name, floor, heartbeat, min_free_bytes, attempt, total=0):
    """Одне з'єднання — основний шлях; при поганому темпі просить ескалацію.

    🔴 Вирок про темп виноситься за ВИМІРЯНИМ качанням, а не за заявою боксу
    про свій канал: `inet_down` в офері й проба при оренді на маршруті до R2 не
    справджуються (заявлено 166-424 Мбіт/с, фактично 2.2 МБ/с). Привезене до
    вироку не викидається — його дописує `_download_ranged`.

    🔴 Чекання лишилось на `proc.wait(timeout=…)`, а не на `poll()`, хоч у
    паралельній гілці зручніший другий. Це єдиний шлях, який працював у
    продакшені весь час, і `tests/test_stall_between_cases_and_wasted_rents.py`
    стереже саме його форму: один виклик `wait` на такт серцебиття. Перехід на
    `poll()` тут нічого не давав і мовчки міняв кількість тактів.
    """
    proc = subprocess.Popen(["curl", "-fsSL", "--retry", "3", "--max-time", "7200",
                             "--speed-limit", str(floor), "--speed-time", "60",
                             "-o", str(local), url])
    last = -1
    started = time.time()
    while True:
        try:
            rc = proc.wait(timeout=DOWNLOAD_HEARTBEAT_SEC)
            break
        except subprocess.TimeoutExpired:
            size = local.stat().st_size if local.exists() else 0
            if heartbeat:
                _set_phase("downloading", download=name, bytes=size, attempt=attempt,
                           stalled=(size == last))
            elapsed = time.time() - started
            if (total and elapsed >= DOWNLOAD_ESCALATE_SEC
                    and size / max(0.001, elapsed) < DOWNLOAD_ESCALATE_BPS
                    and (total - size) >= DOWNLOAD_PARALLEL_MIN_BYTES):
                _stop(proc)
                return _ESCALATE
            if min_free_bytes:
                free = _disk_free_bytes(local.parent)
                if free is not None and free < min_free_bytes:
                    _stop(proc)
                    print("[htr-case] ⚠ качання %s обірвано: вільного диска %.1f ГБ"
                          % (name, free / 2 ** 30), flush=True)
                    try:
                        local.unlink()
                    except OSError:
                        pass
                    return -2
            last = size
    return rc


def _download_with_heartbeat(url, local, name, tries=DOWNLOAD_TRIES, heartbeat=True,
                             min_free_bytes=0):
    """curl із серцебиттям: доки качається, прогрес публікує фазу
    `downloading` з розміром файла, і наглядач бачить рух, а не тишу.
    `--max-time` лишається стелею на випадок, коли й серцебиття бреше.
    Обрив НЕ скидає привезеного: повтор продовжує з наявного байта діапазонними
    з'єднаннями, а частини, що вже докачались, лишаються (див. `_adopt_leftovers`).
    З нуля качання починається лише тоді, коли діапазонний шлях за весь виклик
    не привіз жодного байта, — тоді винен він, і лишається перевірений один потік.
    rc curl повертається як є.

    Качання ПОЧИНАЄТЬСЯ одним потоком. Якщо за `DOWNLOAD_ESCALATE_SEC` темп
    не дотягнув до `DOWNLOAD_ESCALATE_BPS`, решта файла береться кількома
    з'єднаннями (див. `DOWNLOAD_PARTS`) — а привезене дописується, не
    качається вдруге. Коли сервер не вміє діапазонів або не вистачає диска на
    склейку, лишається один потік, як було.

    Невдале качання лишає привезене на диску разом із реєстром — його підхопить
    наступний виклик для того самого об'єкта (повтор тому в кінці черги, або
    звичайне качання після невдалого передзавантаження).

    ``heartbeat=False`` — фонове передзавантаження: фазу публікує той, хто
    зараз працює (флот попереднього тому), і перебивати її не можна.
    ``min_free_bytes`` — обрив, коли диск спускається нижче: передзавантаження
    не сміє забрати місце в тому, що читається зараз. Тоді rc=-2 без повтору.
    """
    rc = 1
    # Число частин рахується не тут, а в момент ескалації: до неї вже щось
    # привезено, і дробити треба ЗАЛИШОК, а не повний розмір.
    total = _ranged_plan(url, local)
    _adopt_leftovers(local, total)
    if total:
        _write_ledger(local, total=total, etag=_OBJECT_TAG.get(str(local), ""))
    ranged_worked = False     # діапазонний шлях хоч раз привіз байти

    def _ranged(attempt, floor):
        """Докачати решту частинами; (rc, чи привезено бодай щось)."""
        got = _file_size(local)
        left = total - got
        led = _read_ledger(local) or {}
        n = (led["n"] if led.get("begin") == got and led.get("n")
             else max(2, min(DOWNLOAD_PARTS, left // DOWNLOAD_MIN_PART_BYTES)))
        before = _have_bytes(local)
        rc = _download_ranged(url, local, name, total, int(n), floor,
                              heartbeat, min_free_bytes, attempt, begin=got)
        return rc, rc == 0 or _have_bytes(local) > before

    for attempt in range(1, tries + 1):
        floor = _download_floor(attempt)
        t_attempt = time.time()
        resumed = bool(total) and _have_bytes(local) > 0 and _file_size(local) < total
        if resumed:
            print("[htr-case] ⏬ %s: продовжую з %.0f МБ з %.0f МБ"
                  % (name, _have_bytes(local) / 1e6, total / 1e6), flush=True)
            rc, moved = _ranged(attempt, floor)
            ranged_worked = ranged_worked or moved
        else:
            _drop_parts(_part_paths(local, DOWNLOAD_PARTS))
            first = _PARALLEL_FIRST[0] and bool(total)
            rc = _ESCALATE if first else _download_stream(
                url, local, name, floor, heartbeat, min_free_bytes, attempt, total=total)
            if rc == _ESCALATE:
                got = _file_size(local)
                left = total - got
                n = max(2, min(DOWNLOAD_PARTS, left // DOWNLOAD_MIN_PART_BYTES))
                if first:
                    print("[htr-case] ⏬ %s: проба машини за паралель — %.0f МБ одразу "
                          "в %d з'єднань" % (name, left / 1e6, n), flush=True)
                else:
                    print("[htr-case] ⏬ %s: один потік дав %.2f МБ/с — решту (%.0f МБ) "
                          "беру в %d з'єднань"
                          % (name, got / 1e6 / max(0.001, time.time() - t_attempt),
                             left / 1e6, n), flush=True)
                rc, moved = _ranged(attempt, floor)
                ranged_worked = ranged_worked or moved
                if rc not in (0, -2) and not moved:
                    # 🔴 Паралель не привезла НІЧОГО — річ у маршруті, а не в
                    # числі з'єднань. Далі один потік, як до ескалації.
                    print("[htr-case] ⚠ паралельне качання %s не вдалось (rc=%s) — "
                          "далі одним потоком" % (name, rc), flush=True)
                    total = 0
        if rc == -2:
            _drop_download(local)     # диску бракує — привезене не тримаємо
            return -2
        if rc == 0:
            _drop_parts([_ledger_path(local)])
            try:
                size = local.stat().st_size
                if size >= 8 * 2 ** 20:    # малий файл швидкості каналу не показує
                    sec = max(0.001, time.time() - t_attempt)
                    _DOWNLOAD_SEEN_BPS.append(size / sec)
                    print("[htr-case] завантажено %s: %.0f МБ за %.0f с (%.1f МБ/с)"
                          % (name, size / 1e6, sec, size / 1e6 / sec), flush=True)
            except OSError:
                pass
            return 0
        have = _have_bytes(local)
        print("[htr-case] ⚠ качання %s: curl rc=%s (спроба %d/%d, привезено %.0f МБ)"
              % (name, rc, attempt, tries, have / 1e6), flush=True)
        # 🔴🔴 ПРОДОВЖУЄМО, а не качаємо з нуля. `rc=28` означає, що темп упав
        # нижче підлоги на 60 с, — тобто обрив коштує рівно тієї хвилини, а не
        # всього привезеного. 22.09.2026, spr-160: архів 2.25 ГБ на боксі з
        # ВИМІРЯНИМИ 21.6 Мбіт/с (в офері обіцяли 1821) тягнеться 14 хвилин, і
        # кожен повтор з нуля з'їдав їх заново — три спроби по 14 хв оплаченої
        # машини, після чого справа однаково падала.
        #
        # Умова безпеки одна: файл на диску мусить бути ПРЕФІКСОМ об'єкта, а
        # кожна частина — префіксом свого діапазону. Так і є: один потік пише
        # послідовно, частини дописуються в кінець, склейка йде строго по черзі.
        if not resumed and total and have > 0 and _file_size(local) < total \
                and attempt < tries:
            print("[htr-case] ⏬ %s: продовжую з %.0f МБ, лишилось %.0f МБ"
                  % (name, have / 1e6, (total - have) / 1e6), flush=True)
            rc, moved = _ranged(attempt + 1, _download_floor(attempt + 1))
            ranged_worked = ranged_worked or moved
            if rc == -2:
                _drop_download(local)
                return -2
            if rc == 0:
                _drop_parts([_ledger_path(local)])
                print("[htr-case] завантажено %s: %.0f МБ (з продовженням)"
                      % (name, local.stat().st_size / 1e6), flush=True)
                return 0
            print("[htr-case] ⚠ продовження %s не вдалось (rc=%s)" % (name, rc), flush=True)
        if not (total and ranged_worked):
            # Діапазонний шлях за весь виклик не привіз нічого — лишається
            # перевірений: наступна спроба одним потоком і з нуля.
            print("[htr-case] ⏬ %s: наступна спроба з нуля" % name, flush=True)
            _drop_download(local)
        if attempt < tries:
            time.sleep(DOWNLOAD_RETRY_SLEEP_SEC)
    return rc


#: ⏩ Передзавантаження кадрів наступного тому стартує лише за стількох вільних
#: байтів і обривається, коли диск спускається нижче другої межі. Бокси Vast
#: приходять із 15 ГБ, а архів тому — до 2 ГБ плюс стільки ж розпакованого.
PREFETCH_MIN_FREE_BYTES = 4 * 2 ** 30
PREFETCH_ABORT_FREE_BYTES = 2 * 2 ** 30
#: Скільки разів у кінці черги повторювати томи, що впали або лишились неповні.
QUEUE_RETRY_PASSES = 1


def _disk_free_bytes(path="/tmp"):
    """Вільне місце на диску теки (або найближчої наявної вище); None — невідомо."""
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return shutil.disk_usage(str(p)).free
    except OSError:
        return None


def _url_name(url, default="download.tgz"):
    # ‼ Ім'я — БЕЗ query. Presigned URL несе підпис (`?X-Amz-Signature=…`), і
    # взяте цілком воно стає недопустимим іменем файла: curl падає з rc=23
    # (write error), що читається як «мережа», хоча мережа ні до чого.
    return url.split("?", 1)[0].rsplit("/", 1)[-1] or default


class _Prefetch:
    """⏩ Кадри НАСТУПНОГО тому качаються, поки флот читає поточний.

    🔴 Між томами черги бокс стояв на качанні: spr-2462 — 913 МБ за 417 с
    (13.09.2026), а на боксі з каналом 30 Мбіт/с (irnbuv1 q23, 23 томи) качання
    з'їдало помітну частку оренди. Карта й ядра в цей час простоювали.
    """

    def __init__(self, url, local):
        self.url = url
        self.local = Path(local)
        self.name = self.local.name
        self.rc = None
        self.sec = None
        self._thread = None

    def start(self):
        free = _disk_free_bytes(self.local.parent)
        if free is not None and free < PREFETCH_MIN_FREE_BYTES:
            print("[htr-case] ⏩ передзавантаження %s пропущено: вільного диска %.1f ГБ"
                  % (self.name, free / 2 ** 30), flush=True)
            return False
        self.local.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._run, name="prefetch", daemon=True)
        self._thread.start()
        print("[htr-case] ⏩ передзавантажую кадри наступного тому: %s" % self.name, flush=True)
        return True

    def _run(self):
        t = time.time()
        try:
            self.rc = _download_with_heartbeat(self.url, self.local, self.name, heartbeat=False,
                                               min_free_bytes=PREFETCH_ABORT_FREE_BYTES)
        except Exception as exc:
            print("[htr-case] ⚠ передзавантаження %s: %r" % (self.name, exc), flush=True)
            self.rc = -3
        self.sec = time.time() - t

    def take(self, url, resume_to=None):
        """Готовий файл (дочекавшись, якщо ще качається) або None — качати звичайно.

        ``resume_to`` — куди качатиме звичайний шлях. Невдале передзавантаження
        переносить туди привезене разом із частинами й реєстром, і звичайне
        качання продовжує, а не починає з нуля (`_adopt_leftovers` перевірить,
        що це той самий об'єкт).
        """
        if url != self.url or self._thread is None:
            return None
        while self._thread.is_alive():
            size = self.local.stat().st_size if self.local.exists() else 0
            _set_phase("downloading", download=self.name, bytes=size, prefetch=True)
            self._thread.join(timeout=DOWNLOAD_HEARTBEAT_SEC)
        return self.settle(resume_to)

    def settle(self, resume_to=None):
        """Підсумок качання, що вже скінчилось: готовий файл або None."""
        if self.rc == 0 and self.local.is_file():
            return self.local
        print("[htr-case] ⚠ передзавантаження %s не вдалось (rc=%s) — качаю звичайно"
              % (self.name, self.rc), flush=True)
        if resume_to is not None and self.rc != -2 and _ledger_path(self.local).exists():
            dst = Path(resume_to)
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                _drop_download(dst)
                pairs = [(self.local, dst), (_ledger_path(self.local), _ledger_path(dst))]
                pairs += list(zip(_part_paths(self.local, DOWNLOAD_PARTS),
                                  _part_paths(dst, DOWNLOAD_PARTS)))
                for src, to in pairs:
                    if src.exists():
                        shutil.move(str(src), str(to))
                tag = _OBJECT_TAG.get(str(self.local))
                if tag is not None:
                    _OBJECT_TAG[str(dst)] = tag
                return None
            except OSError as exc:
                print("[htr-case] ⚠ привезене передзавантаженням не перенеслось: %r"
                      % (exc,), flush=True)
        _drop_download(self.local)
        return None


class _PrefetchSet:
    """⏩ Усі частини наступного тому — одним потоком, по черзі.

    Том частинами мусить приїхати наперед увесь, як приїздив один архів:
    інакше решту частин бокс качав би вже на старті тому, з флотом у простої.
    """

    def __init__(self, urls, folder):
        self.items = [_Prefetch(u, Path(folder) / _url_name(u)) for u in urls]
        self._thread = None

    def start(self):
        folder = self.items[0].local.parent
        free = _disk_free_bytes(folder)
        if free is not None and free < PREFETCH_MIN_FREE_BYTES:
            print("[htr-case] ⏩ передзавантаження %d частин пропущено: вільного диска "
                  "%.1f ГБ" % (len(self.items), free / 2 ** 30), flush=True)
            return False
        folder.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._run, name="prefetch", daemon=True)
        self._thread.start()
        print("[htr-case] ⏩ передзавантажую кадри наступного тому: %d частин"
              % len(self.items), flush=True)
        return True

    def _run(self):
        for item in self.items:
            item._run()
            if item.rc == -2:
                # Диск під кінець: решту частин том довезе сам, на своєму старті.
                break

    def take(self, url, resume_to=None):
        """Готова частина (дочекавшись своєї черги) або None — качати звичайно."""
        item = next((it for it in self.items if it.url == url), None)
        if item is None or self._thread is None:
            return None
        while self._thread.is_alive() and item.rc is None:
            size = item.local.stat().st_size if item.local.exists() else 0
            _set_phase("downloading", download=item.name, bytes=size, prefetch=True)
            self._thread.join(timeout=DOWNLOAD_HEARTBEAT_SEC)
        if item.rc is None:
            return None
        return item.settle(resume_to)


def _start_prefetch(queue, n, prefetches):
    """Почати качати кадри тому №n (1-based), якщо він є і ще не качається."""
    if n > len(queue) or n in prefetches:
        return
    folder = Path("/tmp/htrcase/prefetch_%02d" % n)
    urls = [url for url, _frames in _frame_parts(queue[n - 1])]
    if not urls:
        return
    pf = _PrefetchSet(urls, folder) if len(urls) > 1 \
        else _Prefetch(urls[0], folder / _url_name(urls[0]))
    if pf.start():
        prefetches[n] = pf


def _adopt_legacy_seg_cache(work):
    """Перенести кеш сегментації зі старих тек у стабільну `SEG_CACHE_ARC`.

    🔴 Чекпоінти й засіви, зроблені до 15.09.2026, несуть кеш у теці з хешу
    шляху `/tmp/htrcase/pages_dl_NN__<хеш>`, а раннер тепер шукає його в
    `case`. Без перенесення такий кеш мовчки не влучає: irnbuv1 q9 (Скриба,
    засів прототипом) сегментував t03, t07, t08 наново, хоча сегментація
    лежала на боксі поруч. Наявний у `case` файл не перезаписується.
    """
    root = Path(work) / "data" / "derived" / "htr_seg"
    target = Path(work) / SEG_CACHE_ARC
    if not root.is_dir():
        return 0
    moved = 0
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.resolve() == target.resolve():
            continue
        for f in sorted(d.glob("*.seg.json.gz")):
            dst = target / f.name
            if dst.exists():
                continue
            target.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), str(dst))
            moved += 1
    return moved


def _drop_case_frames(merged):
    """Прибрати кадри закритого тому: вивід лежить окремо, а диск боксу — 15 ГБ.

    Досі кадри кожного тому лишались у `/tmp/htrcase/pages_dl_NN` до кінця
    черги — на 23 томах це кілька гігабайт, яких бракує передзавантаженню.
    """
    for key in ("_pages_dl", "_pages_unpack", "_prefetch_dir"):
        d = merged.get(key)
        if d:
            shutil.rmtree(str(d), ignore_errors=True)


def _record_result(results, n, res, attempt, retry_pending):
    """Підсумок тому №n — у список черги й у прогрес для наглядача."""
    while len(results) < n:
        results.append({"complete": False})
    results[n - 1] = res
    entry = {"index": n, "case": res.get("case"), "complete": bool(res.get("complete")),
             "n_pages_txt": res.get("n_pages_txt"), "attempt": attempt}
    if not entry["complete"]:
        entry["error"] = str(res.get("error") or "неповна")[:400]
        entry["retry_pending"] = bool(retry_pending)
    for j, old in enumerate(_QUEUE_RESULTS):
        if old.get("index") == n:
            _QUEUE_RESULTS[j] = entry
            break
    else:
        _QUEUE_RESULTS.append(entry)
    # Термінальна фаза публікується через `_set_phase`, який копіює останній
    # прогрес — підсумок останнього тому мусить бути вже в ньому.
    _LAST_PROGRESS["results"] = list(_QUEUE_RESULTS)


def _material_key(model_name, voices, frame_mpx_p95):
    return {"model": str(model_name), "voices": sorted(str(v) for v in voices or []),
            "mpx": float(frame_mpx_p95 or 0)}


def _carried_fleet(memory, material):
    """Що флот попереднього тому може передати цьому — або None.

    Переноситься лише на ту саму модель із тими самими голосами й на кадри,
    близькі за площею: від цього залежить і пам'ять шарда, і коліно карти.
    Невідома площа (0) з будь-якого боку переносу не забороняє — черга йде
    одним планом по одному жанру.
    """
    if not memory or not memory.get("n_stable"):
        return None
    old = memory.get("material") or {}
    if old.get("model") != material["model"] or old.get("voices") != material["voices"]:
        return None
    a, b = float(old.get("mpx") or 0), float(material.get("mpx") or 0)
    if a > 0 and b > 0 and max(a, b) / min(a, b) > FLEET_MEMORY_MPX_RATIO:
        return None
    return memory


def _wait_for_appended(queue, seen, keep_warm_sec, done_count):
    """Фаза `idle`: чекати довісок до `keep_warm_sec` тиші. True = черга виросла.

    Публікує `idle` кожні `IDLE_POLL_SEC` — це і серцебиття для наглядача
    (інакше старий прогрес виглядав би як мертвий раннер), і момент, коли він
    може забрати вже готове, не чекаючи гасіння.
    """
    if keep_warm_sec <= 0:
        return False
    t0 = time.time()
    while time.time() - t0 < keep_warm_sec:
        _set_phase("idle", idle_since_epoch=int(t0),
                   keep_warm_sec=keep_warm_sec,
                   idle_left_sec=int(keep_warm_sec - (time.time() - t0)),
                   case_index=done_count, cases_total=done_count)
        fresh = _read_appended(seen)
        if fresh:
            queue.extend(fresh)
            return True
        time.sleep(IDLE_POLL_SEC)
    print("[htr-case] теплий бокс: тиша %d с — завершую" % keep_warm_sec, flush=True)
    return False


def _verify_scripts(code_dir, expected):
    """sha256 скриптів на боксі; розбіжність з очікуваними — RuntimeError.

    Повертає {ім'я: sha256} усіх `*.py` у теці — це йде в підсумок заходу
    (`summary["scripts_sha256"]`), щоб реєстр знав, ЯКИМ раннером зняте число.
    """
    import hashlib

    actual = {}
    for path in sorted(Path(code_dir).glob("*.py")):
        actual[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    stale = {name: (sha, actual.get(name))
             for name, sha in (expected or {}).items()
             if sha and actual.get(name) != sha}
    if stale:
        lines = ["%s: очікувано %s…, у ассетах %s…" % (n, e[:12], (a or "немає")[:12])
                 for n, (e, a) in sorted(stale.items())]
        raise RuntimeError("застарілі скрипти в ассетах — перепакуй архів: "
                           + "; ".join(lines))
    return actual


def _resume_from_urls(work, resume_urls):
    """Розпакувати в `work` чекпоінти попередніх оренд. (скільки, останній номер).

    Серія чекпоінтів іде без дірок, тож три 404 поспіль — кінець серії.
    """
    got = 0
    last_present = 0  # найбільший номер архіву, який РЕАЛЬНО існує в хмарі
    misses = 0        # 404 поспіль — серія чекпоінтів без дірок, далі порожньо
    # 🔴 Тека — ТУТ, а не в качанні кадрів. 30.09.2026 відновлення стало першим
    # кроком справи, `/tmp/htrcase` на свіжій машині ще не існувало, і curl
    # падав на записі (rc=23) на кожному чекпоінті: пересадка перечитала всі
    # 1186 сторінок spr-8464, хоча в сховищі лежали 457.
    Path("/tmp/htrcase").mkdir(parents=True, exist_ok=True)
    for i, url in enumerate(resume_urls, 1):
        dst = Path("/tmp/htrcase/resume_%04d.tgz" % i)
        rc = subprocess.call(["curl", "-fsSL", "--retry", "2", "--max-time", "1800",
                              "--speed-limit", "10240", "--speed-time", "120",
                              "-o", str(dst), url])
        if rc != 0:
            # rc=22 — HTTP 4xx, тобто «такого чекпоінта ще немає». Це НОРМА:
            # посилання нарізаються з запасом на всі можливі раунди, і на
            # першому запуску не існує жодного. Шуміти тут означало б виводити
            # шість десятків «помилок» на здоровому старті.
            if rc != 22:
                print("[htr-case] ⚠ resume-архів №%d не завантажився (rc=%s)" % (i, rc),
                      flush=True)
                continue
            # 🔴 Серія чекпоінтів іде без дірок (порожній раунд слот не палить),
            # тож три 404 поспіль означають «далі нічого немає». Доти цикл
            # проходив УСІ посилання: `max_hours=8` = 392 curl по ~0.5 с на
            # КОЖНУ справу черги — `startup_sec` 232 с на другій справі, де
            # pip і ассети вже пропущено (захід live2, 04.09.2026).
            misses += 1
            # Серія починається з №1: його немає — немає й решти. Три проби
            # на кожну свіжу справу коштували секунди на кожному двосторінковому
            # номері газети (1 606 номерів, 16.10.2026).
            if misses >= RESUME_MISSES_TO_STOP or (i == 1 and not last_present):
                print("[htr-case] resume: спинився на №%d — %d порожніх поспіль"
                      % (i, misses), flush=True)
                break
            continue
        misses = 0
        last_present = i
        try:
            with tarfile.open(dst) as tf:
                tf.extractall(work)
            got += 1
        except Exception as exc:
            print("[htr-case] ⚠ resume-архів №%d биті дані: %r" % (i, exc), flush=True)
        dst.unlink(missing_ok=True)
    if resume_urls:
        print("[htr-case] з хмари підхоплено %d/%d архів(ів) стану"
              % (got, len(resume_urls)), flush=True)
    return got, last_present


# ── 🚂 конвеєр черги ─────────────────────────────────────────────────────────
# 🔴🔴 Навіщо. Черга читалась справа за справою, і кожна справа платила свій
# повний цикл: чекати кадри, розпакувати, запитати старі чекпоінти, підняти
# шарди (моделі — 7 с на кожен), дочитати хвіст, по черзі залити чекпоінт,
# підсумок і службовий архів. 23.09.2026, 194 справи по ~15 сторінок: справа
# займала ~41 с, з яких читання — ~12. Тобто навіть найкраща машина ринку
# давала на такій черзі ~2 000 стор/год.
#
# Тут шарди стартують ОДИН раз і йдуть по файлу черги (`htr_case_run.py
# --queue`), підготовка наступних справ і закриття попередніх ідуть поруч із
# читанням, а не між справами. Великі справи й повтори неповних лишаються
# звичайному шляху: там накладні розмазані по сотнях сторінок, а догін і
# регулятор на справу вже вивірені.

#: Справи, більші за це, йдуть звичайним шляхом (див. вище).
PIPELINE_MAX_PAGES = 400
#: Запас НЕПРОЧИТАНИХ сторінок, який підготовка тримає перед шардами: не менше
#: `PIPELINE_BUFFER_MIN` і по `PIPELINE_BUFFER_PER_SHARD` на живий шард.
#: 🔴 Доти вікно міряло кількість НЕЗАКРИТИХ справ (4). Одна повільна сторінка
#: чи шард, що вантажить модель, не давали закрити голову черги, вікно
#: заповнювалось, і решта флоту стояла: приймач 23.09.2026 — дві паузи, 18 хв і
#: 3 хв, із 47 хв заходу (темп 3 658 замість 7–8.7 тис. між паузами).
PIPELINE_BUFFER_MIN = 60
PIPELINE_BUFFER_PER_SHARD = 12
#: Запобіжник диска: більше стільки розпакованих справ одночасно не буває.
PIPELINE_OPEN_MAX = 32
#: Скільки архівів кадрів качати одночасно: на далекому боксі один потік
#: бере 1–1.8 МБ/с (Корея, 23.09.2026) — довше, ніж справа читається.
PIPELINE_DL_WORKERS = 3
QUEUE_DIR = Path("/tmp/htrcase/queue")


def _pipeline_supported(code):
    """Раннер в ассетах уміє чергу — інакше справи їдуть звичайним шляхом."""
    return _runner_supports(Path(code) / "htr_case_run.py", "--queue")


#: 🖨 Рушій друку (`engine=paddle_vl`): PaddleOCR-VL через vLLM-сервер. Живе
#: ЛИШЕ на машині — у Нишпорці локального друку немає (Paddle з vLLM важать
#: гігабайти й хочуть карту на 20+ ГБ). Середовище окреме від kraken: vLLM
#: тягне torch 2.8, а рукописний рушій стоїть на torch образу.
ENGINE_PRINT = "paddle_vl"
PRINT_WORKER = "print_vl_worker.py"
PRINT_MODEL = "PaddleOCR-VL-1.6-0.9B"
PRINT_VENV = Path("/opt/pvl")
PRINT_PORT = 8118
PRINT_INDEX = "https://www.paddlepaddle.org.cn/packages/stable/cu126/"
#: Піни, на яких зібрано й заміряно 12.10.2026 (RTX 3090, драйвер 12.7):
#: `paddlex[genai-vllm-server]` тягне vllm 0.10.2 і torch 2.8.0, а плагін
#: vLLM у paddlex вимагає ще xformers і flash-attn. flash-attn — готовим
#: колесом: з джерела він не збирається без nvcc, якого в runtime-образі немає.
#:
#: 🔴 ТРИ кроки, а не один. Paddle 3.3.1 (cu126) пінить бібліотеки CUDA 12.6
#: (`nvidia-cuda-nvrtc-cu12==12.6.77`), torch 2.8 — 12.8 (`==12.8.93`), і
#: спільне розв'язання каже «unsatisfiable» (живий захід 12.10.2026). Заміряне
#: середовище ставилось почергово: Paddle, потім PaddleOCR, потім плагін vLLM,
#: який підтягнув новіші бібліотеки CUDA, — і Paddle на них працює.
PRINT_STAGES = (
    ("Paddle", ("paddlepaddle-gpu==3.3.1",), True),
    ("PaddleOCR", ("paddleocr[doc-parser]==3.7.0",), False),
    ("vLLM для PaddleOCR-VL", (
        "paddlex[genai-vllm-server]>=3.7.0,<3.8.0",
        "xformers==0.0.32.post1",
        "flash-attn @ https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/"
        "flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl",
    ), False),
)
PRINT_REQUIREMENTS = tuple(r for _, reqs, _ in PRINT_STAGES for r in reqs)
#: Без gcc triton у vLLM не збирає свої ядра («Failed to find C compiler»),
#: без libgomp не вантажиться paddle, без libgl — opencv.
PRINT_APT = ("gcc", "libgomp1", "libgl1", "libglib2.0-0")
#: Скільки чекати відповіді сервера: модель качається й компілюється.
PRINT_SERVER_WAIT_SEC = 1500
#: Як часто писати в лог під час сетапу. Наглядач гасить бокс, лог якого не
#: росте `setup_stall_sec` (15 хв), а uv і vLLM мовчать довше.
PRINT_BEAT_SEC = 60
_PRINT_ENV = {}


def _is_print(params):
    return str((params or {}).get("engine") or "") == ENGINE_PRINT


def _run_logged(cmd, log, what, env=None, timeout=3600):
    """Команда з виводом у свій лог і рядком у лог раннера щохвилини."""
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
        while proc.poll() is None:
            time.sleep(5)
            if time.time() - t0 > timeout:
                proc.kill()
                break
            if int(time.time() - t0) % PRINT_BEAT_SEC < 5:
                print("[htr-case] 🖨 %s: %.0f с" % (what, time.time() - t0), flush=True)
    rc = proc.returncode
    print("[htr-case] 🖨 %s: rc=%s за %.0f с" % (what, rc, time.time() - t0), flush=True)
    _telemetry_event("step", what=what, rc=rc, t0=round(t0, 2), sec=round(time.time() - t0, 1))
    if rc != 0:
        try:
            tail = Path(log).read_text(encoding="utf-8", errors="replace")[-2000:]
        except OSError:
            tail = "(лог недоступний)"
        print("[htr-case] --- хвіст %s ---\n%s" % (log, tail), flush=True)
        raise RuntimeError("%s: rc=%s" % (what, rc))


def _print_server_alive(url):
    try:
        import urllib.request
        with urllib.request.urlopen(url.rstrip("/") + "/models", timeout=10) as r:
            return r.status == 200
    except Exception:
        return False


def _ensure_print_env(params):
    """Середовище друку й vLLM-сервер — раз на бокс. (python, адреса сервера).

    На теплому боксі (довісок черги) усе вже стоїть: venv із позначкою пінів і
    живий сервер пропускаються.
    """
    if _PRINT_ENV.get("python") and _print_server_alive(_PRINT_ENV["server"]):
        return _PRINT_ENV["python"], _PRINT_ENV["server"]
    import shutil as _sh

    Path("/tmp/htrcase").mkdir(parents=True, exist_ok=True)
    _set_phase("starting", setup="print-env")
    env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
    _run_logged(["bash", "-lc", "apt-get update -qq && apt-get install -y -qq %s"
                 % " ".join(PRINT_APT)], "/tmp/htrcase/print_apt.log", "apt для друку",
                env=env, timeout=900)
    here = str(Path(sys.executable).parent)
    uv = _sh.which("uv") or _sh.which("uv", path=here)
    if not uv:
        _run_logged([sys.executable, "-m", "pip", "install", "uv"],
                    "/tmp/htrcase/print_uv.log", "uv", timeout=600)
        uv = _sh.which("uv") or _sh.which("uv", path=here) or ""
    if not uv:
        raise RuntimeError("uv не встав на боксі — середовища друку не зібрати")
    py = PRINT_VENV / "bin" / "python"
    stamp = PRINT_VENV / ".pins"
    pins = "\n".join(PRINT_REQUIREMENTS)
    if not (py.exists() and stamp.exists() and stamp.read_text(encoding="utf-8") == pins):
        if not py.exists():
            _run_logged([uv, "venv", str(PRINT_VENV), "--python", "3.11", "--seed"],
                        "/tmp/htrcase/print_venv.log", "venv друку", timeout=900)
        for k, (what, reqs, paddle_index) in enumerate(PRINT_STAGES, 1):
            extra = (["--extra-index-url", PRINT_INDEX, "--index-strategy", "unsafe-best-match"]
                     if paddle_index else [])
            # `--no-cache`: інакше кожне колесо лежить на диску двічі (кеш uv і
            # venv), а torch з бібліотеками CUDA — це гігабайти.
            _run_logged([uv, "pip", "install", "--no-cache", "--python", str(py), *extra, *reqs],
                        "/tmp/htrcase/print_pip_%d.log" % k, "пакети друку: %s" % what,
                        timeout=2400)
        stamp.write_text(pins, encoding="utf-8")
    _run_logged([str(py), "-c",
                 "import paddle, paddleocr, vllm, flash_attn; "
                 "from paddlex.utils.deps import is_genai_engine_plugin_available as f; "
                 "assert f('vllm-server'), 'плагін vLLM у paddlex недоступний'"],
                "/tmp/htrcase/print_check.log", "перевірка середовища друку", timeout=600)
    url = "http://127.0.0.1:%d/v1" % PRINT_PORT
    if not _print_server_alive(url):
        server = PRINT_VENV / "bin" / "paddlex_genai_server"
        # лог живе, поки живе сервер (Popen пише в нього весь захід)
        log = open("/tmp/htrcase/print_server.log", "a", encoding="utf-8")  # noqa: SIM115
        cmd = [str(server), "--model_name", PRINT_MODEL, "--backend", "vllm",
               "--port", str(PRINT_PORT)]
        opts = str(params.get("vl_server_opts") or "").strip()
        if opts:
            # 🎛 Опції vLLM поверх типових paddlex (`gpu-memory-utilization`,
            # `max-num-seqs`…): JSON — це й YAML, який читає `--backend_config`.
            json.loads(opts)
            cfg = Path("/tmp/htrcase/vl_server.yaml")
            cfg.write_text(opts, encoding="utf-8")
            cmd += ["--backend_config", str(cfg)]
            print("[htr-case] 🖨 опції vLLM: %s" % opts, flush=True)
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ))
        t0 = time.time()
        while not _print_server_alive(url):
            if proc.poll() is not None:
                tail = Path("/tmp/htrcase/print_server.log").read_text(
                    encoding="utf-8", errors="replace")[-2000:]
                print("[htr-case] --- хвіст print_server.log ---\n%s" % tail, flush=True)
                raise RuntimeError("vLLM-сервер друку вийшов rc=%s" % proc.returncode)
            if time.time() - t0 > PRINT_SERVER_WAIT_SEC:
                proc.kill()
                raise RuntimeError("vLLM-сервер друку не відповів за %d с"
                                   % PRINT_SERVER_WAIT_SEC)
            time.sleep(5)
            if int(time.time() - t0) % PRINT_BEAT_SEC < 5:
                print("[htr-case] 🖨 vLLM-сервер піднімається: %.0f с" % (time.time() - t0),
                      flush=True)
        print("[htr-case] 🖨 vLLM-сервер друку живий за %.0f с" % (time.time() - t0),
              flush=True)
        _telemetry_event("vl_server_up", sec=round(time.time() - t0, 1))
    _PRINT_ENV.update(python=str(py), server=url)
    return str(py), url


def _stage_print(params):
    """Ассети друку: середовище, сервер і робітник (він їде всередині job.py)."""
    _ensure_print_env(params)
    code = Path("/tmp/htrcase/print")
    code.mkdir(parents=True, exist_ok=True)
    src = str(params.get("_print_worker_src") or "")
    if not src:
        raise RuntimeError("план друку без робітника (_print_worker_src) — gpuhire застарий?")
    (code / PRINT_WORKER).write_text(src, encoding="utf-8")
    return code, Path(str(params.get("model") or PRINT_MODEL)), [], {}


def _stage_assets(params):
    """Ассети, скрипти й моделі — ОДИН раз на чергу. (code, модель, голоси, sha)."""
    if _is_print(params):
        return _stage_print(params)
    _ensure_deps(params)
    url = str(params.get("assets_url") or "")
    if url:
        KAGGLE_INPUT.mkdir(parents=True, exist_ok=True)
        name = _url_name(url)
        local = Path("/tmp/htrcase") / name
        local.parent.mkdir(parents=True, exist_ok=True)
        t = time.time()
        rc = _download_with_heartbeat(url, local, name)
        if rc != 0:
            raise RuntimeError("curl %s провалився (rc=%s)" % (name, rc))
        size = local.stat().st_size
        print("[htr-case] завантажено %s: %.0f МБ за %.0f с"
              % (name, size / 1e6, time.time() - t), flush=True)
        with tarfile.open(local) as tf:
            tf.extractall(KAGGLE_INPUT)
        local.unlink(missing_ok=True)
    models_root = _slug_dir(str(params.get("models_slug") or "models"))
    scripts_root = _slug_dir(str(params.get("scripts_slug") or "scripts"))
    code = Path("/tmp/htrcase/scripts")
    code.mkdir(parents=True, exist_ok=True)
    for src in scripts_root.rglob("*.py"):
        shutil.copy2(src, code / src.name)
    sha = _verify_scripts(code, params.get("scripts_sha256") or {})
    missing = [n for n in NEEDED_SCRIPTS if not (code / n).is_file()]
    if missing:
        raise RuntimeError("у ассетах бракує скриптів: %s" % missing)
    model_path = _find_model(models_root, str(params.get("model") or "pysar_cyr_v17.pt"))
    voices = [v.strip() for v in str(params.get("voices") or "").split(",") if v.strip()]
    voice_paths = [str(_find_model(models_root, v)) for v in voices]
    return code, model_path, voice_paths, sha


def _prepare_case(i, case, params, local):
    """Справа №i готова для шардів: кадри розпаковано, стан відновлено."""
    name = str(case.get("case") or "case%d" % i)
    work = KAGGLE_WORKING / _case_slug(name)
    out_dir = work / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    (work / "logs").mkdir(parents=True, exist_ok=True)
    pages_root = Path("/tmp/htrcase/pq_%03d" % i)
    shutil.rmtree(pages_root, ignore_errors=True)
    pages_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(local) as tf:
        tf.extractall(pages_root)
    Path(local).unlink(missing_ok=True)
    for tb in [p for p in sorted(pages_root.rglob("*"))
               if p.suffix.lower() in (".tgz", ".tar") or p.name.lower().endswith(".tar.gz")]:
        with tarfile.open(tb) as tf:
            tf.extractall(pages_root)
        tb.unlink(missing_ok=True)
    expected = [p.stem for p in _script_pages(pages_root)]
    limit = int(params.get("limit") or 0)
    if limit:
        expected = expected[:limit]
    if not expected:
        raise RuntimeError("під %s немає кадрів" % pages_root)
    _, last_present = _resume_from_urls(work, list(case.get("resume_urls") or []))
    if params.get("seg_cache"):
        _adopt_legacy_seg_cache(work)
    return {
        "i": i, "case": name, "work": work, "out_dir": out_dir,
        "pages_root": pages_root, "expected": expected,
        "resumed": len(list(out_dir.glob("*.txt"))),
        "sink": _CkptSink(work, case.get("ckpt_urls") or [], last_present, label=name),
        "service_put_url": case.get("service_put_url"),
        "case_key": str(case.get("case_key") or ""),
        "t_ready": time.time(),
    }


def _queue_append(qfile, entry):
    """Дописати рядок у файл черги ОДНИМ записом (шарди читають його на ходу)."""
    with open(qfile, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _case_left_by_all(fleet, i):
    """Кожен живий шард, що вже йде чергою, вийшов зі справи №i (мета дописана).

    Шард, який ще вантажить модель (жодної події черги), справ не тримає: він
    пройде чергу з початку, а закриті справи пропустить. Доти піднятий на
    місце мертвого шард тримав відкритою ВСЮ чергу, поки не завантажиться, —
    18 хв простою флоту на приймачі 23.09.2026, коли 12 нових шардів умирали
    на старті й піднімались знову.

    🔴 Але справу мусить спершу хтось ПРОЙТИ: на старті заходу жоден шард ще не
    в черзі, і без цієї умови закрились би всі підготовлені справи до першої
    сторінки.
    """
    if i not in (fleet.get("qi_left") or {}):
        return False
    for st in fleet["shards"].values():
        if st.get("rc") is not None or not st.get("queue_seen"):
            continue
        if int(st.get("qi_done") or 0) < i:
            return False
    return True


def _live_claims(out_dir):
    """Сторінки справи без тексту, які зараз тримають ЖИВІ процеси.

    Клейм лишається й після прочитання (як у Нишпорці: `claimed_by_others`),
    тож рахується лише той, чия сторінка ще без `.txt`.
    """
    d = Path(out_dir) / "_claims"
    if not d.is_dir():
        return 0
    n = 0
    for c in d.glob("*.claim"):
        if (Path(out_dir) / (c.name[:-len(".claim")] + ".txt")).exists():
            continue
        try:
            pid = int(c.read_text().split()[0])
            os.kill(pid, 0)
        except (ValueError, IndexError, ProcessLookupError, PermissionError, OSError):
            continue
        n += 1
    return n


def _pending_pages(ctx, fleet):
    """Непрочитані сторінки відкритої справи (для запасу підготовки)."""
    done = int((fleet.get("qi_pages") or {}).get(ctx["i"], 0))
    return max(0, len(ctx["expected"]) - int(ctx.get("resumed") or 0) - done)


def _finalize_case(ctx, fleet, params, scripts_sha):
    """Закрити справу: фінальний чекпоінт, підсумок, службовий архів, прибирання."""
    work, out_dir = ctx["work"], ctx["out_dir"]
    # Один фінальний чекпоінт — ПІСЛЯ підсумку (нижче): він везе і тексти, і
    # підсумок. Ще один PUT перед підсумком був зайвим обміном на справу.
    missing = _missing_pages(out_dir, ctx["expected"])
    meta_pages = {}
    for part in [out_dir / "_htr_meta.json", *sorted(out_dir.glob("_htr_meta.part*.json"))]:
        try:
            meta_pages.update(json.loads(part.read_text(encoding="utf-8")).get("pages", {}))
        except Exception:
            pass
    lines = sorted(v.get("lines") for v in meta_pages.values()
                   if isinstance(v, dict) and isinstance(v.get("lines"), int))
    done_now = max(0, len(list(out_dir.glob("*.txt"))) - int(ctx.get("resumed") or 0))
    summary = {
        "case": ctx["case"],
        "pipeline": True,
        "n_pages_input": len(ctx["expected"]),
        "n_pages_expected": len(ctx["expected"]),
        "n_pages_total": len(meta_pages),
        "n_pages_txt": len(list(out_dir.glob("*.txt"))),
        "n_pages_this_run": done_now,
        "resumed_pages": int(ctx.get("resumed") or 0),
        "missing_pages": missing,
        "quarantined_pages": sorted(_quarantined_stems(out_dir)),
        "complete": not missing,
        "failed_shards": [],
        "model": Path(str(params.get("_model_path") or params.get("model") or "")).name,
        "voices": [Path(v).name for v in params.get("_voice_paths") or []],
        "lines_per_page_median": lines[len(lines) // 2] if lines else None,
        "oom_events": fleet.get("oom_events", 0),
        "oom_events_total": fleet.get("oom_events_total", 0),
        "scripts_sha256": scripts_sha,
        **_fingerprint(params, params.get("_model_path") or "",
                       params.get("_voice_paths") or [], params.get("_runner_path") or ""),
        "wall_sec": round(time.time() - ctx["t_ready"], 1),
        "gpu": _gpu_name(),
        "finished": _utc_iso(),
    }
    (work / "htr_case_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    ctx["sink"].push()
    _service_to_url(ctx.get("service_put_url"), work)
    shutil.rmtree(str(ctx["pages_root"]), ignore_errors=True)
    print("[htr-case] 🚂 справа %d %s закрита: %d/%d текстів%s"
          % (ctx["i"], ctx["case"], summary["n_pages_txt"], len(ctx["expected"]),
             "" if summary["complete"] else " — неповна, піде в повтор"), flush=True)
    return summary


def _run_pipeline(params, cases, results, retry_pending, numbers=None, attempt=1):
    """Прогнати `cases` конвеєром. Повертає множину номерів (1-based), закритих тут.

    Номер справи — її місце в `cases`. У результатах для наглядача вона стоїть
    під своїм номером ЧЕРГИ: `numbers[i - 1]` (повтор друку жене конвеєром лише
    неповні справи, і їхні номери в черзі інші).
    """
    from concurrent.futures import ThreadPoolExecutor

    numbers = list(numbers or range(1, len(cases) + 1))

    def record(i, summary):
        _record_result(results, numbers[i - 1], summary, attempt, retry_pending)

    code, model_path, voice_paths, scripts_sha = _stage_assets(params)
    printing = _is_print(params)
    if not printing and not _pipeline_supported(code):
        print("[htr-case] 🚂 раннер в ассетах не знає --queue — справи підуть по одній",
              flush=True)
        return set()
    params = dict(params)
    params["_model_path"] = str(model_path)
    params["_voice_paths"] = voice_paths
    params["_runner_path"] = str(code / (PRINT_WORKER if printing else "htr_case_run.py"))
    shutil.rmtree(QUEUE_DIR, ignore_errors=True)
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    (QUEUE_DIR / "logs").mkdir(parents=True, exist_ok=True)
    qfile = QUEUE_DIR / "queue.jsonl"
    qfile.write_text("", encoding="utf-8")

    seg_cache = bool(params.get("seg_cache"))
    base = [
        sys.executable, str(code / "htr_case_run.py"),
        "--queue", str(qfile),
        "--model", str(model_path),
        "--device", "cuda:0",
        "--script", str(params.get("script") or "cyrillic"),
        "--enhance", str(params.get("enhance") or "auto"),
        "--progress-json",
    ]
    base += _pp_line_lift_args(model_path, code / "htr_case_run.py")
    if voice_paths:
        base += ["--models", ",".join(voice_paths)]
    if int(params.get("limit") or 0):
        base += ["--limit", str(int(params["limit"]))]
    if int(params.get("batch") or 0):
        base += ["--batch", str(int(params["batch"]))]
    if int(params.get("voice_batch") or 0) > 1:
        base += ["--voice-batch", str(int(params["voice_batch"]))]
    if not seg_cache:
        base += ["--no-seg-cache"]
    if params.get("max_endpoints"):
        base += ["--max-endpoints", str(int(params["max_endpoints"]))]
    if params.get("seg_height"):
        base += ["--seg-height", str(int(params["seg_height"]))]
    if params.get("ceiling_retry") is not None:
        base += ["--ceiling-retry", str(int(params["ceiling_retry"]))]
    base += _pysar_fp16_flag(params)
    base += _seg_max_mpx_flag(params, code / "htr_case_run.py")
    base += _engine_patch_flags(params, code / "htr_case_run.py")
    base += _form_cells_flag(params, code / "htr_case_run.py")
    base += _whole_line_flag(params, code / "htr_case_run.py")
    if params.get("orient_check"):
        base += ["--orient-check"]
    if params.get("no_gpu_sato"):
        base += ["--no-gpu-sato"]
    # 🔴 Лок карти в конвеєрі — ЗАВЖДИ один на чергу. Без нього раннер виводить
    # лок сам у теці виходу СПРАВИ, тож шарди, що читали різні справи черги
    # (перехід між справами, сегментатори наперед), мали різні локи, і піки
    # сегментації складались (05.10.2026, 1×V100: OOM на сьомому шарді).
    # Безумовно, а не за `gpu_lock` job'а (там типово False): лок раннер ставить
    # однаково, від ручки залежало лише те, СПІЛЬНИЙ він чи посправний.
    base += ["--gpu-lock", "/tmp/htrcase/gpu.lock"]

    n_gpus = max(1, len(_free_vram_per_card()))
    reg_cores = float(params.get("cores_per_shard") or 0) or REG_CORES_PER_SHARD
    cores_cap = max(1, int(_usable_cores() // reg_cores))
    shards_max = max(1, min(MAX_SHARDS, int(params.get("shards_max") or params.get("shards")
                                            or _auto_shards(1.5))))
    start_gb = float(params.get("vram_gb_per_shard") or 0) or REG_START_GB
    shards = max(1, min(shards_max, _auto_shards(start_gb),
                        REG_START_PER_CARD_MAX * n_gpus, cores_cap))
    threads = int(params.get("threads_per_shard") or 0) or max(
        1, min(8, _usable_cores() // max(shards, shards_max)))
    if printing:
        # 🖨 Шард один — робітник друку в середовищі Paddle; паралелить сам
        # vLLM (блоки сторінки йдуть на сервер разом). Команда інша цілком:
        # прапорці рукописного рушія робітнику не потрібні.
        base = [_PRINT_ENV["python"], str(code / PRINT_WORKER), "--queue", str(qfile),
                "--progress-json", "--vl-server", _PRINT_ENV["server"],
                "--model", Path(str(model_path)).name]
        if int(params.get("limit") or 0):
            base += ["--limit", str(int(params["limit"]))]
        # 🎛 ручки робітника друку (профілювання 22.11.2026)
        if int(params.get("vl_batch_pages") or 0):
            base += ["--batch-pages", str(int(params["vl_batch_pages"]))]
        if int(params.get("vl_max_concurrency") or 0):
            base += ["--max-concurrency", str(int(params["vl_max_concurrency"]))]
        shards = shards_max = 1
        threads = max(1, min(8, _usable_cores()))
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[var] = str(threads)
    print("[htr-case] 🚂 конвеєр: %d справ, %d шардів (стеля %d), %d потоків на шард, "
          "качаю по %d наперед" % (len(cases), shards, shards_max, threads,
                                   PIPELINE_DL_WORKERS), flush=True)

    t0 = time.time()
    total = sum(int(c.get("estimated_n_pages") or 0) for c in cases)
    fleet = {
        "schema": 1,
        # Не ім'я справи: прогрес конвеєра — про всю чергу, і наглядач не має
        # класти його в стан однієї справи.
        "case": "черга: %d справ" % len(cases),
        "case_index": 1,
        "cases_total": len(cases),
        "phase": "running",
        "n_pages_expected": total,
        "started": _utc_iso(),
        "shards": {},
        "oom_events": 0,
        "n_gpus": n_gpus,
        "quarantine": [],
        "suspects": {},
        "resumed_pages": 0,
        "threads_per_shard": threads,
        # 🖨 Робітник друку один і прапорців шардів (`--shard k/N`, `--claim`)
        # не знає: на першому живому заході (12.10.2026) він падав на них з rc=2
        # тричі поспіль, і справи закривались порожніми.
        "dynamic": not printing,
        "denom": 1 if printing else REG_DENOM,
        "pipeline": True,
    }
    prepared = {}          # i → ctx
    closed = set()
    lock = threading.Lock()
    stop = threading.Event()
    # 🔴🔴 Чекпоінти ПІД ЧАС справи, а не лише при закритті. Доти конвеєр писав
    # один знімок на закритті: велика справа годину жила лише на диску бокса.
    checkpoint_sec = max(30, int(params.get("checkpoint_sec") or 120))
    fleet["ckpt"] = {"ok": 0, "files": 0, "last_ok": None, "exhausted": False,
                     "tail_rewrites": 0}

    def push_all():
        with lock:
            live = [c for i, c in prepared.items() if i not in closed]
            every = [c["sink"] for c in prepared.values()]
        for c in live:
            try:
                c["sink"].push()
            except Exception as exc:
                print("[htr-case] ⚠ чекпоінт %s упав: %r" % (c["case"], exc), flush=True)
        _ckpt_health(fleet["ckpt"], every)

    def checkpointer():
        _checkpoint_loop(stop, checkpoint_sec, push_all)

    def download(i):
        url = str(cases[i - 1].get("pages_url") or "")
        local = Path("/tmp/htrcase/pdl_%03d" % i) / _url_name(url)
        local.parent.mkdir(parents=True, exist_ok=True)
        rc = _download_with_heartbeat(url, local, local.name, heartbeat=False)
        if rc != 0:
            # Дрібні справи конвеєра повторно не качаються з цієї теки — огризок
            # лише займав би диск під томи, що читаються.
            _drop_download(local)
            raise RuntimeError("curl %s провалився (rc=%s)" % (local.name, rc))
        return local

    def preparer():
        pool = ThreadPoolExecutor(max_workers=PIPELINE_DL_WORKERS)
        futures = {}
        try:
            for i in range(1, len(cases) + 1):
                # Вікно — запас непрочитаних сторінок, а не число незакритих
                # справ: повільна справа в голові черги більше не зупиняє решту.
                while not stop.is_set():
                    with lock:
                        open_ctx = [c for j, c in prepared.items() if j not in closed]
                        pending = sum(_pending_pages(c, fleet) for c in open_ctx)
                    live = sum(1 for st in list(fleet["shards"].values())
                               if st.get("rc") is None)
                    want = max(PIPELINE_BUFFER_MIN, PIPELINE_BUFFER_PER_SHARD * live)
                    if len(open_ctx) < PIPELINE_OPEN_MAX and pending < want:
                        break
                    time.sleep(0.5)
                if stop.is_set():
                    return
                for j in range(i, min(len(cases), i + 2 * PIPELINE_DL_WORKERS) + 1):
                    if j not in futures:
                        futures[j] = pool.submit(download, j)
                try:
                    local = futures.pop(i).result()
                    ctx = _prepare_case(i, cases[i - 1], params, local)
                except Exception as exc:
                    print("[htr-case] ✗ справа %d %s не готова: %r — піде в повтор"
                          % (i, cases[i - 1].get("case"), exc), flush=True)
                    with lock:
                        closed.add(i)
                    record(i, {"case": cases[i - 1].get("case"),
                               "complete": False, "error": repr(exc)})
                    continue
                with lock:
                    prepared[i] = ctx
                    fleet["resumed_pages"] += ctx["resumed"]
                    _BOX_RESUMED[0] += ctx["resumed"]
                seg_dir = str(ctx["work"] / SEG_CACHE_ARC) if seg_cache else ""
                entry = {"case_dir": str(ctx["pages_root"]),
                         "out_dir": str(ctx["out_dir"]),
                         "case_key": ctx["case_key"],
                         "seg_cache_dir": seg_dir, "index": i}
                if "form_cells" in cases[i - 1]:
                    # 📋 Бланк поклітинно — рішення СПРАВИ, а не заходу: у мішаній
                    # черзі акти цивільного стану читаються з клітинками, метрики —
                    # без. Конвеєр має один процес на всі справи, тож прапорець
                    # процесу (`base`) тут не годиться — раннер бере його з рядка.
                    entry["form_cells"] = bool(_form_cells_flag(
                        {**params, **cases[i - 1]}, params["_runner_path"]))
                _queue_append(qfile, entry)
        finally:
            _queue_append(qfile, {"end": True})
            pool.shutdown(wait=False, cancel_futures=True)

    def finalizer():
        # 🔴 Закривається БУДЬ-ЯКА справа, з якої всі вийшли, а не лише голова
        # черги: доти одна повільна сторінка тримала закритими всі наступні.
        while len(closed) < len(cases):
            with lock:
                open_ids = sorted(j for j in prepared if j not in closed)
            if not open_ids:
                if stop.is_set():
                    return
                time.sleep(1.0)
                continue
            shards_now = list(fleet["shards"].values())
            fleet_gone = bool(shards_now) and all(st.get("rc") is not None
                                                  for st in shards_now)
            progressed = False
            for j in open_ids:
                ctx = prepared[j]
                # Неповна справа теж закривається, щойно всі живі шарди з неї
                # вийшли: цим проходом її сторінок уже ніхто не прочитає
                # (клейм померлого, отруйна сторінка); доганяє повтор томів.
                # Живий клейм — сторінка ще в руках (зокрема шарда, що лише
                # увійшов і не встиг подати подію).
                if not fleet_gone and (not _case_left_by_all(fleet, j)
                                       or _live_claims(ctx["out_dir"])):
                    continue
                try:
                    summary = _finalize_case(ctx, fleet, params, scripts_sha)
                except Exception as exc:
                    summary = {"case": ctx["case"], "complete": False, "error": repr(exc)}
                record(j, summary)
                with lock:
                    # `case_index` лишається 1: `pages_done` конвеєра — уже вся
                    # черга (див. наглядач).
                    closed.add(j)
                progressed = True
            if not progressed:
                time.sleep(1.0)

    prep_t = threading.Thread(target=preparer, name="pipeline-prep", daemon=True)
    fin_t = threading.Thread(target=finalizer, name="pipeline-fin", daemon=True)
    ck_t = threading.Thread(target=checkpointer, name="pipeline-ckpt", daemon=True)
    prep_t.start()
    fin_t.start()
    ck_t.start()

    def out_dir_of(state):
        ctx = prepared.get(int(state.get("qi") or 0))
        return ctx["out_dir"] if ctx else QUEUE_DIR

    for k in range(shards):
        _start_shard(k, fleet["denom"], base, env, QUEUE_DIR / "logs", fleet)
    regulate = not printing and bool(params.get("regulate", True)) and _runner_supports(
        code / "htr_case_run.py", "_drain")
    regulator = (_FleetRegulator(fleet, out_dir=QUEUE_DIR, base=base, env=env,
                                 logs_dir=QUEUE_DIR / "logs", denom=REG_DENOM,
                                 ceiling=shards_max, cores=_usable_cores(), t0=t0,
                                 memory=None, cores_per_shard=reg_cores,
                                 frames_source=lambda: [(c["pages_root"], c["out_dir"])
                                                        for c in list(prepared.values())],
                                 seg_cap_mpx=_seg_cap_of(params, code / "htr_case_run.py"),
                                 seg_mode=_seg_mode_of(params, code / "htr_case_run.py"))
                 if regulate else None)
    stall_sec = max(60, int(params.get("stall_sec") or STALL_SEC_DEFAULT))
    restart_max = max(0, int(params.get("shard_restart_max") or SHARD_RESTART_MAX))
    try:
        _watch_fleet(fleet, QUEUE_DIR, shards=shards, stall_sec=stall_sec,
                     restart_max=restart_max, base=base, env=env,
                     logs_dir=QUEUE_DIR / "logs", t0=t0, regulator=regulator,
                     out_dir_of=out_dir_of)
    finally:
        stop.set()
        prep_t.join(timeout=120)
        fin_t.join(timeout=1800)
    # Флот вийшов: справи, яких фіналізатор не встиг закрити (підготовка
    # впала посередині, шарди злиті), закриваються тут — як є, а неповні
    # піде доганяти звичайний повтор.
    for i in sorted(prepared):
        if i not in closed:
            try:
                summary = _finalize_case(prepared[i], fleet, params, scripts_sha)
            except Exception as exc:
                summary = {"case": prepared[i]["case"], "complete": False, "error": repr(exc)}
            record(i, summary)
            closed.add(i)
    for i in range(1, len(cases) + 1):
        if i not in closed:
            record(i, {"case": cases[i - 1].get("case"), "complete": False,
                       "error": "конвеєр не дійшов до справи"})
            closed.add(i)
    _ckpt_health(fleet["ckpt"], [c["sink"] for c in prepared.values()])
    done = sum(1 for n in closed
               if numbers[n - 1] <= len(results) and results[numbers[n - 1] - 1].get("complete"))
    print("[htr-case] 🚂 конвеєр завершено за %.0f с: %d/%d справ повні"
          % (time.time() - t0, done, len(cases)), flush=True)
    return closed


# ── 📈 Телеметрія боксу ──────────────────────────────────────────────────────
#: Куди пишеться: поруч із каналом прогресу, і разом зі службовими файлами їде
#: додому (`SERVICE_FILES`). Рядок JSON на вибірку або подію; розбір удома —
#: `gpurunner htr profile`.
TELEMETRY_PATH = PROGRESS_PATH.parent / "_telemetry.jsonl"
_TELEMETRY = {"on": False}


def _telemetry_event(ev, **kw):
    """Подія в телеметрію (фаза, сервер піднявся). Телеметрію не ввімкнено — нічого."""
    if not _TELEMETRY["on"]:
        return
    try:
        with open(TELEMETRY_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(t=round(time.time(), 2), ev=ev, **kw), ensure_ascii=False)
                     + "\n")
    except Exception:
        pass


def _proc_cpu():
    """[(зайнято, усього)] тіків по ядрах з /proc/stat; порожньо — недоступно."""
    out = []
    try:
        for line in Path("/proc/stat").read_text().splitlines():
            if line.startswith("cpu") and line[3:4].isdigit():
                v = [int(x) for x in line.split()[1:]]
                idle = v[3] + (v[4] if len(v) > 4 else 0)
                out.append((sum(v) - idle, sum(v)))
    except Exception:
        return []
    return out


def _proc_net():
    """(прийнято, віддано) байт усіма інтерфейсами, крім lo."""
    rx = tx = 0
    try:
        for line in Path("/proc/net/dev").read_text().splitlines()[2:]:
            name, _, rest = line.partition(":")
            if name.strip() == "lo":
                continue
            v = rest.split()
            rx += int(v[0])
            tx += int(v[8])
    except Exception:
        pass
    return rx, tx


def _proc_disk():
    """(прочитано, записано) байт цілими дисками — без розділів, loop і ram."""
    rd = wr = 0
    try:
        for line in Path("/proc/diskstats").read_text().splitlines():
            v = line.split()
            name = v[2]
            if name.startswith(("loop", "ram", "dm-")):
                continue
            part = ("p" in name[4:]) if name.startswith("nvme") else name[-1].isdigit()
            if part:
                continue
            rd += int(v[5]) * 512
            wr += int(v[9]) * 512
    except Exception:
        pass
    return rd, wr


def _gpu_sample():
    """[{util, mem_util, mem_mb, power_w}] по картах з nvidia-smi."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return []
    cards = []
    for line in out.strip().splitlines():
        v = [x.strip() for x in line.split(",")]
        try:
            power = float(v[3]) if v[3] not in ("[N/A]", "") else None
            cards.append({"util": float(v[0]), "mem_util": float(v[1]), "mem_mb": float(v[2]),
                          "power_w": power})
        except (ValueError, IndexError):
            continue
    return cards


#: Метрики vLLM, що кажуть, чи сервер завантажений: черга, KV-кеш, лічильники токенів.
_VLLM_KEYS = ("vllm:num_requests_running", "vllm:num_requests_waiting",
              "vllm:gpu_cache_usage_perc", "vllm:kv_cache_usage_perc",
              "vllm:prompt_tokens_total", "vllm:generation_tokens_total",
              "vllm:request_success_total")


def _vllm_sample(port):
    """Ключові метрики vLLM-сервера друку (`/metrics`); порожньо — сервера немає."""
    import urllib.request
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/metrics" % port, timeout=3) as r:
            text = r.read().decode("utf-8", "replace")
    except Exception:
        return {}
    got = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in _VLLM_KEYS:
            key = name.split(":", 1)[1]
            try:
                got[key] = got.get(key, 0.0) + float(line.rsplit(" ", 1)[1])
            except ValueError:
                pass
    return got


def _telemetry_loop(period, vllm_port):
    """Вибірка завантаження боксу раз на `period` с, доки живий раннер.

    Карта (зайнятість, пам'ять, потужність), процесор по ядрах, мережа й диск
    (байт/с між вибірками) і, для друку, черга й кеш vLLM-сервера. З цього видно,
    хто на кого чекає: карта простоює, бо зайняте одне ядро процесора, чи бо в
    сервера немає запитів.
    """
    prev_cpu, prev_net, prev_disk, prev_t = _proc_cpu(), _proc_net(), _proc_disk(), time.time()
    while True:
        time.sleep(period)
        now = time.time()
        dt = max(1e-3, now - prev_t)
        cpu, net, disk = _proc_cpu(), _proc_net(), _proc_disk()
        cores = [round(100.0 * (b1 - b0) / max(1, t1 - t0))
                 for (b1, t1), (b0, t0) in zip(cpu, prev_cpu)]
        rec = {"t": round(now, 2), "ev": "sample",
               "phase": str(_LAST_PROGRESS.get("phase") or ""),
               "gpu": _gpu_sample(), "cpu": cores,
               "net_rx_bps": round((net[0] - prev_net[0]) / dt),
               "net_tx_bps": round((net[1] - prev_net[1]) / dt),
               "disk_rd_bps": round((disk[0] - prev_disk[0]) / dt),
               "disk_wr_bps": round((disk[1] - prev_disk[1]) / dt)}
        try:
            rec["load1"] = float(Path("/proc/loadavg").read_text().split()[0])
        except Exception:
            pass
        if vllm_port:
            vm = _vllm_sample(vllm_port)
            if vm:
                rec["vllm"] = vm
        try:
            with open(TELEMETRY_PATH, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass
        prev_cpu, prev_net, prev_disk, prev_t = cpu, net, disk, now


def _start_telemetry(params):
    """Телеметрія: `telemetry_sec` > 0 (для друку типово 5 с). Один потік-демон."""
    period = float(params.get("telemetry_sec") or 0)
    if period <= 0 or _TELEMETRY["on"]:
        return
    _TELEMETRY["on"] = True
    try:
        TELEMETRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    _telemetry_event("start", period=period,
                     usable_cores=_usable_cores(), engine=str(params.get("engine") or ""),
                     gpu=_gpu_name_safe())
    th = threading.Thread(target=_telemetry_loop,
                          args=(period, PRINT_PORT if _is_print(params) else 0),
                          name="telemetry", daemon=True)
    th.start()


def _gpu_name_safe():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def _main_inner(params):
    _start_telemetry(params)
    cases = list(params.get("cases") or [])
    if not cases:
        return _run_case(params)

    print("[htr-case] черга з %d справ на одному боксі" % len(cases), flush=True)
    results = []
    # 🚂 Дрібні справи — першими й конвеєром (див. `_run_pipeline`); великі
    # лишаються за ними звичайним шляхом. Порядок у черзі — і є `index`
    # результатів для наглядача, тож переставляємо ДО всього іншого.
    # Справа частинами йде звичайним шляхом: конвеєр качає один архів на справу.
    small = [c for c in cases
             if 0 < int(c.get("estimated_n_pages") or 0) <= PIPELINE_MAX_PAGES
             and len(c.get("pages_parts") or []) <= 1]
    use_pipeline = bool(params.get("pipeline", True)) and len(small) >= 2
    if _is_print(params):
        # 🖨 Друк іде ЛИШЕ конвеєром: шлях однієї справи — це шарди рукописного
        # рушія. Стеля сторінок тут ні до чого (вона про пам'ять kraken), і одна
        # справа — теж черга. Справа частинами конвеєром не качається, тож її
        # відхиляємо вголос, а не віддаємо kraken-шляху.
        small = [c for c in cases if len(c.get("pages_parts") or []) <= 1]
        use_pipeline = bool(small)
    if use_pipeline:
        cases = small + [c for c in cases if c not in small]
    # 🔴 Черга РОСТЕ: між справами читається довісок. Тому не `for` по списку.
    queue = list(cases)
    seen = {str(c.get("case") or "").strip() for c in queue}
    # 🔥 Теплий бокс: після вичерпання черги бокс лишається живим ще
    # `keep_warm_sec` і приймає довісок. Холодний старт коштує ~5 хв оренди
    # (std160 05.09.2026: оренда → перша сторінка), а справа на 160 сторінок —
    # 2.5 хв роботи; довісити на теплий бокс — лише дані.
    keep_warm_sec = int(params.get("keep_warm_sec") or 0)
    retry_passes = max(0, int(params.get("queue_retry_passes", QUEUE_RETRY_PASSES) or 0))
    # 🎛 Пам'ять флоту живе ВСЮ чергу: том передає наступному розмір флоту,
    # коліно й виміряну пам'ять шарда (`_FleetRegulator.remember`).
    fleet_memory = {}
    # ⏩ Кадри наступного тому, що качаються, поки читається поточний.
    prefetches = {}
    del _QUEUE_RESULTS[:]

    def run_one(i, attempt):
        case = queue[i - 1]
        merged = dict(params)
        # 🔴🔴 Кадри, чекпоінти й службовий архів — лише СВОЇ. Верхній рівень
        # job'а несе посилання ПЕРШОЇ справи черги (для однокейсового запуску),
        # і поле, якого в справи немає, тихо бралося звідти. 30.09.2026 черга
        # [spr-7298 частинами, spr-6750 одним архівом]: 6750 успадкувала
        # `pages_parts` сповідки 7298, прочитала її кадри й залила 2357 чужих
        # сторінок під своїми ключами.
        for key in CASE_OWN_KEYS:
            merged.pop(key, None)
        merged.update(case)
        merged["_case_index"] = i
        merged["_cases_total"] = len(queue)
        # 🔴🔴 ЖОДНА справа в черзі не оголошує себе останньою. `_final_case`
        # публікує `phase="done"`, а наглядач вважає це терміналом: забирає
        # результат і ГАСИТЬ бокс. Доки останню справу позначали фінальною,
        # довісок був неможливий саме в найтиповішому випадку — «докинути малу
        # справу, поки рахується велика»: велика і є остання. Термінал тепер
        # публікує сам цикл, після фінального перечитування довіска.
        merged["_final_case"] = False
        # Кожна справа — своя тека виводу й свої кадри: інакше друга побачила б
        # тексти першої як «уже зроблені» й тихо оголосила себе повною.
        merged["_out_root"] = str(KAGGLE_WORKING / _case_slug(case.get("case") or f"case{i}"))
        merged["_pages_dl"] = "/tmp/htrcase/pages_dl_%02d" % i
        # 🔴 І тека РОЗПАКУВАННЯ теж посправна. Тека завантаження була
        # посправною з самого початку, а розпаковувались усі справи в одну
        # константу `/tmp/htrcase/pages` — при тому, що `htr_cloud_plan.py`
        # пакує кадри ПЛАСКО (`arcname=frame.name`), а імена кадрів у різних
        # справах однакові (`0001_L.jpg`). Тобто справа 2 перезаписувала
        # частину кадрів справи 1 і успадковувала її хвіст як свій: тексти
        # чужої справи лягали в її теку під її ж іменами. Знаменник рахується
        # з тієї самої теки, тож усі три ворота повноти казали «повно».
        # Ціна помилки тут не грошова, а доказова — хибна прив'язка аркуша.
        merged["_pages_unpack"] = "/tmp/htrcase/pages_%02d" % i
        merged["_prefetch_dir"] = "/tmp/htrcase/prefetch_%02d" % i
        # Ассети качаються лише першою справою — далі вони вже в /kaggle/input.
        merged["_skip_assets"] = i > 1 or bool(params.get("_assets_staged"))
        merged["_fleet_memory"] = fleet_memory
        merged["_prefetch"] = prefetches.pop(i, None)
        if attempt == 1:
            # Наступний том ще не читався — його кадри можна тягнути вже зараз.
            merged["_on_frames_ready"] = lambda: _start_prefetch(queue, i + 1, prefetches)
        print("[htr-case] ── справа %d/%d: %s%s" % (
            i, len(queue), case.get("case"),
            "" if attempt == 1 else " (повтор №%d)" % (attempt - 1)), flush=True)
        # 🔴 Лічильники попереднього тому НЕ успадковуються: `_set_phase` копіює
        # останній прогрес, і новий том показував «11 збоїв» і чужий темп
        # (irnbuv1_opys1_t21–t23, 14.09.2026).
        _set_phase("starting", case=case.get("case"), case_index=i, cases_total=len(queue),
                   n_pages_expected=int(case.get("estimated_n_pages") or 0),
                   pages_done=0, shards=[], attempt=attempt,
                   pages_failed=0, pages_skipped=0, pages_resumed=0, pages_per_hour=0,
                   eta_sec=None, oom_events=0, complete=None, missing=[], missing_count=0)
        try:
            return _run_case(merged)
        except Exception as exc:
            # Провал однієї справи не має ховати решту черги: наступні можуть
            # пройти, а звіт мусить назвати саме ту, що впала.
            print("[htr-case] ✗ справа %s впала: %r" % (case.get("case"), exc), flush=True)
            return {"case": case.get("case"), "complete": False, "error": repr(exc)}
        finally:
            # Службові файли їдуть у сховище ТУТ, а не в кінці заходу: якщо
            # наступна справа завалить бокс, діагностика цієї вже вдома.
            # 🔴 Тека БОКСУ (`_out_root`), а не `out_dir`: останнє — адреса
            # вдома, і логів шардів там немає за побудовою.
            _service_to_url(merged.get("service_put_url"),
                            merged.get("_out_root"))
            _drop_case_frames(merged)

    i = 0
    retries_left = retry_passes
    if use_pipeline:
        closed = _run_pipeline(params, queue[:len(small)], results, retry_passes > 0)
        if closed:
            # ассети вже на боксі — звичайний шлях їх не качає
            params = dict(params)
            params["_assets_staged"] = True
            i = len(small)
    while True:
        # 🔴 Довісок, що прилетів під час КОНВЕЄРА. Конвеєр закриває всі малі
        # справи разом, після нього `i == len(queue)`, і внутрішній цикл, де
        # стоїть читання довіска, не виконувався жодного разу: 08.10.2026 дві
        # довішені справи ф.224 лежали на складі машини, а бокс опублікував
        # `done` на шести й погас — захід `incomplete`, 174 сторінки не читані.
        queue.extend(_read_appended(seen))
        if _is_print(params) and i < len(queue):
            # 🖨 Довісок друку — теж конвеєром (див. повтор нижче).
            rest = list(range(i + 1, len(queue) + 1))
            _run_pipeline(params, [queue[n - 1] for n in rest], results, retry_passes > 0,
                          numbers=rest)
            i = len(queue)
            continue
        while i < len(queue):
            i += 1
            _record_result(results, i, run_one(i, 1), 1, retry_passes > 0)
            # МІЖ справами, а не всередині: напівстан посеред справи рятувати нема
            # чим, а тут черга в чистому місці — попередня закрита, наступна ще не
            # почалась.
            #
            # 🔴 Читається ПІСЛЯ кожної справи, зокрема після останньої відомої.
            # Саме це й закриває гонку: доки внутрішній цикл не вичерпав чергу,
            # `done` ще не опубліковано, і бокс живий.
            queue.extend(_read_appended(seen))
        # 🔁 Повтор томів, що впали або лишились неповні, — поки бокс теплий.
        # Досі провал тому лише писався в лог: irnbuv1 q23 (14.09.2026) закрив
        # чергу з 8 томами без жодного чекпоінта, і дочитати їх можна було лише
        # новою орендою.
        failed = [n for n, r in enumerate(results, 1) if not r.get("complete")]
        if failed and retries_left > 0:
            retries_left -= 1
            attempt = retry_passes - retries_left + 1
            print("[htr-case] 🔁 повтор неповних томів черги (%d): %s" % (
                len(failed), ", ".join(str(queue[n - 1].get("case")) for n in failed)),
                flush=True)
            if _is_print(params):
                # 🖨 Повтор друку — теж конвеєром: шлях однієї справи — це шарди
                # рукописного рушія, і 12.10.2026 повтор падав там на воротах
                # друку, не прочитавши жодної сторінки.
                _run_pipeline(params, [queue[n - 1] for n in failed], results,
                              retries_left > 0, numbers=failed, attempt=attempt)
                queue.extend(_read_appended(seen))
                continue
            for n in failed:
                _record_result(results, n, run_one(n, attempt), attempt, retries_left > 0)
            queue.extend(_read_appended(seen))
            continue
        if _wait_for_appended(queue, seen, keep_warm_sec, len(queue)):
            continue
        break

    ok = sum(1 for r in results if r.get("complete"))
    # 🔴 Термінал публікує ЦИКЛ, а не остання справа: доки це робила справа,
    # наглядач гасив бокс до того, як довісок міг бути прочитаний.
    _set_phase("done" if ok == len(queue) else "failed",
               case_index=len(queue), cases_total=len(queue))
    print("%s%s" % (DONE_SENTINEL, json.dumps(
        {"queue": len(queue), "complete": ok,
         "cases": [{"case": r.get("case"), "complete": r.get("complete"),
                    "n_pages_txt": r.get("n_pages_txt"),
                    "missing": len(r.get("missing_pages") or [])} for r in results]},
        ensure_ascii=False)), flush=True)
    if ok < len(queue):
        raise RuntimeError("черга: %d із %d справ неповні" % (len(queue) - ok, len(queue)))
    return {"queue": len(queue), "results": results}


def _case_slug(name):
    keep = "".join(ch for ch in str(name) if ch.isalnum() or ch in "-_.")
    return keep[:64] or "case"


def _run_case(params):
    if _is_print(params):
        raise RuntimeError(
            "друк читається лише конвеєром, а ця справа пішла шляхом однієї справи "
            "(частинами?) — план друку складайте без частин (`--part-pages` більше "
            "за справу)")
    t_start = time.time()
    _ensure_deps(params)
    pages_slug = str(params.get("pages_slug") or "pages")
    models_slug = str(params.get("models_slug") or "models")
    scripts_slug = str(params.get("scripts_slug") or "scripts")
    state_slug = str(params.get("state_slug") or "").strip()
    model_name = str(params.get("model") or "pysar_cyr_v17.pt")
    voices = [v.strip() for v in str(params.get("voices") or "").split(",") if v.strip()]
    shards = int(params.get("shards") or 0)
    enhance = str(params.get("enhance") or "auto")
    script = str(params.get("script") or "cyrillic")
    limit = int(params.get("limit") or 0)
    batch = int(params.get("batch") or 0)
    voice_batch = int(params.get("voice_batch") or 0)
    gpu_lock = bool(params.get("gpu_lock") or False)
    seg_cache = bool(params.get("seg_cache") or False)
    checkpoint_sec = max(30, int(params.get("checkpoint_sec") or 120))
    make_bundle = bool(params.get("bundle") or False)
    threads_per_shard = int(params.get("threads_per_shard") or 0)
    ckpt_urls = list(params.get("ckpt_urls") or [])      # presigned PUT, по одному на раунд
    resume_urls = list(params.get("resume_urls") or [])  # presigned GET на попередні ckpt
    case_label = str(params.get("case") or "")
    stall_sec = max(60, int(params.get("stall_sec") or STALL_SEC_DEFAULT))
    restart_max = max(0, int(params.get("shard_restart_max") or SHARD_RESTART_MAX))
    # Скільки разів доганяти сторінки, які шарди не зробили. Нуль — свідома
    # відмова від догону (для тестів воріт повноти).
    catchup_passes = int(params.get("catchup_passes", 2) or 0)
    # 🔴 Неповний результат за замовчуванням = ПРОВАЛ job'а. Саме тому, що
    # раніше він виглядав як успіх: `rc=0`, `failed_shards: []`, і 46
    # сторінок просто не існувало.
    allow_incomplete = bool(params.get("allow_incomplete") or False)

    # ── вхід по HTTP замість SFTP ───────────────────────────────────────────
    # ‼ SFTP бекенда дає ~0.4 МБ/с (замір Vast 2026-08-09: 302 МБ за 20 хв), тобто
    # корпус на 31 ГБ їхав би ~22 години — довше за саму роботу. Тому великі
    # архіви качає САМ бокс зі свого каналу (755 Mbps), а SFTP лишається лише для
    # дрібниць. Джерело — будь-який HTTP: власний VPS, S3, що завгодно.
    # ‼ Замір каналу ПЕРЕД тим, як на нього покластися. Заявлена швидкість хоста
    # у маркетплейсі не означає нічого: оффер #47127187 обіцяв 755/797 Mbps, а
    # віддавав 0.5 Mbps (2026-08-09) — 302 МБ їхали 20 хв, pip падав із
    # «versions: none» (обрив індексу), і діагностувалось це годину. Десять
    # секунд тут рятують годину там.
    # ‼ НЕ `or 5.0`: нуль у Python falsy, тож «вимкнути перевірку» (0) мовчки
    # перетворювалось назад на 5 — і job падав на порозі, який щойно зняли.
    _nm = params.get("min_net_mbps")
    net_min = 5.0 if _nm is None or _nm == "" else float(_nm)
    probe_url = str(params.get("assets_url") or params.get("pages_url") or "")
    if probe_url and net_min > 0:
        t = time.time()
        rc = subprocess.call(["curl", "-s", "-o", "/dev/null", "--max-time", "15",
                              "-r", "0-8000000", probe_url])
        dt = max(0.001, time.time() - t)
        mbps = (8.0 / dt) * 8  # 8 МБ → Мбіт/с
        print("[htr-case] канал до джерела: ~%.1f Мбіт/с (%.1f с на 8 МБ, rc=%s)"
              % (mbps, dt, rc), flush=True)
        # rc=28 — це `--max-time`, тобто ЗАМІР дійшов до стелі часу, а не збій:
        # на повільному каналі 8 МБ просто не влазять у вікно, і швидкість при
        # цьому виміряна правильно. Все інше (DNS, 404, обрив) — справжня помилка.
        if rc not in (0, 28) or (net_min > 0 and mbps < net_min):
            raise RuntimeError(
                "мережа бокса непридатна: ~%.1f Мбіт/с при порозі %.1f. "
                "Це хост, а не наш код — беріть інший оффер "
                "(-p min_net_mbps=0 щоб ігнорувати)." % (mbps, net_min))

    pages_dl = Path(params.get("_pages_dl") or "/tmp/htrcase/pages_dl")
    assets_url = "" if params.get("_skip_assets") else str(params.get("assets_url") or "")
    if params.get("_skip_assets"):
        print("[htr-case] моделі й скрипти вже на боксі — качаю лише кадри", flush=True)
    # Робоча тека — у /kaggle/working: бекенд синхронізує саме її, тож навіть
    # аварійне завершення раннера лишає текст на томі. У черзі кожна справа
    # має ВЛАСНУ підтеку: спільна означала б, що друга справа бачить тексти
    # першої як свої вже готові й оголошує себе повною, не прочитавши нічого.
    work = Path(params.get("_out_root") or KAGGLE_WORKING)
    work.mkdir(parents=True, exist_ok=True)
    out_dir = work / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = work / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    # ── стан із попереднього запуску ────────────────────────────────────────
    state_root = None
    resumed = 0
    if state_slug:
        in_mount = _mount(IN_MOUNTS)
        if in_mount is None:
            print("[htr-case] ⚠ state_slug задано, але вхідного тому не видно — "
                  "чекпоінт МІЖ запусками вимкнено", flush=True)
        else:
            state_root = in_mount / state_slug
            state_root.mkdir(parents=True, exist_ok=True)
            # Архіви розпаковуються ПО ПОРЯДКУ: пізніший чекпоінт перекриває
            # раніший, бо `_htr_meta.part*.json` у ньому повніший.
            ckpts = sorted(state_root.glob("ckpt_*.tgz"))
            for ck in ckpts:
                try:
                    with tarfile.open(ck) as tf:
                        tf.extractall(work)
                    resumed += 1
                except Exception as exc:
                    print("[htr-case] ⚠ чекпоінт %s не розпакувався: %r" % (ck.name, exc),
                          flush=True)
            loose = _mirror(state_root, work, {})
            print("[htr-case] стан із %s: %d архів(ів) + %d файл(ів)"
                  % (state_root, resumed, loose), flush=True)
    got, last_present = _resume_from_urls(work, resume_urls)
    resumed += got
    if seg_cache:
        adopted = _adopt_legacy_seg_cache(work)
        if adopted:
            print("[htr-case] 💾 кеш сегментації зі старої теки → %s: %d кадрів"
                  % (SEG_CACHE_ARC, adopted), flush=True)
    if last_present:
        params = dict(params)
        params["_ckpt_start"] = last_present
        print("[htr-case] нумерація чекпоінтів продовжиться з №%d — щоб не "
              "затерти серію попередньої оренди" % (last_present + 1), flush=True)

    # 🧩 Архів кадрів ЧАСТИНАМИ. Справа їхала одним tar, і після пересадки нова
    # машина тягла його цілком, хоч би лишилось дочитати п'яту частину
    # (30.09.2026, томи ф.315 по 4–5 ГБ: 14–18 хв простою на кожній пересадці).
    # Стан попередніх оренд уже розпаковано вище, тож відомо, що прочитано:
    # частину, яку шарди однаково пропустили б цілком, не качаємо, а на місці
    # її кадрів лишаємо порожні файли — знаменник, індекси догону й
    # `frames_total` у меті лишаються такими, ніби приїхало все.
    def fetch(url, dest):
        dest.mkdir(parents=True, exist_ok=True)
        name = _url_name(url)
        local = Path("/tmp/htrcase") / name
        local.parent.mkdir(parents=True, exist_ok=True)
        t = time.time()
        prefetched = params.get("_prefetch") if dest == pages_dl else None
        ready = prefetched.take(url, resume_to=local) if prefetched is not None else None
        if ready is not None:
            local, rc = ready, 0
        else:
            rc = _download_with_heartbeat(url, local, name)
        if rc != 0:
            # 🔴 У текст іде ІМ'Я файла, а не підписане посилання. Повне
            # посилання R2 — 368 символів, і разом із обгорткою це 392 при
            # ліміті запису 400: причина трималась на восьми символах, а в
            # наглядача (300) не влазила вже точно. 21.09.2026 три справи
            # поспіль упали, і жоден запис не зберіг ні rc, ні тексту —
            # діагноз довелось вгадувати, і вгадали неправильно.
            raise RuntimeError("curl %s провалився (rc=%s)" % (name, rc))
        size = local.stat().st_size
        dt = max(0.001, time.time() - t)
        if ready is not None:
            print("[htr-case] ⏩ кадри %s уже передзавантажено: %.0f МБ (дочікування %.0f с)"
                  % (name, size / 1e6, dt), flush=True)
        else:
            print("[htr-case] завантажено %s: %.0f МБ за %.0f с (%.1f МБ/с)"
                  % (name, size / 1e6, dt, size / 1e6 / dt), flush=True)
        _set_phase("unpacking", download=name, bytes=size)
        with tarfile.open(local) as tf:
            tf.extractall(dest)
        local.unlink(missing_ok=True)

    if assets_url:
        fetch(assets_url, KAGGLE_INPUT)
    skipped_parts = []
    frame_parts = _frame_parts(params)
    for url, frames in frame_parts:
        if frames and _part_is_read(out_dir, frames, len(voices)):
            skipped_parts.append((url, frames))
            print("[htr-case] ⏭ %s: усі %d кадрів уже прочитані — не качаю"
                  % (_url_name(url), len(frames)), flush=True)
            continue
        fetch(url, pages_dl)
    if frame_parts:
        pages_dl.mkdir(parents=True, exist_ok=True)
        _touch_placeholders(pages_dl, skipped_parts)
        params = dict(params)
        params["_pages_root"] = str(pages_dl)

    # ⏩ Свої кадри на місці — канал вільний для кадрів наступного тому черги.
    on_ready = params.get("_on_frames_ready")
    if on_ready is not None:
        try:
            on_ready()
        except Exception as exc:
            print("[htr-case] ⚠ передзавантаження не стартувало: %r" % (exc,), flush=True)

    forced_pages = params.get("_pages_root")
    pages_root = Path(forced_pages) if forced_pages else _slug_dir(pages_slug)
    models_root = _slug_dir(models_slug)
    scripts_root = _slug_dir(scripts_slug)

    # Архів кадрів замість голих файлів: бекенд заливає том ФАЙЛ ЗА ФАЙЛОМ, і на
    # справі в тисячі сканів це години на самій лише заливці. Один tgz їде як один
    # файл; розпакування в контейнері коштує секунди.
    tarballs = [p for p in sorted(pages_root.rglob("*")) if p.suffix.lower() in (".tgz", ".tar")
                or p.name.lower().endswith(".tar.gz")]
    if tarballs:
        unpacked = Path(params.get("_pages_unpack") or "/tmp/htrcase/pages")
        # Прибрати перед розпакуванням: тека могла лишитись від попередньої
        # справи (повторний запуск, resume з чекпоінта), і тоді до кадрів цієї
        # справи домішались би чужі — мовчки, бо знаменник береться звідси ж.
        if unpacked.exists():
            shutil.rmtree(unpacked, ignore_errors=True)
        unpacked.mkdir(parents=True, exist_ok=True)
        for tb in tarballs:
            t = time.time()
            with tarfile.open(tb) as tf:
                tf.extractall(unpacked)
            print("[htr-case] розпаковано %s за %.0f с" % (tb.name, time.time() - t), flush=True)
        pages_root = unpacked

    pages = _pages_of(pages_root)
    if not pages:
        raise RuntimeError("під %s немає кадрів %s" % (pages_root, PAGE_SUFFIXES))
    n_pages = min(limit, len(pages)) if limit else len(pages)

    # Скрипти — на локальний диск: htr_case_run.py кладе теку свого файла в sys.path
    # і звідти бере gpu_sato / fast_geom / pysar_lines_infer.
    code = Path("/tmp/htrcase/scripts")
    code.mkdir(parents=True, exist_ok=True)
    staged = []
    for src in scripts_root.rglob("*.py"):
        shutil.copy2(src, code / src.name)
        staged.append(src.name)
    # 🔴 Свіжість раннера: 05.09.2026 в ассетах лежала копія без ліміту
    # потоків, і флот ішов утричі повільніше — перевірялись лише ІМЕНА.
    # Хеші приходять із плану (`htr plan` рахує їх з архіву); розбіжність
    # валить старт до завантаження моделей, тобто до оплачуваної роботи.
    scripts_sha = _verify_scripts(code, params.get("scripts_sha256") or {})
    missing = [n for n in NEEDED_SCRIPTS if n not in staged]
    if missing:
        raise RuntimeError("у слагу %r бракує скриптів: %s" % (scripts_slug, missing))

    model_path = _find_model(models_root, model_name)
    voice_paths = [str(_find_model(models_root, v)) for v in voices]

    already = len(list(out_dir.glob("*.txt")))
    _BOX_RESUMED[0] += already
    if already:
        print("[htr-case] ▶ у теці вже %d сторінок — вони будуть пропущені" % already,
              flush=True)

    lock_path = Path("/tmp/htrcase/gpu.lock")
    base = [
        sys.executable, str(code / "htr_case_run.py"),
        "--case-dir", str(pages_root),
        "--out-dir", str(out_dir),
        "--model", str(model_path),
        "--device", "cuda:0",
        "--script", script,
        "--enhance", enhance,
        # Машинний канал прогресу: без нього тиша шарда невідрізненна від
        # роботи, і вотчдогу нема на що дивитись.
        "--progress-json",
    ]
    base += _pp_line_lift_args(model_path, code / "htr_case_run.py")
    if voice_paths:
        base += ["--models", ",".join(voice_paths)]
    if limit:
        base += ["--limit", str(limit)]
    if batch:
        base += ["--batch", str(batch)]
    if voice_batch > 1:
        base += ["--voice-batch", str(voice_batch)]
    if not seg_cache:
        base += ["--no-seg-cache"]
    else:
        # 💾 Кеш сегментації — у СТАБІЛЬНІЙ теці справи. Без явного шляху раннер
        # рахує її з хешу `/tmp/htrcase/pages_NN`, тобто з місця справи в черзі:
        # кеш, засіяний для перечитування іншою моделлю, влучав лише тоді, коли
        # справа стояла в черзі на тому самому місці, що й першого разу.
        base += ["--seg-cache-dir", str(work / SEG_CACHE_ARC)]
    # Стеля рядків на сторінку. Дефолти локального скрипта (400 + автоперепуск
    # 1600) працюють і тут, але щільний формуляр дешевше пустити одразу з
    # піднятою стелею: перепуск коштує ДРУГОГО проходу сторінки (48 с проти
    # 23), а на шлюбній метриці в стелю впирається більш як половина аркушів.
    if params.get("max_endpoints"):
        base += ["--max-endpoints", str(int(params["max_endpoints"]))]
    if params.get("seg_height"):
        base += ["--seg-height", str(int(params["seg_height"]))]
    if params.get("ceiling_retry") is not None:
        base += ["--ceiling-retry", str(int(params["ceiling_retry"]))]
    base += _pysar_fp16_flag(params)
    base += _seg_max_mpx_flag(params, code / "htr_case_run.py")
    base += _engine_patch_flags(params, code / "htr_case_run.py")
    base += _form_cells_flag(params, code / "htr_case_run.py")
    base += _whole_line_flag(params, code / "htr_case_run.py")
    # 🔴 Перевірка орієнтації кадру. Локально її вмикають звично, а в хмару
    # прапорець не доходив ЗОВСІМ — і перевернутий аркуш давав псевдокириличний
    # шум, невідрізненний від поганого письма. На костелі ф.685 це 109 сторінок
    # і два раунди підозр за маркерами формуляра, поки не прогнали локально.
    if params.get("orient_check"):
        base += ["--orient-check"]
    # 🔴 Куди рахувати sato: на карту чи на процесор. Дефолт раннера — карта, і
    # сам він попереджає, що на CPU «сторінка коштує вдвічі». Але це замір
    # ОДНОГО процесу; під шардингом картина інша, бо шарди б'ються за карту, а
    # ядра простоюють. Заміряно на живому боксі 04.09.2026: GPU 91%, при цьому
    # з 46 ядер квоти працює 11.7. Перевірити це можна лише прапорцем, і доти
    # він у хмару не доходив узагалі.
    if params.get("no_gpu_sato"):
        base += ["--no-gpu-sato"]
    if gpu_lock:
        # ⚠ Лок серіалізує GPU-фазу. На кількох картах спільний лок звів би
        # усю багатокартковість нанівець, тож ім'я лока робиться пер-карту
        # нижче, у `_start_shard`; тут лише позначаємо, що лок потрібен.
        base += ["--gpu-lock", str(lock_path)]

    n_gpus = max(1, len(_free_vram_per_card()))
    # 🎛 Регулятор — лише коли раннер в ассетах уміє і клейми, і злив: старий
    # раннер без зливу не вийшов би з флоту за проханням, і звужувати флот
    # довелося б убивством посеред сторінки.
    runner_script = code / "htr_case_run.py"
    regulate = (bool(params.get("regulate"))
                and bool(params.get("dynamic_pages", True))
                and _runner_supports(runner_script, "--claim")
                and _runner_supports(runner_script, "_drain"))
    if params.get("regulate") and not regulate:
        print("[htr-case] ⚠ регулятор вимкнено: раннер в ассетах не знає клеймів або "
              "зливу — флот фіксований (перепакуй архів новим раннером)", flush=True)
    shards_max = 0
    fleet_memory = params.get("_fleet_memory")
    material = _material_key(model_name, voices, params.get("frame_mpx_p95"))
    carried = None
    # 🎛 Ядер на шард. Перечитування іншою моделлю з готовою сегментацією не
    # платить за геометрію й sato (~74% процесора сторінки) — там план кладе
    # менше число, і регулятор може вирости понад звичну стелю за ядрами.
    reg_cores = float(params.get("cores_per_shard") or 0) or REG_CORES_PER_SHARD
    if regulate:
        # Число від воріт (або з рук) — СТЕЛЯ.
        shards_max = (int(params.get("shards_max") or shards or 0)
                      or _auto_shards(1.5, cores_per_shard=min(CORES_PER_SHARD, reg_cores)))
        shards_max = max(1, min(MAX_SHARDS, shards_max))
        # 🔴 Старт і за ядрами: вище `ядра / ядер на шард` регулятор однаково
        # не виросте, а стартувати там — одразу оверсабскрайб.
        cores_cap = max(1, int(_usable_cores() // reg_cores))
        carried = _carried_fleet(fleet_memory, material)
        if carried:
            # 🎛 Том черги стартує з того, до чого флот дійшов на попередньому.
            # Досі кожен том починав з нуля: 23 томи irnbuv1 (14.09.2026) — усі
            # від 10 шардів при стелі 20, бо регулятор дозріває 4–5 хв, а том
            # живе 3–6; коліно, знайдене на spr-2467 і cdiak1040-1-3, губилось
            # на наступному ж томі.
            shards = max(1, min(shards_max, int(carried["n_stable"]), cores_cap))
            knee = carried.get("knee")
            print("[htr-case] 🎛 регулятор: старт %d шардів — з попереднього тому (%s), "
                  "стеля %d" % (shards, "коліно %s" % knee if knee is not None
                               else "коліна ще не знайдено", shards_max), flush=True)
        else:
            # 🔴 Старт — від оцінки наглядача (площа кадру), а не від
            # `max(3.3, оцінка)`: на легких кадрах шард займає 0.6–1.3 ГБ карти
            # (A10, spr-2474: 592 МБ), і 3.3 ГБ садили флот удвічі нижче, ніж
            # влазить. Від важкого матеріалу стережуть OOM і тиск карти.
            start_gb = float(params.get("vram_gb_per_shard") or 0) or REG_START_GB
            shards = max(1, min(shards_max, _auto_shards(start_gb),
                                REG_START_PER_CARD_MAX * n_gpus, cores_cap))
            print("[htr-case] 🎛 регулятор: старт %d шардів (%.1f ГБ на шард), стеля %d — "
                  "далі флот міряє темп і пам'ять сам" % (shards, start_gb, shards_max),
                  flush=True)
    elif shards < 1:
        shards = _auto_shards(float(params.get("vram_gb_per_shard") or GB_PER_SHARD))
    if n_gpus > 1:
        print("[htr-case] карт %d — шарди розкладаю по всіх (cuda:0..%d)"
              % (n_gpus, n_gpus - 1), flush=True)
    if threads_per_shard <= 0:
        # під регулятором флот може вирости до стелі — потоки ділимо на неї
        threads_per_shard = max(1, min(8, _usable_cores() // max(shards, shards_max)))
    print("[htr-case] %d кадрів, %d шард(ів), карта=%s, ядер %d (видно %s)"
          % (n_pages, shards, _gpu_name(), _usable_cores(), os.cpu_count()),
          flush=True)
    print("[htr-case] модель=%s, голоси=%s" % (model_path.name,
                                               [Path(v).name for v in voice_paths]), flush=True)

    # ── чекпоінт-тред ───────────────────────────────────────────────────────
    # ЄДИНА ціль — `state_slug` на вхідному томі, і тільки архівами. Вихідний том
    # сюди не входить навмисно: бекенд синхронізує `working` сам (періодично і в
    # `finally`), а другий пофайловий обхід того самого дерева коштував би ще
    # хвилину на раунд — на мережевому томі один дрібний файл ≈ 1 с.
    stop = threading.Event()
    # 🔴 Нумерація ПРОДОВЖУЄТЬСЯ після відновлення, а не починається з одиниці.
    # Інакше нова оренда пише `ckpt_0001.tgz` поверх першого архіву попередньої
    # серії. Поки resume спрацював, це безпечно (новий перший чекпоінт містить
    # усе відновлене, тобто є надмножиною) — але саме тоді, коли resume впав
    # ЧАСТКОВО, ми затираємо базу попереднього прогону остаточно. Тобто
    # рятувальний механізм ламався рівно у випадку, заради якого існує.
    # Здоров'я чекпоінтів. Окремий словник, а не поле `fleet`, СВІДОМО: потік
    # чекпоінтів стартує РАНІШЕ, ніж будується `fleet`, і пряме звертання
    # працювало б лише завдяки тому, що перший раунд настає через 120 с. Той
    # самий словник кладеться у `fleet` за посиланням, тож усі оновлення
    # видно в кожній публікації без жодної залежності від порядку.
    ck_health = {"ok": 0, "files": 0, "last_ok": None, "exhausted": False}
    ck_state = {"rounds": int(params.get("_ckpt_start") or 0), "files": 0, "last_sec": None}
    ck_seen = {}
    ck_sink = _CkptSink(work, ckpt_urls, ck_state["rounds"]) if ckpt_urls else None
    if state_root is None and not ckpt_urls:
        print("[htr-case] ⚠ ні state_slug, ні ckpt_urls — чекпоінт лише штатним "
              "синком бекенда (а на Vast томів немає взагалі: урвана робота "
              "триматиметься на диску інстансу)", flush=True)

    def checkpoint(tag=""):
        if state_root is None and not ckpt_urls:
            return
        nxt = ck_state["rounds"] + 1
        t = time.time()
        if ck_sink is not None:
            # Ковзний останній слот: вичерпання немає (див. `_CkptSink`).
            n = ck_sink.push()
            nxt = ck_sink.rounds
        else:
            n = _mirror_archive(work, state_root, ck_seen, nxt)
        # Порожній раунд НЕ палить слот посилання: нема чого лити — нема чого
        # й нумерувати.
        if n:
            ck_state["rounds"] = nxt
            ck_state["ok"] = ck_state.get("ok", 0) + 1
            ck_state["last_ok"] = _utc_iso()
        ck_state["exhausted"] = bool(ck_sink is not None and ck_sink.stuck)
        ck_state["files"] += n
        # 🔴 Здоров'я чекпоінтів мусить бути ВИДНИМ наглядачу. Досі вичерпані
        # чи протерміновані посилання лишали слід лише в лозі на боксі — у
        # який агенту за контрактом дивитись не треба, — і захід міг годинами
        # їхати без жодної точки відновлення, не знаючи про це.
        ck_health["ok"] = ck_state.get("ok", 0)
        ck_health["files"] = ck_state["files"]
        ck_health["last_ok"] = ck_state.get("last_ok")
        ck_health["exhausted"] = bool(ck_state.get("exhausted"))
        ck_health["tail_rewrites"] = ck_sink.tail_rewrites if ck_sink is not None else 0
        ck_state["last_sec"] = round(time.time() - t, 1)
        if n and ck_sink is None:
            print("[htr-case] чекпоінт%s → ckpt_%04d.tgz: %d файл(ів) за %.1f с"
                  % (tag, ck_state["rounds"], n, ck_state["last_sec"]), flush=True)

    def checkpointer():
        _checkpoint_loop(stop, checkpoint_sec, checkpoint)

    ck_thread = threading.Thread(target=checkpointer, daemon=True)
    if state_root is not None or ckpt_urls:
        ck_thread.start()

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    # ‼ Без цього кожен шард вважає машину своєю: на Beam-хості з 255 ядрами
    # чотири шарди розгорнули BLAS/OpenMP на 182 ядра сумарно (дашборд, 2026-08-09),
    # тоді як контейнеру замовлено 8. Це не швидкість, а контекст-світчі й тротлінг
    # до квоти. Дефолт рахується від КВОТИ (`_usable_cores`), а не від видимих:
    # до 04.09.2026 тут стояв `os.cpu_count()`, тобто хост, і рятував лише
    # стеля 8 — на боксі з 96 видимими проти 46 квоти виходило 8 потоків там,
    # де бюджет 5.
    if threads_per_shard > 0:
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[var] = str(threads_per_shard)
        print("[htr-case] потоків на шард: %d · ядер %d із %s видимих"
              % (threads_per_shard, _usable_cores(), os.cpu_count()), flush=True)

    t0 = time.time()
    rcs = {}
    fleet = {
        "ckpt": ck_health,   # той самий об'єкт — оновлення видно без копіювання
        "schema": 1,
        "case": case_label,
        "case_index": params.get("_case_index") or 1,
        "cases_total": params.get("_cases_total") or 1,
        "phase": "running",
        "n_pages_expected": n_pages,
        "started": _utc_iso(),
        "shards": {},
        "oom_events": 0,
        "n_gpus": n_gpus,
        "quarantine": [],
        "suspects": {},
        "resumed_pages": already,
        "threads_per_shard": threads_per_shard,
        # 🔴 Лише якщо раннер в ассетах прапорець знає: 06.09.2026 бокс-раннер
        # додав `--claim` до копії без нього — усі шарди впали на argparse ще
        # до першої сторінки, і захід пішов у догін з нулем. Старий раннер
        # мовчки їде статичним зрізом, і це видно в лозі.
        "dynamic": bool(params.get("dynamic_pages", True))
        and _runner_supports(code / "htr_case_run.py", "--claim"),
    }
    if params.get("dynamic_pages", True) and not fleet["dynamic"]:
        print("[htr-case] ⚠ раннер в ассетах не знає --claim — статичний зріз "
              "сторінок (перепакуй архів новим раннером)", flush=True)
    try:
        # 🔴🔴 САМОЛІКУВАННЯ ПРИ OOM: звужуємо флот, а не доліковуємо потім.
        #
        # Доти OOM лише РАХУВАВСЯ. Шард, який уперся у VRAM, падав на кожній
        # наступній сторінці до кінця своєї частки — і «лікуванням» ставав
        # догінний прохід, що переганяв усе пропущене ОДНИМ шардом. На справі
        # 2026-08-12 це означало: 70% сторінок у збоях, а потім ті самі 70%
        # серіалізовано — тобто найдорожчий можливий спосіб.
        #
        # Тепер: помітили OOM у кількох шардів — гасимо флот, зменшуємо його на
        # третину й піднімаємо знову. Уже прочитані сторінки лежать на диску й
        # пропускаються самим скриптом, тож ніщо не рахується двічі. Дві спроби
        # звуження, далі працюємо тим, що є, і лишаємо решту догону.
        oom_shrinks = 0
        while True:
            fleet["shards"] = {}
            fleet["oom_events"] = 0
            # 🧲 Клейми з попереднього флоту (переоренда, OOM-звуження) несуть
            # pid-и, які на цій машині можуть належати іншим процесам —
            # перевірка життя збрехала б. Чистий старт: без txt = без клейму.
            _clear_claims(out_dir)
            _clear_drains(out_dir)
            denom = REG_DENOM if regulate else shards
            fleet["denom"] = denom
            for k in range(shards):
                _start_shard(k, denom, base, env, logs_dir, fleet)
                print("[htr-case] шард %d/%d стартував" % (k + 1, shards), flush=True)
            regulator = (_FleetRegulator(fleet, out_dir=out_dir, base=base, env=env,
                                         logs_dir=logs_dir, denom=denom,
                                         ceiling=shards_max, cores=_usable_cores(), t0=t0,
                                         memory=carried, cores_per_shard=reg_cores,
                                         frames_source=lambda: [(pages_root, out_dir)],
                                         seg_cap_mpx=_seg_cap_of(params,
                                                                 code / "htr_case_run.py"),
                                         seg_mode=_seg_mode_of(params,
                                                               code / "htr_case_run.py"))
                         if regulate else None)

            rcs = _watch_fleet(fleet, out_dir, shards=shards, stall_sec=stall_sec,
                               restart_max=restart_max, base=base, env=env,
                               logs_dir=logs_dir, t0=t0, regulator=regulator)
            if regulator is not None and fleet_memory is not None:
                fleet_memory.clear()
                fleet_memory.update(regulator.remember())
                fleet_memory["material"] = material
                carried = fleet_memory

            oom = int(fleet.get("oom_events") or 0)
            left = len(_missing_pages(out_dir, [pp.stem for pp in _script_pages(pages_root)]))
            if oom < OOM_SHRINK_TRIGGER or shards <= 1 or oom_shrinks >= OOM_SHRINK_MAX                     or not left:
                if oom >= OOM_SHRINK_TRIGGER and shards <= 1:
                    print("[htr-case] ⚠ OOM на ОДНОМУ шарді — звужувати нікуди; "
                          "справі потрібна карта з більшою VRAM або більший "
                          "vram_gb_per_shard", flush=True)
                break
            oom_shrinks += 1
            smaller = max(1, shards - max(1, shards // 3))
            print("[htr-case] 🔧 OOM ×%d → звужую флот %d → %d шардів "
                  "(лишилось %d сторінок; зроблене не переробляється)"
                  % (oom, shards, smaller, left), flush=True)
            fleet["oom_shrinks"] = oom_shrinks
            fleet["shards_now"] = smaller
            shards = smaller
            _set_phase("running", shards=[])
    finally:
        # Ловить і виняток, і KeyboardInterrupt: усе, що вже прочитано, мусить
        # доїхати на том до того, як процес помре.
        stop.set()
        try:
            checkpoint(" (фінальний)")
        except Exception as exc:
            print("[htr-case] ⚠ фінальний чекпоінт упав: %r" % (exc,), flush=True)
    # ── ворота повноти + догін ──────────────────────────────────────────────
    # 🔴 Тут і тільки тут з'ясовується, чи справа справді зроблена. Усе решта
    # (rc шардів, `failed_shards`, «✓ готово:» у логах) уже показувало успіх
    # на прогоні, де 46 сторінок з'їв CUDA OOM. Єдина правда — файли на диску.
    expected_paths = _script_pages(pages_root)
    if limit:
        expected_paths = expected_paths[:limit]
    expected_stems = [p.stem for p in expected_paths]
    catchup_rounds = 0
    missing = _missing_pages(out_dir, expected_stems)
    # 🧩 Частина, яку не качали як прочитану, а тексту сторінки бракує: порожній
    # файл на місці кадру догін не прочитає ніколи. Довозимо справжні кадри.
    ghosts = {Path(n).stem: url for url, frames in skipped_parts for n in frames}
    for url in sorted({ghosts[stem] for stem in missing if stem in ghosts}):
        print("[htr-case] 🔴 %s пропущено як прочитану, а сторінок бракує — качаю"
              % _url_name(url), flush=True)
        fetch(url, pages_dl)
    while missing and catchup_rounds < catchup_passes:
        catchup_rounds += 1
        fleet["phase"] = "catchup"
        _publish(fleet, t0)
        idx = [i for i, stem in enumerate(expected_stems, 1) if stem in set(missing)]
        print("[htr-case] 🩹 догін №%d: %d сторінок (%s)"
              % (catchup_rounds, len(idx), ", ".join(missing[:8])
                 + ("…" if len(missing) > 8 else "")), flush=True)
        rc = _catchup_pass(base, idx, env, logs_dir, catchup_rounds)
        print("[htr-case] 🩹 догін №%d rc=%s" % (catchup_rounds, rc), flush=True)
        before, missing = missing, _missing_pages(out_dir, expected_stems)
        if len(missing) >= len(before):
            # Догін нічого не дав — це вже не OOM, а отруйні кадри.
            print("[htr-case] 🩹 догін не зрушив (%d → %d) — далі немає сенсу"
                  % (len(before), len(missing)), flush=True)
            break

    wall = time.time() - t0
    bad = [k for k, rc in rcs.items() if rc != 0]

    # ── замір ───────────────────────────────────────────────────────────────
    meta_pages = {}
    whole = out_dir / "_htr_meta.json"
    if whole.is_file():
        try:
            meta_pages.update(json.loads(whole.read_text(encoding="utf-8")).get("pages", {}))
        except Exception:
            pass
    for part in sorted(out_dir.glob("_htr_meta.part*.json")):
        try:
            meta_pages.update(json.loads(part.read_text(encoding="utf-8")).get("pages", {}))
        except Exception:
            pass

    secs = [v.get("sec") for v in meta_pages.values() if isinstance(v.get("sec"), (int, float))]
    lines = [v.get("lines") for v in meta_pages.values() if isinstance(v.get("lines"), int)]
    chars = [v.get("chars") for v in meta_pages.values() if isinstance(v.get("chars"), int)]
    enhanced = sum(1 for v in meta_pages.values() if v.get("enhanced") not in (None, "", "none"))

    done_now = max(0, len(meta_pages) - already)
    summary = {
        "n_pages_input": n_pages,
        "n_pages_total": len(meta_pages),
        "n_pages_this_run": done_now,
        "resumed_pages": already,
        "shards": shards,
        "gpu": _gpu_name(),
        "cpu_count": os.cpu_count(),
        "gpu_lock": gpu_lock,
        "n_gpus": n_gpus,
        "shards_by_gpu": fleet.get("shards_by_gpu") or {},
        "seg_cache": seg_cache,
        "enhance": enhance,
        "model": model_path.name,
        "voices": [Path(v).name for v in voice_paths],
        "wall_sec": round(wall, 1),
        # ‼ Головне число заміру: wall / зроблені В ЦЬОМУ запуску сторінки. Саме
        # воно, а не сума посторінкових `sec`: у шардах вони йдуть паралельно, і
        # їхня сума більша за wall рівно в стільки разів, скільки паралелізму
        # реально вийшло — цю величину видно нижче як `parallel_gain`.
        "sec_per_page": round(wall / done_now, 2) if done_now else None,
        "pages_per_hour": round(3600.0 * done_now / wall) if wall > 0 and done_now else None,
        "sum_page_sec": round(sum(secs), 1) if secs else None,
        "parallel_gain": round(sum(secs) / wall, 2) if secs and wall > 0 else None,
        "lines_total": sum(lines) if lines else 0,
        "chars_total": sum(chars) if chars else 0,
        "lines_per_page_median": (sorted(lines)[len(lines) // 2] if lines else None),
        "enhanced_pages": enhanced,
        "shard_rc": rcs,
        "failed_shards": bad,
        # ── повнота ─────────────────────────────────────────────────────────
        # Ці п'ять полів і є ворота: `complete` рахується з ФАЙЛІВ на диску, а
        # не з лічильників конвеєра, і саме його дивиться `fetch`.
        "n_pages_expected": len(expected_stems),
        "n_pages_txt": len(list(out_dir.glob("*.txt"))),
        "missing_pages": missing,
        "quarantined_pages": sorted(_quarantined_stems(out_dir)),
        "complete": not missing,
        "catchup_rounds": catchup_rounds,
        "scripts_sha256": scripts_sha,
        "oom_events": fleet.get("oom_events", 0),
        "oom_events_total": fleet.get("oom_events_total", 0),
        "oom_kills": fleet.get("oom_kills", 0),
        # 🎛 що флот виміряв сам: коліно, темп на кожному рівні, пам'ять шарда.
        # Це калібрування на наступні плани замість формули з площі кадру.
        "regulator": fleet.get("regulator"),
        "shards_max": shards_max,
        "shard_restarts": {k: v.get("restarts", 0) for k, v in fleet["shards"].items()
                           if v.get("restarts")},
        "stall_sec": stall_sec,
        "checkpoint_sec": checkpoint_sec,
        "checkpoint_rounds": ck_state["rounds"],
        "checkpoint_files": ck_state["files"],
        "checkpoint_state": str(state_root) if state_root else None,
        "checkpoint_last_sec": ck_state["last_sec"],
        **_fingerprint(params, model_path, voice_paths, code / "htr_case_run.py"),
        "startup_sec": round(t0 - t_start, 1),
        "finished": _utc_iso(),
    }

    if make_bundle:
        with tarfile.open(work / "htr_case_bundle.tgz", "w:gz") as tf:
            for d in sorted(work.glob("out*")):
                if d.is_dir():
                    tf.add(d, arcname=d.name)
            tf.add(logs_dir, arcname="logs")
    (work / "htr_case_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        checkpoint(" (підсумок)")
    except Exception:
        pass

    # 🔴 `done` означає «черга скінчилась», а не «ця справа скінчилась».
    # Інакше наглядач забере результат після ПЕРШОЇ справи й погасить бокс,
    # на якому ще мали рахуватись решта.
    final = bool(params.get("_final_case", True))
    # 🔴 `_final_case` мусить керувати ОБОМА гілками. Гілка `done` його
    # перевіряла, а `failed` — ні: неповна справа №1 із трьох публікувала
    # `phase="failed"`, наглядач трактує `failed` як термінал, забирає
    # результат і гасить бокс ПОСЕРЕД черги — при тому, що решта справ ще
    # мали рахуватись і вже оплачені.
    if not summary["complete"]:
        fleet["phase"] = "failed" if final else "running"
    else:
        fleet["phase"] = "done" if final else "running"
    fleet["complete"] = summary["complete"]
    fleet["missing"] = missing[:20]
    fleet["missing_count"] = len(missing)
    fleet["catchup_rounds"] = catchup_rounds
    _publish(fleet, t0)

    # 🔴 Сентинел, а не фраза. «✓ готово:» друкує КОЖЕН шард у свій лог, і
    # саме на ньому конвеєр вирішив, що справа завершена, забравши 203 з 323
    # сторінок. Цей рядок з'являється рівно один раз на прогін.
    if final:
        print("%s%s" % (DONE_SENTINEL, json.dumps(
        {k: summary[k] for k in ("n_pages_expected", "n_pages_txt", "n_pages_this_run",
                                 "complete", "missing_pages", "catchup_rounds",
                                 "oom_events", "wall_sec", "sec_per_page",
                                 "pages_per_hour", "parallel_gain", "failed_shards")},
            ensure_ascii=False)), flush=True)
    summary["case"] = case_label

    if bad:
        raise RuntimeError("шарди впали: %s — див. logs/ у виході" % bad)
    if missing and not allow_incomplete:
        raise RuntimeError(
            "НЕПОВНО: %d із %d сторінок без тексту після %d догонів — %s%s. "
            "Це саме той випадок, коли раніше job звітував успіх "
            "(-p allow_incomplete=true щоб прийняти як є)."
            % (len(missing), len(expected_stems), catchup_rounds,
               ", ".join(missing[:10]), "…" if len(missing) > 10 else ""))
    return summary


if __name__ == "__main__":
    main({})
