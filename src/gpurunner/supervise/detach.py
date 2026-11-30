"""Запустити наглядача так, щоб він пережив сесію, яка його запустила.

🔴🔴 Це не зручність, а умова роботи. Наглядач живе годинами, а запускає його
агент із сесії, яку зачищають; виміряно 19.08.2026 тричі поспіль:

| спосіб | що сталось |
|---|---|
| `Start-Process -WindowStyle Hidden` | помер разом із зачисткою сесії |
| `cmd /c` через WMI | те саме |
| `nohup … &` | те саме (на Windows `nohup` не рятує взагалі) |
| `.bat` у власній консолі | пережив, але лишав вікно |
| **Планувальник завдань** | **пережив** |

Тобто відв'язати процес від батька на Windows надійно вміє лише служба
планувальника: вона стартує задачу від себе, а не від нашого дерева процесів.
(21.11.2026: Bash і PowerShell агента Claude Code НЕ сидять у job-об'єкті —
`IsProcessInJob` = false, — тож `CREATE_BREAKAWAY_FROM_JOB` нічого не змінює;
як саме харнес зачищає сесію, не міряно, тому таблиця вище лишається в силі.)

🔴 Задача одноразова (без тригерів, лише `/run`, без умов живлення — див.
`schedule_hidden`) і ВИДАЛЯЄТЬСЯ, щойно наглядач завершився.
Забута задача одного разу підняла НОВУ оренду о 23:59 без жодного нагляду —
саме тому прибирання тут не «охайність», а запобіжник від витрат.

🔴🔴 Linux: `setsid` відчіплює від термінала, але НЕ від cgroup запуску. Звіт
дослідника 14.10.2026: п'ять наглядачів, запущених `--detach`, зникли
одночасно без вердикту й без `atexit`, а п'ять боксів горіли далі ($0.90/год)
— systemd прибрав контекст запуску разом з усім його cgroup (`KillMode=
control-group`), і `setsid`, `nohup` чи подвійний fork від цього не рятують.
Те саме роблять пісочниці агентів (Codex, Claude Code): після виклику гине весь
їхній простір процесів. Тому там, де є user-менеджер systemd, наглядач іде
окремим transient-юнітом (`systemd-run --user`) — власний cgroup, батько —
systemd, а не ми. `setsid` лишається запасним шляхом і каже про себе чесно.
"""

from __future__ import annotations

import contextlib
import os
import re
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

TASK_PREFIX = "gpurunner-htr"

#: Через цю змінну відчеплений наглядач дізнається, ЯК його відчепили, і пише це
#: в стан (`detached_how`): викликач (Нишпорка, агент) бачить «setsid — не
#: переживе пісочницю» там само, де й решту стану, а не лише в рядку консолі.
ENV_DETACHED_HOW = "GPURUNNER_DETACHED_HOW"


def task_name(session: str) -> str:
    return f"{TASK_PREFIX}-{session}"


def self_argv() -> list[str]:
    """Чим кликати САМ gpurunner із задачі планувальника, де PATH порожній.

    🔴🔴 Було `which("gpurunner") or sys.executable` — і без gpurunner у PATH
    задача кликала `python.exe htr supervise …`: «can't open file …\\htr».
    Наглядач не стартував, стану не було, а викликач (обгортка над
    `gpurunner htr …`) рапортував «пішов у фон» (10.09.2026, перший бойовий запуск). До того ж `sys.executable` тут
    буває БАЗОВИМ інтерпретатором (Python312), а не venv — тож і «сусід
    python.exe» не рятує. Тому порядок: PATH → сам запущений `gpurunner.exe`
    (`sys.argv[0]`) → `Scripts` у `sys.prefix` (у venv це venv, навіть коли
    `sys.executable` базовий) → поруч із `sys.executable` → `python -m gpurunner`.
    Спільне для наглядача й `gpurunner bg`: дві копії пошуку вже розійшлись раз.
    """
    name = "gpurunner.exe" if os.name == "nt" else "gpurunner"
    found = shutil.which("gpurunner")
    if found:
        return [found]
    me = Path(sys.argv[0]) if sys.argv and sys.argv[0] else None
    if me is not None and me.stem.lower() == "gpurunner" and me.is_file():
        return [str(me.resolve())]
    for cand in (Path(sys.prefix) / ("Scripts" if os.name == "nt" else "bin") / name,
                 Path(sys.executable).with_name(name)):
        if cand.is_file():
            return [str(cand)]
    return [sys.executable, "-m", "gpurunner"]


def _windows() -> bool:
    """Окремою функцією, щоб тести POSIX-гілок не підміняли `os.name` усьому
    процесу: на Windows це ламає `pathlib` (PosixPath не створюється)."""
    return os.name == "nt"


def supported() -> bool:
    """Чи вміємо відчепити процес на цій системі.

    🔴 На POSIX бінарник `setsid` НЕ потрібен: `_spawn_posix` відчіплює через
    `Popen(start_new_session=True)`, тобто системним викликом. Стара умова
    вимагала саме бінарника, а його немає на macOS — і `--detach` там
    відхилявся, хоча все потрібне для нього було на місці.
    """
    return os.name in ("nt", "posix")


def spawn(argv: list[str], *, session: str, owner: str = "") -> str:
    """Запустити `gpurunner htr supervise …` відчепленим. Повертає опис способу.

    `argv` — аргументи ПІСЛЯ `gpurunner`, тобто `["htr", "supervise", ...]`.
    """
    if os.name == "nt":
        return _spawn_schtasks(argv, session=session, owner=owner)
    return _spawn_posix(argv, session=session, owner=owner)


def _script_path(session: str) -> Path:
    from gpurunner.config import data_dir

    path = data_dir() / "htr" / f"{session}.cmd"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _launcher_path(session: str) -> Path:
    """Старий пускач WSH (до 21.11.2026). Більше не пишеться; `cleanup` прибирає
    той, що лишився від старої версії."""
    return _script_path(session).with_suffix(".vbs")


def started_scripts(script: Path) -> list[Path]:
    """Усі скрипти старту, що `schedule_hidden` заводив під цю базову назву.

    Кожен старт має власне ім'я `<база>.<8 hex>.cmd` (див. `schedule_hidden`);
    точний шаблон, а не `<база>*`: сесія `htr-x` не має зачепити `htr-x-2`.
    """
    pattern = re.compile(re.escape(script.stem) + r"\.[0-9a-f]{8}\.cmd")
    try:
        return [p for p in script.parent.iterdir() if pattern.fullmatch(p.name)]
    except OSError:
        return []


def _spawn_schtasks(argv: list[str], *, session: str, owner: str) -> str:
    """Windows: задача планувальника на «через хвилину», яку сама себе прибере.

    🔴🔴 Команда їде ФАЙЛОМ-ОБГОРТКОЮ, а не рядком у `/tr`, і це не смак.
    Спроба зібрати `cmd /c "…"` з екранованими лапками провалилась на першому ж
    бойовому запуску 04.09.2026: у задачі опинялась зворотна скісна перед
    кожною лапкою навколо шляху. Так екранує C-рантайм, а `cmd` такого не
    розуміє — він бачить саме скісну. Задача відпрацьовувала за секунду з кодом
    1, стан не створювався, і причини не було ніде.

    З файлом вкладених лапок немає взагалі: у `/tr` їде один шлях, а всі лапки
    лишаються всередині скрипта, де їх читає той самий `cmd`, що їх і написав.
    Побічний виграш: файл можна прочитати очима й запустити руками.
    """
    name = task_name(session)
    command = " ".join(f'"{a}"' if (" " in a or not a) else a for a in [*self_argv(), *argv])
    script = _script_path(session)
    lines: list[str] = []
    # 🔴 Робочий каталог. Задача планувальника не має його взагалі й дістає
    # `C:\Windows\System32`, де створити теку не можна. Наглядач тепер усі свої
    # шляхи будує абсолютно, але другий рубіж дешевий: будь-який відносний
    # шлях, який колись знову з'явиться, впаде тут у видиме місце, а не в
    # системну теку. Спіймано бойовим експериментом 04.09.2026 —
    # `PermissionError: 'out'` посеред рятувального забору.
    workdir = _spawn_log_path(session).parent
    lines.append(f'cd /d "{workdir}"')
    # 🔴 Задача планувальника НЕ успадковує оточення того, хто її завів: вона
    # стартує з оточенням входу користувача. Тому наше `GPURUNNER_*` їде явно —
    # інакше Нишпорчин `GPURUNNER_REPO_DATA_DIR` губився, і відчеплений наглядач
    # заводив порожній реєстр боксів у профілі (на POSIX `Popen` передає все).
    for key, value in sorted(_inherited_env().items()):
        lines.append(f'set "{key}={value}"')
    if owner:
        lines.append(f"set GPURUNNER_OWNER={owner}")
    how = f"задача планувальника {name} (без вікна, {launcher_kind()})"
    lines.append(f'set "{ENV_DETACHED_HOW}={how}"')
    # 🔴 Вивід МУСИТЬ кудись іти. Власний лог наглядач заводить лише ПІСЛЯ того,
    # як прочитав план і створив стан; усе, що падає раніше, інакше зникає
    # безслідно — лишається код повернення в планувальнику й нічого більше.
    lines.append(f'{command} > "{_spawn_log_path(session)}" 2>&1')
    schedule_hidden(name, script, lines, log=_spawn_log_path(session))
    return how


def _inherited_env() -> dict[str, str]:
    """`GPURUNNER_*` цього процесу, які відчеплена задача мусить побачити.

    `GPURUNNER_OWNER` іде окремо (його дає викликач), а `%` подвоюється: у
    `.cmd` він розкривав би змінні посеред шляху.
    """
    # `PYTHONPATH` — теж: код робочої гілки (worktree), з яким складено план, мусить
    # вести й сам захід. Без нього задача планувальника брала встановлений пакет, і
    # робітник на боксі був не той, що в плані (22.11.2026, проба ручок друку).
    return {k: v.replace("%", "%%") for k, v in os.environ.items()
            if (k.upper().startswith("GPURUNNER_") or k.upper() == "PYTHONPATH")
            and k.upper() not in ("GPURUNNER_OWNER", ENV_DETACHED_HOW)
            and v and "\n" not in v and '"' not in v}


def _pythonw() -> Path | None:
    """`pythonw.exe` для пускача: будь-який, бо пускач — лише stdlib.

    Порядок: поруч із `sys.executable` (venv чи `uv tool`), `Scripts` у
    `sys.prefix` (venv, коли `sys.executable` базовий — див. `self_argv`), корінь
    `sys.prefix`, базовий інтерпретатор.
    """
    for cand in (Path(sys.executable).with_name("pythonw.exe"),
                 Path(sys.prefix) / "Scripts" / "pythonw.exe",
                 Path(sys.prefix) / "pythonw.exe",
                 Path(sys.base_prefix) / "pythonw.exe"):
        if cand.is_file():
            return cand
    return None


def _conhost() -> Path:
    return Path(os.environ.get("SYSTEMROOT") or r"C:\Windows") / "System32" / "conhost.exe"


def launcher_kind() -> str:
    """Чим задача стартує `.cmd` без вікна — для `how` і стану наглядача."""
    return "pythonw" if _pythonw() is not None else "conhost --headless"


def _launch_action(script: Path, log: Path | None) -> tuple[str, str]:
    """Дія задачі планувальника: (Command, Arguments).

    🔴🔴 НЕ `wscript.exe` + `.vbs` — ця ланка зламалась 21.11.2026 (повна
    історія — у `_win_launch.py`). Перший вибір — `pythonw.exe` з нашим
    stdlib-пускачем: виміряно живцем, старт за 0,5 с, без вікна ні в нього,
    ні в `cmd`, ні в консольних дітей наглядача. Запасний — `conhost.exe
    --headless` (Windows 10 1809+), коли `pythonw` поруч немає взагалі
    (вбудований Python без нього): він тримає консоль без вікна сам.
    """
    pyw = _pythonw()
    if pyw is not None:
        launcher = Path(__file__).with_name("_win_launch.py")
        args = f'-I "{launcher}" "{script}"' + (f' "{log}"' if log else "")
        return str(pyw), args
    cmd = Path(os.environ.get("SYSTEMROOT") or r"C:\Windows") / "System32" / "cmd.exe"
    return str(_conhost()), f'--headless "{cmd}" /d /c "{script}"'


def schedule_hidden(name: str, script: Path, lines: list[str], *,
                    log: Path | None = None) -> Path:
    """Задача планувальника БЕЗ ВІКНА, що видаляє СЕБЕ першим рядком.

    Спільне для наглядача й `gpurunner bg`: обидві пастки нижче куплені
    інцидентами, і тримати їх у двох копіях означало б полагодити одну.

    `script` — базова назва; справжній файл — `<база>.<8 hex>.cmd`, власний у
    кожного старту (повертається). `log` — куди пускач запише, якщо САМ не
    зміг стартувати скрипт (інакше `pythonw` ковтає помилку безслідно).
    """
    body = [# 🔴🔴 `chcp 65001` — у тому самому рядку, ДО будь-якого шляху. Файл
            # пишеться в UTF-8, а `cmd` читає батник кодовою сторінкою консолі:
            # на звичайній українській чи російській Windows це OEM 866.
            # Простір Нишпорки за замовчуванням — `Documents\Нишпорка`, і шлях
            # до плану доїжджав до наглядача кашею: «[Errno 2] No such file»
            # (звіт користувачки 10.10.2026). `chcp` у її консолі не рятував:
            # задача має власну. Машина розробника цього не бачила — на ній
            # увімкнено системний UTF-8 (ACP = OEMCP = 65001). `cmd` читає
            # батник рядок за рядком, тож усе нижче вже йде в UTF-8.
            "@echo off & chcp 65001 >nul",
            # 🔴🔴 Задача прибирає СЕБЕ першим рядком, а не в `finally`.
            # До 21.11.2026 поруч із `/run` стояв одноразовий тригер «+1 хв», а
            # пускач виходить за мить — тож для планувальника задача вже
            # завершена, і за хвилину тригер піднімав ДРУГУ копію. 10.09.2026
            # саме так двічі стартувала черга FS, і дві копії писали в одну
            # теку кадрів. Тригера тепер немає взагалі, але задача, що
            # лишилась у планувальнику, — це сміття, яке хтось колись
            # запустить руками. Видалення визначення не чіпає процесу, що вже
            # біжить (перевірено 21.11.2026 і для пускача pythonw).
            f'schtasks /delete /f /tn "{name}" >nul 2>&1',
            # 🔴 Вивід Python у файл (`> spawn.log`) інакше пишеться ANSI-
            # сторінкою (1251), і перший же `💵` чи `🔥` у рядку наглядача
            # кидав би `UnicodeEncodeError` — уже ПІСЛЯ оренди. Оточення
            # викликача з його `PYTHONIOENCODING` задача не успадковує.
            'if not defined PYTHONIOENCODING set "PYTHONIOENCODING=utf-8"',
            *lines,
            # Скрипт старту прибирає себе, коли команда скінчилась: у кожного
            # старту тепер власне ім'я, і без цього вони накопичувались би.
            # `(goto)` спершу виводить `cmd` з батника, тож `del` не лається
            # «не вдається знайти пакетний файл».
            '(goto) 2>nul & del "%~f0"']
    # 🔴🔴 Власне ім'я скрипта на КОЖЕН старт. 21.11.2026 пускач (тоді ще
    # `wscript`) прокидався через хвилини, коли викликач уже здався й прибрав
    # усе. Якби новий старт тієї самої сесії писав скрипт за тим самим шляхом,
    # запізнілий пускач виконав би вже НОВИЙ скрипт — друга копія наглядача.
    # Тому старі скрипти цієї бази прибираються, а новий має свій суфікс:
    # запізнілий пускач не знайде свого файла й просто вийде.
    for old in (*started_scripts(script), script, script.with_suffix(".vbs")):
        with contextlib.suppress(OSError):
            old.unlink()
    started = script.with_name(f"{script.stem}.{secrets.token_hex(4)}.cmd")
    started.write_text("\r\n".join(body) + "\r\n", encoding="utf-8")

    # 🔴 БЕЗ ВІКНА. Задача планувальника виконується в ІНТЕРАКТИВНІЙ сесії, і
    # `cmd` відкриває чорне вікно консолі на весь захід — тобто на години.
    #
    # ⚠ Штатний спосіб це прибрати (`/ru <користувач> /np`, «виконувати, коли
    # користувач не ввійшов») на цій машині ЗАБОРОНЕНО політикою — перевірено
    # 04.09.2026, `schtasks` відмовляє. Тому вікно ховає пускач задачі
    # (`_launch_action`): він стартує наш `cmd` без вікна й виходить. Прав не
    # треба, процес переживає і пускач, і сесію.
    #
    # 🔴🔴 Задача — з XML, а не з `/sc once /tr`. Так заведена задача мовчки
    # дістає умову «лише від мережі» (`DisallowStartIfOnBatteries` і
    # `StopIfGoingOnBatteries` = true, перевірено `schtasks /query /xml`). На
    # ноутбуці від батареї `schtasks /run` відповідає SUCCESS і НЕ запускає
    # нічого: ні лога старту, ні запису в журналі Application, а за 120 с
    # задачу прибирали — «наглядач НЕ стартував» без жодного сліду (звіт
    # користувачки 10.10.2026, тричі поспіль; у передньому плані той самий план
    # пройшов). Машина розробника — стаціонарна, тому не бачила цього ніколи.
    xml = started.with_suffix(".xml")
    command, arguments = _launch_action(started, log)
    # schtasks читає XML задачі лише в UTF-16
    xml.write_text(_task_xml(command, arguments), encoding="utf-16")
    try:
        subprocess.run(["schtasks", "/create", "/f", "/tn", name, "/xml", str(xml)],
                       check=True, capture_output=True, text=True)
    finally:
        with contextlib.suppress(OSError):
            xml.unlink()
    subprocess.run(["schtasks", "/run", "/tn", name],
                   check=True, capture_output=True, text=True)
    return started


def _task_xml(command: str, arguments: str) -> str:
    """Визначення одноразової задачі, яку не спиняє живлення від батареї.

    🔴 БЕЗ `<Triggers>`: задачу стартує лише наш `/run` (живцем 21.11.2026:
    така задача реєструється й стартує за секунду). Одноразовий тригер «+1 хв»,
    що стояв тут до того, нічого не страхував, а лише підіймав другу копію:
    21.11.2026 саме він дав `Last Result 0x800710E0` — `IgnoreNew` відкинув
    його, бо перший запуск (завислий `wscript`) ще «біг».
    """
    from xml.sax.saxutils import escape

    return (
        '<?xml version="1.0" encoding="UTF-16"?>\n'
        '<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">\n'
        "  <Principals>\n"
        '    <Principal id="Author">\n'
        "      <LogonType>InteractiveToken</LogonType>\n"
        "      <RunLevel>LeastPrivilege</RunLevel>\n"
        "    </Principal>\n"
        "  </Principals>\n"
        "  <Settings>\n"
        "    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>\n"
        "    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>\n"
        "    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>\n"
        "    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>\n"
        "    <Enabled>true</Enabled>\n"
        "  </Settings>\n"
        '  <Actions Context="Author">\n'
        "    <Exec>\n"
        f"      <Command>{escape(command)}</Command>\n"
        f"      <Arguments>{escape(arguments)}</Arguments>\n"
        "    </Exec>\n"
        "  </Actions>\n"
        "</Task>\n"
    )


#: Що означає «Last Result» задачі, яка лишилась після невдалого старту.
_TASK_RESULTS = {
    0x41303: "планувальник її так і не запустив",
    0x41301: "пускач задачі досі «біжить» і до скрипта старту не дійшов",
    # Перевірено живцем 21.11.2026: саме цей код ставить `IgnoreNew`, коли
    # задачу кличуть удруге, а перший запуск ще не скінчився. До того тут
    # стояло «умови живлення», і через це 21.11 шукали не там.
    0x800710E0: ("другий запуск відкинуто: перший пускач задачі ще висів "
                 "(IgnoreNew)"),
}


def task_report(name: str) -> str:
    """Що планувальник каже про задачу після невдалого старту — людською.

    🔴 Без цього «наглядач НЕ стартував» лишався без причини: задача прибирає
    себе першим рядком скрипта, а невдалу прибирав викликач — тож користувач
    шукав її в Планувальнику й журналі подій і не знаходив нічого. Задача, що
    ДОСІ існує, означає: `cmd` до першого рядка не дійшов, тобто справа в
    планувальнику чи пускачі, а не в наглядачі.

    Стовпці CSV читаються за позицією: заголовки й статуси локалізовані, а
    порядок і числовий «Last Result» — ні.
    """
    if os.name != "nt":
        return ""
    import csv
    import io

    try:
        done = subprocess.run(["schtasks", "/query", "/tn", name, "/v", "/fo", "csv", "/nh"],
                              capture_output=True, text=True, errors="replace", check=False)
    except OSError:
        return ""
    if done.returncode != 0:
        return ("задачі планувальника вже немає — отже, скрипт старту запускався "
                "(він прибирає її першим рядком); причину шукати в лозі старту")
    rows = [r for r in csv.reader(io.StringIO(done.stdout)) if len(r) > 6]
    if not rows:
        return ""
    raw = rows[0][6].strip()
    try:
        code = int(raw) & 0xFFFFFFFF
    except ValueError:
        return f"задача лишилась незапущеною (Last Result: {raw})"
    meaning = _TASK_RESULTS.get(code, "скрипт старту до першого рядка не дійшов")
    return f"задача лишилась: {meaning} (Last Result 0x{code:08X})"


#: Які символи systemd пускає в ім'я юніта без екранування.
_UNIT_SAFE = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789:_.-")


def unit_name(session: str) -> str:
    """Ім'я user-юніта сесії: `task_name` з екрануванням у стилі `systemd-escape`.

    Сесії бувають кирилицею (`htr-закарлюка`), а systemd приймає в імені лише
    ASCII з кількох знаків — решта йде байтами `\\xNN`, як у самого systemd.
    """
    out = []
    for ch in task_name(session):
        if ch in _UNIT_SAFE:
            out.append(ch)
        else:
            out.extend(f"\\x{b:02x}" for b in ch.encode("utf-8"))
    return "".join(out) + ".service"


def _systemd_user_ok() -> bool:
    """Чи є живий user-менеджер systemd, якому можна віддати наглядача.

    `is-system-running` повертає ненуль і на `degraded` (один зламаний чужий
    юніт), тож дивимось на слово, а не на код. Немає `systemd-run`,
    `systemctl`, D-Bus сесії (контейнер, WSL без systemd, macOS) — ні.
    """
    if _windows() or not (shutil.which("systemd-run") and shutil.which("systemctl")):
        return False
    try:
        done = subprocess.run(["systemctl", "--user", "is-system-running"],
                              capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return done.stdout.strip() in ("running", "degraded", "starting")


def _linger() -> str:
    """`yes`/`no` для lingering поточного користувача; порожньо — невідомо.

    🔴 Без lingering user-менеджер systemd гасне з останнім виходом користувача
    (закрито SSH, вийшли з графічної сесії) — і забирає наглядача з собою.
    Вмикати його (`loginctl enable-linger`) — рішення людини, не наше: це
    змінює поведінку ВСІХ її user-сервісів.
    """
    import getpass

    try:
        user = getpass.getuser()
        done = subprocess.run(["loginctl", "show-user", user, "-p", "Linger", "--value"],
                              capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError, KeyError):
        return ""
    value = done.stdout.strip().lower()
    return value if value in ("yes", "no") else ""


def _env_file_path(session: str) -> Path:
    return _spawn_log_path(session).with_name(f"{session}.env")


_ENV_KEY_OK = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_")


def _write_env_file(session: str, env: dict[str, str]) -> Path:
    """Оточення юніта — файлом із правами 0600, а не `--setenv`.

    🔴 `--setenv` кладе значення у властивості юніта, які показує `systemctl
    --user show` — а в оточенні лежать ключі Vast і R2. Файл читає лише
    власник, і `cleanup` його прибирає. Значення в лапках з екрануванням:
    так systemd читає `EnvironmentFile=` без розкриття `$`.
    """
    path = _env_file_path(session)
    lines = []
    for key, value in sorted(env.items()):
        if not key or key[0].isdigit() or not set(key) <= _ENV_KEY_OK or "\n" in value:
            continue
        quoted = value.replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'{key}="{quoted}"')
    with contextlib.suppress(OSError):
        path.unlink()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def _spawn_posix(argv: list[str], *, session: str, owner: str) -> str:
    env = dict(os.environ)
    if owner:
        env["GPURUNNER_OWNER"] = owner
    # 🔴 Вивід — у той самий `spawn.log`, що й на Windows, а не в DEVNULL.
    # Власний лог наглядач заводить лише ПІСЛЯ того, як прочитав план; усе, що
    # падає раніше (битий план, немає ключа), на POSIX зникало безслідно, і
    # `spawn_log()` — єдина діагностика невдалого старту — завжди був порожній.
    log_path = _spawn_log_path(session)
    if _systemd_user_ok():
        return _spawn_systemd(argv, session=session, env=env, log_path=log_path)
    how = ("відчеплено setsid — ⚠ НЕ переживе пісочницю агента (Codex, Claude Code "
           "вбивають свої процеси після виклику) і зачистку cgroup systemd: "
           "user-менеджера systemd тут немає")
    env[ENV_DETACHED_HOW] = how
    # Дескриптор у батька закриваємо одразу: дитина тримає свою копію, а наш
    # процес за мить виходить.
    with open(log_path, "wb") as log:
        subprocess.Popen(
            [*self_argv(), *argv], env=env, start_new_session=True,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    return how


def _spawn_systemd(argv: list[str], *, session: str, env: dict[str, str],
                   log_path: Path) -> str:
    """Наглядач — transient user-юніт: власний cgroup, батько — systemd.

    Без `Restart=`: перезапуск із тією ж сесією зараз стирає стан і обнуляє
    бюджет, години й ліміт оренд (див. `Supervisor.run`), тож автоматичний
    підйом — окрема робота разом зі справжнім відновленням сесії.
    `--collect` прибирає юніт і після невдалого кінця, інакше ім'я сесії
    лишилось би зайнятим `failed`-юнітом.
    """
    unit = unit_name(session)
    linger = _linger()
    how = f"user-юніт systemd {unit}"
    if linger == "no":
        how += (" — ⚠ lingering вимкнено: юніт загине з виходом користувача із "
                "системи; щоб пережив, людина вмикає `loginctl enable-linger`")
    elif not linger:
        how += " — lingering невідомий (`loginctl` не відповів)"
    env[ENV_DETACHED_HOW] = how
    env_file = _write_env_file(session, env)
    log_path.write_bytes(b"")
    cmd = ["systemd-run", "--user", "--quiet", "--collect", f"--unit={unit}",
           f"--working-directory={log_path.parent}",
           f"--property=EnvironmentFile={env_file}",
           f"--property=StandardOutput=append:{log_path}",
           f"--property=StandardError=append:{log_path}",
           "--", *self_argv(), *argv]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    if done.returncode != 0:
        with contextlib.suppress(OSError):
            env_file.unlink()
        raise OSError(f"systemd-run не завів юніт {unit} (код {done.returncode}): "
                      f"{(done.stderr or done.stdout).strip()[-600:]}")
    return how


def unit_report(session: str) -> str:
    """Що systemd каже про юніт наглядача після невдалого старту — людською.

    Пара до `task_report` на Windows: без неї «наглядач НЕ стартував» на Linux
    лишався без причини, а юніт із `--collect` після смерті вже не знайти.
    """
    if _windows() or not shutil.which("systemctl"):
        return ""
    unit = unit_name(session)
    try:
        done = subprocess.run(
            ["systemctl", "--user", "show", unit,
             "-p", "LoadState,ActiveState,SubState,Result,ExecMainStatus"],
            capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    props = dict(line.split("=", 1) for line in done.stdout.splitlines() if "=" in line)
    if props.get("LoadState") in (None, "", "not-found"):
        return (f"юніта {unit} уже немає — systemd його запускав і прибрав "
                "(`--collect`); причину шукати в лозі старту")
    return (f"юніт {unit}: {props.get('ActiveState')}/{props.get('SubState')}, "
            f"result={props.get('Result')}, код={props.get('ExecMainStatus')}")


def stop_unit(session: str) -> bool:
    """Зупинити user-юніт сесії, якщо він є. Без юніта — тихий `False`."""
    if _windows() or not shutil.which("systemctl"):
        return False
    try:
        done = subprocess.run(["systemctl", "--user", "stop", unit_name(session)],
                              capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0


def _spawn_log_path(session: str) -> Path:
    """Куди відчеплена задача пише все, що сказала ДО власного лога."""
    from gpurunner.config import data_dir

    path = data_dir() / "htr" / f"{session}.spawn.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def spawn_log(session: str) -> str:
    """Що сказала відчеплена задача на старті. Порожньо — не сказала нічого."""
    try:
        return _spawn_log_path(session).read_text(
            encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def cleanup(session: str) -> bool:
    """Прибрати задачу планувальника. Викликається наглядачем у `finally`.

    🔴 Мовчазний no-op, якщо задачі немає: наглядача могли запустити й руками,
    а падати на прибиранні того, чого не заводили, — це втратити вердикт уже
    завершеного заходу.
    """
    if not _windows():
        # Юніт із `--collect` systemd прибирає сам; наше — файл оточення з
        # ключами, який інакше лежав би вічно.
        with contextlib.suppress(OSError):
            _env_file_path(session).unlink(missing_ok=True)
        return False
    try:
        done = subprocess.run(
            ["schtasks", "/delete", "/f", "/tn", task_name(session)],
            capture_output=True, text=True, check=False)
    except OSError:
        return False
    # Обгортку прибираємо разом із задачею; лог старту лишаємо — він може
    # бути єдиним, що пояснює, чому заходу не сталося. Без скрипта пускач,
    # що прокинеться запізно, просто вийде (`_win_launch.py`).
    for path in (*started_scripts(_script_path(session)), _script_path(session),
                 _launcher_path(session)):
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)
    return done.returncode == 0


def kill(session: str, pid: int = 0) -> list[str]:
    """Убити наглядача сесії й прибрати за ним. Повертає, що саме зроблено.

    🔴 `Stop-Process` по pid `uv.exe` наглядача НЕ вбиває: під ним живе окреме
    дерево, і головний процес лишається (17.08.2026 довелось шукати `python.exe`
    за рядком `--plan` руками). Тому вбиваємо ДЕРЕВО.
    """
    done: list[str] = []
    if not _windows() and stop_unit(session):
        # Юніт спиняє systemd — а не наш `killpg` по групі, якої в юніта
        # може й не бути в тому вигляді, як після setsid.
        done.append(f"зупинено юніт {unit_name(session)}")
        pid = 0
    if pid > 0:
        if os.name == "nt":
            result = subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)],
                                    capture_output=True, text=True, check=False)
            if result.returncode == 0:
                done.append(f"убито дерево процесів pid {pid}")
        else:
            # `killpg`/`getpgid` існують лише на POSIX, і mypy на Windows про
            # це знає — беремо через getattr, щоб не тягти ignore на весь файл.
            killpg = getattr(os, "killpg", None)
            getpgid = getattr(os, "getpgid", None)
            if killpg and getpgid:
                try:
                    killpg(getpgid(pid), 15)
                    done.append(f"SIGTERM групі pid {pid}")
                except (OSError, ProcessLookupError):
                    pass
    if cleanup(session):
        done.append(f"видалено задачу {task_name(session)}")
    return done


def release_locks(session: str, *, owner: str) -> list[str]:
    """Зняти замки справ, які тримала ця сесія.

    Без цього наступний захід відмовляється брати справу («тримає замок іншої
    сесії»), хоч тієї сесії давно немає — а мертві замки накопичувались до
    шести десятків віком 10 000+ хвилин.
    """
    import json

    from gpurunner.core import locks

    freed: list[str] = []
    directory = locks.locks_dir()
    if not directory.is_dir():
        return freed
    # 🔴 Ім'я файла — САНІТИЗОВАНИЙ ресурс (`market:rent` → `market_rent`), тож
    # відновити ресурс з імені не можна: двокрапка й підкреслення дають однакове
    # ім'я. Справжнє ім'я лежить усередині, тому читаємо вміст.
    for path in sorted(directory.glob("*.lock")):
        try:
            holder = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if str(holder.get("session") or "") != session:
            continue
        resource = str(holder.get("resource") or "")
        if resource and locks.release(
                resource, owner=owner or str(holder.get("owner") or "")):
            freed.append(resource)
    return freed


def state_pid(session: str) -> int:
    """pid наглядача зі стану сесії (0 — невідомо)."""
    from gpurunner.supervise import state as state_mod

    data = state_mod.load(session) or {}
    try:
        return int(data.get("pid") or 0)
    except (TypeError, ValueError):
        return 0


def log_path_for(session: str) -> Path | None:
    from gpurunner.supervise import state as state_mod

    data = state_mod.load(session) or {}
    raw = data.get("log_path")
    return Path(str(raw)) if raw else None
