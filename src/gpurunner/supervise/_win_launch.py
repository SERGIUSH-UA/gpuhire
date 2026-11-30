"""Пускач задачі планувальника на Windows: стартує `.cmd` БЕЗ ВІКНА й виходить.

    pythonw.exe -I <цей файл> <script.cmd> [<лог старту>]

🔴🔴 Заміна пускача WSH (`wscript.exe` + `.vbs`). 21.11.2026 відчеплені
старти на машині розробника ПЕРЕМЕЖОВАНО кінчались «наглядач не доповів про
старт (код 3)» (відмови о 00:08 і 01:55–01:57, успіхи о 02:49–02:50).
Виміряно: екземпляр `wscript` задачі був «Running» понад 60 с і не дійшов до
першого рядка скрипта (`0x800710E0` — це `IgnoreNew`, що відкинув тригер
«+1 хв», перевірено живцем); подія `VBScriptDeprecationAlert` для сесій
00:08/00:09 з'явилась лише о 00:49. Причину зависання встановити не вдалось,
але воно не нове: той самий `0x800710E0` лишився на 26 задачах від 28.10 і на
одній від 16.11. За 120 с викликач прибирав задачу й `.cmd`, а пізно
прокинутий `wscript` показував діалог «Не удается найти указанный файл,
80070002» і висів далі. До того ж VBScript у Windows оголошено застарілим, і
його вимикають (Feature on Demand) — тримати на ньому старт наглядача означає
чекати, поки це станеться в кожного користувача.

Тому файл навмисно ЛИШЕ на stdlib і запускається за шляхом, а не як модуль
пакета: годиться будь-який `pythonw.exe` (з venv, базовий), а `-I` не дає
підхопити чужі `PYTHON*` і файли з робочої теки задачі (`System32`).
`pythonw` не має консолі, а `cmd` дістає `CREATE_NO_WINDOW` — консоль без
вікна, яку успадковують і `gpurunner.exe`, і його дочірні `ssh`/`rclone`.
`DETACHED_PROCESS` тут НЕ можна: з ним `CREATE_NO_WINDOW` ігнорується, і
кожна консольна дитина наглядача відкривала б власне вікно.
"""

from __future__ import annotations

import os
import subprocess
import sys
import traceback
from datetime import datetime

CREATE_NO_WINDOW = 0x08000000
CREATE_NEW_PROCESS_GROUP = 0x00000200


def _note(log: str | None, text: str) -> None:
    """`pythonw` ковтає все, що не записано у файл: без цього збій пускача
    знову був би «лог старту порожній» без жодної причини."""
    if not log:
        return
    try:
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(f"[пускач {datetime.now():%Y-%m-%d %H:%M:%S}] {text}\n")
    except OSError:
        pass


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        return 2
    script = argv[1]
    log = argv[2] if len(argv) > 2 else None
    try:
        if not os.path.isfile(script):
            # 🔴 Пускач, що прокинувся ПІЗНО (викликач уже здався й прибрав
            # скрипт), мусить просто вийти — а не висіти з вікном помилки, як
            # `wscript` 21.11.2026. Скрипт кожного старту має власне ім'я, тож
            # запізнілий пускач не підхопить і скрипт НОВОГО старту.
            _note(log, f"скрипта вже немає, нічого не запускаю: {script}")
            return 3
        cmd = os.path.join(os.environ.get("SYSTEMROOT") or r"C:\Windows", "System32", "cmd.exe")
        subprocess.Popen([cmd, "/d", "/c", script],
                         cwd=os.path.dirname(script) or None,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, close_fds=True,
                         creationflags=CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP)
    except BaseException:  # pythonw: інакше слід зникає
        _note(log, "не вдалось запустити скрипт:\n" + traceback.format_exc())
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
