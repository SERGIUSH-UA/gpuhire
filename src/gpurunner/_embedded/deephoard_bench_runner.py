"""DeepHoard 2.0 на парах заміру: установка його ж установником і прогони з часом, на одній карті.

Вхід (`/kaggle/input`, на Vast — залита тека `bench`):
  deephoard_app.tar   — дерево програми з релізу (тека `app/`), без середовищ і ваг;
  frames.tar          — кадри `<id>.jpg` обох тестів;
  pary_*.json — пари (кадр, прізвище), у корені теки входу (підтеки не їдуть);
  deephoard_progin.py — драйвер: ріже кадри, шукає рядки, на кожному кадрі шукає лише прізвища його пар.
Прогони (параметр `runs`):
  pilot — 3 сторінки 904 з парами (бали звірити з процесорним прогоном удома);
  fs    — 176 кадрів holdout з індексом FS, негативи `pool`;
  p904  — 41 сторінка 904-24-24, негативи `book` і `foreign`;
  real  — ті самі 41 сторінки, 3 прізвища (сценарій людини);
  more  — ще одне прізвище на вже розмічених рядках `real` (час на нове прізвище);
  genres — кожен `pary_g*.json` окремим прогоном (інші жанри й століття);
  gold  — кожен `pary_gold*.json`: прізвища `gold_surnames` на всіх кадрах (голдсет приймання моделей);
  xeval — читачі DeepHoard (CRNN і e10) на пакеті заміру HTR `_xeval_*.tgz` скриптом `deephoard_xeval.py`
          → `xeval_crnn.tsv`, `xeval_e10.tsv`, `xeval_timing.json` (кадри й драйвер тоді не потрібні).
Вихід у `/kaggle/working`: `dh_bundle.tgz`, `dh_timing.json`, `dh.log`.
"""

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

IN = Path("/kaggle/input")
OUT = Path("/kaggle/working")
WS = Path("/opt/dh")
TIMING: dict = {}


def log(msg: str) -> None:
    line = f"[dh {time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(OUT / "dh.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def sh(cmd, env=None, label="", logfile=None) -> int:
    t = time.time()
    log(f"$ {' '.join(map(str, cmd))[:400]}")
    lf = logfile or (OUT / "dh.log")
    with open(lf, "a", encoding="utf-8") as fh:
        rc = subprocess.run([str(c) for c in cmd], env={**os.environ, **(env or {})},
                            stdout=fh, stderr=subprocess.STDOUT).returncode
    dt = round(time.time() - t, 1)
    if label:
        TIMING[label] = dt
    log(f"  rc={rc} за {dt}s")
    return rc


def _find(name: str) -> Path:
    hits = sorted(IN.rglob(name))
    if not hits:
        raise RuntimeError(f"немає {name} під {IN}")
    return hits[0]


def hw() -> dict:
    out = {}
    for k, cmd in (("gpu", ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
                   ("cpu", ["nproc"])):
        try:
            out[k] = subprocess.check_output(cmd, text=True).strip()
        except Exception as e:
            out[k] = f"? {e}"
    return out


def main(params: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    WS.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    TIMING["hw"] = hw()
    log(f"машина: {TIMING['hw']}")
    with tarfile.open(_find("deephoard_app.tar")) as tf:
        tf.extractall(WS)
    app = WS / "app"
    frames = WS / "frames"
    frames.mkdir(exist_ok=True)
    runs = [r for r in params["runs"].split(",") if r]
    driver = None
    if set(runs) - {"xeval"}:
        t = time.time()
        with tarfile.open(_find("frames.tar")) as tf:
            tf.extractall(frames)
        log(f"кадрів {len(list(frames.glob('*.jpg')))} за {time.time() - t:.0f}s")
        driver = _find("deephoard_progin.py")
    pairs = {p.stem: p for p in IN.rglob("pary_*.json")}
    env = {"DEEPHOARD_DEVICE": "gpu", "PYTHONUNBUFFERED": "1"}
    # установка — його власним установником, як «Встановити» у вікні
    os.chdir(app)
    rc = sh([sys.executable, str(app / "start.py"), "--install"], env=env, label="install",
            logfile=OUT / "install.log")
    if rc:
        raise RuntimeError("установка DeepHoard не пройшла — install.log")
    py = app / ".venv-htr" / "bin" / "python"
    work = WS / "work"

    def run(name, pairs_key, extra, key=None):
        w = work / name
        w.mkdir(parents=True, exist_ok=True)
        cmd = [py, "-X", "utf8", driver, "--app", app, "--pairs", pairs[pairs_key], "--work", w,
               "--frames-root", frames, "--key", key or name, *extra]
        e = {**env, "DEEPHOARD_OUT": str(w / "out")}
        rc = sh(cmd, env=e, label=f"run:{name}", logfile=w / "run.log")
        if rc:
            log(f"прогін {name} rc={rc} — див. {name}/run.log")
        return w

    if "pilot" in runs:
        run("pilot", "pary_904", ["--limit", "3", "--tiers", "book,foreign"])
    if "fs" in runs:
        run("fs", "pary_fs", ["--group", "holdout", "--tiers", "pool"])
    if "p904" in runs:
        run("p904", "pary_904", ["--tiers", "book,foreign"])
    if "genres" in runs:
        # набір «жанри»: кожен pary_g*.json — окремий прогін (сповідка XVIII ст., відомості, списки)
        for key in sorted(k for k in pairs if k.startswith("pary_g") and not k.startswith("pary_gold")):
            run(key.replace("pary_", ""), key, ["--tiers", "book,foreign"])
    if "gold" in runs:
        # голдсет приймання моделей: кожен pary_gold*.json — усі кадри справ, ті самі прізвища на кожному кадрі
        for key in sorted(k for k in pairs if k.startswith("pary_gold")):
            run(key.replace("pary_", ""), key, ["--surnames", params["gold_surnames"]])
    if "real" in runs:
        w = run("real", "pary_904", ["--surnames", params["real_surnames"]])
        if "more" in runs:
            # нове прізвище на ТИХ САМИХ рядках: та сама тека, той самий ключ — RF-DETR і панелі з кешу
            m = work / "more"
            shutil.copytree(w, m, dirs_exist_ok=True)
            cmd = [py, "-X", "utf8", driver, "--app", app, "--pairs", pairs["pary_904"], "--work", m,
                   "--frames-root", frames, "--key", "real", "--surnames", params["more_surname"]]
            (m / "timing.jsonl").unlink(missing_ok=True)
            sh(cmd, env={**env, "DEEPHOARD_OUT": str(m / "out")}, label="run:more", logfile=m / "run_more.log")
    if "xeval" in runs:
        bundle = WS / "xeval_bundle"
        bundle.mkdir(exist_ok=True)
        tgz = sorted(IN.rglob("_xeval_*.tgz"))[0]
        t = time.time()
        with tarfile.open(tgz) as tf:
            tf.extractall(bundle)
        log(f"пакет заміру {tgz.name} за {time.time() - t:.0f}s")
        sh([py, "-X", "utf8", _find("deephoard_xeval.py"), "--app", app, "--bundle", bundle, "--out", OUT,
            "--models", params.get("xeval_models", "crnn,e10"), "--batch", str(params.get("xeval_batch", 32))],
           env=env, label="run:xeval", logfile=OUT / "xeval.log")
    TIMING["total"] = round(time.time() - t_all, 1)
    (OUT / "dh_timing.json").write_text(json.dumps(TIMING, ensure_ascii=False, indent=1), encoding="utf-8")
    with tarfile.open(OUT / "dh_bundle.tgz", "w:gz") as tf:
        for w in sorted(work.iterdir()) if work.exists() else []:
            for sub in ("out/runs", "timing.jsonl", "run.log", "run_more.log", "rfdetr_boxes.jsonl",
                        "rfdetr_boxes.stat.json"):
                p = w / sub
                if p.exists():
                    tf.add(p, arcname=f"{w.name}/{sub}")
        tf.add(OUT / "install.log", arcname="install.log")
    log(f"готово за {TIMING['total']}s")


if __name__ == "__main__":
    # ручний запуск: параметри JSON першим аргументом (прізвища в код не вписувати — пакет публічний)
    main(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {"runs": "pilot,fs,p904"})
