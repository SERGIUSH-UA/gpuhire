"""PaddleOCR PP-OCRv5 batch loop executed inside the remote runtime.

This module is **not** meant to be imported by gpurunner locally — it is
read as source by ``PaddleOCRJob.render_remote_code`` and injected into the
remote notebook. It must therefore be self-contained: stdlib + the packages
listed in ``PaddleOCRJob.requirements()``.

Output layout (under ``output_root``):

  <label>/page_0000.txt   plain text per page (one OCR block per line)
  <label>/page_0000.json  {page, blocks: [{text, score, poly}]}
  <label>/_meta.json      {url, pages, elapsed_s, hash, started_at, finished_at}

It is resume-friendly: a page is skipped if both ``page_NNNN.txt`` and
``page_NNNN.json`` already exist (so partial runs can pick up cleanly).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import traceback
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat(timespec="seconds")


def _safe_label(label: str) -> str:
    """Strip path separators and anything else that breaks filesystem layout."""
    bad = '<>:"/\\|?*\0'
    return "".join("_" if c in bad else c for c in label).strip(". ") or "pdf"


def _resolve_local(url: str) -> str:
    """For ``file://`` URLs, return a usable **local filesystem path** if the
    file can be located, else the original url.

    Two Kaggle quirks are handled:
      * a dataset ``owner/slug`` mounts under a directory whose name can differ
        from the URL we guessed → glob by basename under the input roots;
      * Kaggle **strips non-ASCII characters** from uploaded filenames (e.g.
        ``…Д-174-1-т.1.pdf`` becomes ``…-174-1-.1.pdf``) → also glob by the
        ASCII-only basename so cyrillic-named PDFs still resolve.
    """
    if not url.startswith("file://"):
        return url
    import glob as _glob
    from urllib.parse import unquote, urlparse

    path = unquote(urlparse(url).path)
    if os.path.exists(path):
        return path
    base = os.path.basename(path)
    ascii_base = "".join(c for c in base if ord(c) < 128)
    patterns = {base, ascii_base} - {""}
    for root in ("/kaggle/input", "/kaggle/working", "/mnt/input"):
        for pat in patterns:
            hits = _glob.glob(os.path.join(root, "**", pat), recursive=True)
            if hits:
                if hits[0] != path:
                    print(f"  file:// fallback: {base!r} -> {hits[0]}", flush=True)
                return hits[0]
    return url  # not found; let _download raise


def _download(url: str, dest: Path, *, max_attempts: int = 3) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    resolved = _resolve_local(url)

    # Local file (file:// resolved to a path): copy directly. Avoids urlretrieve
    # choking on spaces / non-ASCII in the path, which Kaggle filenames contain.
    if not resolved.startswith(("http://", "https://", "file://")) and os.path.exists(resolved):
        import shutil

        shutil.copy(resolved, dest)
        return

    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            tmp = dest.with_suffix(dest.suffix + f".part{attempt}")
            # Wikimedia (and other hosts) 403 the default Python-urllib UA.
            req = urllib.request.Request(
                resolved,
                # Контакт у UA — адреса проєкту, не людини: рядок осідає в логах чужих
                # серверів із кожного орендованого боксу.
                headers={"User-Agent": "gpurunner (+https://github.com/SERGIUSH-UA/gpuhire)"},
            )
            with urllib.request.urlopen(req) as resp, tmp.open("wb") as fh:
                while chunk := resp.read(1 << 20):
                    fh.write(chunk)
            tmp.replace(dest)
            return
        except Exception as e:
            last_err = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"failed to download {url} after {max_attempts} attempts: {last_err}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _iter_pages(pdf_path: Path, scale: float, target_h: int = 0):
    """`target_h` > 0 — масштаб кожної сторінки так, щоб висота рендеру була
    target_h пікселів. Потрібно там, де сторінка PDF має крихітний розмір у
    пунктах: скани описів ЦДІАК на Commons — 240×359 pt, і `scale=2` давав
    480×718 px з рядком у 14 px (20.11.2026)."""
    import pypdfium2 as pdfium  # type: ignore[import-not-found]

    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        for idx in range(len(pdf)):
            page = pdf[idx]
            s = scale
            if target_h > 0:
                s = target_h / max(1.0, float(page.get_size()[1]))
            pil = page.render(scale=s).to_pil()
            yield idx, pil
    finally:
        pdf.close()


#: Ручки швидкості, що йдуть у PaddleOCR(...) як є, коли задані в params.
#: Порожні/нульові — не передаються, і поведінка лишається типовою.
OCR_KNOBS = (
    "text_detection_model_name",   # напр. PP-OCRv5_mobile_det (легший детектор)
    "text_det_limit_side_len",     # межа сторони під детектор
    "text_det_limit_type",         # "max" — зменшувати до межі по більшій стороні
    "text_recognition_batch_size", # рядків за прохід розпізнавача
    "precision",                   # "fp16" — має сенс лише з TensorRT
    "use_tensorrt",
    "enable_hpi",
)


def _init_ocr(lang: str, knobs: dict[str, Any] | None = None) -> Any:
    from paddleocr import PaddleOCR  # type: ignore[import-not-found]

    # PaddleOCR 3.x init signature (PP-OCRv5). The booleans below disable
    # extra pipeline stages we don't need for scanned upright pages.
    extra = {k: v for k, v in (knobs or {}).items() if k in OCR_KNOBS and v not in (None, "", 0, False)}
    if extra:
        print(f"  ручки PaddleOCR: {extra}", flush=True)
    return PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        lang=lang,
        **extra,
    )


#: True — сторінка йде в predict() масивом BGR, без запису й читання PNG.
ARRAY_INPUT = False


def _ocr_one_page(ocr: Any, pil_img: Any, scratch: Path) -> tuple[list[str], list[dict[str, Any]]]:
    # PaddleOCR 3.x ``predict()`` returns a list of dicts with
    # ``rec_texts``/``rec_scores``/``rec_polys`` keys, one per input image.
    if ARRAY_INPUT:
        import numpy as np  # type: ignore[import-not-found]

        result = ocr.predict(np.ascontiguousarray(np.asarray(pil_img.convert("RGB"))[:, :, ::-1]))
    else:
        scratch.parent.mkdir(parents=True, exist_ok=True)
        pil_img.save(scratch, "PNG")
        result = ocr.predict(str(scratch))

    texts: list[str] = []
    blocks: list[dict[str, Any]] = []
    for res in result:
        rec_texts = res.get("rec_texts", []) or []
        rec_scores = res.get("rec_scores", []) or []
        rec_polys = res.get("rec_polys", []) or []
        for t, s, poly in zip(rec_texts, rec_scores, rec_polys):
            texts.append(t)
            blocks.append(
                {
                    "text": t,
                    "score": float(s),
                    "poly": [[float(x), float(y)] for x, y in poly],
                }
            )
    return texts, blocks


#: Детектор PP-OCRv5 на великому рендері машинопису мовчки дає 0 блоків: опис ANRM ф.205
#: (кадри ~3100 px по висоті) — 514 порожніх сторінок з 761; ті самі сторінки на ~1750 px —
#: 514 з 514 (26.10.2026). Порожню сторінку понад цю сторону повторюємо зменшеною.
RETRY_MAX_SIDE = 2000
#: «порожньо» — і сторінка з однією крапкою: 27 кадрів того ж опису дали 1–2 блоки
RETRY_MIN_BLOCKS = 3


def _retry_downscaled(ocr: Any, pil: Any, scratch: Path) -> tuple[list[str], list[dict[str, Any]], float | None]:
    """Повтор порожньої сторінки, зменшеної до RETRY_MAX_SIDE·0.9 по більшій стороні.
    Координати блоків повертаються в масштаб основного рендера."""
    k = RETRY_MAX_SIDE * 0.9 / max(pil.size)
    small = pil.resize((max(1, round(pil.width * k)), max(1, round(pil.height * k))))
    texts, blocks = _ocr_one_page(ocr, small, scratch)
    if not texts:
        return texts, blocks, None
    for b in blocks:
        b["poly"] = [[x / k, y / k] for x, y in b["poly"]]
    return texts, blocks, round(k, 4)


def run_one(item: dict[str, Any], output_root: Path, *, lang: str, scale: float, skip_existing: bool, ocr: Any, scratch_pdf: Path, scratch_png: Path, target_h: int = 0, predownloaded: bool = False) -> dict[str, Any]:
    label = _safe_label(item.get("label") or "pdf")
    url = item["url"]
    dest_dir = output_root / label
    dest_dir.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    started_iso = _utc_iso()

    if predownloaded and scratch_pdf.exists():
        print(f"[{started_iso}] {label}: уже скачано у фоні", flush=True)
    else:
        print(f"[{started_iso}] {label}: download {url}", flush=True)
        _download(url, scratch_pdf)
    pdf_hash = _sha256(scratch_pdf)
    print(f"  sha256={pdf_hash[:16]}…  size={scratch_pdf.stat().st_size // 1024} KB", flush=True)

    pages_processed = 0
    pages_skipped = 0
    pages_total = 0
    pages = _iter_pages(scratch_pdf, scale, target_h) if target_h else _iter_pages(scratch_pdf, scale)
    for page_idx, pil in pages:
        pages_total = max(pages_total, page_idx + 1)
        txt_path = dest_dir / f"page_{page_idx:04d}.txt"
        json_path = dest_dir / f"page_{page_idx:04d}.json"
        if skip_existing and txt_path.exists() and json_path.exists():
            pages_skipped += 1
            continue
        t1 = time.monotonic()
        try:
            texts, blocks = _ocr_one_page(ocr, pil, scratch_png)
            retried = None
            if len(texts) < RETRY_MIN_BLOCKS and max(pil.size) > RETRY_MAX_SIDE:
                t2, b2, k = _retry_downscaled(ocr, pil, scratch_png)
                if len(t2) > len(texts):
                    texts, blocks, retried = t2, b2, k
        except Exception as e:
            print(f"  ! page {page_idx} OCR failed: {e}", flush=True)
            traceback.print_exc()
            continue
        txt_path.write_text("\n".join(texts), encoding="utf-8")
        page = {"page": page_idx, "blocks": blocks}
        if retried:
            page["retry_downscale"] = retried
        json_path.write_text(json.dumps(page, ensure_ascii=False), encoding="utf-8")
        pages_processed += 1
        if pages_processed % 10 == 0 or pages_processed <= 3:
            print(
                f"  page {page_idx}: {len(texts)} blocks, {time.monotonic() - t1:.1f}s",
                flush=True,
            )

    elapsed = time.monotonic() - started
    meta = {
        "url": url,
        "label": label,
        "pages_total": pages_total,
        "pages_processed": pages_processed,
        "pages_skipped": pages_skipped,
        "elapsed_s": round(elapsed, 1),
        "sha256": pdf_hash,
        "lang": lang,
        "scale": scale,
        "target_h": target_h,
        "started_at": started_iso,
        "finished_at": _utc_iso(),
    }
    (dest_dir / "_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Free up the downloaded PDF — it can be huge (40 MB+) and we have it OCR'd.
    try:
        scratch_pdf.unlink(missing_ok=True)
    except Exception:
        pass

    print(
        f"[{_utc_iso()}] {label}: done — {pages_processed} new / {pages_skipped} skipped / "
        f"{pages_total} total in {elapsed:.1f}s",
        flush=True,
    )
    return meta


def _ckpt_put(item: dict[str, Any], dest_dir: Path, tag: str = "") -> None:
    """Текст одного PDF — у R2 одразу після читання (presigned PUT, без ключів на машині).
    Зупинений чи впалий кернел тоді не губить прочитаного, а забирати можна, не
    чекаючи кінця кернела."""
    url = item.get("ckpt_put")
    if not url:
        return
    import io
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(dest_dir, arcname=dest_dir.name)
    data = buf.getvalue()
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, data=data, method="PUT",
                                         headers={"Content-Type": "application/gzip"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                resp.read()
            print(f"{tag}  ↑ R2 {dest_dir.name}: {len(data) // 1024} KB", flush=True)
            return
        except Exception as e:
            print(f"{tag}  ! R2 PUT {dest_dir.name} спроба {attempt}: {e}", flush=True)
            time.sleep(5 * attempt)


def _ckpt_restore(item: dict[str, Any], output_root: Path) -> dict[str, Any] | None:
    """Опис уже прочитаний раніше (чекпоінт у R2) — розпакувати й не читати вдруге."""
    url = item.get("ckpt_get")
    if not url:
        return None
    import io
    import tarfile

    try:
        with urllib.request.urlopen(url, timeout=120) as resp:
            data = resp.read()
    except Exception:
        return None                      # 404 — ще не читали
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            tar.extractall(output_root)
        meta = output_root / _safe_label(item.get("label") or "pdf") / "_meta.json"
        m = json.loads(meta.read_text(encoding="utf-8"))
        m["from_ckpt"] = True
        return m
    except Exception as e:
        print(f"  ! чекпоінт {item.get('label')} битий ({e}) — читаю наново", flush=True)
        return None


def _gpu_count() -> int:
    import subprocess

    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
        return max(1, sum(1 for line in out.splitlines() if line.startswith("GPU ")))
    except Exception:
        return 1


def _work(items: list[dict[str, Any]], output_root: Path, *, lang: str, scale: float, target_h: int,
          skip_existing: bool, knobs: dict[str, Any], scratch_dir: Path, prefetch: bool,
          tag: str = "") -> list[dict[str, Any]]:
    """Прогнати перелік PDF одним екземпляром PaddleOCR.

    `prefetch` — наступний PDF качається у фоні, поки читається поточний (великі
    описи з Commons — 150–500 МБ, це секунди на кожен). Файли чергуються між двома
    іменами: поточний видаляє run_one після читання, і лише тоді в його ім'я
    починає качатись через-один.
    """
    from concurrent.futures import ThreadPoolExecutor

    scratch_dir.mkdir(parents=True, exist_ok=True)
    scratch_png = scratch_dir / "current_page.png"
    print(f"{tag}Initializing PaddleOCR PP-OCRv5…", flush=True)
    t_init = time.monotonic()
    ocr = _init_ocr(lang, knobs)
    print(f"{tag}  ready in {time.monotonic() - t_init:.1f}s", flush=True)

    def slot(i: int) -> Path:
        return scratch_dir / (f"pdf_{i % 2}.pdf" if prefetch else "current.pdf")

    pool = ThreadPoolExecutor(max_workers=1) if prefetch else None
    fut = pool.submit(_download, items[0]["url"], slot(0)) if (pool and items) else None
    summaries: list[dict[str, Any]] = []
    for i, item in enumerate(items, 1):
        print(f"\n{tag}=== {i}/{len(items)} {item.get('label') or item['url']}", flush=True)
        pre = False
        if pool is not None and fut is not None:
            try:
                fut.result()
                pre = True
            except Exception as e:
                print(f"{tag}  ! фонове завантаження впало ({e}) — качаю сам", flush=True)
            if i < len(items):
                fut = pool.submit(_download, items[i]["url"], slot(i))
        try:
            meta = run_one(item, output_root, lang=lang, scale=scale,
                           skip_existing=skip_existing, ocr=ocr,
                           scratch_pdf=slot(i - 1), scratch_png=scratch_png,
                           target_h=target_h, predownloaded=pre)
            summaries.append(meta)
            _ckpt_put(item, output_root / _safe_label(item.get("label") or "pdf"), tag)
        except Exception as e:
            print(f"{tag}  ! item failed: {e}", flush=True)
            traceback.print_exc()
            summaries.append({"url": item["url"], "error": str(e)})
    if pool is not None:
        pool.shutdown(wait=True)
    return summaries


def _work_multi_gpu(items: list[dict[str, Any]], n: int, scratch_dir: Path, **kw: Any) -> list[dict[str, Any]]:
    """Процес на карту: fork ДО імпорту paddle, у дитині — CUDA_VISIBLE_DEVICES=<карта>.
    Описи розкладаються по картах по черзі (у шардах вони йдуть від більшого до
    меншого, тож навантаження рівне). Підсумок кожної карти — файлом, бо fork."""
    groups = [items[g::n] for g in range(n)]
    pids = []
    for g in range(n):
        pid = os.fork()
        if pid == 0:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(g)
            code = 0
            try:
                res = _work(groups[g], scratch_dir=scratch_dir / f"gpu{g}", tag=f"[gpu{g}] ", **kw)
                (scratch_dir / f"summary_gpu{g}.json").write_text(json.dumps(res, ensure_ascii=False),
                                                                  encoding="utf-8")
            except BaseException:
                traceback.print_exc()
                code = 1
            sys.stdout.flush()
            os._exit(code)
        pids.append(pid)
    for pid in pids:
        os.waitpid(pid, 0)
    out: list[dict[str, Any]] = []
    for g in range(n):
        p = scratch_dir / f"summary_gpu{g}.json"
        if p.exists():
            out += json.loads(p.read_text(encoding="utf-8"))
        else:
            out += [{"url": it["url"], "error": f"процес карти {g} не залишив підсумку"} for it in groups[g]]
    return out


def main(params: dict[str, Any]) -> dict[str, Any]:
    # Kaggle output retrieval is per-file (one signed-URL GET each) AND the SDK
    # paginates at ~500 files — so a shard emitting thousands of tiny txt/json
    # files is painfully slow and easily truncated to fetch. When ``bundle`` is
    # on (default), write pages to a scratch dir OUTSIDE /kaggle/working and tar
    # the whole tree into a single ``ocr_bundle.tgz`` at the end, so the kernel
    # exposes exactly ONE small output file. The orchestrator untars it locally.
    bundle = bool(params.get("bundle", True))
    if bundle:
        output_root = Path(params.get("output_root") or "/tmp/gpurunner_ocr_out/ocr")
    else:
        output_root = Path(params.get("output_root") or "/kaggle/working/ocr")
    output_root.mkdir(parents=True, exist_ok=True)

    items: list[dict[str, Any]] = params["items"]
    lang: str = params.get("lang", "ru")
    scale: float = float(params.get("scale", 2.0))
    target_h: int = int(params.get("target_h") or 0)
    skip_existing: bool = bool(params.get("skip_existing", True))
    global ARRAY_INPUT
    ARRAY_INPUT = bool(params.get("array_input", False))
    knobs = {k: params.get(k) for k in OCR_KNOBS}

    scratch_dir = Path(params.get("scratch_dir") or "/tmp/gpurunner")
    scratch_dir.mkdir(parents=True, exist_ok=True)

    # One-time diagnostic: show what's actually mounted under /kaggle/input so
    # file:// path mismatches are obvious in the log.
    if os.path.isdir("/kaggle/input"):
        print("Mounted /kaggle/input:", flush=True)
        for root, _dirs, files in os.walk("/kaggle/input"):
            depth = root.count("/") - 2
            if depth <= 2:
                print(f"  {root}  ({len(files)} files)", flush=True)

    print(f"PaddleOCR job: {len(items)} pdf(s), lang={lang}, scale={scale}, "
          f"target_h={target_h}, array_input={ARRAY_INPUT}", flush=True)
    print(f"Output root: {output_root}", flush=True)

    gpus = int(params.get("gpus") or 1)
    if gpus > 1:
        have = _gpu_count()
        print(f"карт видно: {have}, просили {gpus}", flush=True)
        gpus = min(gpus, have)
    prefetch = bool(params.get("prefetch", False))
    kw = dict(lang=lang, scale=scale, target_h=target_h, skip_existing=skip_existing,
              knobs=knobs, prefetch=prefetch)
    job_started = _utc_iso()
    t_job = time.monotonic()
    restored: list[dict[str, Any]] = []
    todo: list[dict[str, Any]] = []
    for it in items:
        m = _ckpt_restore(it, output_root)
        (restored.append(m) if m else todo.append(it))
    if restored:
        print(f"з R2 відновлено {len(restored)} PDF, читати {len(todo)}", flush=True)
    items = todo
    if not items:
        summaries = []
    elif gpus > 1 and len(items) > 1:
        summaries = _work_multi_gpu(items, gpus, output_root=output_root, scratch_dir=scratch_dir, **kw)
    else:
        summaries = _work(items, output_root, scratch_dir=scratch_dir, **kw)
    summaries = restored + summaries

    summary = {
        "started_at": job_started,
        "finished_at": _utc_iso(),
        "elapsed_s": round(time.monotonic() - t_job, 1),
        "items": summaries,
    }
    summary_path = output_root / "_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nFinal summary: {summary_path}", flush=True)

    if bundle:
        import tarfile

        bundle_path = Path("/kaggle/working/ocr_bundle.tgz")
        bundle_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(bundle_path, "w:gz") as tar:
            tar.add(output_root, arcname="ocr")
        print(
            f"Bundled output → {bundle_path} "
            f"({bundle_path.stat().st_size // 1024} KB, one file to fetch)",
            flush=True,
        )

    return summary


if __name__ == "__main__":
    # Allow standalone runs by reading params from env or argv[1] (JSON path).
    if len(sys.argv) > 1 and Path(sys.argv[1]).exists():
        params = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    else:
        raw = os.environ.get("GPURUNNER_PARAMS", "{}")
        params = json.loads(raw)
    main(params)
