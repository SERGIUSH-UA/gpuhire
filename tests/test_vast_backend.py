"""Unit tests for VastBackend.

No network, no paramiko: `_request` is stubbed with a tiny fake of the Vast REST
API, and the SSH layer is replaced by an in-memory fake filesystem. What stays
real: offer-query construction, onstart rendering, the status state machine
(instance state × job state × cost), input resolution, and the fetch walk.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar

import pytest

from gpurunner.backends.vast import REMOTE_ROOT, REMOTE_WORKING, VastBackend
from gpurunner.core import Job, JobStatus
from gpurunner.core.backend import BackendError


@pytest.fixture(autouse=True)
def _isolated_dirs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GPURUNNER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("GPURUNNER_CONFIG_DIR", str(tmp_path / "config"))


class _DummyJob(Job):
    name = "dummy"
    description = "test job"

    def requirements(self) -> list[str]:
        return ["numpy"]

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        return {"echo": str(params.get("echo", "hello")), "dataset": params.get("dataset", "")}

    def render_remote_code(
        self, params: dict[str, Any], *, shard_index: int = 0, total_shards: int = 1
    ) -> str:
        return f"print({params['echo']!r})"

    def colab_input_dirs(self, params: dict[str, Any]) -> dict[str, str]:
        ds = self.validate_params(params)["dataset"]
        return {ds: ds} if ds else {}


class _FakeChannel:
    def __init__(self) -> None:
        self.timeout: float | None = None

    def settimeout(self, sec: float) -> None:
        self.timeout = sec


class _FakeSFTP:
    """In-memory stand-in for paramiko's SFTPClient (only what we call)."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.uploaded: list[tuple[str, str]] = []
        self.channel = _FakeChannel()

    def get_channel(self):
        return self.channel

    def put(self, local: str, remote: str) -> None:
        self.files[remote] = Path(local).read_bytes()
        self.uploaded.append((local, remote))

    def stat(self, remote: str) -> Any:
        import types

        return types.SimpleNamespace(st_size=len(self.files[remote]))

    def get(self, remote: str, local: str) -> None:
        if remote not in self.files:
            raise OSError(f"no such file: {remote}")
        Path(local).write_bytes(self.files[remote])

    def listdir_attr(self, remote: str) -> list[Any]:
        import stat as stat_mod
        import types

        prefix = remote.rstrip("/") + "/"
        names: dict[str, bool] = {}
        for path in self.files:
            if not path.startswith(prefix):
                continue
            rest = path[len(prefix):]
            head, _, tail = rest.partition("/")
            names[head] = bool(tail)
        if not names and not any(p.startswith(prefix) for p in self.files):
            raise OSError(f"no such dir: {remote}")
        return [
            types.SimpleNamespace(
                filename=name,
                st_mode=(stat_mod.S_IFDIR | 0o755) if is_dir else (stat_mod.S_IFREG | 0o644),
            )
            for name, is_dir in sorted(names.items())
        ]

    def open(self, remote: str, mode: str = "r") -> Any:
        if "w" in mode:
            return _WriteCM(self, remote)
        if remote not in self.files:
            raise OSError(f"no such file: {remote}")
        import io

        return _CM(io.BytesIO(self.files[remote]))

    def close(self) -> None:
        pass


class _WriteCM:
    """Writable half of the fake: `sftp.open(path, "wb")` must land bytes that a
    following `sftp.stat()` can size up — that round trip is how `_upload_text`
    detects a truncated upload."""

    def __init__(self, sftp: _FakeSFTP, remote: str) -> None:
        self.sftp = sftp
        self.remote = remote
        self.sftp.files[remote] = b""
        self.pipelined = False

    def __enter__(self) -> Any:
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False

    def set_pipelined(self, value: bool = True) -> None:
        """🔴 Фейк мусить уміти те саме, що справжній paramiko.

        Без конвеєра paramiko пише СИНХРОННО шматками по 32 КБ: ціна файла —
        не смуга, а `розмір / 32 КБ × круговий оберт`. Заміряно 23.09.2026:
        `job.py` на 48 МБ поїхав до Кореї 25 хвилин, і в лозі це була тиша.
        Якби фейк цього методу не мав, тест просто не пустив би виправлення.
        """
        self.pipelined = bool(value)

    def write(self, data: bytes) -> None:
        self.sftp.files[self.remote] += data


class _CM:
    def __init__(self, buf: Any) -> None:
        self.buf = buf

    def __enter__(self) -> Any:
        return self.buf

    def __exit__(self, *exc: Any) -> bool:
        return False

    def read(self) -> bytes:
        return self.buf.read()


class _FakeTransport:
    def __init__(self) -> None:
        self.keepalive: int | None = None

    def set_keepalive(self, sec: int) -> None:
        self.keepalive = sec


class _FakeSSH:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.commands: list[str] = []
        self.closed = False

    def open_sftp(self) -> _FakeSFTP:
        return _FakeSFTP(self.files)

    def get_transport(self):
        # 🔴 Keepalive й таймаути читання — не косметика: без них завмерле
        # з'єднання вішало забір НАЗАВЖДИ (двічі за ніч 2026-08-12, по 4.4 і
        # 4.8 год оренди за нуль роботи). Фейк мусить це підтримувати, інакше
        # тест перестане покривати саме ту гілку, що зламалась.
        return _FakeTransport()

    def close(self) -> None:
        self.closed = True


class _TestBackend(VastBackend):
    """VastBackend with the REST API and SSH replaced by fakes."""

    OFFERS: ClassVar[list[dict[str, Any]]] = [
        {"id": 111, "gpu_name": "RTX 3090", "num_gpus": 1, "dph_total": 0.21,
         "disk_space": 200.0, "inet_down": 500.0, "reliability2": 0.99},
        {"id": 222, "gpu_name": "RTX 3090", "num_gpus": 1, "dph_total": 0.35,
         "disk_space": 400.0, "inet_down": 900.0, "reliability2": 0.99},
    ]

    def __init__(self, *, instance: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.requests: list[tuple[str, str, dict[str, Any]]] = []
        self.remote_files: dict[str, bytes] = {}
        self.ssh_ok = True
        self.instance_row: dict[str, Any] = instance or {
            "actual_status": "running",
            "ssh_host": "ssh1.vast.ai",
            "ssh_port": 40000,
            "dph_total": 0.21,
            "gpu_name": "RTX 3090",
            "start_date": (datetime.now(tz=UTC) - timedelta(hours=2)).timestamp(),
        }
        self.destroyed = False

    def _api_key(self) -> str:
        return "test-key"

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        self.requests.append((method, path, kwargs))
        if path == "/bundles/":
            return {"offers": list(self.OFFERS)}
        if re.fullmatch(r"/asks/\d+/", path):
            return {"success": True, "new_contract": 987654}
        if re.fullmatch(r"/instances/\d+/", path) and method == "GET":
            return {"instances": dict(self.instance_row)}
        if re.fullmatch(r"/instances/\d+/", path) and method == "DELETE":
            self.destroyed = True
            return {"success": True}
        if path.endswith("/ssh/"):
            return {"success": True}
        if "request_logs" in path:
            return {"result_url": "https://example.invalid/logs"}
        return {}

    def _ssh(self, handle: Any, *, timeout: int = 30) -> Any:
        if not self.ssh_ok:
            raise BackendError("ssh refused (fake)")
        return _FakeSSH(self.remote_files)

    def _wait_for_ssh(self, handle: Any, *, timeout: int = 900) -> Any:
        return self._ssh(handle)

    @staticmethod
    def _exec(client: Any, command: str) -> str:
        """Виконує на «машині» те, від чого залежить приймач заливки.

        🔴 Фейк мусить РОЗПАКУВАТИ архів, а не вдавати. Інакше тест не помітить,
        що заливка привезла порожнє: саме перевірка «скільки файлів
        розпакувалось» і є тут приймачем.
        """
        client.commands.append(command)
        if "tar -xf" in command:
            import io
            import tarfile

            remote_tar = command.split("tar -xf", 1)[1].split()[0]
            dest = command.split("-C", 1)[1].split()[0]
            blob = client.files.get(remote_tar) or _FAKE_SCP_SINK.get(remote_tar)
            if blob is None:
                return "0"
            with tarfile.open(fileobj=io.BytesIO(blob)) as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    src = tf.extractfile(member)
                    if src is not None:
                        client.files[f"{dest}/{member.name}"] = src.read()
            client.files.pop(remote_tar, None)
            return str(sum(1 for k in client.files if k.startswith(dest + "/")))
        return ""


@pytest.fixture()
def _fake_scp(monkeypatch: pytest.MonkeyPatch):
    """`scp` без мережі: кладе байти туди, куди поклала б справжня доставка.

    Підміняється саме `box_transport.push` — той самий шов, яким заливка
    користується в бою. Список викликів повертається тесту, щоб він міг
    перевірити, що архів ОДИН на теку, а не файл на файл.
    """
    from gpurunner.htr import box_transport as bt

    calls: list[tuple[Path, str]] = []

    def fake_push(ep: Any, local: Path, remote: str, **kw: Any) -> int:
        calls.append((Path(local), remote))
        _FAKE_SCP_SINK[remote] = Path(local).read_bytes()
        return Path(local).stat().st_size

    monkeypatch.setattr(bt, "push", fake_push)
    monkeypatch.setattr(bt, "endpoint_of", lambda backend, handle: object())
    _FAKE_SCP_SINK.clear()
    return calls


#: Куди «доїхали» файли підробленого scp — фейк SSH читає звідси.
_FAKE_SCP_SINK: dict[str, bytes] = {}


@pytest.fixture()
def _ssh_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    priv = tmp_path / "id_ed25519"
    priv.write_text("PRIVATE", encoding="utf-8")
    (tmp_path / "id_ed25519.pub").write_text("ssh-ed25519 AAAA test", encoding="utf-8")
    monkeypatch.setenv("GPURUNNER_VAST_SSH_KEY", str(priv))
    return priv


# ---------------------------------------------------------------------------


def test_search_offers_query_filters_and_sorts_by_price(_ssh_key: Path) -> None:
    bk = _TestBackend()
    bk.search_offers(gpu="RTX3090", max_price=0.4, disk_gb=100, num_gpus=1)
    _, path, kwargs = bk.requests[-1]
    assert path == "/bundles/"
    q = kwargs["json"]
    assert q["gpu_name"] == {"eq": "RTX 3090"}
    assert q["rentable"] == {"eq": True} and q["rented"] == {"eq": False}
    # 🔴 Стеля ринку — `min(запит, ABSOLUTE_MAX_DPH)`: запит на 0.4 зрізається
    # до 0.365. Тверда межа живе в КОДІ, щоб її не обійшов ані забутий
    # параметр, ані план, згенерований до її появи.
    # Стеля ринку в ЗАПИТІ — на карту × `_QUERY_CARDS`: `num_gpus` у запиті —
    # нижня межа, і стеля «× 1» різала б багатокарткові бокси на сервері
    # (8×V100 за $0.536, 18.11.2026). Стеля на карту — клієнтським відсівом.
    assert q["dph_total"] == {"lte": pytest.approx(0.365 * 8)}
    assert q["disk_space"] == {"gte": 100.0}
    assert q["order"] == [["dph_total", "asc"]]
    assert q["type"] == "on-demand"



def test_driver_floor_is_also_applied_on_our_side(_ssh_key: Path) -> None:
    """`cuda_max_good` відсіюється й після відповіді, як виключення й датацентр:
    серверний фільтр може бути мовчки проігнорований. Без поля — лишаємо."""
    bk = _TestBackend()
    bk.OFFERS = [
        {"id": 1, "machine_id": 1, "gpu_name": "Tesla V100", "num_gpus": 1,
         "dph_total": 0.2, "cuda_max_good": 12.2},
        {"id": 2, "machine_id": 2, "gpu_name": "Tesla V100", "num_gpus": 1,
         "dph_total": 0.2, "cuda_max_good": 12.8},
        {"id": 3, "machine_id": 3, "gpu_name": "Tesla V100", "num_gpus": 1, "dph_total": 0.2},
    ]
    got = bk.search_offers(gpu="any", disk_gb=50, num_gpus=1, min_cuda=12.6, limit=9)
    assert bk.requests[-1][2]["json"]["cuda_max_good"] == {"gte": 12.6}
    assert sorted(o["id"] for o in got) == [2, 3]

def test_pick_offer_takes_the_cheapest(_ssh_key: Path) -> None:
    bk = _TestBackend()
    offer = bk.pick_offer(gpu="RTX3090", max_price=None, disk_gb=60, num_gpus=1)
    assert offer["id"] == 111


def test_pick_offer_raises_with_actionable_message(_ssh_key: Path) -> None:
    class _Empty(_TestBackend):
        OFFERS: ClassVar[list[dict[str, Any]]] = []

    with pytest.raises(BackendError, match="max_price"):
        _Empty().pick_offer(gpu="T4", max_price=0.05, disk_gb=60, num_gpus=1)


def test_submit_creates_instance_uploads_inputs_and_releases_go(
    tmp_path: Path, _ssh_key: Path, _fake_scp: list
) -> None:
    data = tmp_path / "train-v42"
    data.mkdir()
    (data / "train.tgz").write_bytes(b"payload")

    bk = _TestBackend()
    handle = bk.submit(
        _DummyJob(),
        {"echo": "hi", "dataset": "train-v42", "input_root": str(tmp_path)},
        gpu="RTX3090",
    )

    assert handle.remote_id == "987654"
    assert handle.status is JobStatus.RUNNING
    assert "RTX 3090" in (handle.volume_name or "") and "0.210" in (handle.volume_name or "")

    put = next(r for r in bk.requests if r[0] == "PUT" and r[1].startswith("/asks/"))
    payload = put[2]["json"]
    assert payload["runtype"] == "ssh_direc ssh_proxy"
    assert payload["disk"] == 60.0

    # dataset landed where the Kaggle-shaped job will look for it
    assert "/kaggle/input/train-v42/train.tgz" in bk.remote_files
    assert bk.remote_files["/kaggle/input/train-v42/train.tgz"] == b"payload"

    # 🔴🔴 І ОДНИМ архівом, а не файл за файлом. Доти тут стояв paramiko SFTP:
    # заміряно 0.48 МБ/с проти 7.56 у системного `scp`, плюс ДВА обміни на
    # кожен файл (`put` і `stat`) — тека з тисячі кадрів платила дві тисячі
    # кругових обертів через океан.
    assert len(_fake_scp) == 1, f"доставка пішла {len(_fake_scp)} разів замість одного"
    local, remote = _fake_scp[0]
    assert local.name.endswith(".tar") and remote.endswith(".tar")

    # the SSH key was attached to the live instance
    assert any(r[1].endswith("/ssh/") for r in bk.requests)


def test_job_py_is_uploaded_and_onstart_waits_for_the_go_sentinel(_ssh_key: Path) -> None:
    """The job source travels over SFTP, not inside the onstart script.

    It used to be base64-inlined into the onstart (a JSON payload the container
    shell re-quotes). Now it goes over the same SFTP session as the inputs, so
    the onstart's only job is to wait for the `GO` the upload touches.
    """
    bk = _TestBackend()
    bk.submit(_DummyJob(), {"echo": "hi"}, gpu="RTX3090")
    put = next(r for r in bk.requests if r[0] == "PUT" and r[1].startswith("/asks/"))
    onstart = put[2]["json"]["onstart"]

    assert f"{REMOTE_ROOT}/GO" in onstart  # handshake present
    assert REMOTE_WORKING in onstart
    assert "GPURUNNER_EOF" not in onstart  # no inlined source any more

    wrapper = bk.remote_files[f"{REMOTE_ROOT}/job.py"].decode("utf-8")
    compile(wrapper, "<wrapper>", "exec")  # the shipped python must be valid
    assert json.dumps("print('hi')") in wrapper
    assert "write_status" in wrapper and "_FINALIZED" in wrapper


def test_onstart_autodestroy_is_on_by_default_and_can_be_turned_off(_ssh_key: Path) -> None:
    """З 14.10.2026 — 2 год типово (рішення дослідника): без забору й `cancel`
    бокс горів до дедлайну, до 12.5 год. Вимикається лише явним 0."""
    bk = _TestBackend()
    bk.submit(_DummyJob(), {}, gpu="RTX3090")
    armed = next(r for r in bk.requests if r[1].startswith("/asks/"))[2]["json"]["onstart"]
    assert "self-destruct in 7200s" in armed
    assert "CONTAINER_API_KEY" in armed

    bk2 = _TestBackend()
    bk2.submit(_DummyJob(), {"autodestroy_hours": 0}, gpu="RTX3090")
    plain = next(r for r in bk2.requests if r[1].startswith("/asks/"))[2]["json"]["onstart"]
    assert "self-destruct" not in plain


def test_submit_requires_input_location_when_job_declares_one(_ssh_key: Path) -> None:
    bk = _TestBackend()
    with pytest.raises(BackendError, match="input_root"):
        bk.submit(_DummyJob(), {"dataset": "train-v42"}, gpu="RTX3090")


def test_submit_rejects_missing_input_dir(tmp_path: Path, _ssh_key: Path) -> None:
    bk = _TestBackend()
    with pytest.raises(BackendError, match="not a directory"):
        bk.submit(
            _DummyJob(),
            {"dataset": "nope", "input_root": str(tmp_path)},
            gpu="RTX3090",
        )


def test_submit_rejects_unknown_gpu(_ssh_key: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported gpu"):
        _TestBackend().submit(_DummyJob(), {}, gpu="TPU")


def _handle(bk: _TestBackend, **params: Any) -> Any:
    return bk.submit(_DummyJob(), params, gpu="RTX3090")


def test_status_reports_queued_while_the_box_boots(_ssh_key: Path) -> None:
    bk = _TestBackend()
    h = _handle(bk)
    bk.instance_row["actual_status"] = "loading"
    report = bk.status(h)
    assert report.status is JobStatus.QUEUED
    assert "loading" in (report.message or "")


def test_status_includes_accrued_cost_and_destroy_reminder(_ssh_key: Path) -> None:
    bk = _TestBackend()
    h = _handle(bk)
    bk.remote_files[f"{REMOTE_ROOT}/_status.json"] = json.dumps(
        {"status": "completed", "message": "3 files"}
    ).encode("utf-8")
    report = bk.status(h)
    assert report.status is JobStatus.COMPLETED
    # 2 h at $0.21/h — the user must see money, and that it keeps ticking
    assert "$0.42" in (report.message or "")
    assert "cancel" in (report.message or "")


def test_status_flags_stale_heartbeat(_ssh_key: Path) -> None:
    bk = _TestBackend()
    h = _handle(bk)
    old = (datetime.now(tz=UTC) - timedelta(hours=1)).isoformat()
    bk.remote_files[f"{REMOTE_ROOT}/_status.json"] = json.dumps(
        {"status": "running", "heartbeat": old}
    ).encode("utf-8")
    assert bk.status(h).status is JobStatus.UNKNOWN


def test_status_running_with_fresh_heartbeat(_ssh_key: Path) -> None:
    bk = _TestBackend()
    h = _handle(bk)
    bk.remote_files[f"{REMOTE_ROOT}/_status.json"] = json.dumps(
        {"status": "running", "heartbeat": datetime.now(tz=UTC).isoformat()}
    ).encode("utf-8")
    assert bk.status(h).status is JobStatus.RUNNING


def test_status_dead_instance_without_job_status_is_failed(_ssh_key: Path) -> None:
    bk = _TestBackend()
    h = _handle(bk)
    bk.instance_row["actual_status"] = "exited"
    bk.ssh_ok = False
    report = bk.status(h)
    assert report.status is JobStatus.FAILED
    assert "exited" in (report.error or "")


def test_fetch_outputs_walks_working_dir(tmp_path: Path, _ssh_key: Path) -> None:
    bk = _TestBackend()
    h = _handle(bk)
    bk.remote_files[f"{REMOTE_WORKING}/result.txt"] = b"hello"
    bk.remote_files[f"{REMOTE_WORKING}/runs/weights/best.pt"] = b"\x00\x01"
    bk.remote_files[f"{REMOTE_ROOT}/_runner.log"] = b"log line\n"

    written = bk.fetch_outputs(h, tmp_path / "out")
    names = {p.relative_to(tmp_path / "out").as_posix() for p in written}
    assert names == {"result.txt", "runs/weights/best.pt", "_runner.log"}
    assert (tmp_path / "out" / "runs" / "weights" / "best.pt").read_bytes() == b"\x00\x01"


def test_cancel_destroys_the_instance(_ssh_key: Path) -> None:
    bk = _TestBackend()
    h = _handle(bk)
    bk.cancel(h)
    assert bk.destroyed is True


def test_logs_prefer_the_remote_runner_log(_ssh_key: Path) -> None:
    bk = _TestBackend()
    h = _handle(bk)
    bk.remote_files[f"{REMOTE_ROOT}/_runner.log"] = b"a\nb\n"
    assert bk.logs(h) == ["a", "b"]


def test_explicit_inputs_param_overrides_job_declaration(
    tmp_path: Path, _ssh_key: Path, _fake_scp: list
) -> None:
    custom = tmp_path / "elsewhere"
    custom.mkdir()
    (custom / "x.bin").write_bytes(b"z")

    bk = _TestBackend()
    bk.submit(
        _DummyJob(),
        {"dataset": "train-v42", "inputs": {"train-v42": str(custom)}},
        gpu="RTX3090",
    )
    assert bk.remote_files["/kaggle/input/train-v42/x.bin"] == b"z"


# ---- спільна стеля API: 5 запитів/с на КЛЮЧ, а не на процес (2026-08-19) ---


def test_429_is_retried_with_the_delay_vast_asks_for(monkeypatch) -> None:
    """🔴 Дві сесії ділять стелю ключа, і 429 сипле в ОБИДВА логи, хоча кожна
    окремо поводиться чемно. Раніше запит просто падав: добір лишався без
    ринку й ходив по колу («⚠ запит ринку не вдався»), а на оренді той самий
    429 читався як `market_busy` і витрачав спробу.
    """
    from gpurunner.backends import vast as vast_mod
    from gpurunner.core.backend import BackendError

    calls = []
    slept = []

    def fake_once(self, method, path, *, api_version="v0", **kw):
        calls.append(path)
        if len(calls) < 3:
            err = BackendError("429")
            err.status_code = 429
            err.body = '{"error":"HTTPTooManyRequests","retry_after":7}'
            raise err
        return {"ok": True}

    monkeypatch.setattr(vast_mod.VastBackend, "_request_once", fake_once)
    monkeypatch.setattr(vast_mod, "_throttle_vast_api", lambda: None)
    monkeypatch.setattr(vast_mod.time, "sleep", slept.append)

    assert vast_mod.VastBackend()._request("POST", "/bundles/") == {"ok": True}
    assert len(calls) == 3
    # Чекаємо СТІЛЬКИ, СКІЛЬКИ СКАЗАВ Vast, плюс доважок проти локстепу двох сесій.
    assert slept and all(s >= 7 for s in slept)


def test_429_gives_up_after_the_retries(monkeypatch) -> None:
    """Нескінченно не перепитуємо: борг може бути й не наш."""
    from gpurunner.backends import vast as vast_mod
    from gpurunner.core.backend import BackendError

    def always_429(self, method, path, *, api_version="v0", **kw):
        err = BackendError("429")
        err.status_code = 429
        err.body = "{}"
        raise err

    monkeypatch.setattr(vast_mod.VastBackend, "_request_once", always_429)
    monkeypatch.setattr(vast_mod, "_throttle_vast_api", lambda: None)
    monkeypatch.setattr(vast_mod.time, "sleep", lambda _s: None)

    with pytest.raises(BackendError):
        vast_mod.VastBackend()._request("POST", "/bundles/")


def test_throttle_is_shared_through_a_file_not_process_memory(tmp_path, monkeypatch) -> None:
    """Позначка часу мусить лежати в СПІЛЬНОМУ файлі — інакше друга сесія про
    першу не знає, і стеля тримається лише всередині процесу."""
    import time as _time

    from gpurunner.backends import vast as vast_mod

    monkeypatch.setattr(vast_mod, "_rate_state_path", lambda: tmp_path / "rl")
    t0 = _time.monotonic()
    vast_mod._throttle_vast_api()
    vast_mod._throttle_vast_api()
    assert _time.monotonic() - t0 >= vast_mod._RATE_MIN_INTERVAL_SEC * 0.9
    assert (tmp_path / "rl").exists()


def test_price_ceiling_scales_with_the_number_of_cards(_ssh_key: Path) -> None:
    """Стеля $0.365 стояла на БОКС: 2×3090 за $0.40 не потрапляли у видачу,
    хоч на карту це $0.20 (ринок 05.09.2026: 2×3090 $0.264–0.355)."""
    bk = _TestBackend()
    bk.search_offers(gpu="RTX3090", max_price=0.4, disk_gb=100, num_gpus=2)
    q = bk.requests[-1][2]["json"]
    # у запиті — стеля на карту × 8 карт (`num_gpus` — лише нижня межа); на карту
    # відсіює вже наш бік (`test_per_card_ceiling_lets_multi_card_box_through`)
    assert q["dph_total"] == {"lte": pytest.approx(0.365 * 8)}
    assert q["num_gpus"] == {"gte": 2}


def test_inputs_never_travel_by_paramiko_sftp() -> None:
    """🔴🔴 Сторож проти повернення найгіршого каналу з усіх наявних.

    Заміряно на орендованому боксі 20.09.2026, 150 МБ: paramiko SFTP **0.48
    МБ/с**, системний `scp` 7.56, HTTP 20.07. paramiko жене дані одним вікном.
    Тут він стояв до 23.09.2026, і я двічі звітував, що «прибрано з передачі
    даних», маючи на увазі лише забір і службові файли — а заливка входів
    лишалась на ньому.

    Дивимось у ДЖЕРЕЛО функції, бо поведінковий тест цього не ловить: фейк
    підміняє і те, і те, і обидва «працюють».
    """
    from tests.srcprobe import method_body

    src = (Path(__file__).resolve().parents[1] / "src" / "gpurunner"
           / "backends" / "vast.py").read_text(encoding="utf-8")
    body = method_body(src, "_upload_inputs")
    assert "open_sftp" not in body and "sftp.put" not in body, (
        "paramiko повернувся в заливку входів — це 0.48 МБ/с проти 7.56")
    assert "bt.push(" in body, "канал мусить бути системним `scp`"
    assert "tarfile.open" in body, (
        "без архіву кожен файл платить два оберти через океан")
    assert "wc -l" in body, (
        "приймач — КІЛЬКІСТЬ розпакованих файлів; без нього обірвана заливка "
        "лишає теку, що виглядає повною")


def test_an_upload_that_arrived_empty_is_a_refusal(
    tmp_path: Path, _ssh_key: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """🔴 Тека входу, що виглядає повною, — найдорожча з можливих помилок.

    `scp` міг віддати нуль (обрив, повний диск на боксі), а `tar -xf` мовчки
    розпакувати нічого. Без перевірки КІЛЬКОСТІ захід їде далі й падає вже на
    оплачуваній карті — там, де діагностика коштує оренди.
    """
    from gpurunner.htr import box_transport as bt

    data = tmp_path / "train-v42"
    data.mkdir()
    (data / "train.tgz").write_bytes(b"payload")

    # Доставка «вдалась», але на машину нічого не поклала.
    monkeypatch.setattr(bt, "endpoint_of", lambda backend, handle: object())
    monkeypatch.setattr(bt, "push", lambda ep, local, remote, **kw: 0)
    _FAKE_SCP_SINK.clear()

    bk = _TestBackend()
    with pytest.raises(BackendError, match="розпакувалось"):
        bk.submit(_DummyJob(),
                  {"echo": "hi", "dataset": "train-v42", "input_root": str(tmp_path)},
                  gpu="RTX3090")


def test_a_big_text_file_is_not_written_synchronously(_ssh_key: Path) -> None:
    """🔴 Без конвеєра paramiko пише шматками по 32 КБ і чекає кожен.

    Ціна файла тоді — не смуга, а `розмір / 32 КБ × круговий оберт`: `job.py`
    на 48 МБ поїхав до Кореї 25 хвилин, і в лозі це була тиша. Один рядок
    (`set_pipelined`) робить запис потоковим.
    """
    bk = _TestBackend()
    client = bk._ssh(object())
    bk._upload_text(client, "/workspace/gpurunner/job.py", "x" * 100_000)

    assert bk.remote_files["/workspace/gpurunner/job.py"] == b"x" * 100_000
    src = (Path(__file__).resolve().parents[1] / "src" / "gpurunner"
           / "backends" / "vast.py").read_text(encoding="utf-8")
    i = src.index("def _upload_text")
    body = src[i:src.index("def _upload_inputs")]
    # 🪤 Прив'язка саме до ВИКЛИКУ (`fh.`), а не до імені методу: у докстрінгу
    # тієї ж функції воно згадане словами, і перша редакція сторожа ловила
    # власний коментар — мутація «вимкнути конвеєр» лишалась зеленою. Третій
    # такий випадок за день.
    assert "fh.set_pipelined(True)" in body, (
        "синхронний запис повернувся — наступний великий файл заплатить хвилинами")


# ---- денна квота рядків пошуку (кампанія 06.10.2026) ------------------------

_QUOTA_BODY = ('{"error":"search_quota_exceeded","msg":"Daily search row quota exhausted",'
               '"retry_after":8181,"limit":20000,"remaining":0}')


def _quota_429(monkeypatch, calls: list[str]) -> None:
    from gpurunner.backends import vast as vast_mod

    def fake_once(self, method, path, *, api_version="v0", **kw):
        calls.append(path)
        err = BackendError("429")
        err.status_code = 429
        err.body = _QUOTA_BODY
        raise err

    monkeypatch.setattr(vast_mod.VastBackend, "_request_once", fake_once)
    monkeypatch.setattr(vast_mod, "_throttle_vast_api", lambda: None)


def test_daily_quota_is_not_slept_off_inside_the_request(monkeypatch) -> None:
    """🔴 `retry_after: 8181` різався до 30 с і повторювався тричі — а потім
    добір ковтав помилку, і людина бачила «ринок порожній». Квота — окремий
    виняток, одразу, без сну й без повторів."""
    from gpurunner.backends import vast as vast_mod
    from gpurunner.core.backend import SearchQuotaExceeded

    calls: list[str] = []
    slept: list[float] = []
    _quota_429(monkeypatch, calls)
    monkeypatch.setattr(vast_mod.time, "sleep", slept.append)

    with pytest.raises(SearchQuotaExceeded) as info:
        vast_mod.VastBackend()._request("POST", "/bundles/", json={})
    assert calls == ["/bundles/"] and slept == []
    err = info.value
    assert err.limit == 20000 and err.remaining == 0
    assert err.reset_at - err.retry_after == pytest.approx(__import__("time").time(), abs=5)


def test_quota_blocks_every_later_search_without_touching_the_api(monkeypatch) -> None:
    """Запобіжник на акаунт: після відмови пошук до `reset_at` у мережу не йде —
    і з цього процесу, і з будь-якого іншого (файл під `data_dir()`)."""
    from gpurunner.backends import vast as vast_mod
    from gpurunner.core.backend import SearchQuotaExceeded

    calls: list[str] = []
    _quota_429(monkeypatch, calls)
    bk = vast_mod.VastBackend()
    with pytest.raises(SearchQuotaExceeded):
        bk.search_offers(gpu="any", limit=100)
    with pytest.raises(SearchQuotaExceeded):
        vast_mod.VastBackend().search_offers(gpu="any", limit=100)
    assert calls == ["/bundles/"], "другий пошук пішов у мережу попри запобіжник"


def test_find_candidates_does_not_swallow_the_quota(monkeypatch) -> None:
    """Ковтання давало порожній вибір, тобто `market_empty` замість правди."""
    from gpurunner.backends import vast as vast_mod
    from gpurunner.core.backend import SearchQuotaExceeded
    from gpurunner.core.offer_score import Need

    _quota_429(monkeypatch, [])
    with pytest.raises(SearchQuotaExceeded):
        vast_mod.VastBackend().find_candidates(gpu="any", need=Need(pages=1000, max_hours=4.0, budget_usd=2.0,
                                                              target_pph=5000.0))


def test_a_short_rate_limit_is_still_retried_not_called_quota() -> None:
    from gpurunner.backends import vast_market

    assert vast_market.quota_from_body('{"error":"HTTPTooManyRequests","retry_after":7}') is None
    assert vast_market.quota_from_body(_QUOTA_BODY) is not None


def test_too_frequent_with_zero_remaining_is_rate_not_daily_quota() -> None:
    """30.11.2026: два dry-run в одну секунду — Vast відповів частотою
    (`limit 30`, `remaining 0`, `retry_after 1`), а нуль залишку читався як
    денна квота: «30 рядків на добу, скидання о 23:33» і відмова кошторису."""
    from gpurunner.backends import vast_market

    body = ('{"error":"rate_limited","msg":"API requests too frequent",'
            '"retry_after":1.0,"limit":30,"remaining":0}')
    assert vast_market.quota_from_body(body) is None
    # навіть якщо в коді помилки є «quota» — секунду перечікують, а не блокують пошук
    assert vast_market.quota_from_body(body.replace("rate_limited", "search_quota_exceeded")) is None
    # без retry_after нуль залишку — і далі квота
    assert vast_market.quota_from_body('{"error":"x","limit":20000,"remaining":0}') is not None


def test_too_frequent_429_is_slept_and_retried_not_blocked(monkeypatch) -> None:
    """Короткий 429 на пошуку: сон на `retry_after` і повтор, без запобіжника."""
    from gpurunner.backends import vast as vast_mod
    from gpurunner.backends import vast_market

    calls: list[str] = []
    slept: list[float] = []

    def fake_once(self, method, path, *, api_version="v0", **kw):
        calls.append(path)
        if len(calls) == 1:
            err = BackendError("429")
            err.status_code = 429
            err.body = ('{"msg":"API requests too frequent","retry_after":1.0,'
                        '"limit":30,"remaining":0}')
            raise err
        return {"offers": []}

    monkeypatch.setattr(vast_mod.VastBackend, "_request_once", fake_once)
    monkeypatch.setattr(vast_mod, "_throttle_vast_api", lambda: None)
    monkeypatch.setattr(vast_mod.time, "sleep", slept.append)

    assert vast_mod.VastBackend()._request("POST", "/bundles/", json={}) == {"offers": []}
    assert calls == ["/bundles/", "/bundles/"] and len(slept) == 1
    assert vast_market.blocked() is None


def test_every_search_lands_in_the_row_audit(tmp_path, monkeypatch) -> None:
    """Без журналу 20 000 рядків неможливо розкласти між командами."""
    from gpurunner.backends import vast_market

    bk = _TestBackend()
    with vast_market.purpose("estimate"):
        bk.search_offers(gpu="any", limit=100)
    lines = (tmp_path / "data" / "vast_search_audit.jsonl").read_text(
        encoding="utf-8").splitlines()
    rec = json.loads(lines[-1])
    assert rec["purpose"] == "estimate" and rec["limit"] == 100
    assert rec["rows"] == len(_TestBackend.OFFERS) and rec["status"] == "ok"
    assert "key" not in json.dumps(rec).lower()
    assert vast_market.usage(0)["rows"] == len(_TestBackend.OFFERS)


def test_identical_search_within_ttl_comes_from_the_shared_cache(monkeypatch) -> None:
    """Dry-run → живий старт і паралельні наглядачі з тим самим запитом беруть
    одну видачу; взята чи відхилена оренда кеш скидає."""
    from gpurunner.backends import vast_market

    monkeypatch.setenv("GPURUNNER_MARKET_CACHE_SEC", "120")
    bk = _TestBackend()
    bk.search_offers(gpu="any", limit=100)
    bk.search_offers(gpu="any", limit=100)
    assert sum(1 for _m, p, _k in bk.requests if p == "/bundles/") == 1
    bk.search_offers(gpu="any", limit=40)          # інший запит — інший ключ
    assert sum(1 for _m, p, _k in bk.requests if p == "/bundles/") == 2
    vast_market.invalidate()
    bk.search_offers(gpu="any", limit=100)
    assert sum(1 for _m, p, _k in bk.requests if p == "/bundles/") == 3


def test_quota_command_reads_the_journal_without_the_network(tmp_path, monkeypatch) -> None:
    from typer.testing import CliRunner

    from gpurunner import cli
    from gpurunner.backends import vast_market

    with vast_market.purpose("pick"):
        vast_market.audit(limit=100, rows=100, status="ok")
        vast_market.audit(limit=100, rows=100, status="ok", cached=True)
    vast_market.block(vast_market.quota_from_body(_QUOTA_BODY))
    out = CliRunner().invoke(cli.app, ["vast", "quota", "--json"])
    assert out.exit_code == 0, out.output
    data = json.loads(out.output.strip().splitlines()[-1])
    assert data["rows"] == 100 and data["cached"] == 1
    assert data["by_purpose"] == {"pick": 100}
    assert data["blocked"]["limit"] == 20000


def test_a_dead_container_runtime_is_not_called_registry_network() -> None:
    """🔴 06.10.2026 машина 90944 тричі дала `OCI runtime create failed` — образ
    на хості був, не прокидалась карта, — а журнал тричі писав «мережа до
    реєстру»."""
    from gpurunner.backends.vast import _fatal_cause, _fatal_status

    oci = ("Error response from daemon: failed to create task for container: failed "
           "to create shim task: OCI runtime create failed: could not apply required "
           "modification to OCI specification")
    net = ('Error response from daemon: Get "https://registry-1.docker.io/v2/": read: '
           "connection reset by peer")
    assert _fatal_status(oci) and _fatal_status(net)
    assert "OCI/CDI" in _fatal_cause(oci) and "реєстру" not in _fatal_cause(oci)
    assert "мережа ХОСТА до реєстру" in _fatal_cause(net)
    assert "місця" in _fatal_cause("write: no space left on device")


# ---- трен на Vast: стеля знімається лише явно і лише для дозволеного job'а ---


def test_ceiling_is_lifted_only_by_an_explicit_per_card_number(_ssh_key: Path) -> None:
    bk = _TestBackend()
    bk.search_offers(gpu="A100SXM", max_price=1.5, disk_gb=60, num_gpus=1,
                     ceiling_per_card=1.0, datacenter_only=True)
    q = bk.requests[-1][2]["json"]
    assert q["gpu_name"] == {"eq": "A100 SXM4"}
    assert q["dph_total"] == {"lte": pytest.approx(8.0)}   # min(max_price, явна стеля) × 8 карт
    assert q["hosting_type"] == {"eq": 1}
    # без числа — стеля 0.365 незнімна, навіть якщо max_price більший
    bk.search_offers(gpu="A100SXM", max_price=1.5, disk_gb=60, num_gpus=1)
    assert bk.requests[-1][2]["json"]["dph_total"] == {"lte": pytest.approx(0.365 * 8)}


def test_ceiling_is_also_enforced_on_our_side_with_the_lifted_value(_ssh_key: Path) -> None:
    bk = _TestBackend()
    bk.OFFERS = [
        {"id": 1, "machine_id": 1, "gpu_name": "A100 SXM4", "num_gpus": 1, "dph_total": 0.9},
        {"id": 2, "machine_id": 2, "gpu_name": "A100 SXM4", "num_gpus": 1, "dph_total": 1.4},
    ]
    got = bk.search_offers(gpu="A100SXM", disk_gb=60, ceiling_per_card=1.0)
    assert [o["id"] for o in got] == [1]


def test_backend_opts_refuses_ceiling_for_a_job_that_did_not_ask() -> None:
    from gpurunner.backends.vast import _backend_opts
    from gpurunner.core.backend import BackendError
    from gpurunner.jobs.kraken_lines import KrakenLinesJob
    from gpurunner.jobs.kraken_train import KrakenTrainJob

    with pytest.raises(BackendError):
        _backend_opts({"above_ceiling_per_card": 1.0}, KrakenLinesJob())
    with pytest.raises(BackendError):
        _backend_opts({"above_ceiling_per_card": 1.0})           # без job'а
    ok = _backend_opts({"above_ceiling_per_card": 1.2, "datacenter_only": "true"},
                       KrakenTrainJob())
    assert ok["ceiling_per_card"] == 1.2 and ok["datacenter_only"] is True
    # сценарій трену (07.11.2026): без явного числа — власна стеля трену
    from gpurunner.backends.vast import TRAIN_MAX_DPH
    assert _backend_opts({}, KrakenTrainJob())["ceiling_per_card"] == TRAIN_MAX_DPH
    from gpurunner.jobs.parseq_train import ParseqTrainJob
    assert _backend_opts({"above_ceiling_per_card": 1.5}, ParseqTrainJob())["ceiling_per_card"] == 1.5
    assert _backend_opts({}, ParseqTrainJob())["ceiling_per_card"] == TRAIN_MAX_DPH
    # розпізнавання — під незнімною стелею, як доти
    assert _backend_opts({}, KrakenLinesJob())["ceiling_per_card"] is None


def test_train_scenario_default_gpu_and_fallback(monkeypatch) -> None:
    """Трен без `--gpu` — A100 SXM; немає на ринку — наступна з TRAIN_GPUS."""
    from gpurunner.backends import vast as v
    from gpurunner.core.backend import BackendError
    from gpurunner.jobs.kraken_lines import KrakenLinesJob
    from gpurunner.jobs.parseq_train import ParseqTrainJob

    bk = v.VastBackend()
    assert bk.default_gpu_for(ParseqTrainJob()) == v.TRAIN_GPUS[0] == "A100SXM"
    assert bk.default_gpu_for(KrakenLinesJob()) == bk.default_gpu

    asked: list[tuple[str, float | None]] = []

    def fake_pick(self, *, gpu, ceiling_per_card=None, **kw):
        asked.append((gpu, ceiling_per_card))
        if gpu == "A100":
            return {"id": 1, "gpu_name": "A100 PCIE", "dph_total": 0.42}
        raise BackendError(f"no rentable {gpu} offer")

    got: dict = {}

    def fake_submit_to_offer(self, job, params, *, gpu, offer):
        got.update(gpu=gpu, offer=offer["id"])
        return "handle"

    monkeypatch.setattr(v.VastBackend, "pick_offer", fake_pick)
    monkeypatch.setattr(v.VastBackend, "submit_to_offer", fake_submit_to_offer)
    assert bk.submit(ParseqTrainJob(), {}, gpu="A100SXM") == "handle"
    assert [g for g, _ in asked] == ["A100SXM", "A100"]
    assert all(c == v.TRAIN_MAX_DPH for _, c in asked)
    assert got == {"gpu": "A100", "offer": 1}

    # жодної карти — одна помилка з усіма промахами, без оренди
    asked.clear()
    monkeypatch.setattr(v.VastBackend, "pick_offer",
                        lambda self, *, gpu, **kw: (_ for _ in ()).throw(BackendError(f"no {gpu}")))
    with pytest.raises(BackendError, match="жодна з карт A100SXM, A100, H100SXM, H100"):
        bk.submit(ParseqTrainJob(), {}, gpu="A100SXM")

    # явна карта поза переліком трену — рівно вона, без переходів
    seen: list[str] = []

    def one(self, *, gpu, **kw):
        seen.append(gpu)
        raise BackendError(f"no rentable {gpu} offer")

    monkeypatch.setattr(v.VastBackend, "pick_offer", one)
    with pytest.raises(BackendError, match="no rentable RTX3090"):
        bk.submit(ParseqTrainJob(), {}, gpu="RTX3090")
    assert seen == ["RTX3090"]


def test_submit_takes_the_next_offer_when_one_is_gone(monkeypatch: pytest.MonkeyPatch) -> None:
    """14.11.2026: пошук шість разів віддавав оффер, якого вже немає («no_such_ask»),
    `submit` брав саме його й виходив, хоча нижче у видачі стояла придатна машина."""
    from gpurunner.backends import vast as v
    from gpurunner.core.backend import BackendError
    from gpurunner.jobs.parseq_train import ParseqTrainJob

    bk = v.VastBackend()
    market = [{"id": 31632904}, {"id": 29019350}]
    skipped: list[set[int]] = []

    def pick(self, *, gpu, exclude_offer_ids=None, **kw):
        skip = set(exclude_offer_ids or ())
        skipped.append(skip)
        left = [o for o in market if o["id"] not in skip]
        if not left:
            raise BackendError(f"no rentable {gpu} offer")
        return left[0]

    def rent(self, job, params, *, gpu, offer):
        if offer["id"] == 31632904:
            e = BackendError("оффер 31632904 уже зайняли")
            e.outcome = "offer_taken"  # type: ignore[attr-defined]
            e.offer_id = offer["id"]  # type: ignore[attr-defined]
            raise e
        return f"handle-{offer['id']}"

    monkeypatch.setattr(v.VastBackend, "pick_offer", pick)
    monkeypatch.setattr(v.VastBackend, "submit_to_offer", rent)
    assert bk.submit(ParseqTrainJob(), {}, gpu="RTX3090") == "handle-29019350"
    assert skipped == [set(), {31632904}]

    # уся видача недоступна — помилка добору, а не нескінченне коло
    market[:] = [{"id": 31632904}]
    with pytest.raises(BackendError, match="no rentable RTX3090"):
        bk.submit(ParseqTrainJob(), {}, gpu="RTX3090")


def test_kraken_train_defaults_to_the_engine_image_unless_overridden() -> None:
    from gpurunner.backends.vast import ENGINE_IMAGE, _backend_opts
    from gpurunner.jobs.kraken_train import KrakenTrainJob

    o = _backend_opts({}, KrakenTrainJob())
    assert o["image"] == ENGINE_IMAGE and o["min_cuda"] == 12.6
    assert _backend_opts({"image": "x/y:1"}, KrakenTrainJob())["image"] == "x/y:1"


def test_submit_destroys_a_box_whose_setup_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    """10-17: п'ять боксів після «setup failed» горіли, доки їх не погасили руками."""
    from gpurunner.backends.vast import VastBackend
    from gpurunner.core.backend import BackendError
    from gpurunner.jobs.parseq_train import ParseqTrainJob

    bk = VastBackend()
    killed: list[str] = []
    monkeypatch.setattr(bk, "pick_offer", lambda **kw: {"id": 1})

    def boom(*a: object, **k: object) -> None:
        e = BackendError("instance 777 is RUNNING AND BILLING but setup failed: curl 56")
        e.instance_id = "777"  # type: ignore[attr-defined]
        raise e
    monkeypatch.setattr(bk, "submit_to_offer", boom)
    monkeypatch.setattr(bk, "destroy_box", lambda iid, **kw: killed.append(str(iid)))
    with pytest.raises(BackendError, match="знищено автоматично"):
        bk.submit(ParseqTrainJob(), {"dataset": "train"}, gpu="RTX3090")
    assert killed == ["777"]


# ── переривна оренда й стеля на карту (18.11.2026) ─────────────────────────────

def test_per_card_ceiling_lets_multi_card_box_through(_ssh_key: Path) -> None:
    """8 карт по $0.067 проходять; одна карта по $0.40 — ні (стеля $0.365 на карту)."""
    bk = _TestBackend()
    bk.OFFERS = [
        {"id": 1, "machine_id": 1, "gpu_name": "Tesla V100", "num_gpus": 8, "dph_total": 0.536},
        {"id": 2, "machine_id": 2, "gpu_name": "Tesla V100", "num_gpus": 1, "dph_total": 0.40},
        {"id": 3, "machine_id": 3, "gpu_name": "Tesla V100", "num_gpus": 2, "dph_total": 0.80},
    ]
    got = bk.search_offers(gpu="any", disk_gb=50, num_gpus=1, limit=9)
    assert [o["id"] for o in got] == [1]


def test_max_price_stays_per_card_for_single_box(_ssh_key: Path) -> None:
    bk = _TestBackend()
    bk.OFFERS = [
        {"id": 1, "machine_id": 1, "gpu_name": "Tesla V100", "num_gpus": 1, "dph_total": 0.12},
        {"id": 2, "machine_id": 2, "gpu_name": "Tesla V100", "num_gpus": 1, "dph_total": 0.09},
    ]
    got = bk.search_offers(gpu="any", max_price=0.10, disk_gb=50, num_gpus=1, limit=9)
    assert [o["id"] for o in got] == [2]


def test_interruptible_search_asks_for_bids_and_prices_the_bid(_ssh_key: Path) -> None:
    bk = _TestBackend()
    bk.OFFERS = [{"id": 7, "machine_id": 7, "gpu_name": "Tesla V100", "num_gpus": 1,
                  "dph_total": 0.082, "min_bid": 0.080}]
    got = bk.search_offers(gpu="any", disk_gb=50, num_gpus=1, limit=9, interruptible=True)
    assert bk.requests[-1][2]["json"]["type"] == "bid"
    (o,) = got
    assert o["_bid_price"] == pytest.approx(0.092)        # мінімальна ставка × 1.15
    assert o["dph_total"] == pytest.approx(0.092)         # кошторис — за ставкою


def test_bid_price_goes_into_the_rent_request() -> None:
    from gpurunner.backends.vast import _as_bid, _instance_payload

    offer = _as_bid({"id": 7, "num_gpus": 1, "dph_total": 0.08, "min_bid": 0.08})
    body = _instance_payload(offer, image="img", disk_gb=50, label="x", onstart="",
                             num_gpus=1, open_ports=())
    assert body["price"] == pytest.approx(0.092)
    plain = _instance_payload({"id": 8, "num_gpus": 1, "dph_total": 0.1}, image="img",
                              disk_gb=50, label="x", onstart="", num_gpus=1, open_ports=())
    assert "price" not in plain


def test_empty_market_under_a_target_names_the_derived_hour_ceiling(monkeypatch) -> None:
    """🔴 19.11.2026: `--target-pph 1000` знизила стелю години в запиті, ринок
    повернув нуль, а вирок казав «бюджет і строк». Запит знає стелю — вибір
    мусить її назвати."""
    from gpurunner.backends import vast as vast_mod
    from gpurunner.core.offer_score import Need

    caps: list[float | None] = []

    def no_offers(self, **kw):
        caps.append(kw.get("max_price"))
        return []

    monkeypatch.setattr(vast_mod.VastBackend, "search_offers", no_offers)
    need = Need(pages=1143, max_hours=8.0, budget_usd=3.0, target_pph=1000.0)
    sel = vast_mod.VastBackend().find_candidates(gpu="any", need=need)
    assert sel.empty
    assert need.max_dph in caps, "стеля години в запиті — похідна від цілі"
    assert f"${need.max_dph:.3f}/год" in sel.reason
    assert "бюджет" not in sel.reason
    assert "--pace cheap" in sel.action


def test_offers_dropped_by_our_own_filters_do_not_blame_the_hour_ceiling(monkeypatch) -> None:
    """Ринок відповів машинами, а всіх відсіяв фільтр заходу (архітектура
    карти) — стеля години тут ні до чого, і назвати її було б тією ж неправдою,
    що й «бюджет і строк»."""
    from gpurunner.backends import vast as vast_mod
    from gpurunner.core.offer_score import Need

    old_card = {"id": 7, "machine_id": 7, "gpu_name": "Tesla P100", "num_gpus": 1,
                "cpu_cores_effective": 32, "gpu_ram": 16 * 1024, "dph_total": 0.05,
                "disk_space": 200.0, "reliability2": 0.99, "compute_cap": 600}
    monkeypatch.setattr(vast_mod.VastBackend, "search_offers", lambda self, **kw: [old_card])
    need = Need(pages=1143, max_hours=8.0, budget_usd=3.0, target_pph=1000.0)
    sel = vast_mod.VastBackend().find_candidates(gpu="any", need=need, min_compute_cap=7.0)
    assert sel.empty
    assert "/год" not in sel.reason
    assert "відсіяли фільтри заходу" in sel.reason and "старша за 7" in sel.reason
    assert sel.action == ""


def test_all_market_queries_failing_is_not_an_empty_market(monkeypatch) -> None:
    from gpurunner.backends import vast as vast_mod
    from gpurunner.core.backend import BackendError
    from gpurunner.core.offer_score import Need

    def broken(self, **kw):
        raise BackendError("502")

    monkeypatch.setattr(vast_mod.VastBackend, "search_offers", broken)
    need = Need(pages=1143, max_hours=8.0, budget_usd=3.0, target_pph=1000.0)
    sel = vast_mod.VastBackend().find_candidates(gpu="any", need=need)
    assert sel.empty
    assert "жоден запит до ринку не вдався" in sel.reason
    assert "/год" not in sel.reason
