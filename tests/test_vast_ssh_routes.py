"""SSH до машини Vast двома шляхами: посередник `sshN.vast.ai` і прямий порт.

03.12.2026 посередник ssh9.vast.ai відмовляв у з'єднанні, а та сама машина
приймала напряму. Доти gpurunner знав лише посередника: 85 вироків
`ssh_unreachable` на старті й 9 гасінь посеред прогону — живих машин.
Без мережі: paramiko підмінено фейком.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest

from gpurunner.backends import vast as vast_mod
from gpurunner.backends.vast import SshAuthRejected, VastBackend
from gpurunner.core.backend import BackendError
from gpurunner.core.models import JobHandle

PROXY = ("ssh9.vast.ai", 10212)
DIRECT = ("104.189.178.123", 3138)


class _AuthFail(Exception):
    pass


def _fake_paramiko(plan: dict[tuple[str, int], str], tried: list[tuple[str, int]]) -> Any:
    mod = types.ModuleType("paramiko")

    class SSHClient:
        def set_missing_host_key_policy(self, _p: Any) -> None:
            pass

        def connect(self, *, hostname: str, port: int, **_kw: Any) -> None:
            tried.append((hostname, port))
            what = plan.get((hostname, port), "refuse")
            if what == "refuse":
                raise OSError(f"[Errno None] Unable to connect to port {port} on {hostname}")
            if what == "auth":
                raise _AuthFail("Authentication failed.")

        def get_transport(self) -> None:
            return None

        def close(self) -> None:
            pass

    mod.SSHClient = SSHClient  # type: ignore[attr-defined]
    mod.AutoAddPolicy = lambda: None  # type: ignore[attr-defined]
    mod.AuthenticationException = _AuthFail  # type: ignore[attr-defined]
    mod.BadAuthenticationType = _AuthFail  # type: ignore[attr-defined]
    return mod


class _Box(VastBackend):
    def __init__(self, inst: dict[str, Any]) -> None:
        super().__init__()
        self.inst = inst

    def _instance(self, handle: JobHandle) -> dict[str, Any] | None:
        return self.inst


def _inst(*, direct: bool = True) -> dict[str, Any]:
    inst: dict[str, Any] = {"ssh_host": PROXY[0], "ssh_port": PROXY[1],
                            "public_ipaddr": DIRECT[0]}
    if direct:
        inst["ports"] = {"22/tcp": [{"HostIp": "0.0.0.0", "HostPort": str(DIRECT[1])},
                                    {"HostIp": "::", "HostPort": str(DIRECT[1])}]}
    return inst


H = JobHandle(backend="vast", remote_id="63944146", job_name="x", gpu="any")


@pytest.fixture()
def net(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    priv = tmp_path / "id_ed25519"
    priv.write_text("PRIVATE", encoding="utf-8")
    (tmp_path / "id_ed25519.pub").write_text("ssh-ed25519 AAAA test", encoding="utf-8")
    monkeypatch.setenv("GPURUNNER_VAST_SSH_KEY", str(priv))
    monkeypatch.setattr(vast_mod, "_load_private_key", lambda _p: object())
    plan: dict[tuple[str, int], str] = {}
    tried: list[tuple[str, int]] = []
    monkeypatch.setitem(sys.modules, "paramiko", _fake_paramiko(plan, tried))
    return plan, tried


def test_proxy_works_direct_is_not_touched(net) -> None:
    plan, tried = net
    plan[PROXY] = "ok"
    _Box(_inst())._ssh(H)
    assert tried == [PROXY]


def test_proxy_refuses_direct_takes_over_and_is_remembered(net) -> None:
    plan, tried = net
    plan[DIRECT] = "ok"
    box = _Box(_inst())
    box._ssh(H)
    assert tried == [PROXY, DIRECT]
    tried.clear()
    box._ssh(H)
    assert tried == [DIRECT], "робочий шлях — першим, без стуку в мертвого посередника"
    assert box.ssh_endpoint(H)["host"] == DIRECT[0]
    assert box.ssh_endpoint(H)["port"] == DIRECT[1]


def test_remembered_route_dies_the_other_one_is_tried(net) -> None:
    plan, tried = net
    plan[DIRECT] = "ok"
    box = _Box(_inst())
    box._ssh(H)
    plan[DIRECT], plan[PROXY] = "refuse", "ok"
    tried.clear()
    box._ssh(H)
    assert tried == [DIRECT, PROXY]
    assert box.ssh_endpoint(H)["host"] == PROXY[0]


def test_both_routes_silent_is_unreachable_and_names_both(net) -> None:
    with pytest.raises(BackendError) as ei:
        _Box(_inst())._ssh(H)
    assert getattr(ei.value, "outcome", "") == "ssh_unreachable"
    assert "proxy" in str(ei.value) and "direct" in str(ei.value)


def test_key_rejection_wins_over_a_silent_route(net) -> None:
    """Відмова ключа має своє правило в `_wait_for_ssh` (перев'язка) — її не ховати."""
    plan, _ = net
    plan[PROXY] = "auth"
    with pytest.raises(SshAuthRejected):
        _Box(_inst())._ssh(H)


def test_without_mapped_port_only_the_proxy_as_before(net) -> None:
    """Контейнер ще вантажиться: `22/tcp` не мапнуто — поведінка як доти."""
    _, tried = net
    with pytest.raises(BackendError) as ei:
        _Box(_inst(direct=False))._ssh(H)
    assert tried == [PROXY]
    assert getattr(ei.value, "outcome", "") == "ssh_unreachable"
    assert "ssh9.vast.ai" in str(ei.value)


def test_routes_read_from_a_real_instance_row() -> None:
    assert vast_mod._ssh_routes(_inst()) == [("proxy", *PROXY), ("direct", *DIRECT)]
    assert vast_mod._ssh_routes({"ssh_host": "ssh4.vast.ai", "ssh_port": 32394,
                                 "public_ipaddr": "91.150.160.38", "ports": {}}) == [
        ("proxy", "ssh4.vast.ai", 32394)]
