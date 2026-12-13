"""Ensure only one desk-harness-console listens on a given port."""

from __future__ import annotations

import atexit
import fcntl
import os
import signal
import subprocess
import time
from pathlib import Path

# Keep flock fd alive for process lifetime (prevents second instance racing in).
_LOCK_FDS: dict[int, int] = {}


def _pid_path(port: int) -> Path:
    root = Path(__file__).resolve().parents[3]
    d = root / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d / f".console_{port}.pid"


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _ancestor_pids() -> set[int]:
    """PIDs from self up to init — never kill these (e.g. `pixi run` parent)."""
    out: set[int] = set()
    pid = os.getpid()
    for _ in range(64):
        if pid <= 1 or pid in out:
            break
        out.add(pid)
        try:
            ppid = int(
                subprocess.check_output(
                    ["ps", "-o", "ppid=", "-p", str(pid)],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
                or "0"
            )
        except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
            break
        pid = ppid
    return out


def _pids_on_port(port: int) -> list[int]:
    try:
        out = subprocess.check_output(
            ["lsof", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    pids: list[int] = []
    for line in out.splitlines():
        line = line.strip()
        if line.isdigit():
            pids.append(int(line))
    return pids


def _console_pids() -> list[int]:
    """All processes whose cmdline mentions desk-harness-console."""
    try:
        out = subprocess.check_output(
            ["pgrep", "-f", "desk-harness-console"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    return [int(x) for x in out.splitlines() if x.strip().isdigit()]


def _kill_pid(pid: int, *, grace_s: float = 0.8) -> None:
    if pid == os.getpid() or not _pid_alive(pid):
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return
    deadline = time.time() + grace_s
    while time.time() < deadline and _pid_alive(pid):
        time.sleep(0.05)
    if _pid_alive(pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def ensure_singleton(port: int) -> Path:
    """
    Kill any prior console on this port (and stale pid-file owners), then claim the port.
    Returns the pid-file path (removed on process exit).
    """
    path = _pid_path(port)
    protected = _ancestor_pids()

    def _kill_other(pid: int, *, grace_s: float = 0.8) -> None:
        if pid in protected:
            return
        _kill_pid(pid, grace_s=grace_s)

    # 1) Anyone currently listening on the port
    for pid in _pids_on_port(port):
        _kill_other(pid)
    # 2) Stale pid file
    if path.exists():
        try:
            old = int(path.read_text(encoding="utf-8").strip() or "0")
        except ValueError:
            old = 0
        if old and old != os.getpid():
            _kill_other(old)
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
    # 3) Orphan desk-harness-console processes (still pin MuJoCo/GLFW).
    #    Never kill ancestors (pixi/shell wrappers of *this* start).
    for pid in _console_pids():
        _kill_other(pid)

    time.sleep(0.25)
    for pid in _pids_on_port(port):
        _kill_other(pid, grace_s=0.4)
    time.sleep(0.15)

    # Exclusive flock: a second start that races past kill still cannot bind claim.
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(fd)
        raise SystemExit(
            f"desk-harness-console already running on port {port} "
            f"(lock held by another process). Kill it first."
        ) from exc
    os.ftruncate(fd, 0)
    os.write(fd, str(os.getpid()).encode("utf-8"))
    os.fsync(fd)
    _LOCK_FDS[port] = fd

    def _cleanup() -> None:
        try:
            held = _LOCK_FDS.pop(port, None)
            if held is not None:
                try:
                    fcntl.flock(held, fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    os.close(held)
                except OSError:
                    pass
            if path.exists():
                try:
                    if path.read_text(encoding="utf-8").strip() == str(os.getpid()):
                        path.unlink(missing_ok=True)
                except OSError:
                    pass
        except OSError:
            pass

    atexit.register(_cleanup)
    return path
