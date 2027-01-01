# SPDX-License-Identifier: MIT
"""Cooperate with other RTX jobs using the existing atomic directory lock."""

from __future__ import annotations

import ctypes
import os
import re
import stat
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

_INITIAL_TEMP_DIR = Path(tempfile.gettempdir())
DEFAULT_LOCK_PATH = _INITIAL_TEMP_DIR / "rtx4090_gpu.lock"
_MARKER_RE = re.compile(r"render-[0-9a-f]{32}\.lock")
_PID_RE = re.compile(r"(?m)^pid=(\d+)\s*$")
_TICKET_RE = re.compile(r"[0-9]{20}-([1-9][0-9]{0,9})-[a-z0-9_]{8}\.wait")
_DEAD_PID_MIN_AGE_SECONDS = 3.0


def resolve_lock_path(
    lock_path: Path | str | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve the GPU lock directory, honoring explicit args and RTX4090_GPU_LOCK.

    When neither is set, stay anchored to the temp directory captured at module load
    so post-import TEMP/TMP isolation cannot split callers onto separate lock paths.
    """
    if lock_path is not None:
        return Path(lock_path)
    source = os.environ if env is None else env
    configured = source.get("RTX4090_GPU_LOCK")
    if configured:
        return Path(configured)
    return DEFAULT_LOCK_PATH


def _parse_marker_pid(marker: Path) -> int | None:
    try:
        with marker.open("rb") as stream:
            text = stream.read(4096).decode("utf-8", errors="replace")
    except OSError:
        return None
    match = _PID_RE.search(text)
    if not match:
        return None
    try:
        pid = int(match.group(1))
    except ValueError:
        return None
    return pid if 0 < pid <= 0x7FFFFFFF else None


def _is_pid_alive(pid: int) -> bool | None:
    """Return False when `pid` is definitely dead, True when alive, or None if uncertain."""
    if pid <= 0:
        return None
    if sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel32.WaitForSingleObject.restype = ctypes.c_uint32
        kernel32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        kernel32.GetExitCodeProcess.restype = ctypes.c_int
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_int

        query_limited = 0x1000
        synchronize = 0x00100000
        wait_object_0 = 0x00000000
        wait_timeout = 0x00000102
        still_active = 259
        error_access_denied = 5
        error_invalid_parameter = 87

        handle = kernel32.OpenProcess(query_limited | synchronize, False, pid)
        if handle:
            try:
                status = kernel32.WaitForSingleObject(handle, 0)
                if status == wait_object_0:
                    return False
                if status == wait_timeout:
                    return True
                return None
            finally:
                kernel32.CloseHandle(handle)

        err = ctypes.get_last_error()
        if err == error_invalid_parameter:
            return False
        if err == error_access_denied:
            handle = kernel32.OpenProcess(query_limited, False, pid)
            if handle:
                try:
                    code = ctypes.c_uint32()
                    if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                        return code.value == still_active
                    return None
                finally:
                    kernel32.CloseHandle(handle)
            err = ctypes.get_last_error()
            if err == error_invalid_parameter:
                return False
            if err == error_access_denied:
                return True
        return None

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return None
    proc_stat = Path(f"/proc/{pid}/stat")
    if proc_stat.is_file():
        try:
            fields = proc_stat.read_text(encoding="ascii", errors="replace").rsplit(")", 1)[-1].split()
            if fields and fields[0] == "Z":
                return False
        except OSError:
            pass
    return True


def _recover_expired(path: Path, stale_seconds: float) -> bool:
    """Only reclaim empty expired directories, expired markers, or dead-PID markers from this protocol."""
    try:
        info = path.lstat()
        if (
            not stat.S_ISDIR(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError(f"Expected a GPU lock directory at {path}")
        now = time.time()
        cutoff = now - stale_seconds
        files = list(path.iterdir())
        if not files:
            if info.st_mtime > cutoff:
                return False
            path.rmdir()
            return True
        if len(files) != 1 or not _MARKER_RE.fullmatch(files[0].name):
            # Other GPU jobs may use their own owner markers. Never delete those.
            return False
        marker = files[0]
        marker_info = marker.lstat()
        if not stat.S_ISREG(marker_info.st_mode):
            return False
        expired = info.st_mtime <= cutoff and marker_info.st_mtime <= cutoff
        if not expired:
            age = now - max(info.st_mtime, marker_info.st_mtime)
            if age < _DEAD_PID_MIN_AGE_SECONDS:
                return False
            pid = _parse_marker_pid(marker)
            if pid is None or _is_pid_alive(pid) is not False:
                return False
            print(f"[gpu] Reclaiming {path} from exited pid={pid}", flush=True)
        marker.unlink()
        path.rmdir()
        return True
    except FileNotFoundError:
        return True  # The owner or another waiter already released the lock.
    except OSError:
        return False


def _abandoned_ticket(entry, prefix, meta):
    """Retire only our empty wait files after their owner has actually exited."""
    match = _TICKET_RE.fullmatch(entry.name[len(prefix) :])
    if not match or meta.st_size or getattr(meta, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        return False
    pid = int(match[1])
    if pid > 0x7FFFFFFF or _is_pid_alive(pid) is not False:
        return False
    # A killed POSIX waiter can leave its NamedTemporaryFile on disk.
    # Windows normally closes and removes the ticket with the process.
    try:
        current = os.lstat(entry.path)
        if (
            not stat.S_ISREG(current.st_mode)
            or current.st_nlink != 1
            or current.st_size
            or current.st_mtime_ns != meta.st_mtime_ns
        ):
            return False
        os.unlink(entry.path)
    except FileNotFoundError:
        pass  # A concurrent waiter may have won the race.
    except OSError:
        return False
    return True


def _first(ticket, prefix, stale_seconds):
    """Give the oldest waiting render the next chance to make the directory."""
    os.utime(ticket, None)
    with os.scandir(ticket.parent) as siblings:
        for entry in siblings:
            if entry.name >= ticket.name or not (
                entry.name.startswith(prefix) and entry.name.endswith(".wait")
            ):
                continue
            try:
                meta = entry.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(meta.st_mode):
                continue
            age = time.time() - meta.st_mtime
            if age >= _DEAD_PID_MIN_AGE_SECONDS and _abandoned_ticket(entry, prefix, meta):
                continue
            if age < stale_seconds:
                return False
    return True


def _reserve(path, owner_tag, stale_seconds, poll_seconds, timeout):
    # Keep the queue outside the lock. Legacy jobs still see exactly the
    # same atomic directory and one heartbeat. No queue manager is needed.
    prefix = f".{path.name}-render-"
    started = time.monotonic()
    waiting = False
    with tempfile.NamedTemporaryFile(
        prefix=f"{prefix}{time.time_ns():020d}-{os.getpid()}-", suffix=".wait", dir=path.parent
    ) as request:
        ticket = Path(request.name)
        while True:
            if _first(ticket, prefix, stale_seconds):
                try:
                    path.mkdir()
                    return
                except FileExistsError:
                    if _recover_expired(path, stale_seconds):
                        continue
            if not waiting:
                print(f"[gpu] {owner_tag} waiting for {path}", flush=True)
                waiting = True
            remaining = poll_seconds if timeout is None else timeout - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError(f"Timed out waiting for {path}")
            time.sleep(min(poll_seconds, remaining, stale_seconds / 4))


def _drop_marker(marker: Path) -> None:
    # On Windows an observer checking the PID can briefly have the file
    # open without FILE_SHARE_DELETE. Retry only our unique marker. If it
    # vanished, the caller must leave any replacement directory alone.
    for delay in (0.01, 0.02, 0.04, 0.08, 0.16, 0.32):
        try:
            marker.unlink()
            return
        except OSError as exc:
            if getattr(exc, "winerror", None) != 32:  # ERROR_SHARING_VIOLATION
                raise
            time.sleep(delay)
    marker.unlink()


@contextmanager
def acquire_rtx4090_lock(
    lock_path: Path | str | None = None,
    *,
    owner_tag: str = "showcase",
    stale_seconds: float = 600,
    poll_seconds: float = 1,
    timeout: float | None = None,
) -> Iterator[Path]:
    if stale_seconds <= 0 or poll_seconds <= 0:
        raise ValueError("GPU lease and poll intervals must be positive")
    path = resolve_lock_path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _reserve(path, owner_tag, stale_seconds, poll_seconds, timeout)

    # A unique filename prevents an old job from removing a replacement lease.
    marker = path / f"render-{uuid.uuid4().hex}.lock"
    stopped = threading.Event()

    def heartbeat():
        while not stopped.wait(min(30, stale_seconds / 4)):
            try:
                os.utime(marker, None)
                os.utime(path, None)  # Also visible to legacy directory-only waiters.
            except FileNotFoundError:
                return

    worker = threading.Thread(target=heartbeat, name="gpu-lease", daemon=True)
    try:
        marker.write_text(f"{owner_tag}\npid={os.getpid()}\n", encoding="utf-8")
        worker.start()
        yield path
    finally:
        stopped.set()
        if worker.ident is not None:
            worker.join()
        try:
            _drop_marker(marker)
            path.rmdir()
        except FileNotFoundError:
            pass
        except OSError as exc:
            print(f"[gpu] Failed to release {path}: {exc}", flush=True)
